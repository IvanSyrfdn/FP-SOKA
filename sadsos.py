"""SA-DSOS v3 - DSOS berbantuan surrogate: operator DSOS (mutualism/commensalism/parasitism) menghasilkan
beberapa kandidat, surrogate memilih yang terbaik, evaluator RESMI menentukan diterima atau tidak (greedy).

Representasi : satu organisme = (assign[n], prio[n]); satu "gen" = pasangan (VM, prio) milik satu task.
Fitness      : surrogate numpy cepat (rumus sama dengan oracle, memakai estimasi) -> gratis.
Evaluator    : hanya kandidat terbaik menurut surrogate yang dikirim ke evaluate() (memakai FE).
Operator     : mutualism / commensalism / parasitism versi diskret (lihat fungsi di bawah).
"""
import math
import sys
import time

import numpy as np

from soka_sdk import BudgetExhausted, run

# ------------------------------------------------------------------ parameter
POP = 10          # ukuran ekosistem (tiap organisme dinilai dengan evaluator resmi)
SMAX = 0.06       # fraksi maksimum gen yang berubah per langkah mutualism/commensalism
PMAX = 0.10       # fraksi maksimum task yang dipindah oleh parasite
P_SWAP = 0.30     # peluang parasite juga menukar prio beberapa pasang task di VM yang sama
K_EVAL = 4        # kandidat resmi per ronde (naik otomatis bila FE berlimpah dibanding CPU)
CPU_FRAC = 0.80   # berhenti pada 80% CPU limit
DSOS_FRAC = 0.25  # porsi CPU maksimum untuk fase DSOS (0 = langsung penyempurnaan lokal)
STAG_GENS = 80    # fase DSOS berhenti lebih awal bila surrogate terbaik tak membaik selama sekian generasi
M_START = 8       # jumlah organisme DSOS teratas yang dievaluasi resmi di akhir fase DSOS
NB = 60           # tetangga per ronde penyempurnaan
KMAX = 12         # batas kandidat resmi per ronde
STALL = 25        # ronde tanpa perbaikan sebelum pindah ke solusi elit lain
N_ELITE = 6
LATE_TOL = 0.05
CV = 0.35         # koefisien variasi noise durasi untuk surrogate probabilistik (0 = surrogate polos)
ZM = 0.0          # pengali sigma untuk koreksi makespan (E[max] > max E)


def _ndtr(z):
    """CDF normal baku via aproksimasi erf Abramowitz-Stegun 7.1.26 (galat < 1.5e-7), hanya numpy."""
    x = np.abs(z) / math.sqrt(2.0)
    t = 1.0 / (1.0 + 0.3275911 * x)
    poly = ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t
    erf = 1.0 - poly * np.exp(-x * x)
    return 0.5 * (1.0 + np.where(z >= 0, erf, -erf))


# ------------------------------------------------------------------ surrogate cepat
class Fast:
    def __init__(self, p):
        self.n, self.m = p.n, p.m
        self.L = np.asarray(p.est_length, float)
        self.mips = np.asarray(p.mips, float)
        self.pes = np.asarray(p.pes, int)
        self.rate = np.asarray(p.rate, float)
        w = p.weights
        self.wM, self.wC, self.wI = w["makespan"], w["cost"], w["imbalance"]
        self.wS = w.get("sla", 0.0) if p.deadline is not None else 0.0
        self.wR = w.get("response", 0.0)
        self.lam = w.get("lambda", 3.0)
        self.Mn, self.Cn = p.bounds["makespan_norm"], p.bounds["cost_norm"]
        self.D = p.constraints.get("deadline_s")
        self.Cmax = p.constraints.get("cost_max")
        self.dl = None if p.deadline is None else np.asarray(p.deadline, float)
        self.ids = np.arange(self.n)
        self.multi = bool((self.pes > 1).any())
        self.cv, self.zm = CV, ZM

    def load(self, a):
        et = self.L / self.mips[a]
        return np.bincount(a, weights=et, minlength=self.m) / self.pes

    def fitness(self, a, pr):
        n, m = self.n, self.m
        et = self.L / self.mips[a]
        order = np.lexsort((self.ids, pr, a))
        a_s, et_s = a[order], et[order]
        new = np.empty(n, bool)
        new[0] = True
        new[1:] = a_s[1:] != a_s[:-1]
        starts = np.flatnonzero(new)
        seg = np.cumsum(new) - 1
        cs = np.cumsum(et_s)
        fin_s = cs - (cs[starts] - et_s[starts])[seg]
        prob = self.cv > 0
        if prob:  # akumulasi varian durasi (independen) sepanjang antrean
            et2 = et_s * et_s
            c2 = np.cumsum(et2)
            var_s = c2 - (c2[starts] - et2[starts])[seg]
        if self.multi:  # VM multi-PE: task berikutnya ke PE yang paling cepat kosong
            ends = np.r_[starts[1:], n].tolist()
            etl = et_s.tolist()
            e2l = et2.tolist() if prob else None
            for s0, s1, j in zip(starts.tolist(), ends, a_s[starts].tolist()):
                k = int(self.pes[j])
                if k == 1:
                    continue
                f = [0.0] * k
                fv = [0.0] * k
                for pos in range(s0, s1):
                    x = f.index(min(f))
                    f[x] += etl[pos]
                    fin_s[pos] = f[x]
                    if prob:
                        fv[x] += e2l[pos]
                        var_s[pos] = fv[x]
        if prob:
            sig = self.cv * np.sqrt(var_s) + 1e-9
            M = float((fin_s + self.zm * sig).max())
        else:
            M = float(fin_s.max())
        cost = float(np.dot(et, self.rate[a]))
        B = np.bincount(a, weights=et, minlength=m) / self.pes
        meanB = float(B.mean())
        di = float((B.max() - B.min()) / meanB) if meanB > 0 else 0.0
        F = self.wM * M / self.Mn + self.wC * cost / self.Cn + self.wI * di
        if self.wR:
            F += self.wR * float(fin_s.mean()) / self.Mn
        if self.dl is not None and self.wS:
            mu = fin_s - self.dl[order]
            if prob:
                z = mu / sig
                tard = float((mu * _ndtr(z) + sig * np.exp(-0.5 * z * z) / math.sqrt(2 * math.pi)).mean())
                late = float(_ndtr((mu - LATE_TOL) / sig).mean())
            else:
                tard = float(np.maximum(mu, 0.0).mean())
                late = float((mu > LATE_TOL).mean())
            F += self.wS * (tard / self.Mn + late)
        pen = 0.0
        if self.D:
            pen += max(0.0, M - self.D) / self.D
        if self.Cmax:
            pen += max(0.0, cost - self.Cmax) / self.Cmax
        return F + self.lam * pen


# ------------------------------------------------------------------ heuristik awal
def edd_mct(problem):
    free = [[0.0] * problem.pes[j] for j in range(problem.m)]
    key = problem.deadline if problem.deadline else list(range(problem.n))
    order = sorted(range(problem.n), key=lambda i: key[i])
    assign = [0] * problem.n
    for i in order:
        bj, bt = None, float("inf")
        for j in problem.eligible_vms(i):
            t = min(free[j]) + problem.est_length[i] / problem.mips[j]
            if t < bt:
                bj, bt = j, t
        k = free[bj].index(min(free[bj]))
        free[bj][k] = bt
        assign[i] = bj
    return np.array(assign, dtype=np.int64), np.array(key, dtype=float)


CAND = 12         # kandidat per langkah operator; surrogate memilih 1 untuk dievaluasi resmi
Q_EVAL = 1        # kandidat resmi per langkah operator (naik otomatis bila FE berlimpah vs CPU)
MOVES = 3         # maksimum perubahan per kandidat parasite


# ------------------------------------------------------------------ SA-DSOS
def solve(problem, evaluate, rng):
    nr = np.random.default_rng(rng.randrange(2 ** 32))
    n, m = problem.n, problem.m
    fast = Fast(problem)
    elig = [np.array(problem.eligible_vms(i), dtype=np.int64) for i in range(n)]
    E = np.zeros((n, m), dtype=bool)
    for i in range(n):
        E[i, elig[i]] = True
    all_elig = bool(E.all())
    cpu_deadline = CPU_FRAC * problem.cpu_limit_s

    def rand_vm(idx):
        if all_elig:
            return nr.integers(0, m, size=len(idx))
        return np.array([elig[k][int(nr.integers(len(elig[k])))] for k in idx], dtype=np.int64)

    def pick_vm(t, exclude):
        c = elig[t]
        if len(c) > 1:
            c = c[c != exclude]
        return int(c[int(nr.integers(len(c)))])

    sa, sp = edd_mct(problem)
    seen = set()

    def official(cands):
        """Evaluasi resmi (dedupe). Mengembalikan [(fitness, a, p)] untuk yang benar-benar dievaluasi."""
        todo = []
        for a, p in cands:
            h = a.tobytes() + p.tobytes()
            if h not in seen and len(todo) < evaluate.remaining:
                seen.add(h)
                todo.append((a, p))
        if not todo:
            return []
        res = evaluate([(a.tolist(), p.tolist()) for a, p in todo])
        return [(r.fitness, a, p) for (a, p), r in zip(todo, res) if r.feasible and r.fitness is not None]

    def small_move(a, p, crit):
        """Satu langkah tetangga bertarget (dipakai parasite & inisialisasi)."""
        u = nr.random()
        if u < 0.45:
            t = int(nr.integers(n))
            a[t] = pick_vm(t, a[t])
        elif u < 0.70:
            idx = np.flatnonzero(a == crit)
            if len(idx):
                t = int(idx[int(nr.integers(len(idx)))])
                a[t] = pick_vm(t, a[t])
        elif u < 0.85:
            t1, t2 = int(nr.integers(n)), int(nr.integers(n))
            if E[t1, a[t2]] and E[t2, a[t1]]:
                a[t1], a[t2] = a[t2], a[t1]
        else:
            t = int(nr.integers(n))
            same = np.flatnonzero(a == a[t])
            if len(same) > 1:
                s2 = int(same[int(nr.integers(len(same)))])
                p[t], p[s2] = p[s2], p[t]

    A = np.empty((POP, n), dtype=np.int64)
    Pr = np.empty((POP, n), dtype=float)
    Fo = np.full(POP, math.inf)
    stats = {"gens": 0, "acc": 0, "tried": 0}
    try:
        # ---- inisialisasi: organisme 0 = EDD-MCT; lainnya = EDD-MCT + sedikit langkah acak
        crit0 = int(np.argmax(fast.load(sa)))
        init = [(sa.copy(), sp.copy())]
        for i in range(1, POP):
            a, p = sa.copy(), sp.copy()
            for _ in range(2 + 2 * i):
                small_move(a, p, crit0)
            init.append((a, p))
        res = official(init)
        pool = {a.tobytes() + p.tobytes(): f for f, a, p in res}
        for i, (a, p) in enumerate(init):
            A[i], Pr[i] = a, p
            Fo[i] = pool.get(a.tobytes() + p.tobytes(), math.inf)

        def propose(cands):
            """Surrogate memilih kandidat terbaik dari beberapa calon, evaluator resmi menilainya."""
            sc = [fast.fitness(a, p) for a, p in cands]
            q = Q_EVAL
            if stats.get("cost") is not None:
                gens_possible = max(1.0, (cpu_deadline - time.process_time()) / stats["cost"])
                if evaluate.remaining / (4 * POP) > gens_possible:
                    q = min(6, max(1, math.ceil(evaluate.remaining / (4 * POP * gens_possible))))
            best_idx = np.argsort(sc)[:q]
            out = official([cands[i] for i in best_idx])
            stats["tried"] += len(out)
            return min(out, key=lambda r: r[0]) if out else None

        def other(i):
            j = int(nr.integers(POP - 1))
            return j + 1 if j >= i else j

        while evaluate.remaining > 0:
            if time.process_time() >= cpu_deadline:
                break
            g0 = time.process_time()
            for i in range(POP):
                if evaluate.remaining <= 0:
                    break
                b = int(np.argmin(Fo))
                crit = int(np.argmax(fast.load(A[b])))
                # ---- mutualism: i dan j sama-sama tertarik ke organisme terbaik
                j = other(i)
                for x, y in ((i, j), (j, i)):
                    cands = []
                    for _ in range(CAND):
                        BF = int(nr.integers(1, 3))
                        r = nr.random() * SMAX
                        mb = nr.random(n) < min(1.0, r * BF)
                        mm = (nr.random(n) < r) & ~mb
                        na, npr = A[x].copy(), Pr[x].copy()
                        na[mb], npr[mb] = A[b][mb], Pr[b][mb]
                        na[mm], npr[mm] = A[y][mm], Pr[y][mm]
                        cands.append((na, npr))
                    r_ = propose(cands)
                    if r_ and r_[0] < Fo[x]:
                        Fo[x], A[x], Pr[x] = r_[0], r_[1], r_[2]
                        stats["acc"] += 1
                if evaluate.remaining <= 0:
                    break
                # ---- commensalism: i diuntungkan oleh (best - j)
                j = other(i)
                cands = []
                for _ in range(CAND):
                    r = nr.random() * SMAX
                    mk = (A[b] != A[j]) & (nr.random(n) < r)
                    na, npr = A[i].copy(), Pr[i].copy()
                    if nr.random() < 0.5:
                        na[mk], npr[mk] = A[b][mk], Pr[b][mk]
                    else:
                        idx = np.flatnonzero(mk)
                        na[idx] = rand_vm(idx)
                    cands.append((na, npr))
                r_ = propose(cands)
                if r_ and r_[0] < Fo[i]:
                    Fo[i], A[i], Pr[i] = r_[0], r_[1], r_[2]
                    stats["acc"] += 1
                if evaluate.remaining <= 0:
                    break
                # ---- parasitism: parasit dari i menggantikan organisme acak j bila lebih baik (resmi)
                j = other(i)
                cands = []
                for _ in range(CAND):
                    na, npr = A[i].copy(), Pr[i].copy()
                    for _ in range(1 + int(nr.integers(MOVES))):
                        small_move(na, npr, crit)
                    cands.append((na, npr))
                r_ = propose(cands)
                if r_ and r_[0] < Fo[j]:
                    Fo[j], A[j], Pr[j] = r_[0], r_[1], r_[2]
                    stats["acc"] += 1
            dt = time.process_time() - g0
            stats["cost"] = dt if stats.get("cost") is None else 0.7 * stats["cost"] + 0.3 * dt
            stats["gens"] += 1
    except BudgetExhausted:
        pass
    b = int(np.argmin(Fo))
    print(f"[sa-dsos] FE={evaluate.used} gens={stats['gens']} accepted={stats['acc']}/{stats['tried']} "
          f"best_official={Fo[b]:.5g} cpu={time.process_time():.1f}s", file=sys.stderr)
    if not math.isfinite(Fo[b]):
        return sa.tolist(), sp.tolist()
    return A[b].tolist(), Pr[b].tolist()


if __name__ == "__main__":
    run(solve)
