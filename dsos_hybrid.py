"""Evaluator-guided local search dengan surrogate (+ opsi fase DSOS: DSOS_FRAC > 0).

Default (DSOS_FRAC=0): penyempurnaan murni, terbaik di ablation. Tetangga bertarget dengan bobot ukuran task;
surrogate numpy menyaring tetangga, evaluator RESMI menentukan diterima atau tidak.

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
POP = 24          # ukuran ekosistem
SMAX = 0.20       # fraksi maksimum gen yang berubah per langkah mutualism/commensalism
PMAX = 0.10       # fraksi maksimum task yang dipindah oleh parasite
P_SWAP = 0.30     # peluang parasite juga menukar prio beberapa pasang task di VM yang sama
K_EVAL = 4        # kandidat resmi per ronde (naik otomatis bila FE berlimpah dibanding CPU)
CPU_FRAC = 0.80   # berhenti pada 80% CPU limit
DSOS_FRAC = 0.0   # porsi CPU untuk fase DSOS. 0 = penyempurnaan murni (terbaik di ablation); 0.25 = hybrid DSOS+penyempurnaan
STAG_GENS = 80    # fase DSOS berhenti lebih awal bila surrogate terbaik tak membaik selama sekian generasi
M_START = 8       # jumlah organisme DSOS teratas yang dievaluasi resmi di akhir fase DSOS
NB = 60           # tetangga per ronde penyempurnaan
KMAX = 12         # batas kandidat resmi per ronde
STALL = 25        # ronde tanpa perbaikan sebelum pindah ke solusi elit lain
N_ELITE = 6
WALL_FRAC = 0.75  # berhenti juga bila waktu dinding > 75% batas wall (jaga dari TLE saat evaluator lambat)
LOOK = False      # lookahead surrogate (tidak terbukti membantu; dimatikan)
SIZE_BIAS = 0.5   # peluang memilih task dengan bobot panjang (task besar lebih berpengaruh)
LOOK_MAX = 3000   # maksimum evaluasi surrogate per ronde
STEP_NB = 24      # tetangga per langkah rantai lookahead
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


# ------------------------------------------------------------------ hybrid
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
    wall0 = time.monotonic()
    wall_deadline = WALL_FRAC * problem.time_limit_s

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

    # ---- evaluator resmi + arsip elit
    seen = set()
    elites = []  # (fitness resmi, a, p), terurut naik

    def official(cands):
        todo = []
        for a, p in cands:
            h = a.tobytes() + p.tobytes()
            if h not in seen and len(todo) < evaluate.remaining:
                seen.add(h)
                todo.append((a, p))
        if not todo:
            return []
        res = evaluate([(a.tolist(), p.tolist()) for a, p in todo])
        out = []
        for (a, p), r in zip(todo, res):
            if r.feasible and r.fitness is not None:
                out.append((r.fitness, a.copy(), p.copy()))
        elites.extend(out)
        elites.sort(key=lambda e: e[0])
        del elites[N_ELITE:]
        return out

    stats = {"gens": 0, "rounds": 0, "dsos_cpu": 0.0}
    try:
        official([(sa, sp)])

        # ================= FASE A: DSOS pada surrogate =================
        if DSOS_FRAC > 0:
            A = np.empty((POP, n), dtype=np.int64)
            Pr = np.empty((POP, n), dtype=float)
            for i in range(POP):
                A[i], Pr[i] = sa, sp
                if i > 0:
                    frac = 0.02 + 0.38 * (i / (POP - 1))
                    idx = np.flatnonzero(nr.random(n) < frac)
                    A[i, idx] = rand_vm(idx)
            F = np.array([fast.fitness(A[i], Pr[i]) for i in range(POP)])

            def other(i):
                j = int(nr.integers(POP - 1))
                return j + 1 if j >= i else j

            def take(base_a, base_p, donor, mask):
                na, npr = base_a.copy(), base_p.copy()
                na[mask] = A[donor][mask]
                npr[mask] = Pr[donor][mask]
                return na, npr

            def mutualism(i):
                j, b = other(i), int(np.argmin(F))
                cands = []
                for x, y in ((i, j), (j, i)):
                    BF = int(nr.integers(1, 3))
                    r = nr.random() * SMAX
                    mb = nr.random(n) < min(1.0, r * BF)
                    mm = (nr.random(n) < r) & ~mb
                    na, npr = take(A[x], Pr[x], b, mb)
                    na[mm], npr[mm] = A[y][mm], Pr[y][mm]
                    cands.append((x, na, npr, fast.fitness(na, npr)))
                for x, na, npr, f in cands:
                    if f < F[x]:
                        A[x], Pr[x], F[x] = na, npr, f

            def commensalism(i):
                j, b = other(i), int(np.argmin(F))
                r = nr.random() * SMAX
                mk = (A[b] != A[j]) & (nr.random(n) < r)
                if nr.random() < 0.5:
                    na, npr = take(A[i], Pr[i], b, mk)
                else:
                    na, npr = A[i].copy(), Pr[i].copy()
                    idx = np.flatnonzero(mk)
                    na[idx] = rand_vm(idx)
                f = fast.fitness(na, npr)
                if f < F[i]:
                    A[i], Pr[i], F[i] = na, npr, f

            def parasitism(i):
                j = other(i)
                na, npr = A[i].copy(), Pr[i].copy()
                k = max(1, int(nr.random() * PMAX * n))
                idx = nr.choice(n, size=k, replace=False)
                na[idx] = rand_vm(idx)
                if nr.random() < P_SWAP:
                    for _ in range(max(1, k // 3)):
                        x = int(nr.integers(n))
                        same = np.flatnonzero(na == na[x])
                        y = int(same[int(nr.integers(len(same)))])
                        npr[x], npr[y] = npr[y], npr[x]
                f = fast.fitness(na, npr)
                if f < F[j]:
                    A[j], Pr[j], F[j] = na, npr, f

            t_end = DSOS_FRAC * cpu_deadline
            best_s, stag = float(F.min()), 0
            while time.process_time() < t_end and stag < STAG_GENS:
                for i in range(POP):
                    mutualism(i)
                    commensalism(i)
                    parasitism(i)
                stats["gens"] += 1
                cur = float(F.min())
                if cur < best_s - 1e-9:
                    best_s, stag = cur, 0
                else:
                    stag += 1
            stats["dsos_cpu"] = time.process_time()
            top = np.argsort(F)[: min(M_START, max(1, evaluate.remaining))]
            official([(A[i].copy(), Pr[i].copy()) for i in top])

        # ================= FASE B: penyempurnaan dipandu fitness resmi =================
        if not elites:  # pengaman: seed belum punya nilai resmi
            elites.append((math.inf, sa.copy(), sp.copy()))
        cur_f, cur_a, cur_p = elites[0]
        stall, round_cost = 0, None

        cumw = np.cumsum(fast.L) / float(fast.L.sum())

        def pick_task():
            if SIZE_BIAS > 0 and nr.random() < SIZE_BIAS:
                return min(n - 1, int(np.searchsorted(cumw, nr.random())))
            return int(nr.integers(n))

        def neighbor(a, p, crit):
            na, npr = a.copy(), p.copy()
            for _ in range(1 + int(nr.random() < 0.3)):
                u = nr.random()
                if u < 0.45:                                     # pindah task ke VM lain
                    t = pick_task()
                    na[t] = pick_vm(t, na[t])
                elif u < 0.70:                                   # keluarkan task dari VM paling terbebani
                    idx = np.flatnonzero(na == crit)
                    if len(idx):
                        if SIZE_BIAS > 0 and nr.random() < SIZE_BIAS:
                            w = np.cumsum(fast.L[idx])
                            t = int(idx[min(len(idx) - 1, int(np.searchsorted(w, nr.random() * w[-1])))])
                        else:
                            t = int(idx[int(nr.integers(len(idx)))])
                        na[t] = pick_vm(t, na[t])
                elif u < 0.85:                                   # tukar VM dua task
                    t1, t2 = pick_task(), pick_task()
                    if E[t1, na[t2]] and E[t2, na[t1]]:
                        na[t1], na[t2] = na[t2], na[t1]
                else:                                            # tukar urutan dua task di VM yang sama
                    t = pick_task()
                    same = np.flatnonzero(na == na[t])
                    if len(same) > 1:
                        s2 = int(same[int(nr.integers(len(same)))])
                        npr[t], npr[s2] = npr[s2], npr[t]
            return na, npr

        eval_cost = None  # detik CPU per evaluasi surrogate (EMA)
        while evaluate.remaining > 0:
            avail = cpu_deadline - time.process_time()
            if avail <= 0 or time.monotonic() - wall0 > wall_deadline:
                break
            t0 = time.process_time()
            k = 4
            if round_cost is not None:
                rounds_possible = max(1.0, avail / round_cost)
                if evaluate.remaining / k > rounds_possible:
                    k = min(KMAX, math.ceil(evaluate.remaining / rounds_possible))
            # anggaran evaluasi surrogate untuk ronde ini: bagi rata sisa CPU ke sisa ronde (FE-bound -> lebih dalam)
            n_eval = NB
            if LOOK and eval_cost is not None:
                rounds_left = max(1.0, evaluate.remaining / k)
                n_eval = int(min(LOOK_MAX, max(NB, 0.9 * avail / rounds_left / eval_cost)))
            # langkah 1: tetangga langsung dari solusi saat ini
            crit = int(np.argmax(fast.load(cur_a)))
            nbs = [neighbor(cur_a, cur_p, crit) for _ in range(NB)]
            sc = np.array([fast.fitness(a, p) for a, p in nbs])
            used = NB
            order1 = np.argsort(sc)
            cand = [nbs[i] for i in order1[:max(2, k // 2)]]
            # lookahead: rantai langkah surrogate menurun; titik di kedalaman 2,4,8,... jadi kandidat tambahan
            if LOOK and n_eval > NB:
                head_a, head_p, head_s = nbs[order1[0]][0], nbs[order1[0]][1], float(sc[order1[0]])
                chain, depth = [], 1
                while used + STEP_NB <= n_eval:
                    hc = int(np.argmax(fast.load(head_a)))
                    nb2 = [neighbor(head_a, head_p, hc) for _ in range(STEP_NB)]
                    sc2 = np.array([fast.fitness(a, p) for a, p in nb2])
                    used += STEP_NB
                    i2 = int(np.argmin(sc2))
                    if sc2[i2] >= head_s:
                        break
                    head_a, head_p, head_s = nb2[i2][0], nb2[i2][1], float(sc2[i2])
                    depth += 1
                    if depth >= 2 and (depth & (depth - 1)) == 0:
                        chain.append((head_a, head_p))
                if depth >= 2:
                    chain.append((head_a, head_p))
                cand += chain[::-1][: max(2, k - len(cand))]
            else:
                cand = [nbs[i] for i in order1[:k]]
            res = official(cand[: max(k, len(cand))] if LOOK else cand[:k])
            better = [r for r in res if r[0] < cur_f]
            if better:
                cur_f, cur_a, cur_p = min(better, key=lambda r: r[0])
                stall = 0
            else:
                stall += 1
                if stall >= STALL and len(elites) > 1:
                    _, cur_a, cur_p = elites[int(nr.integers(len(elites)))]
                    cur_f = evaluate_best(elites, cur_a)
                    stall = 0
            dt = time.process_time() - t0
            eval_cost = dt / used if eval_cost is None else 0.7 * eval_cost + 0.3 * dt / used
            round_cost = dt if round_cost is None else 0.7 * round_cost + 0.3 * dt
            stats["rounds"] += 1
    except BudgetExhausted:
        pass
    bf = elites[0][0] if elites else math.nan
    print(f"[hybrid] FE={evaluate.used} dsos_gens={stats['gens']} dsos_cpu={stats['dsos_cpu']:.1f}s "
          f"rounds={stats['rounds']} best_official={bf:.5g} cpu={time.process_time():.1f}s", file=sys.stderr)
    if not elites:
        return sa.tolist(), sp.tolist()
    return elites[0][1].tolist(), elites[0][2].tolist()


def evaluate_best(elites, a):
    """Fitness resmi (yang sudah diketahui) untuk solusi elit tertentu."""
    for f, ea, _ in elites:
        if ea is a:
            return f
    return math.inf


if __name__ == "__main__":
    run(solve)
