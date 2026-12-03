"""DSOS v1 - Discrete Symbiotic Organisms Search untuk SOKA task scheduler.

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


# ------------------------------------------------------------------ DSOS
def solve(problem, evaluate, rng):
    nr = np.random.default_rng(rng.randrange(2 ** 32))
    n, m = problem.n, problem.m
    fast = Fast(problem)
    elig = [np.array(problem.eligible_vms(i), dtype=np.int64) for i in range(n)]
    all_elig = all(len(e) == m for e in elig)
    cpu_deadline = CPU_FRAC * problem.cpu_limit_s

    def rand_vm(idx):
        if all_elig:
            return nr.integers(0, m, size=len(idx))
        return np.array([elig[k][int(nr.integers(len(elig[k])))] for k in idx], dtype=np.int64)

    # ---- inisialisasi ekosistem: organisme 0 = EDD-MCT, sisanya = versi terganggu
    sa, sp = edd_mct(problem)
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
            BF = int(nr.integers(1, 3))  # benefit factor 1 atau 2
            r = nr.random() * SMAX
            mb = nr.random(n) < min(1.0, r * BF)          # tarik gen dari organisme terbaik
            mm = (nr.random(n) < r) & ~mb                 # bagi gen dengan partner (mutual)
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
        if nr.random() < 0.5:                             # arah +: ikuti organisme terbaik
            na, npr = take(A[i], Pr[i], b, mk)
        else:                                             # arah -: menjauh, pindah acak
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
        if nr.random() < P_SWAP:                          # tukar prio dua task di VM yang sama
            for _ in range(max(1, k // 3)):
                x = int(nr.integers(n))
                same = np.flatnonzero(na == na[x])
                y = int(same[int(nr.integers(len(same)))])
                npr[x], npr[y] = npr[y], npr[x]
        f = fast.fitness(na, npr)
        if f < F[j]:
            A[j], Pr[j], F[j] = na, npr, f

    def generation():
        for i in range(POP):
            mutualism(i)
            commensalism(i)
            parasitism(i)

    # ---- evaluator resmi: simpan terbaik yang pernah dievaluasi
    seen = set()
    best = {"f": math.inf, "a": None, "p": None}

    def official(cands):
        todo = []
        for a, p in cands:
            h = a.tobytes() + p.tobytes()
            if h not in seen and len(todo) < evaluate.remaining:
                seen.add(h)
                todo.append((a, p))
        if not todo:
            return
        res = evaluate([(a.tolist(), p.tolist()) for a, p in todo])
        for (a, p), r in zip(todo, res):
            if r.feasible and r.fitness < best["f"]:
                best["f"], best["a"], best["p"] = r.fitness, a.copy(), p.copy()

    try:
        official([(sa, sp)])
        gen_cost, gens, rounds = None, 0, 0
        while evaluate.remaining > 0:
            now = time.process_time()
            avail = cpu_deadline - now
            if avail <= 0:
                break
            if gen_cost is None:
                t0 = time.process_time()
                generation()
                gen_cost = max(time.process_time() - t0, 1e-4)
                gens += 1
            gens_possible = max(1.0, avail / gen_cost)
            k = K_EVAL
            if evaluate.remaining / k > gens_possible:    # FE berlimpah vs CPU: evaluasi lebih banyak per ronde
                k = min(POP, math.ceil(evaluate.remaining / gens_possible))
                G = 1
            else:
                G = max(1, int(gens_possible / (evaluate.remaining / k)))
            t0 = time.process_time()
            for _ in range(G):
                generation()
                gens += 1
            gen_cost = 0.7 * gen_cost + 0.3 * max((time.process_time() - t0) / G, 1e-4)
            order = np.argsort(F)[:k]
            official([(A[i].copy(), Pr[i].copy()) for i in order])
            rounds += 1
    except BudgetExhausted:
        pass
    print(f"[dsos] FE={evaluate.used} rounds={rounds} gens={gens} best_official={best['f']:.5g} "
          f"best_surrogate={F.min():.5g} cpu={time.process_time():.1f}s", file=sys.stderr)
    if best["a"] is None:
        return sa.tolist(), sp.tolist()
    return best["a"].tolist(), best["p"].tolist()


if __name__ == "__main__":
    run(solve)
