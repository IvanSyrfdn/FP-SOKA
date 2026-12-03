"""SSLS - Size-biased Surrogate-assisted Local Search untuk SOKA task scheduler.

Ide singkat
  1. Mulai dari EDD-MCT (urutkan task menurut deadline, tiap task ke VM yang paling cepat selesai).
  2. Ulangi: dari solusi resmi terbaik saat ini, buat banyak tetangga (gratis), nilai SEMUA tetangga dengan
     surrogate numpy (gratis), kirim hanya beberapa terbaik ke evaluator (1 FE per kandidat).
  3. Solusi baru diterima hanya bila fitness RESMI-nya lebih baik (surrogate hanya penyaring, bukan hakim).

Tiga ide khusus
  - Surrogate probabilistik: SLA dihitung sebagai ekspektasi di bawah noise durasi (CV), bukan satu titik.
  - Tetangga berbobot ukuran: task besar lebih sering dipilih karena paling memengaruhi makespan dan cost.
  - Anggaran adaptif: jumlah kandidat resmi per ronde dihitung agar FE dan waktu CPU habis berbarengan.

Constraint
  - RAM    : semua operator hanya memilih VM dari problem.eligible_vms(i) (solusi selalu feasible).
  - Deadline: ada di fitness (surrogate dan evaluator); operator menukar urutan (prio) task di satu VM.
  - Cost cap: penalty dihitung di surrogate (sama dengan evaluator) sehingga ikut menyaring tetangga.
"""
import hashlib
import math
import sys
import time

import numpy as np

from soka_sdk import BudgetExhausted, run

# ------------------------------------------------------------------ parameter
CV = 0.35          # koefisien variasi noise durasi (terukur dari data public: aktual/estimasi, std ~0.35)
SIZE_BIAS = 0.5    # peluang memilih task berbobot panjang (selain itu seragam)
NB = 60            # tetangga yang dinilai surrogate per ronde
K_BASE = 4         # kandidat resmi per ronde (naik otomatis bila FE berlimpah dibanding CPU)
K_MAX = 12         # batas atas kandidat resmi per ronde
STALL = 25         # ronde tanpa perbaikan sebelum pindah ke solusi elit lain
N_ELITE = 6        # ukuran arsip elit
CPU_FRAC = 0.80    # berhenti di 80% CPU limit
WALL_FRAC = 0.75   # berhenti di 75% batas waktu dinding (jaga dari TLE)
LATE_TOL = 0.05    # task terlambat bila selesai > deadline + 0.05 s (sama dengan evaluator)
CAP_MARGIN = 1.0   # kalibrasi skala durasi sudah cenderung overshoot ~2% (konservatif), tanpa margin tambahan
D_MARGIN = 0.95    # batas makespan global (jika ada): E[max] > max E, jadi sedikit lebih ketat
REPAIR_FRAC = 0.20 # porsi maksimum CPU untuk fase perbaikan cap di surrogate (tanpa FE)


def _ndtr(z):
    """CDF normal baku (aproksimasi erf Abramowitz-Stegun 7.1.26, galat < 1.5e-7)."""
    x = np.abs(z) / math.sqrt(2.0)
    t = 1.0 / (1.0 + 0.3275911 * x)
    poly = ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t
    erf = 1.0 - poly * np.exp(-x * x)
    return 0.5 * (1.0 + np.where(z >= 0, erf, -erf))


# ------------------------------------------------------------------ surrogate cepat
class Surrogate:
    """Fitness dari ESTIMASI durasi; rumus sama dengan evaluator. CV > 0 -> SLA berupa ekspektasi."""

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
        self.D_raw, self.cap_raw = p.constraints.get("deadline_s"), p.constraints.get("cost_max")
        self.has_limits = bool(self.D_raw or self.cap_raw)
        self.L0 = self.L.copy()                        # estimasi asli; self.L bisa diskalakan oleh kalibrasi
        self.limits(margin=False)
        self.last_pen = 0.0
        self.dl = None if p.deadline is None else np.asarray(p.deadline, float)
        self.ids = np.arange(self.n)
        self.multi = bool((self.pes > 1).any())

    def limits(self, margin):
        """Pasang batas cost cap / makespan global; margin=True -> sedikit lebih ketat (untuk pencarian)."""
        self.D = self.D_raw * D_MARGIN if (self.D_raw and margin) else self.D_raw
        self.Cmax = self.cap_raw * CAP_MARGIN if (self.cap_raw and margin) else self.cap_raw

    def calibrate(self, a, p, f_true):
        """Cari faktor skala durasi k (aktual ~ k x estimasi) agar fitness surrogate = fitness resmi solusi (a, p)."""
        self.limits(margin=False)
        lo, hi = 0.8, 2.2
        for _ in range(20):
            mid = 0.5 * (lo + hi)
            self.L = self.L0 * mid
            if self.fitness(a, p) < f_true:
                lo = mid
            else:
                hi = mid
        k = 0.5 * (lo + hi)
        self.L = self.L0 * k
        self.limits(margin=True)
        return k

    def load(self, a):
        """Beban (detik kerja / jumlah core) tiap VM; dipakai untuk mencari VM paling terbebani."""
        return np.bincount(a, weights=self.L / self.mips[a], minlength=self.m) / self.pes

    def fitness(self, a, pr):
        n, m = self.n, self.m
        et = self.L / self.mips[a]
        order = np.lexsort((self.ids, pr, a))          # urutan: VM, lalu prio, lalu id
        a_s, et_s = a[order], et[order]
        new = np.empty(n, bool)
        new[0] = True
        new[1:] = a_s[1:] != a_s[:-1]
        starts = np.flatnonzero(new)
        seg = np.cumsum(new) - 1
        cs = np.cumsum(et_s)
        fin_s = cs - (cs[starts] - et_s[starts])[seg]   # waktu selesai (VM 1 core)
        prob = CV > 0
        if prob:                                        # varian durasi menumpuk sepanjang antrean
            et2 = et_s * et_s
            c2 = np.cumsum(et2)
            var_s = c2 - (c2[starts] - et2[starts])[seg]
        if self.multi:                                  # VM 2 core: task ke core yang paling cepat kosong
            ends = np.r_[starts[1:], n].tolist()
            etl = et_s.tolist()
            e2l = et2.tolist() if prob else None
            for s0, s1, j in zip(starts.tolist(), ends, a_s[starts].tolist()):
                k = int(self.pes[j])
                if k == 1:
                    continue
                f, fv = [0.0] * k, [0.0] * k
                for pos in range(s0, s1):
                    x = f.index(min(f))
                    f[x] += etl[pos]
                    fin_s[pos] = f[x]
                    if prob:
                        fv[x] += e2l[pos]
                        var_s[pos] = fv[x]
        M = float(fin_s.max())
        cost = float(np.dot(et, self.rate[a]))
        B = np.bincount(a, weights=et, minlength=m) / self.pes
        meanB = float(B.mean())
        di = float((B.max() - B.min()) / meanB) if meanB > 0 else 0.0
        F = self.wM * M / self.Mn + self.wC * cost / self.Cn + self.wI * di
        if self.wR:
            F += self.wR * float(fin_s.mean()) / self.Mn
        if self.dl is not None and self.wS:
            mu = fin_s - self.dl[order]                 # keterlambatan (estimasi)
            if prob:
                sig = CV * np.sqrt(var_s) + 1e-9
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
        self.last_pen = pen
        return F + self.lam * pen


# ------------------------------------------------------------------ titik awal: EDD-MCT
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


# ------------------------------------------------------------------ SSLS
def solve(problem, evaluate, rng):
    nr = np.random.default_rng(rng.randrange(2 ** 32))
    n, m = problem.n, problem.m
    sur = Surrogate(problem)
    elig = [np.array(problem.eligible_vms(i), dtype=np.int64) for i in range(n)]
    E = np.zeros((n, m), dtype=bool)
    for i in range(n):
        E[i, elig[i]] = True
    cpu_deadline = CPU_FRAC * problem.cpu_limit_s
    wall0 = time.monotonic()
    wall_deadline = WALL_FRAC * problem.time_limit_s
    cumw = np.cumsum(sur.L) / float(sur.L.sum())       # untuk memilih task berbobot panjang

    # ---- evaluator resmi + arsip elit ------------------------------------------------------
    seen = set()          # digest solusi yang sudah dievaluasi (jangan buang FE untuk solusi yang sama)
    elites = []           # (fitness resmi, assign, prio), terurut naik
    marks = [0.10, 0.25, 0.50, 1.00]

    def official(cands):
        todo = []
        for a, p in cands:
            h = hashlib.blake2b(a.tobytes() + p.tobytes(), digest_size=16).digest()  # 16 byte, bukan 16 KB
            if h not in seen and len(todo) < evaluate.remaining:
                seen.add(h)
                todo.append((a, p))
        if not todo:
            return []
        res = evaluate([(a.tolist(), p.tolist()) for a, p in todo])      # <-- memakai FE
        out = [(r.fitness, a.copy(), p.copy()) for (a, p), r in zip(todo, res)
               if r.feasible and r.fitness is not None]
        elites.extend(out)
        elites.sort(key=lambda e: e[0])
        del elites[N_ELITE:]
        while marks and evaluate.used >= marks[0] * problem.budget and elites:
            print(f"[trace] FE={evaluate.used} ({marks.pop(0):.0%} budget) best_official={elites[0][0]:.4f} "
                  f"cpu={time.process_time():.1f}s", file=sys.stderr)
        return out

    # ---- operator tetangga -------------------------------------------------------------------
    def pick_task():
        if nr.random() < SIZE_BIAS:
            return min(n - 1, int(np.searchsorted(cumw, nr.random())))
        return int(nr.integers(n))

    def pick_vm(t, exclude):
        c = elig[t]
        if len(c) > 1:
            c = c[c != exclude]
        return int(c[int(nr.integers(len(c)))])

    def neighbor(a, p, crit):
        na, npr = a.copy(), p.copy()
        for _ in range(1 + int(nr.random() < 0.3)):    # 1 langkah (70%) atau 2 langkah (30%)
            u = nr.random()
            if u < 0.45:                               # (a) pindahkan satu task ke VM lain
                t = pick_task()
                na[t] = pick_vm(t, na[t])
            elif u < 0.70:                             # (b) keluarkan task dari VM paling terbebani
                idx = np.flatnonzero(na == crit)
                if len(idx):
                    if nr.random() < SIZE_BIAS:
                        w = np.cumsum(sur.L[idx])
                        t = int(idx[min(len(idx) - 1, int(np.searchsorted(w, nr.random() * w[-1])))])
                    else:
                        t = int(idx[int(nr.integers(len(idx)))])
                    na[t] = pick_vm(t, na[t])
            elif u < 0.85:                             # (c) tukar VM dua task (bila sama-sama eligible)
                t1, t2 = pick_task(), pick_task()
                if E[t1, na[t2]] and E[t2, na[t1]]:
                    na[t1], na[t2] = na[t2], na[t1]
            else:                                      # (d) tukar urutan (prio) dua task di VM yang sama
                t = pick_task()
                same = np.flatnonzero(na == na[t])
                if len(same) > 1:
                    s2 = int(same[int(nr.integers(len(same)))])
                    npr[t], npr[s2] = npr[s2], npr[t]
        return na, npr

    def repair(a, p):
        """Bila ada cost cap / batas makespan: turunkan penalty memakai surrogate saja (0 FE)."""
        f = sur.fitness(a, p)
        t_stop = time.process_time() + REPAIR_FRAC * cpu_deadline
        idle = 0
        while sur.last_pen > 0 and idle < 30 and time.process_time() < t_stop:
            crit = int(np.argmax(sur.load(a)))
            nbs = [neighbor(a, p, crit) for _ in range(NB)]
            sc = np.array([sur.fitness(x, y) for x, y in nbs])
            i = int(np.argmin(sc))
            if sc[i] < f:
                a, p, f = nbs[i][0], nbs[i][1], float(sc[i])
                idle = 0
            else:
                idle += 1
            sur.fitness(a, p)                          # perbarui last_pen untuk solusi saat ini
        return a, p

    sa, sp = edd_mct(problem)
    rounds = 0
    try:
        official([(sa, sp)])                           # FE pertama: titik awal EDD-MCT
        if sur.has_limits and elites:                  # instance dengan cost cap / batas makespan:
            k = sur.calibrate(sa, sp, elites[0][0])    #   1) kalibrasi skala durasi dari fitness resmi awal
            ra, rp = repair(sa, sp)                    #   2) turunkan penalty di surrogate (0 FE)
            official([(ra, rp)])                       #   3) 1 FE untuk titik awal hasil perbaikan
            print(f"[cap] kalibrasi skala durasi k={k:.3f}", file=sys.stderr)
        if not elites:
            elites.append((math.inf, sa.copy(), sp.copy()))
        cur_f, cur_a, cur_p = elites[0]
        stall, round_cost = 0, None
        while evaluate.remaining > 0:
            avail = cpu_deadline - time.process_time()
            if avail <= 0 or time.monotonic() - wall0 > wall_deadline:
                break
            t0 = time.process_time()
            # anggaran adaptif: bila FE tersisa lebih banyak daripada ronde yang sempat dijalankan,
            # kirim lebih banyak kandidat per ronde (FE tidak terbuang saat CPU yang membatasi)
            k = K_BASE
            if round_cost is not None:
                rounds_possible = max(1.0, avail / round_cost)
                if evaluate.remaining / k > rounds_possible:
                    k = min(K_MAX, math.ceil(evaluate.remaining / rounds_possible))
            crit = int(np.argmax(sur.load(cur_a)))
            nbs = [neighbor(cur_a, cur_p, crit) for _ in range(NB)]
            sc = np.array([sur.fitness(a, p) for a, p in nbs])
            cand = [nbs[i] for i in np.argsort(sc)[:k]]  # k tetangga terbaik menurut surrogate
            res = official(cand)
            better = [r for r in res if r[0] < cur_f]
            if better:                                  # terima hanya bila fitness RESMI membaik
                cur_f, cur_a, cur_p = min(better, key=lambda r: r[0])
                stall = 0
            else:
                stall += 1
                if stall >= STALL and len(elites) > 1:  # macet: lompat ke solusi elit acak
                    cur_f, cur_a, cur_p = elites[int(nr.integers(len(elites)))]
                    stall = 0
            dt = time.process_time() - t0
            round_cost = dt if round_cost is None else 0.7 * round_cost + 0.3 * dt
            rounds += 1
    except BudgetExhausted:
        pass
    best = elites[0] if elites else (math.nan, sa, sp)
    print(f"[ssls] FE={evaluate.used}/{problem.budget} rounds={rounds} best_official={best[0]:.5g} "
          f"cpu={time.process_time():.1f}s wall={time.monotonic() - wall0:.1f}s", file=sys.stderr)
    return best[1].tolist(), best[2].tolist()


if __name__ == "__main__":
    run(solve)
