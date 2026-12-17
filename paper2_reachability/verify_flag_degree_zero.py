#!/usr/bin/env python3
"""
verify_flag_degree_zero.py -- checks for the flag-manifold degree-zero theorem
(Paper II, Theorem "Degree zero on flag manifolds is topological", Appendix proof; cited in Paper I, Sec. V).

Claim P(N), N >= 3: two-forms y_1..y_N with e_1(y) = ... = e_N(y) = 0 have y_1^{N-1} y_2^{N-2} ... y_{N-1} = 0.

(A) Pfaffian-adjugate identities used in the base case, on random real skew 6x6 matrices:
    G G^# = Pf(G) I,  Pf(G^#) = -Pf(G)^2,  and G^# encodes the four-form gamma^2/2.
(B) Base case N = 3 on R^6: sample solutions of alpha^2 + beta^2 = 0 (equivalently e_1 = e_2 = 0) and check that
    y_1^2 y_2 = 0 and that y_1, y_2 together use at most four covectors.  Adversarial: try to solve the same system
    together with y_1^2 y_2 = t for t != 0 (must fail).
(C) N = 2 really is an exception: y_1 = e12, y_2 = -e12.
(D) Commuting square-zero ("Boolean") model, y_j = sum_a c_ja w_a with w_a = e^{2a-1} e^{2a}: e_k = 0 for all k
    iff sum_j prod_{a in S} c_ja = 0 for every nonempty S.  Search for solutions with nonzero top coefficient
    for N = 3 (m = 3) and N = 4 (m = 6).
numpy + scipy only.
"""
import sys
sys.dont_write_bytecode = True
import itertools
import numpy as np
from scipy.optimize import least_squares

rng = np.random.default_rng(16)
ok_all = True
def report(name, ok, msg):
    global ok_all
    ok_all &= bool(ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {msg}")

# ---------- exterior algebra on R^n: forms as dicts {sorted index tuple: coefficient} ----------
def wedge(f, g):
    out = {}
    for I, a in f.items():
        for J, b in g.items():
            if set(I) & set(J): continue
            seq = list(I) + list(J)
            # sign of the sorting permutation (count inversions)
            inv = sum(1 for p in range(len(seq)) for q in range(p + 1, len(seq)) if seq[p] > seq[q])
            K = tuple(sorted(seq))
            out[K] = out.get(K, 0.0) + (-1) ** inv * a * b
    return out
def add(*fs, coeffs=None):
    out = {}
    for k, f in enumerate(fs):
        c = 1.0 if coeffs is None else coeffs[k]
        for I, a in f.items(): out[I] = out.get(I, 0.0) + c * a
    return out
def two_form(vec, n):
    pairs = list(itertools.combinations(range(n), 2))
    return {p: v for p, v in zip(pairs, vec)}
def skew(vec, n):
    G = np.zeros((n, n))
    for (i, j), v in zip(itertools.combinations(range(n), 2), vec): G[i, j] = v; G[j, i] = -v
    return G
def comp(f, keys): return np.array([f.get(K, 0.0) for K in keys])

def pf(G):
    n = G.shape[0]
    if n == 0: return 1.0
    if n % 2: return 0.0
    s = 0.0
    for j in range(1, n):
        idx = [k for k in range(n) if k not in (0, j)]
        s += (-1) ** (j - 1) * G[0, j] * pf(G[np.ix_(idx, idx)])
    return s
def sharp(G):
    n = G.shape[0]; S = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            idx = [k for k in range(n) if k not in (i, j)]
            S[i, j] = (-1) ** (i + j) * pf(G[np.ix_(idx, idx)]); S[j, i] = -S[i, j]
    return S

print("=== Flag-manifold degree-zero lemma ===")
# (A)
e_gg, e_pf, e_enc = 0.0, 0.0, 0.0
keys4 = list(itertools.combinations(range(6), 4))
for _ in range(200):
    v = rng.standard_normal(15); G = skew(v, 6); S = sharp(G); p = pf(G)
    e_gg = max(e_gg, np.abs(G @ S - p * np.eye(6)).max() / max(1, abs(p)))
    e_pf = max(e_pf, abs(pf(S) + p ** 2) / max(1, p ** 2))
    g = two_form(v, 6); half_sq = {K: 0.5 * c for K, c in wedge(g, g).items()}
    # G^#_{ij} is, up to the sign (-1)^{i+j}, the coefficient of gamma^2/2 on the complementary four indices
    for (i, j) in itertools.combinations(range(6), 2):
        K = tuple(k for k in range(6) if k not in (i, j))
        e_enc = max(e_enc, abs(S[i, j] - (-1) ** (i + j) * half_sq.get(K, 0.0)))
report("(A) G G# = Pf(G) I", e_gg < 1e-12, f"max rel. error {e_gg:.1e} (200 random G)")
report("(A) Pf(G#) = -Pf(G)^2", e_pf < 1e-12, f"max rel. error {e_pf:.1e}")
report("(A) G# encodes gamma^2/2", e_enc < 1e-12, f"max error {e_enc:.1e}")

# (B) base case on R^6
n = 6; keys4 = list(itertools.combinations(range(n), 4)); keys6 = [tuple(range(6))]
def forms(x):
    y1 = two_form(x[:15], n); y2 = two_form(x[15:], n); return y1, y2
def e2_res(x):
    y1, y2 = forms(x)
    return comp(add(wedge(y1, y1), wedge(y1, y2), wedge(y2, y2)), keys4)
def omega3(x):
    y1, y2 = forms(x); return comp(wedge(wedge(y1, y1), y2), keys6)[0]
max_om, max_rank, n_sol, n_nontriv = 0.0, 0, 0, 0
for trial in range(150):
    x0 = rng.standard_normal(30)
    sol = least_squares(lambda x: np.concatenate([e2_res(x), [x @ x - 1.0]]), x0, xtol=1e-15, ftol=1e-15, gtol=1e-15,
                        max_nfev=4000)
    x = sol.x
    if np.abs(e2_res(x)).max() > 1e-10: continue
    n_sol += 1
    max_om = max(max_om, abs(omega3(x)))
    M = np.hstack([skew(x[:15], n), skew(x[15:], n)])
    sv = np.linalg.svd(M, compute_uv=False); r = int(np.sum(sv > 1e-7 * sv[0]))
    max_rank = max(max_rank, r)
    y1, y2 = forms(x)
    if np.abs(comp(wedge(y1, y1), keys4)).max() > 1e-6 or np.abs(comp(wedge(y1, y2), keys4)).max() > 1e-6: n_nontriv += 1
report("(B) solutions of e1 = e2 = 0 on R^6", n_sol >= 100, f"{n_sol} converged of 150 random starts, "
       f"{n_nontriv} with y1^2 or y1 y2 nonzero")
report("(B) y1^2 y2 vanishes on all of them", max_om < 1e-9, f"max |y1^2 y2| = {max_om:.1e}")
report("(B) at most four covectors", max_rank <= 4, f"max rank of [A B] = {max_rank}")
# adversarial: demand y1^2 y2 = t
best = np.inf
for t in (0.2, 0.05, 0.01):
    for trial in range(40):
        x0 = rng.standard_normal(30)
        sol = least_squares(lambda x: np.concatenate([e2_res(x), [x @ x - 1.0, omega3(x) - t]]), x0, max_nfev=4000)
        best = min(best, np.linalg.norm(sol.fun) / t)
report("(B) adversarial: y1^2 y2 = t together with e2 = 0", best > 1e-3,
       f"smallest relative residual {best:.2e} over t in (0.2, 0.05, 0.01), 120 starts (0 would be a counterexample)")

# (C) N = 2 exception
y1 = {(0, 1): 1.0}; y2 = {(0, 1): -1.0}
e1 = add(y1, y2); e2 = wedge(y1, y2)
report("(C) N = 2: e1 = e2 = 0 but y1 != 0", all(abs(v) < 1e-15 for v in e1.values()) and not e2 and y1[(0, 1)] != 0,
       "y1 = e12, y2 = -e12 (the degree-one map T^2 -> S^2)")

# (D) Boolean model
def boolean_test(N, m, n_starts):
    subsets = [S for k in range(1, m + 1) for S in itertools.combinations(range(m), k)]
    def full(c): return np.vstack([c.reshape(N - 1, m), -c.reshape(N - 1, m).sum(0, keepdims=True)])
    def res(c):
        C = full(c); return np.array([sum(np.prod(C[j, list(S)]) for j in range(N)) for S in subsets if len(S) > 1])
    sizes = list(range(N - 1, 0, -1))           # y1^{N-1} y2^{N-2} ... y_{N-1}
    parts = []
    def rec(rem, k, acc):
        if k == len(sizes): parts.append(acc); return
        for S in itertools.combinations(rem, sizes[k]):
            rec([a for a in rem if a not in S], k + 1, acc + [S])
    rec(list(range(m)), 0, [])
    def top(c):
        C = full(c); return sum(np.prod([np.prod(C[j, list(S)]) for j, S in enumerate(P)]) for P in parts)
    worst_top, n_conv = 0.0, 0
    for _ in range(n_starts):
        c0 = rng.standard_normal((N - 1) * m)
        sol = least_squares(lambda c: np.concatenate([res(c), [c @ c - 1.0]]), c0, max_nfev=3000)
        if np.abs(res(sol.x)).max() > 1e-10: continue
        n_conv += 1; worst_top = max(worst_top, abs(top(sol.x)))
    # adversarial: demand top = t
    best = np.inf
    for t in (0.1, 0.01):
        for _ in range(n_starts // 2):
            c0 = rng.standard_normal((N - 1) * m)
            sol = least_squares(lambda c: np.concatenate([res(c), [c @ c - 1.0, top(c) - t]]), c0, max_nfev=3000)
            best = min(best, np.linalg.norm(sol.fun) / t)
    return n_conv, worst_top, best
for N, m in ((3, 3), (4, 6)):
    n_conv, wt, best = boolean_test(N, m, 60)
    report(f"(D) Boolean model N = {N}, m = {m}", (n_conv == 0 or wt < 1e-9) and best > 1e-3,
           f"{n_conv} solutions found, max |top| = {wt:.1e}; adversarial relative residual {best:.2e}")
print("ALL PASS" if ok_all else "SOME FAIL")
