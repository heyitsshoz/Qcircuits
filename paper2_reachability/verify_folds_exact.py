#!/usr/bin/env python3
"""
verify_folds_exact.py -- Paper II, Sec. VI: exact checks of the Whitney folds of the WKK Table-I circuits for
SU(8) (63 rotations) and SU(16) (255 rotations, both trailing-R_Z variants). Only the dependent column involves
the pivot angle, and the irrational normalisation cancels in the fold coefficient.

Setting (left-trivialised Jacobian): Y_a = U_{<=a}^dag (-i P_a / 2) U_{<=a}, J = [coords(Y_a)].
 1. All angles except the pivot have rational t_k = tan(theta_k / 4), so every gate has Gaussian-rational entries.
 2. Exactly (over Q): conjugated back to the pivot, every later generator commutes with Z_q except the dependent one,
    which anticommutes.  Hence Y_dep(theta) = cos(theta) Y_A + sin(theta) Y_B and every other column is independent of
    the pivot angle theta.
 3. Modulo a prime p = 3 mod 4 (F_p[i] is a field and reduction Z_(p)[i] -> F_p[i] is a ring map):
      rank J_rest = d - 1  (J without the dependent column; rank mod p <= rank over Q, so rank over Q = d - 1),
      lambda = left kernel of J_rest, A' = lambda.Y_A, B' = lambda.Y_B, (A', B') != 0.
    Over R the pivot theta* with A' cos theta* + B' sin theta* = 0 exists; there J has corank exactly one, its
    dependent column is w / r with w = -B' Y_A + A' Y_B (as coordinates) and r = sqrt(A'^2 + B'^2).
 4. Fold coefficient Q = lambda . coords( sum_{b<a} v_a v_b [Y_a, Y_b] ) with v the kernel of J(theta*):
    v_dep Y_dep = v'_dep W with W = -B' Y_A + A' Y_B, so r cancels and Q is rational.  Q != 0 mod p implies Q != 0,
    and d/dt det J(theta* + t v) = kappa Q with kappa != 0 (corank one), so theta* is a Whitney fold and the critical
    values have dimension d - 1.
Circuits are those of v12 (imported read-only).  numpy + fractions only.
"""
import os, sys, time, random
sys.dont_write_bytecode = True
from fractions import Fraction as Fr
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import verify_folds_num as v12             # noqa: E402

def is_prime(n):
    if n < 2: return False
    for q in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n % q == 0: return n == q
    d, s = n - 1, 0
    while d % 2 == 0: d //= 2; s += 1
    for a in (2, 3, 5, 7, 11, 13, 17):
        x = pow(a, d, n)
        if x in (1, n - 1): continue
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1: break
        else: return False
    return True
def primes_3mod4(below, count):
    out, n = [], below - 1
    while len(out) < count:
        if n % 4 == 3 and is_prime(n): out.append(n)
        n -= 1
    return out

# ---------------------------------------------------------------- arithmetic in F_p[i] (pairs of int64 arrays)
class Fp:
    def __init__(s, p): s.p = p
    def inv(s, a): return pow(int(a) % s.p, s.p - 2, s.p)
    def mm(s, A, B):
        p = s.p; ar, ai = A; br, bi = B          # entries < p < 2^29, N <= 16: each product sum < 2^62
        return (((ar @ br) % p - (ai @ bi) % p) % p, ((ar @ bi) % p + (ai @ br) % p) % p)
    def dag(s, A): return (A[0].T.copy(), (-A[1].T) % s.p)
    def sub(s, A, B): return ((A[0] - B[0]) % s.p, (A[1] - B[1]) % s.p)
    def add(s, A, B): return ((A[0] + B[0]) % s.p, (A[1] + B[1]) % s.p)
    def scal(s, c, A): return ((c * A[0]) % s.p, (c * A[1]) % s.p)
    def frac(s, f): f = Fr(f); return f.numerator % s.p * s.inv(f.denominator) % s.p
def rank_and_kernels(M, p):
    """Gauss-Jordan mod p of an (m x n) int64 matrix: returns rank, a right-kernel basis vector (if nullity 1)."""
    A = M.copy() % p; m, n = A.shape; piv_cols = []; r = 0
    for c in range(n):
        rows = np.nonzero(A[r:, c])[0]
        if len(rows) == 0: continue
        k = r + rows[0]; A[[r, k]] = A[[k, r]]
        A[r] = A[r] * pow(int(A[r, c]), p - 2, p) % p
        others = np.nonzero(A[:, c])[0]
        for i in others:
            if i != r: A[i] = (A[i] - A[i, c] * A[r]) % p
        piv_cols.append(c); r += 1
        if r == m: break
    free = [c for c in range(n) if c not in piv_cols]
    ker = None
    if len(free) == 1:
        f = free[0]; ker = np.zeros(n, dtype=np.int64); ker[f] = 1
        for i, c in enumerate(piv_cols): ker[c] = (-A[i, f]) % p
    return r, ker

# ---------------------------------------------------------------- exact (over Q) structural check
def gq_mul(A, B):   # exact Gaussian-rational matrices as (re, im) object arrays of Fractions
    return (A[0].dot(B[0]) - A[1].dot(B[1]), A[0].dot(B[1]) + A[1].dot(B[0]))
def exact_gate(n, g, t):
    """exact 2^n x 2^n matrix of a gate; rotations exp(-i theta P / 2) with tan(theta/4) = t (Fraction)."""
    N = 2 ** n; re = np.zeros((N, N), dtype=object); im = np.zeros((N, N), dtype=object)
    re[:, :] = Fr(0); im[:, :] = Fr(0)
    if g[0] == "cz":
        a, b = g[1], g[2]
        for y in range(N): re[y, y] = Fr(-1) if (y >> (n - 1 - a)) & 1 and (y >> (n - 1 - b)) & 1 else Fr(1)
        return (re, im)
    axis, w = g[1], g[2]; c, s = (1 - t * t) / (1 + t * t), 2 * t / (1 + t * t)
    for y in range(N):
        bit = (y >> (n - 1 - w)) & 1; y2 = y ^ (1 << (n - 1 - w))
        if axis == "Z":
            re[y, y] = c; im[y, y] = -s if bit == 0 else s
        else:      # Y: [[c, -s], [s, c]]
            re[y, y] = c; re[y, y2] = -s if bit == 0 else s
    return (re, im)
def exact_omega(n, g):   # -i P / 2
    N = 2 ** n; re = np.zeros((N, N), dtype=object); im = np.zeros((N, N), dtype=object); re[:, :] = Fr(0); im[:, :] = Fr(0)
    axis, w = g[1], g[2]
    for y in range(N):
        bit = (y >> (n - 1 - w)) & 1; y2 = y ^ (1 << (n - 1 - w))
        if axis == "Z": im[y, y] = Fr(-1, 2) if bit == 0 else Fr(1, 2)
        else: re[y, y2] = Fr(-1, 2) if bit == 0 else Fr(1, 2)      # -i Y / 2 = [[0, -1/2], [1/2, 0]]
    return (re, im)
def structure_exact(circ, ts, piv, dep):
    """Over Q: for every parameter a > piv, conjugate -i P_a / 2 back to just after the pivot gate and test
    commutation (a != dep) or anticommutation (a == dep) with Z on the pivot qubit."""
    n = circ.n; rot_idx = [k for k, g in enumerate(circ.gates) if g[0] == "rot"]
    gp = rot_idx[piv]; q = circ.gates[gp][2]
    zq = np.array([1 if ((y >> (n - 1 - q)) & 1) == 0 else -1 for y in range(2 ** n)], dtype=object)
    ok = True
    for a in range(piv + 1, circ.npar):
        ga = rot_idx[a]; X = exact_omega(n, circ.gates[ga])
        for k in range(ga - 1, gp, -1):
            g = circ.gates[k]
            if g[0] == "rot": t = ts[rot_idx.index(k)]
            else: t = None
            G = exact_gate(n, g, t); Gd = (G[0].T, -G[1].T)
            X = gq_mul(gq_mul(Gd, X), G)
        same = (zq[:, None] == zq[None, :])
        nz = [(X[0][i, j] != 0 or X[1][i, j] != 0) for i in range(2 ** n) for j in range(2 ** n)]
        nz = np.array(nz).reshape(2 ** n, 2 ** n)
        commutes = not np.any(nz & ~same); anti = not np.any(nz & same)
        ok &= (anti and not commutes) if a == dep else commutes
    return ok

# ---------------------------------------------------------------- modular Jacobian
def coords_p(Y, N):   # (Im Y_kk, k < N-1) + (Re Y_ij, Im Y_ij, i < j): coordinates of su(N)
    iu = np.triu_indices(N, 1)
    return np.concatenate([Y[1][np.arange(N - 1), np.arange(N - 1)], Y[0][iu], Y[1][iu]])
def gate_p(F, n, g, t):
    """gate mod p; t = Fraction (rotations)."""
    p = F.p; N = 2 ** n; re = np.zeros((N, N), dtype=np.int64); im = np.zeros((N, N), dtype=np.int64)
    if g[0] == "cz":
        a, b = g[1], g[2]
        for y in range(N): re[y, y] = (p - 1) if (y >> (n - 1 - a)) & 1 and (y >> (n - 1 - b)) & 1 else 1
        return (re, im)
    c = F.frac((1 - t * t) / (1 + t * t)); s = F.frac(2 * t / (1 + t * t)); axis, w = g[1], g[2]
    for y in range(N):
        bit = (y >> (n - 1 - w)) & 1; y2 = y ^ (1 << (n - 1 - w))
        if axis == "Z": re[y, y] = c; im[y, y] = (p - s) % p if bit == 0 else s
        else: re[y, y] = c; re[y, y2] = (p - s) % p if bit == 0 else s
    return (re, im)
def omega_p(F, n, g):
    p = F.p; N = 2 ** n; h = F.inv(2); re = np.zeros((N, N), dtype=np.int64); im = np.zeros((N, N), dtype=np.int64)
    axis, w = g[1], g[2]
    for y in range(N):
        bit = (y >> (n - 1 - w)) & 1; y2 = y ^ (1 << (n - 1 - w))
        if axis == "Z": im[y, y] = (p - h) % p if bit == 0 else h
        else: re[y, y2] = (p - h) % p if bit == 0 else h
    return (re, im)
def columns_p(F, circ, ts, piv, tpiv):
    n, N = circ.n, 2 ** circ.n; U = (np.eye(N, dtype=np.int64), np.zeros((N, N), dtype=np.int64)); Ys = []; j = 0
    for g in circ.gates:
        if g[0] == "cz": U = F.mm(gate_p(F, n, g, None), U)
        else:
            t = tpiv if j == piv else ts[j]
            U = F.mm(gate_p(F, n, g, t), U)
            Ys.append(F.mm(F.mm(F.dag(U), omega_p(F, n, g)), U)); j += 1
    return Ys
def certify(name, circ, piv, dep, seed, p):
    t0 = time.time(); F = Fp(p); n, N, d = circ.n, 2 ** circ.n, circ.npar
    rnd = random.Random(seed)
    def draw():
        while True:
            t = Fr(rnd.choice([-1, 1]) * rnd.randint(1, 19), rnd.randint(1, 17))
            if abs(t) != 1 and (t.numerator ** 2 + t.denominator ** 2) % p != 0: return t
    ts = [draw() for _ in range(d)]
    struct = structure_exact(circ, ts, piv, dep)
    t1 = Fr(1, 2); c1, s1 = Fr(-7, 25), Fr(24, 25)                     # theta_1 = 4 arctan(1/2)
    Y0 = columns_p(F, circ, ts, piv, Fr(0)); Y1 = columns_p(F, circ, ts, piv, t1)
    same_other = all(np.array_equal(Y0[a][0], Y1[a][0]) and np.array_equal(Y0[a][1], Y1[a][1]) for a in range(d) if a != dep)
    YA = Y0[dep]; YB = F.scal(F.frac(1 / s1), F.sub(Y1[dep], F.scal(F.frac(c1), YA)))
    J = np.array([coords_p(Y, N) for Y in Y0]).T % p                        # d x d, column dep = coords(Y_A)
    Jrest = np.delete(J, dep, axis=1)
    rk, _ = rank_and_kernels(Jrest, p)
    rkT, lam = rank_and_kernels(Jrest.T.copy(), p)                         # left kernel of J_rest
    cA, cB = coords_p(YA, N), coords_p(YB, N)
    dotp = lambda x, y: int(np.dot(np.asarray(x, dtype=object), np.asarray(y, dtype=object))) % p   # exact, no overflow
    Ap = dotp(lam, cA); Bp = dotp(lam, cB)
    w = ((-Bp) * cA + Ap * cB) % p
    W = F.add(F.scal((p - Bp) % p, YA), F.scal(Ap, YB))
    Jstar = J.copy(); Jstar[:, dep] = w
    rk2, v = rank_and_kernels(Jstar, p)
    S = (np.zeros((N, N), dtype=np.int64), np.zeros((N, N), dtype=np.int64)); acc = (S[0].copy(), S[1].copy())
    for a in (range(d) if v is not None else []):
        Ya = W if a == dep else Y0[a]
        com = F.sub(F.mm(Ya, acc), F.mm(acc, Ya))
        S = F.add(S, F.scal(int(v[a]), com)); acc = F.add(acc, F.scal(int(v[a]), Ya))
    Q = dotp(lam, coords_p(S, N)) if (lam is not None and v is not None) else 0
    ok = struct and same_other and rk == d - 1 and lam is not None and (Ap, Bp) != (0, 0) and rk2 == d - 1 and Q != 0
    print(f"  [{name}] p = {p}: exact structure (only column {dep} depends on theta_{piv}, as a first harmonic): {struct}; "
          f"other columns unchanged mod p: {same_other}; rank J_rest = {rk}/{d - 1}; (A', B') = ({Ap}, {Bp}) mod p; "
          f"rank J(theta*) = {rk2} (corank one); fold coefficient Q = {Q} mod p (nonzero: {Q != 0}) -> "
          f"{'PASS' if ok else 'FAIL'} ({time.time() - t0:.0f}s)", flush=True)
    return ok

def validate(circ, seed, p):
    """Self-test on SU(8): exact Jacobian over Q (Fractions) vs (a) v12's floating-point columns at the same angles,
    (b) the modular columns, reduced mod p entry by entry."""
    F = Fp(p); n, N, d = circ.n, 2 ** circ.n, circ.npar; rnd = random.Random(seed)
    ts = [Fr(rnd.choice([-1, 1]) * rnd.randint(2, 19), rnd.randint(1, 17)) for _ in range(d)]
    ts = [t if abs(t) != 1 else Fr(2, 3) for t in ts]
    U = (np.array([[Fr(int(i == j)) for j in range(N)] for i in range(N)], dtype=object),
         np.array([[Fr(0)] * N for _ in range(N)], dtype=object)); Yex = []; j = 0
    for g in circ.gates:
        if g[0] == "cz": U = gq_mul(exact_gate(n, g, None), U)
        else:
            U = gq_mul(exact_gate(n, g, ts[j]), U); Ud = (U[0].T, -U[1].T)
            Yex.append(gq_mul(gq_mul(Ud, exact_omega(n, g)), U)); j += 1
    th = np.array([4 * np.arctan(float(t)) for t in ts]); _, Yf = circ.left_columns(th)
    fl = max(np.abs(np.vectorize(float)(Y[0]) + 1j * np.vectorize(float)(Y[1]) - Yf[a]).max() for a, Y in enumerate(Yex))
    Ym = columns_p(F, circ, ts, -1, None)
    red = lambda X: np.vectorize(lambda f: F.frac(f), otypes=[np.int64])(X)
    md = all(np.array_equal(red(Y[0]), Ym[a][0]) and np.array_equal(red(Y[1]), Ym[a][1]) for a, Y in enumerate(Yex))
    print(f"  self-test (SU(8), exact Jacobian over Q at rational tan(theta/4)): max |exact - v12 float| = {fl:.1e}; "
          f"exact columns reduced mod p equal the modular columns: {md}", flush=True)
    return fl < 1e-12 and md

def main():
    t0 = time.time()
    print("=== Exact Whitney fold checks for the WKK Table-I circuits ===", flush=True)
    ps = primes_3mod4(2 ** 29, 2)
    print(f"  primes p = 3 mod 4 below 2^29: {ps}", flush=True)
    allok = validate(v12.build_su8_tabI(), 7, ps[0])
    # names as in Paper II, Table tab:folds: SU(16) = final R_Z on qubit 0 (v12 variant 1), SU(16)' = on qubit 1 (variant 0)
    cases = [("SU(8) Table I", v12.build_su8_tabI(), 60, 61), ("SU(16) Table I", v12.build_su16_tabI(1), 249, 254),
             ("SU(16)' Table I variant", v12.build_su16_tabI(0), 241, 252)]
    for name, circ, piv, dep in cases:
        ok = any(certify(name, circ, piv, dep, 2026, p) for p in ps[:1]) or certify(name, circ, piv, dep, 2026, ps[1])
        allok &= ok
    print(f"SUMMARY ({time.time() - t0:.0f}s): {'ALL PASS' if allok else 'FAILED'} -- corank-one Whitney folds, "
          f"so the critical values of all three circuits have dimension d - 1 (exact)")

if __name__ == "__main__":
    main()
