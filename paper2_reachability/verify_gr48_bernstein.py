#!/usr/bin/env python3
"""
verify_gr48_bernstein.py -- rational Bernstein check of the Gr(4,8) wall in Paper II (Theorem 6, Appendix E):

    min over 2-planes S of C^4_{12} of E_{U*}(S) >= 14/25,

hence (Part (i): E is 8-Lipschitz in the chordal distance; Part (ii): every circuit of the sixteen pinched layouts
has a frame with E_W = 0) every circuit of those layouts stays at chordal distance >= 14/200 = 0.07 from [U*]
(from the swapped targets for the words on qubit pairs (0,2) and (0,1)).

Proof steps, each checked below:
 (1) H = U*^T (Z x I_4) U* splits over C^2_0 x (U + L), U = span(e00, e01), L = span(e10, e11) on qubits (1,2):
       H|_U = I - 2 w w^T,  w = -(3/5)|0>e01 + (4/5)|1>e00;     H|_L = -I + 2 z z^T,  z = |0>e10.
 (2) Every plane S has a cosine-sine frame Q = [[V1 C],[V2 S]] (V1, V2 in U(2), C, S = diag cos/sin th_j,
     th_j in [0, pi/2]); in it  A = I x cos 2Th - 2 om om^+ + 2 ze ze^+,  om = (I x C V1^+) w,  ze = (I x S V2^+) z.
 (3) By the matrix determinant lemma the spectrum of A depends only on u_j = cos^2 th_j, x = |V1_00|^2,
     y = |V2_00|^2 and tau = Re(g1 conj g2), g_j = <om_j, ze_j>; so E^2 = P(u1,u2,x,y,tau), a polynomial with
     rational coefficients, P = A0 + A1 tau + 64 tau^2, of degree <= 4 in each of u1,u2,x,y.  Every plane has
     (u1,u2,x,y) in [0,1]^4 and |tau| <= K = (9/25) sqrt(u1(1-u1) u2(1-u2) x(1-x) y(1-y)).
 (4) Hence E^2 >= A0 - |A1| K.  A Bernstein branch-and-bound in exact rational arithmetic proves
     A0 - |A1| K >= (14/25)^2 on [0,1]^4.
numpy + scipy + standard library only.
"""
import sys
sys.dont_write_bytecode = True
import itertools, time
from fractions import Fraction as Fr
from collections import defaultdict
from math import comb
import numpy as np
from scipy.optimize import minimize

rng = np.random.default_rng(1717)
ok_all = True
def report(name, ok, msg):
    global ok_all
    ok_all &= bool(ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {msg}")

# ===================================================================== (A) exact target and reflection
print("=== Exact Bernstein check for the Gr(4,8) wall ===")
print("(A) target and reflection, exact")
Ue = [[Fr(int(i == j)) for j in range(8)] for i in range(8)]          # U*, columns = images of basis states
def setcol(M, j, entries):
    for i in range(8): M[i][j] = Fr(0)
    for i, v in entries: M[i][j] = Fr(v)
setcol(Ue, 1, [(1, Fr(4, 5)), (4, Fr(-3, 5))])     # |001> -> 4/5|001> - 3/5|100>
setcol(Ue, 4, [(1, Fr(3, 5)), (4, Fr(4, 5))])      # |100> -> 3/5|001> + 4/5|100>
setcol(Ue, 3, [(5, -1)])                           # |011> -> -|101>
setcol(Ue, 5, [(3, 1)])                            # |101> -> |011>
def mT(M): return [list(r) for r in zip(*M)]
def mm(A, B): return [[sum((A[i][k] * B[k][j] for k in range(len(B))), Fr(0)) for j in range(len(B[0]))] for i in range(len(A))]
I8 = [[Fr(int(i == j)) for j in range(8)] for i in range(8)]
orth = mm(mT(Ue), Ue) == I8
def det(M):
    M = [r[:] for r in M]; n = len(M); d = Fr(1)
    for c in range(n):
        p = next((r for r in range(c, n) if M[r][c] != 0), None)
        if p is None: return Fr(0)
        if p != c: M[c], M[p] = M[p], M[c]; d = -d
        d *= M[c][c]
        for r in range(c + 1, n):
            f = M[r][c] / M[c][c]; M[r] = [a - f * b for a, b in zip(M[r], M[c])]
    return d
Z0 = [[Fr((1 if i < 4 else -1) * int(i == j)) for j in range(8)] for i in range(8)]
H = mm(mT(Ue), mm(Z0, Ue))
# index of |q0 q1 q2> is 4 q0 + 2 q1 + q2; U-part: (q1,q2) in {00, 01}; L-part: {10, 11}
Uidx = [0, 1, 4, 5]; Lidx = [2, 3, 6, 7]                       # order |0,00>,|0,01>,|1,00>,|1,01> etc.
w = {1: Fr(-3, 5), 4: Fr(4, 5)}; z = {2: Fr(1)}
Hup_ok = all(H[i][j] == int(i == j) - 2 * w.get(i, 0) * w.get(j, 0) for i in Uidx for j in Uidx)
Hlo_ok = all(H[i][j] == -int(i == j) + 2 * z.get(i, 0) * z.get(j, 0) for i in Lidx for j in Lidx)
cross0 = all(H[i][j] == 0 for i in Uidx for j in Lidx)
report("U* rational orthogonal, det +1", orth and det(Ue) == 1, "exact")
report("H = (I - 2ww^T) + (-I + 2zz^T) over C^2 x (U + L)", Hup_ok and Hlo_ok and cross0,
       "w = -(3/5)|0,01> + (4/5)|1,00>, z = |0,10>, no U-L coupling (exact)")

# ===================================================================== (B) exact polynomial
print("(B) the polynomial E^2 = P(u1, u2, x, y, tau)")
NV = 5
def clean(d): return {k: v for k, v in d.items() if v != 0}
def C(c): return {(0,) * NV: Fr(c)}
def Vr(i): e = [0] * NV; e[i] = 1; return {tuple(e): Fr(1)}
def add(*ps):
    out = defaultdict(Fr)
    for p in ps:
        for k, v in p.items(): out[k] += v
    return clean(out)
def sc(c, p): return clean({k: Fr(c) * v for k, v in p.items()})
def mul(*ps):
    out = ps[0]
    for q in ps[1:]:
        o = defaultdict(Fr)
        for k1, v1 in out.items():
            for k2, v2 in q.items(): o[tuple(a + b for a, b in zip(k1, k2))] += v1 * v2
        out = clean(o)
    return out
u1, u2, x, y, t = (Vr(i) for i in range(5)); one = C(1)
def om1(p): return add(one, sc(-1, p))
k1 = add(sc(2, u1), C(-1)); k2 = add(sc(2, u2), C(-1))                         # cos 2 th_j
a1 = sc(Fr(1, 25), mul(u1, add(C(9), sc(7, x))))                                # |om_1|^2
a2 = sc(Fr(1, 25), mul(u2, add(C(16), sc(-7, x))))                              # |om_2|^2
b1 = mul(om1(u1), y); b2 = mul(om1(u2), om1(y))                                 # |ze_j|^2
G1 = sc(Fr(9, 25), mul(om1(x), u1, om1(u1), y)); G2 = sc(Fr(9, 25), mul(x, u2, om1(u2), om1(y)))   # |g_j|^2
# det(lam - A) = Pw Pz + 4 |g1 (lam - k2) + g2 (lam - k1)|^2  (matrix determinant lemma)
m1 = add(sc(-1, k1), sc(-1, k2), sc(2, a1), sc(2, a2)); m0 = add(mul(k1, k2), sc(-2, mul(a1, k2)), sc(-2, mul(a2, k1)))
n1 = add(sc(-1, k1), sc(-1, k2), sc(-2, b1), sc(-2, b2)); n0 = add(mul(k1, k2), sc(2, mul(b1, k2)), sc(2, mul(b2, k1)))
c3 = add(m1, n1)
c2 = add(m0, n0, mul(m1, n1), sc(4, add(G1, G2, sc(2, t))))
c1 = add(mul(m1, n0), mul(m0, n1), sc(-8, add(mul(G1, k2), mul(G2, k1), mul(t, add(k1, k2)))))
c0 = add(mul(m0, n0), sc(4, add(mul(G1, k2, k2), mul(G2, k1, k1), sc(2, mul(t, k1, k2)))))
e1, e2, e3, e4 = sc(-1, c3), c2, sc(-1, c1), c0
p2 = add(mul(e1, e1), sc(-2, e2))
p4 = add(mul(e1, e1, e1, e1), sc(-4, mul(e1, e1, e2)), sc(4, mul(e1, e3)), sc(2, mul(e2, e2)), sc(-4, e4))
P = add(mul(e1, e1), p4, sc(Fr(-1, 4), mul(p2, p2)))          # E^2 = p1^2 + p4 - p2^2/4
degs = [max(k[i] for k in P) for i in range(5)]
A0 = {k[:4]: v for k, v in P.items() if k[4] == 0}; A1 = {k[:4]: v for k, v in P.items() if k[4] == 1}
A2 = {k[:4]: v for k, v in P.items() if k[4] == 2}
report("shape of P", degs == [4, 4, 4, 4, 2] and A2 == {(0, 0, 0, 0): Fr(64)},
       f"{len(P)} terms, degrees {degs}, tau^2 coefficient {dict((k, str(v)) for k, v in A2.items())}")
def evP(pt):
    return sum(v * pt[0] ** k[0] * pt[1] ** k[1] * pt[2] ** k[2] * pt[3] ** k[3] * pt[4] ** k[4] for k, v in P.items())

# ===================================================================== (C) exact identities at rational planes
print("(C) exact identities at random rational planes (complex rationals)")
def cadd(a, b): return (a[0] + b[0], a[1] + b[1])
def cmul(a, b): return (a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0])
def cconj(a): return (a[0], -a[1])
def cdiv(a, b):
    n = b[0] * b[0] + b[1] * b[1]; q = cmul(a, cconj(b)); return (q[0] / n, q[1] / n)
CZERO = (Fr(0), Fr(0))
def cmm(A, B): return [[sum_c(cmul(A[i][k], B[k][j]) for k in range(len(B))) for j in range(len(B[0]))] for i in range(len(A))]
def sum_c(it):
    s = CZERO
    for v in it: s = cadd(s, v)
    return s
def cdag(A): return [[cconj(A[j][i]) for j in range(len(A))] for i in range(len(A[0]))]
def realm(M): return [[(Fr(v), Fr(0)) for v in row] for row in M]
def rnd_fr(lo, hi, den=12): return Fr(int(rng.integers(lo * den, hi * den + 1)), den)
def cayley():
    a, b, c, d = (rnd_fr(-3, 3) for _ in range(4))
    K = [[(Fr(0), a), (b, c)], [(-b, c), (Fr(0), d)]]                     # anti-Hermitian
    IpK = [[cadd((Fr(1), Fr(0)), K[0][0]), K[0][1]], [K[1][0], cadd((Fr(1), Fr(0)), K[1][1])]]
    ImK = [[cadd((Fr(1), Fr(0)), (-K[0][0][0], -K[0][0][1])), (-K[0][1][0], -K[0][1][1])],
           [(-K[1][0][0], -K[1][0][1]), cadd((Fr(1), Fr(0)), (-K[1][1][0], -K[1][1][1]))]]
    dt = cadd(cmul(IpK[0][0], IpK[1][1]), (-(cmul(IpK[0][1], IpK[1][0]))[0], -(cmul(IpK[0][1], IpK[1][0]))[1]))
    inv = [[cdiv(IpK[1][1], dt), cdiv((-IpK[0][1][0], -IpK[0][1][1]), dt)],
           [cdiv((-IpK[1][0][0], -IpK[1][0][1]), dt), cdiv(IpK[0][0], dt)]]
    return cmm(ImK, inv)
Wm = [[Fr(0), Fr(-3, 5)], [Fr(4, 5), Fr(0)]]          # w as matrix [qubit 0][U-index]
Zm = [[Fr(1), Fr(0)], [Fr(0), Fr(0)]]                 # z as matrix [qubit 0][L-index]
Hc = realm(H)
n_ok, n_tot, tau_ok = 0, 0, True
tvals = [Fr(0), Fr(1)] + [rnd_fr(0, 1) for _ in range(6)]
for trial in range(14):
    V1, V2 = cayley(), cayley()
    tt = [tvals[(2 * trial) % len(tvals)], tvals[(2 * trial + 3) % len(tvals)]] if trial < 6 else [rnd_fr(0, 1), rnd_fr(0, 1)]
    cs = [(1 - s * s) / (1 + s * s) for s in tt]; sn = [2 * s / (1 + s * s) for s in tt]
    Q = [[cmul(V1[i][j], (cs[j], Fr(0))) for j in range(2)] for i in range(2)] + \
        [[cmul(V2[i][j], (sn[j], Fr(0))) for j in range(2)] for i in range(2)]
    IQ = [[CZERO] * 4 for _ in range(8)]
    for a in range(2):
        for i in range(4):
            for j in range(2): IQ[4 * a + i][2 * a + j] = Q[i][j]
    iso = cmm(cdag(IQ), IQ) == [[(Fr(int(i == j)), Fr(0)) for j in range(4)] for i in range(4)]
    A = cmm(cdag(IQ), cmm(Hc, IQ))
    om = [[cmul(sum_c(cmul((Wm[i][k], Fr(0)), cconj(V1[k][j])) for k in range(2)), (cs[j], Fr(0))) for j in range(2)] for i in range(2)]
    ze = [[cmul(sum_c(cmul((Zm[i][k], Fr(0)), cconj(V2[k][j])) for k in range(2)), (sn[j], Fr(0))) for j in range(2)] for i in range(2)]
    vo = [om[i][j] for i in range(2) for j in range(2)]; vz = [ze[i][j] for i in range(2) for j in range(2)]
    Af = [[cadd(cadd(((cs[q % 2] ** 2 - sn[q % 2] ** 2) * int(p == q), Fr(0)),
                     cmul((Fr(-2), Fr(0)), cmul(vo[p], cconj(vo[q])))), cmul((Fr(2), Fr(0)), cmul(vz[p], cconj(vz[q]))))
           for q in range(4)] for p in range(4)]
    A2m = cmm(A, A); A4m = cmm(A2m, A2m)
    tr = lambda M: sum_c(M[i][i] for i in range(4))
    T1, T2, T4 = tr(A), tr(A2m), tr(A4m)
    E2_direct = T1[0] ** 2 + T4[0] - T2[0] ** 2 / 4
    g1 = sum_c(cmul(cconj(om[i][0]), ze[i][0]) for i in range(2)); g2 = sum_c(cmul(cconj(om[i][1]), ze[i][1]) for i in range(2))
    tau = cmul(g1, cconj(g2))[0]
    U1, U2 = cs[0] ** 2, cs[1] ** 2; X = V1[0][0][0] ** 2 + V1[0][0][1] ** 2; Y = V2[0][0][0] ** 2 + V2[0][0][1] ** 2
    Kq = Fr(81, 625) * U1 * (1 - U1) * U2 * (1 - U2) * X * (1 - X) * Y * (1 - Y)
    tau_ok &= tau * tau <= Kq
    good = iso and A == Af and T1[1] == 0 and T2[1] == 0 and T4[1] == 0 and E2_direct == evP((U1, U2, X, Y, tau))
    n_ok += good; n_tot += 1
report("frame formula A = I x cos2Th - 2 om om^+ + 2 ze ze^+ and E^2 = P(invariants)", n_ok == n_tot,
       f"{n_ok}/{n_tot} random rational planes, exact equality (Cayley-transform V1, V2; th = 0, pi/2 included)")
report("|tau| <= K", tau_ok, "exact, same planes")

# ===================================================================== (D) float checks on general planes
print("(D) floating-point checks on general and degenerate planes")
Hf = np.array([[float(v) for v in r] for r in H])
def E_direct(Q):
    Vv = np.kron(np.eye(2), Q); A = Vv.conj().T @ Hf @ Vv; A2 = A @ A
    return np.sqrt(np.trace(A).real ** 2 + np.linalg.norm(A2 - np.trace(A2).real / 4 * np.eye(4)) ** 2)
Pf = [(np.array(k, float), float(v)) for k, v in P.items()]
def P_float(pt): return sum(v * np.prod(np.asarray(pt) ** k) for k, v in Pf)
def invariants(Q):
    V1, c, Wh = np.linalg.svd(Q[:2]); c = np.clip(c, 0, 1); s = np.sqrt(np.maximum(0, 1 - c ** 2))
    W = Wh.conj().T; X = Q[2:] @ W; V2 = np.zeros((2, 2), complex)
    for j in range(2):
        if s[j] > 1e-9: V2[:, j] = X[:, j] / s[j]
    for j in range(2):
        if s[j] <= 1e-9:
            o = V2[:, 1 - j]
            V2[:, j] = (np.eye(2)[j] if np.linalg.norm(o) < 0.5 else np.array([-np.conj(o[1]), np.conj(o[0])]))
    Wmf = np.array([[0, -0.6], [0.8, 0]]); Zmf = np.array([[1.0, 0], [0, 0]])
    om = (Wmf @ V1.conj()) * c; ze = (Zmf @ V2.conj()) * s
    g1 = om[:, 0].conj() @ ze[:, 0]; g2 = om[:, 1].conj() @ ze[:, 1]
    frame_err = np.abs(Q @ W - np.vstack([V1 * c, V2 * s])).max()
    return (c[0] ** 2, c[1] ** 2, abs(V1[0, 0]) ** 2, abs(V2[0, 0]) ** 2, (g1 * np.conj(g2)).real), frame_err
def haar_iso():
    M = rng.standard_normal((4, 2)) + 1j * rng.standard_normal((4, 2)); q, _ = np.linalg.qr(M); return q
e = np.eye(4)
degen = {"U = span(e00,e01)": e[:, [0, 1]], "L = span(e10,e11)": e[:, [2, 3]], "span(e00,e10)": e[:, [0, 2]],
         "span(e01,e11)": e[:, [1, 3]], "span(e00,e11)": e[:, [0, 3]], "span(e01,e10)": e[:, [1, 2]],
         "th1 = th2 = pi/4": np.vstack([np.eye(2), np.eye(2)]) / np.sqrt(2),
         "contains e00": np.linalg.qr(np.column_stack([e[:, 0], rng.standard_normal(4) + 1j * rng.standard_normal(4)]))[0]}
worst, worst_frame, worst_sin = 0.0, 0.0, None
for name, Q in list(degen.items()) + [("random", haar_iso()) for _ in range(400)] + \
               [("random real", np.linalg.qr(rng.standard_normal((4, 2)))[0].astype(complex)) for _ in range(100)]:
    inv, fe = invariants(Q); worst_frame = max(worst_frame, fe)
    err = abs(P_float(inv) - E_direct(Q) ** 2)
    if err > worst: worst, worst_sin = err, np.sqrt(max(0.0, 1 - max(inv[0], inv[1])))
# The identity itself is exact (part C).  Here the extracted invariants carry rounding errors amplified by
# 1/sin(th_j) when a principal angle is small, and P has coefficient sum ~2.5e3; a wrong formula would give O(1).
report("E^2 = P(invariants) on general planes (floating point)", worst < 1e-9 and worst_frame < 1e-12,
       f"max error {worst:.1e} (at a plane with min sin th = {worst_sin:.3f}) over 8 degenerate + 500 random planes; "
       f"cosine-sine frame error {worst_frame:.1e}")

# ===================================================================== (E) exact Bernstein certificate
print("(E) exact Bernstein branch-and-bound:  A0 - |A1| K >= (14/25)^2  on [0,1]^4")
c0 = Fr(14, 25); target = c0 * c0
def tensor(poly):
    T = np.empty((5, 5, 5, 5), dtype=object); T[...] = Fr(0)
    for k, v in poly.items(): T[k] += v
    return T
Mb = np.empty((5, 5), dtype=object)
for kk in range(5):
    for j in range(5): Mb[kk, j] = Fr(comb(kk, j), comb(4, j)) if j <= kk else Fr(0)
def to_bern(T):
    for ax in range(4): T = np.moveaxis(np.tensordot(Mb, np.moveaxis(T, ax, 0), axes=(1, 0)), 0, ax)
    return T
B0, B1 = to_bern(tensor(A0)), to_bern(tensor(A1))
def split(B, ax):
    B = np.moveaxis(B, ax, 0); rows = [B[i] for i in range(5)]
    left, right = [rows[0]], [rows[4]]; cur = rows
    for _ in range(4):
        cur = [(cur[i] + cur[i + 1]) / 2 for i in range(len(cur) - 1)]
        left.append(cur[0]); right.append(cur[-1])
    return np.moveaxis(np.stack(left), 0, ax), np.moveaxis(np.stack(right[::-1]), 0, ax)
def wmax(lo, hi): return Fr(1, 4) if lo <= Fr(1, 2) <= hi else max(lo * (1 - lo), hi * (1 - hi))
# self-test of the Bernstein machinery, exact: after random paths of midpoint splits, the child Bernstein form must
# reproduce the polynomial at rational points of the child box
def mono_eval(poly, p):
    return sum(v * p[0] ** k[0] * p[1] ** k[1] * p[2] ** k[2] * p[3] ** k[3] for k, v in poly.items())
def bern_eval(Bt, s):
    vec = [[comb(4, i) * s[a] ** i * (1 - s[a]) ** (4 - i) for i in range(5)] for a in range(4)]
    return sum(Bt[i, j, k, l] * vec[0][i] * vec[1][j] * vec[2][k] * vec[3][l]
               for i in range(5) for j in range(5) for k in range(5) for l in range(5))
st_ok, st_n = True, 0
for trial in range(12):
    Bc, Bd, lo_, hi_ = B0, B1, [Fr(0)] * 4, [Fr(1)] * 4
    for _ in range(int(rng.integers(1, 9))):
        ax = int(rng.integers(4)); mid = (lo_[ax] + hi_[ax]) / 2
        (L0_, R0_), (L1_, R1_) = split(Bc, ax), split(Bd, ax)
        if rng.random() < 0.5: Bc, Bd, hi_[ax] = L0_, L1_, mid
        else: Bc, Bd, lo_[ax] = R0_, R1_, mid
    for _ in range(2):
        s = [Fr(int(rng.integers(0, 17)), 16) for _ in range(4)]
        p = [l + (h - l) * si for l, h, si in zip(lo_, hi_, s)]
        st_ok &= bern_eval(Bc, s) == mono_eval(A0, p) and bern_eval(Bd, s) == mono_eval(A1, p); st_n += 1
report("Bernstein conversion and midpoint subdivision", st_ok,
       f"{st_n} rational points in boxes reached by random split paths: exact agreement with A0 and A1")
t0 = time.time()
stack = [(B0, B1, (Fr(0),) * 4, (Fr(1),) * 4, 0)]; leaves = []; nodes = 0; maxd = 0; fails = 0; min_slack = None
while stack:
    b0, b1, lo, hi, d = stack.pop(); nodes += 1; maxd = max(maxd, d)
    m0 = b0.min(); M1 = max(abs(b1.min()), abs(b1.max()))
    K2 = Fr(81, 625)
    for l, h in zip(lo, hi): K2 *= wmax(l, h)
    slack = m0 - target
    if slack >= 0 and slack * slack >= M1 * M1 * K2:
        leaves.append((lo, hi)); min_slack = slack if min_slack is None else min(min_slack, slack); continue
    if d >= 60: fails += 1; continue
    widths = [h - l for l, h in zip(lo, hi)]; ax = widths.index(max(widths)); mid = (lo[ax] + hi[ax]) / 2
    L0, R0 = split(b0, ax); L1, R1 = split(b1, ax)
    hl = list(hi); hl[ax] = mid; lr = list(lo); lr[ax] = mid
    stack.append((L0, L1, lo, tuple(hl), d + 1)); stack.append((R0, R1, tuple(lr), hi, d + 1))
vol = sum(np.prod([float(h - l) for l, h in zip(lo, hi)]) for lo, hi in leaves)
report("certificate", fails == 0 and abs(vol - 1) < 1e-12,
       f"{len(leaves)} boxes ({nodes} tree nodes, depth <= {maxd}) cover [0,1]^4 (volume {vol:.15f}); "
       f"smallest Bernstein margin above (14/25)^2: {float(min_slack):.4f}; {time.time() - t0:.0f}s")
if "--save-leaves" in sys.argv:
    with open("gr48_bernstein_leaves.txt", "w") as fh:
        fh.write("# boxes lo_u1 hi_u1 lo_u2 hi_u2 lo_x hi_x lo_y hi_y on which A0 - |A1| K >= (14/25)^2\n")
        for lo, hi in leaves: fh.write(" ".join(f"{l} {h}" for l, h in zip(lo, hi)) + "\n")

# ===================================================================== (F) adversarial numerics
print("(F) adversarial checks")
Es = np.array([E_direct(haar_iso()) for _ in range(100000)])
def E_gen(v): q, _ = np.linalg.qr((v[:8] + 1j * v[8:]).reshape(4, 2)); return E_direct(q)
starts = [rng.standard_normal(16) for _ in range(120)]
mins = [minimize(E_gen, s0, method="Nelder-Mead", options=dict(maxiter=40000, maxfev=80000, xatol=1e-11, fatol=1e-13)).fun
        for s0 in starts]
report("no plane below 14/25", min(mins) >= 0.56 and Es.min() >= 0.56,
       f"100000 random planes: min {Es.min():.4f}; 120 local minimizations: min {min(mins):.6f}")
# the three wire pairs reduce to the same minimization
SW = {}
for (a, b) in ((0, 1), (0, 2)):
    Pm = np.zeros((8, 8))
    for idx in range(8):
        bits = [(idx >> (2 - q)) & 1 for q in range(3)]; bits[a], bits[b] = bits[b], bits[a]
        Pm[4 * bits[0] + 2 * bits[1] + bits[2], idx] = 1
    SW[(a, b)] = Pm
Uf = np.array([[float(v) for v in r] for r in Ue]); Zf = np.diag([1.0] * 4 + [-1.0] * 4)
def E_pair(Ut, pair, Q):
    r = ({0, 1, 2} - set(pair)).pop(); Hm = Ut.T @ Zf @ Ut; Vv = np.zeros((8, 4), complex)
    for ar in range(2):
        for j in range(2):
            for k in range(4):
                bits = [0, 0, 0]; bits[r] = ar; bits[pair[0]] = k >> 1; bits[pair[1]] = k & 1
                Vv[4 * bits[0] + 2 * bits[1] + bits[2], 2 * ar + j] += Q[k, j]
    A = Vv.conj().T @ Hm @ Vv; A2 = A @ A
    return np.sqrt(np.trace(A).real ** 2 + np.linalg.norm(A2 - np.trace(A2).real / 4 * np.eye(4)) ** 2)
SWin = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1.0]])
dev = 0.0
for _ in range(300):
    Q = haar_iso()
    dev = max(dev, abs(E_pair(Uf, (1, 2), Q) - E_direct(Q)),
              abs(E_pair(Uf @ SW[(0, 1)], (0, 2), Q) - E_direct(Q)),
              abs(E_pair(Uf @ SW[(0, 2)], (0, 1), SWin @ Q) - E_direct(Q)))
report("pairs (0,2), (0,1) with swapped targets = pair (1,2)", dev < 1e-12,
       f"pointwise identity of E on 300 random planes, max deviation {dev:.1e}")
# Part (i): E is 8-Lipschitz in the chordal distance
def haar(dm):
    M = rng.standard_normal((dm, dm)) + 1j * rng.standard_normal((dm, dm)); q, r = np.linalg.qr(M)
    return q * (np.diag(r) / np.abs(np.diag(r)))
def E_U(Um, Q):
    Hm = Um.conj().T @ Zf @ Um; Vv = np.kron(np.eye(2), Q); A = Vv.conj().T @ Hm @ Vv; A2 = A @ A
    return np.sqrt(np.trace(A).real ** 2 + np.linalg.norm(A2 - np.trace(A2).real / 4 * np.eye(4)) ** 2)
def ratio(v, Um, Q):
    G = (v[:64] + 1j * v[64:]).reshape(8, 8); Wm_ = Um @ np.linalg.qr(np.eye(8) + 0.3 * (G - G.conj().T))[0]
    d = np.linalg.norm((Wm_ @ Um.conj().T)[:4, 4:])
    return abs(E_U(Um, Q) - E_U(Wm_, Q)) / max(d, 1e-12)
rmax = 0.0
for _ in range(20):
    Um, Q = haar(8), haar_iso()
    r0 = minimize(lambda v: -ratio(v, Um, Q), rng.standard_normal(128) * 0.1, method="Nelder-Mead",
                  options=dict(maxiter=3000)).fun
    rmax = max(rmax, -r0)
report("Part (i): |E_U - E_W| <= 8 d([W],[U])", rmax <= 8 + 1e-9, f"largest ratio found by maximization: {rmax:.3f}")
print("ALL PASS -- min E_{U*} >= 14/25, so the sixteen pinched layouts miss the chordal ball of radius 0.07"
      if ok_all else "SOME FAIL")
