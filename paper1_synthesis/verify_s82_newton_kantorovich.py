#!/usr/bin/env python3
"""
verify_s82_newton_kantorovich.py -- Paper I, Sec. VI: checks the one-sided closed 6-cycle route
(g_out = I) on the CKM target with Jarlskog invariant J = 20736/274625 and general U(16).

 (A) Exact data: U_3 unitary, J(U_3) = 20736/274625, target U = (I (+) A_J) U_mux in Gaussian rationals.
 (B) Block-ZXZ factors from the cosine-sine decomposition, with channel-sign freedom s in {+-1}^8;
     also evaluates the restricted fixed-spectrum model W* for comparison.
 (C) Restricted CKM system: g_in in CP^1 and the two-torus gauge (eta_1, eta_2): four equations (balance of C,
     balance of A, alpha_010 = alpha_101 = 0) in four unknowns.  Newton finds roots from random starts.
 (D) Each root becomes an explicit circuit on the layout GenMux_PureD_82 (S_82 of Paper I): four three-qubit blocks
     compiled by the PureD_16 compiler, the punctured walks E_R, E_L and the closed 6-cycle, and single-qubit gates
     on wire 0 only at the input end (g_out = I).  We check the CNOT list against the declared skeleton and
     U = Delta * circuit, Delta diagonal.
 (E) Newton-Kantorovich certificate in exact rational arithmetic: near one root there is an EXACT solution of
        U = Delta (I x X1) mux_A RES (I x X2) HH mux_6 HH (I x X3) RES mux_C (I x X4) (g x I)
     with X_k in U(8), g in U(2), Delta diagonal unitary, and mux_A, mux_C, mux_6 multiplexed R_Z rotations on wire 0
     with the Walsh supports of the punctured walks and the closed 6-cycle.  Hence the CKM target is implemented on
     S_82 up to a diagonal with g_out = I.  The same certificate is run for random exactly unitary rational targets.
 (F) Haar-random U(16): the general solver (g_in and the full diagonal gauge) and the explicit-circuit check.
Imports the local fixed-skeleton compilers from compilers.py.
numpy + scipy + fractions only.  Wire 0 is the most significant bit.
"""
import os, sys, time, math, itertools
sys.dont_write_bytecode = True
from fractions import Fraction as Fr
import numpy as np
from scipy.linalg import cossin, schur
from scipy.optimize import linear_sum_assignment, minimize
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compilers as BB

T0 = time.time()
def stamp(): return f"[{time.time() - T0:6.0f}s]"

# ================================================================== basic gates
I2, I8 = np.eye(2), np.eye(8)
Hd = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
HH = np.kron(Hd, I8)
Z12 = np.diag([1, 1, -1, -1, -1, -1, 1, 1]).astype(complex)        # (-1)^(y1 xor y2), y = 4 y1 + 2 y2 + y3
POP = [bin(x).count("1") for x in range(8)]
WAL = np.array([[(-1) ** POP[s & y] for y in range(8)] for s in range(8)], float)   # WAL[s, y]
SUPP_OUT = [s for s in range(8) if s != 0b010]                      # Walsh support of E_R and E_L
SUPP_MID = [s for s in range(8) if s not in (0b010, 0b101)]         # Walsh support of the closed 6-cycle
def walsh(ph): return WAL @ ph / 8
def mux(al):
    """exp(-i sum_s al_s Z_0 Z^s): wire 0 = 0 -> exp(-i phi_y), wire 0 = 1 -> exp(+i phi_y), phi = WAL^T al."""
    phi = WAL.T @ al
    return np.diag(np.concatenate([np.exp(-1j * phi), np.exp(1j * phi)]))
def cnot_to0(j):
    M = np.zeros((16, 16))
    for x in range(16):
        b0, bj = x >> 3, (x >> (3 - j)) & 1
        M[((b0 ^ bj) << 3) | (x & 7), x] = 1
    return M
RES = cnot_to0(1) @ cnot_to0(2)                                     # residual of the punctured walks
def op_on(n, q, g): return np.kron(np.kron(np.eye(2 ** q), g), np.eye(2 ** (n - 1 - q)))
def cnot(n, c, t):
    d = 2 ** n; M = np.zeros((d, d))
    for x in range(d):
        y = x ^ (1 << (n - 1 - t)) if (x >> (n - 1 - c)) & 1 else x
        M[y, x] = 1
    return M
def rebuild(gates, n):
    C = np.eye(2 ** n, dtype=complex); cn = []
    for g in gates:
        if g[0] == "CNOT": C = cnot(n, g[1], g[2]) @ C; cn.append((g[1], g[2]))
        else: C = op_on(n, g[1], np.asarray(g[2])) @ C
    return C, cn
def haar(d, rng):
    Z = (rng.standard_normal((d, d)) + 1j * rng.standard_normal((d, d))) / np.sqrt(2)
    Q, R = np.linalg.qr(Z); return Q * (np.diag(R) / np.abs(np.diag(R)))
def g_of(beta, phi):
    u = np.cos(beta / 2); v = np.exp(1j * phi) * np.sin(beta / 2)
    return np.array([[u, -np.conj(v)], [v, np.conj(u)]])

# ================================================================== combinatorics of the closed 6-cycle
SPLITS = [S for S in itertools.combinations(range(8), 4) if 0 in S]            # 35 half-splits (S ~ complement)
def masks_for(S):
    Sc = [i for i in range(8) if i not in S]; out = set()
    for a in itertools.combinations(S, 2):
        for b in itertools.combinations(Sc, 2):
            T = tuple(sorted(a + b)); Tc = tuple(sorted(set(range(8)) - set(T))); out.add(min(T, Tc))
    return sorted(out)                                                          # 18 per split
MASKS = {S: masks_for(S) for S in SPLITS}
def matchings(el):
    if not el: yield []; return
    for k in range(1, len(el)):
        for m in matchings(el[1:k] + el[k + 1:]): yield [(el[0], el[k])] + m
PAIRINGS = [(m[a], m[b], m[c], m[d]) for m in matchings(list(range(8)))
            for (a, b), (c, d) in (((0, 1), (2, 3)), ((0, 2), (1, 3)), ((0, 3), (1, 2)))]   # 315
PI = np.array([[p[0][0], p[0][1], p[1][0], p[1][1], p[2][0], p[2][1], p[3][0], p[3][1]] for p in PAIRINGS])
def sixcycle_defect(mu):
    m = mu[..., PI]
    v = np.abs(m[..., 0] * m[..., 1] - m[..., 2] * m[..., 3]) ** 2 + np.abs(m[..., 4] * m[..., 5] - m[..., 6] * m[..., 7]) ** 2
    return v.min(axis=-1), v.argmin(axis=-1)
def eig_tracked(M, Qref):
    lam, Q = np.linalg.eig(M); Q = Q / np.linalg.norm(Q, axis=0)
    if Qref is None: return lam, Q
    O = np.abs(Qref.conj().T @ Q); ri, ci = linear_sum_assignment(-O); perm = np.empty(len(lam), int); perm[ri] = ci
    return lam[perm], Q[:, perm]
ang = np.angle

# ================================================================== (A) exact data
def cm(a, b): return (a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0])
def ca(a, b): return (a[0] + b[0], a[1] + b[1])
def cconj(a): return (a[0], -a[1])
def ex_mm(A, B):
    n, k, m = len(A), len(B), len(B[0]); out = []
    for i in range(n):
        row = []
        for j in range(m):
            s = (Fr(0), Fr(0))
            for t in range(k):
                if A[i][t] != (0, 0) and B[t][j] != (0, 0): s = ca(s, cm(A[i][t], B[t][j]))
            row.append(s)
        out.append(row)
    return out
def ex_dag(A): return [[cconj(A[j][i]) for j in range(len(A))] for i in range(len(A[0]))]
def ex_eye(n): return [[(Fr(1), Fr(0)) if i == j else (Fr(0), Fr(0)) for j in range(n)] for i in range(n)]
def ex_float(A): return np.array([[complex(float(a), float(b)) for a, b in row] for row in A])
def g_rat(t, u, v):
    S = t * t + u * u + v * v; d = 1 + S
    return [[((1 - S) / d, 2 * t / d), (-2 * u / d, 2 * v / d)], [(2 * u / d, 2 * v / d), ((1 - S) / d, -2 * t / d)]]
QSET1 = [(Fr(1, 6), Fr(1, 4), Fr(-1, 9)), (Fr(-2, 7), Fr(1, 3), Fr(1, 5)), (Fr(1, 3), Fr(-1, 2), Fr(1, 7)),
         (Fr(-3, 7), Fr(2, 5), Fr(-1, 3)), (Fr(1, 2), Fr(2, 3), Fr(-1, 4)), (Fr(-3, 5), Fr(-3, 4), Fr(2, 7)),
         (Fr(2, 3), Fr(-5, 6), Fr(1, 2)), (Fr(-4, 5), Fr(6, 5), Fr(3, 4))]
def ckm_exact():
    q = Fr(1, 325)
    U3 = [[(240 * q, Fr(0)), (180 * q, Fr(0)), (Fr(0), -125 * q)],
          [(-156 * q, -60 * q), (208 * q, -45 * q), (180 * q, Fr(0))],
          [(117 * q, -80 * q), (-156 * q, -60 * q), (240 * q, Fr(0))]]
    E = ex_eye(8); idx = [0, 3, 4]
    for a in range(3):
        for b in range(3): E[idx[a]][idx[b]] = U3[a][b]
    P35 = [[(Fr(0), Fr(0))] * 8 for _ in range(8)]
    for c in range(3): P35[(c + 1) % 3][c] = (Fr(1), Fr(0))
    for c in range(5): P35[3 + (c + 1) % 5][3 + c] = (Fr(1), Fr(0))
    AJ = ex_mm(E, P35)
    Um = [[(Fr(0), Fr(0))] * 16 for _ in range(16)]
    for y in range(8):
        V = g_rat(*QSET1[y])
        Um[y][y], Um[y][8 + y], Um[8 + y][y], Um[8 + y][8 + y] = V[0][0], V[0][1], V[1][0], V[1][1]
    L = ex_eye(16)
    for i in range(8):
        for j in range(8): L[8 + i][8 + j] = AJ[i][j]
    return U3, AJ, ex_mm(L, Um)

# ================================================================== (B) block-ZXZ factors with channel signs
def factor(U, g, s):
    """U (g x I) = (I + A)(H x I)(B1 + B2)(H x I)(I + C) from the CSD; s in {+-1}^8 is the per-channel sign gauge."""
    u, cs, vdh = cossin(U @ np.kron(g, I8), p=8, q=8)
    V0, V1 = u[:8, :8], u[8:, 8:]; W0, W1 = vdh[:8, :8].conj().T, vdh[8:, 8:].conj().T
    th = np.arctan2(np.diag(cs[8:, :8]).real, np.diag(cs[:8, :8]).real)
    A = 1j * (V1 * s) @ V0.conj().T; C = -1j * W0 @ (W1 * s).conj().T
    B1 = V0 @ np.diag(np.exp(-1j * s * th)) @ W0.conj().T; B2 = V0 @ np.diag(np.exp(1j * s * th)) @ W0.conj().T
    return A, B1, B2, C
def zxz(A, B1, B2, C):
    Z = 0 * I8
    return np.block([[I8, Z], [Z, A]]) @ HH @ np.block([[B1, Z], [Z, B2]]) @ HH @ np.block([[I8, Z], [Z, C]])

class CKM:
    """Closed-form factors for U = (I + A_J) U_mux, the two-torus gauge, and the fixed central spectrum W*."""
    def __init__(s, AJ, U):
        s.AJ, s.U = AJ, U
        # U = (I + AJ) Umux, so the 2x2 blocks of Umux are read from (I + AJ^dag) U
        Um = np.block([[I8, 0 * I8], [0 * I8, AJ.conj().T]]) @ U
        s.VY = [np.array([[Um[y, y], Um[y, 8 + y]], [Um[8 + y, y], Um[8 + y, 8 + y]]]) for y in range(8)]
    def Mhat(s, e1, e2):
        d = np.ones(8, complex); d[0] = np.exp(1j * e1); d[3] = np.exp(1j * e2); d[4] = np.exp(-1j * (e1 + e2))
        return d[:, None] * s.AJ
    def sides(s, g, sg):
        ab = np.array([V @ g for V in s.VY]); a, b, c = ab[:, 0, 0], ab[:, 0, 1], ab[:, 1, 0]
        th = np.arccos(np.clip(np.abs(a), 0, 1)); al = np.angle(a)
        Dl = 1j * sg * c * np.conj(a) / (np.abs(a) * np.abs(c))
        return dict(th=th, Cd=sg * 1j * b * np.conj(a) / (np.abs(a) * np.abs(c)), Delta=Dl, A=s.AJ * Dl[None, :],
                    B1=np.exp(1j * (al - sg * th)), B2=np.exp(1j * (al + sg * th)))
WSTAR = np.array([(12 + 5j) / 13, (20 + 21j) / 29, (35 - 12j) / 37, (-60 + 11j) / 61, (4 + 3j) / 5, (13 - 84j) / 85,
                  (5 - 12j) / 13, (-4 - 3j) / 5])

def restricted_spectrum_defect(ck, e):
    """Combined defect on the two-torus for the fixed central spectrum W* (QZ sub-route)."""
    lam, Q = np.linalg.eig(ck.Mhat(*e)); best = np.inf
    for S in SPLITS:
        Sc = [i for i in range(8) if i not in S]
        b = abs(np.prod(lam[list(S)]) - np.prod(lam[Sc])) ** 2
        if b > best: continue
        for T in MASKS[S]:
            r = -np.ones(8); r[list(T)] = 1
            v, _ = sixcycle_defect(np.linalg.eigvals((Q * r) @ Q.conj().T * WSTAR[None, :])[None, :])
            best = min(best, b + v[0])
    return best

# ================================================================== (C) restricted CKM solver (4 x 4)
class CkmBranch:
    def __init__(b, ck, SC, rm, sg, S, T, P):
        b.ck, b.SC, b.rm, b.sg, b.S, b.T, b.P = ck, list(SC), np.array(rm, float), np.array(sg, float), list(S), list(T), P
        b.SCc = [i for i in range(8) if i not in SC]; b.Sc = [i for i in range(8) if i not in S]
    def resid(b, x, QA_ref, QB_ref):
        f = b.ck.sides(g_of(x[0], x[1]), b.sg); Cd = f["Cd"]
        r1 = ang(np.prod(Cd[b.SC]) * np.conj(np.prod(Cd[b.SCc])))
        lam, QA = eig_tracked(b.ck.Mhat(x[2], x[3]), QA_ref)
        r2 = ang(np.prod(lam[b.S]) * np.conj(np.prod(lam[b.Sc])))
        rr = -np.ones(8); rr[b.T] = 1
        W = b.rm * np.exp(2j * b.sg * f["th"])
        mu, QB = eig_tracked((QA * rr) @ QA.conj().T * W[None, :], QB_ref)
        (a0, a1), (b0, b1), (c0, c1), (d0, d1) = b.P
        r3 = ang(mu[a0] * mu[a1] * np.conj(mu[b0] * mu[b1])); r4 = ang(mu[c0] * mu[c1] * np.conj(mu[d0] * mu[d1]))
        return np.array([r1, r2, r3, r4]), QA, QB, lam
def ckm_newton(br, x, QA, QB, iters=60, tol=1e-13):
    r, QA, QB, _ = br.resid(x, QA, QB)
    for _ in range(iters):
        if np.linalg.norm(r) < tol: return x, r, QA, QB, True
        J = np.zeros((4, 4)); h = 1e-7
        for j in range(4):
            xp = x.copy(); xp[j] += h; J[:, j] = (br.resid(xp, QA, QB)[0] - r) / h
        dx = np.linalg.lstsq(J, -r, rcond=None)[0]; t = 1.0; ok = False
        while t > 1e-4:
            n_sub = int(np.ceil(np.abs(t * dx).max() / 0.05)) or 1; QAk, QBk = QA, QB
            for k in range(1, n_sub + 1): rk, QAk, QBk, _ = br.resid(x + t * dx * k / n_sub, QAk, QBk)
            if np.linalg.norm(rk) < np.linalg.norm(r): x, r, QA, QB, ok = x + t * dx, rk, QAk, QBk, True; break
            t /= 2
        if not ok: return x, r, QA, QB, False
    return x, r, QA, QB, np.linalg.norm(r) < tol
def ckm_candidates(ck, x):
    lam, QA = eig_tracked(ck.Mhat(x[2], x[3]), None); g = g_of(x[0], x[1])
    bal = lambda l, S: abs(ang(np.prod(l[list(S)]) * np.conj(np.prod(l[[i for i in range(8) if i not in S]]))))
    S = min(SPLITS, key=lambda S: bal(lam, S))
    best = (9, None)
    for sig in (1, -1):
        s0 = np.ones(8); s0[0] = sig; Cd = ck.sides(g, s0)["Cd"]
        for SC in SPLITS:
            if bal(Cd, SC) < best[0]: best = (bal(Cd, SC), (SC, sig))
    SC, sig = best[1]
    svecs = np.array([s for s in itertools.product([1, -1], repeat=8) if np.prod(s) == sig])
    th = ck.sides(g, np.ones(8))["th"]; cand = []
    for T in MASKS[S]:
        rr = -np.ones(8); rr[list(T)] = 1; RA = (QA * rr) @ QA.conj().T
        for rm in MASKS[SC]:
            rmask = -np.ones(8); rmask[list(rm)] = 1
            W = rmask[None, :] * np.exp(2j * svecs * th[None, :])
            v, k = sixcycle_defect(np.linalg.eigvals(RA[None, :, :] * W[:, None, :]))
            j = int(np.argmin(v)); cand.append((v[j], T, rm, svecs[j]))
    cand.sort(key=lambda c: c[0])
    return S, SC, cand[:6]
def ckm_solve(ck, rng, tries=20):
    for _ in range(tries):
        x0 = np.array([rng.uniform(0.2, np.pi - 0.2), rng.uniform(0, 2 * np.pi), rng.uniform(0, 2 * np.pi), rng.uniform(0, 2 * np.pi)])
        S, SC, cands = ckm_candidates(ck, x0)
        for v, T, rm, sg in cands:
            br = CkmBranch(ck, SC, [1 if i in rm else -1 for i in range(8)], sg, S, T, None)
            lam, QA = eig_tracked(ck.Mhat(x0[2], x0[3]), None)
            rr = -np.ones(8); rr[list(T)] = 1
            W = br.rm * np.exp(2j * sg * ck.sides(g_of(x0[0], x0[1]), sg)["th"])
            mu, QB = eig_tracked((QA * rr) @ QA.conj().T * W[None, :], None)
            br.P = PAIRINGS[int(sixcycle_defect(mu[None, :])[1][0])]
            x, r, QA, QB, ok = ckm_newton(br, x0.copy(), QA, QB)
            if ok: return x, r, br, QA
    return None
def ckm_root_to_data(ck, x, br, QA):
    """Factors of (I + D) U (g x I) at a root of the restricted system, with labelled eigenbases."""
    g = g_of(x[0], x[1]); f = ck.sides(g, br.sg)
    _, QA, _, lam = br.resid(x, QA, None)
    dm = np.ones(8, complex); dm[0] = np.exp(1j * x[2]); dm[3] = np.exp(1j * x[3]); dm[4] = np.exp(-1j * (x[2] + x[3]))
    D = dm / f["Delta"]                                  # D A = Delta^-1 Mhat Delta
    QAp = QA / f["Delta"][:, None]; QAp = QAp / np.linalg.norm(QAp, axis=0)
    return dict(g=g, D=D, Ap=D[:, None] * f["A"], B1=np.diag(f["B1"]), B2=np.diag(f["B2"]), C=np.diag(f["Cd"]),
                QA=QAp, lamA=lam, QC=np.eye(8, dtype=complex), lamC=f["Cd"], S=br.S, T=br.T, SC=br.SC,
                RC=[i for i in range(8) if br.rm[i] > 0])

# ================================================================== (F) general solver (g_in + full diagonal gauge)
def unpack(x): return g_of(x[0], x[1]), np.exp(1j * np.concatenate([[0.0], x[2:9]]))
class GenBranch:
    def __init__(b, U, s, S, T, SC, RC, P): b.U, b.s, b.S, b.T, b.SC, b.RC, b.P = U, s, list(S), list(T), list(SC), list(RC), P
    def resid(b, x, refs):
        g, D = unpack(x); A, B1, B2, C = factor(b.U, g, b.s); A = D[:, None] * A
        lam, QA = eig_tracked(A, refs[0]); lc, QC = eig_tracked(C, refs[1])
        Sc = [i for i in range(8) if i not in b.S]; SCc = [i for i in range(8) if i not in b.SC]
        r1 = ang(np.prod(lc[b.SC]) * np.conj(np.prod(lc[SCc]))); r2 = ang(np.prod(lam[b.S]) * np.conj(np.prod(lam[Sc])))
        ra = -np.ones(8); ra[b.T] = 1; rc = -np.ones(8); rc[b.RC] = 1
        RA = (QA * ra) @ QA.conj().T; RC = (QC * rc) @ QC.conj().T
        mu, QB = eig_tracked(RA @ B2 @ RC @ B1.conj().T, refs[2])
        (a0, a1), (b0, b1), (c0, c1), (d0, d1) = b.P
        r3 = ang(mu[a0] * mu[a1] * np.conj(mu[b0] * mu[b1])); r4 = ang(mu[c0] * mu[c1] * np.conj(mu[d0] * mu[d1]))
        return np.array([r1, r2, r3, r4]), (QA, QC, QB), dict(g=g, D=D, Ap=A, B1=B1, B2=B2, C=C, QA=QA, lamA=lam, QC=QC, lamC=lc)
def gen_newton(br, x, refs, iters=80, tol=1e-13):
    r, refs, _ = br.resid(x, refs)
    for _ in range(iters):
        if np.linalg.norm(r) < tol: return x, r, refs, True
        J = np.zeros((4, len(x))); h = 1e-7
        for j in range(len(x)):
            xp = x.copy(); xp[j] += h; J[:, j] = (br.resid(xp, refs)[0] - r) / h
        dx = np.linalg.lstsq(J, -r, rcond=None)[0]; t = 1.0; ok = False
        while t > 1e-4:
            n_sub = int(np.ceil(np.abs(t * dx).max() / 0.03)) or 1; rk_refs = refs
            for k in range(1, n_sub + 1): rk, rk_refs, _ = br.resid(x + t * dx * k / n_sub, rk_refs)
            if np.linalg.norm(rk) < np.linalg.norm(r): x, r, refs, ok = x + t * dx, rk, rk_refs, True; break
            t /= 2
        if not ok: return x, r, refs, False
    return x, r, refs, np.linalg.norm(r) < tol
def gen_start(U, x):
    g, D = unpack(x); A, B1, B2, C = factor(U, g, np.ones(8)); A = D[:, None] * A
    lam, QA = eig_tracked(A, None); lc, QC = eig_tracked(C, None)
    bal = lambda l, S: abs(ang(np.prod(l[list(S)]) * np.conj(np.prod(l[[i for i in range(8) if i not in S]]))))
    S = min(SPLITS, key=lambda S: bal(lam, S)); SC = min(SPLITS, key=lambda S: bal(lc, S)); best = (np.inf, None)
    for T in MASKS[S]:
        ra = -np.ones(8); ra[list(T)] = 1; RA = (QA * ra) @ QA.conj().T
        for RCm in MASKS[SC]:
            rc = -np.ones(8); rc[list(RCm)] = 1; RC = (QC * rc) @ QC.conj().T
            v, k = sixcycle_defect(np.linalg.eigvals(RA @ B2 @ RC @ B1.conj().T)[None, :])
            if v[0] < best[0]: best = (v[0], (T, RCm))
    T, RCm = best[1]; ra = -np.ones(8); ra[list(T)] = 1; rc = -np.ones(8); rc[list(RCm)] = 1
    mu, QB = eig_tracked(((QA * ra) @ QA.conj().T) @ B2 @ ((QC * rc) @ QC.conj().T) @ B1.conj().T, None)
    br = GenBranch(U, np.ones(8), S, T, SC, RCm, PAIRINGS[int(sixcycle_defect(mu[None, :])[1][0])])
    return br, (QA, QC, QB)
def gen_solve(U, rng, tries=8):
    for attempt in range(tries):
        x0 = np.concatenate([[rng.uniform(0.3, np.pi - 0.3), rng.uniform(0, 2 * np.pi)], rng.uniform(0, 2 * np.pi, 7)])
        br, refs = gen_start(U, x0)
        x, r, refs, ok = gen_newton(br, x0, refs)
        if ok:
            r, refs, dat = br.resid(x, refs)
            dat.update(S=br.S, T=br.T, SC=br.SC, RC=br.RC)
            return x, r, dat, attempt
    return None

# ================================================================== (D) from a root to the S_82 word and circuit
def assign(S, T):
    """eigen-label -> slot; slots (y2, Z12): {0,1} = (0,+), {4,5} = (0,-), {6,7} = (1,+), {2,3} = (1,-)."""
    S, T = set(S), set(T); c = [sorted(S & T), sorted(S - T), sorted(T - S), sorted(set(range(8)) - S - T)]
    assert all(len(x) == 2 for x in c)
    pi = np.empty(8, int); pi[[0, 1]] = c[0]; pi[[4, 5]] = c[1]; pi[[6, 7]] = c[2]; pi[[2, 3]] = c[3]
    return pi
def balanced_halfphases(lam, lo, hi):
    ph = np.angle(lam) / 2; dlt = ph[lo].sum() - ph[hi].sum(); k = np.round(dlt / np.pi)
    assert abs(dlt - k * np.pi) < 1e-8, dlt - k * np.pi
    ph[hi[0]] += k * np.pi; return ph
def orthonormal(Q):
    u, _, vh = np.linalg.svd(Q); return u @ vh
def word_float(b):
    """Delta (I x X1) mux_A RES (I x X2) HH mux_6 HH (I x X3) RES mux_C (I x X4) (g x I)."""
    K = lambda X: np.kron(I2, X)
    return (np.diag(b["Delta"]) @ K(b["X1"]) @ mux(b["alA"]) @ RES @ K(b["X2"]) @ HH @ mux(b["al6"]) @ HH
            @ K(b["X3"]) @ RES @ mux(b["alC"]) @ K(b["X4"]) @ np.kron(b["g"], I8))
def root_to_word(d):
    QA = orthonormal(d["QA"]); QC = orthonormal(d["QC"])
    piA = assign(d["S"], d["T"]); QAs = QA[:, piA]; phA = balanced_halfphases(d["lamA"][piA], [0, 1, 4, 5], [2, 3, 6, 7])
    piC = assign(d["SC"], d["RC"]); QCs = QC[:, piC]; phC = balanced_halfphases(d["lamC"][piC], [0, 1, 4, 5], [2, 3, 6, 7])
    M0 = QAs.conj().T @ d["B1"] @ QCs; M1 = Z12 @ QAs.conj().T @ d["B2"] @ QCs @ Z12
    Tm, VB = schur(M1 @ M0.conj().T, output="complex"); muB = np.diag(Tm)
    _, k = sixcycle_defect(muB[None, :]); pa, pb, pc, pd = PAIRINGS[int(k[0])]
    slot = np.empty(8, int); slot[[0, 5]] = pa; slot[[3, 6]] = pb; slot[[1, 4]] = pc; slot[[2, 7]] = pd
    VBs = VB[:, slot]; ph = np.angle(muB[slot]) / 2
    for lo, hi in (([0, 5], [3, 6]), ([1, 4], [2, 7])):
        dlt = ph[lo].sum() - ph[hi].sum(); kk = np.round(dlt / np.pi); assert abs(dlt - kk * np.pi) < 1e-7, dlt
        ph[hi[0]] += kk * np.pi
    alA, al6, alC = walsh(phA), walsh(ph), walsh(phC)
    drop = max(abs(alA[2]), abs(alC[2]), abs(al6[2]), abs(al6[5]))
    for a, supp in ((alA, SUPP_OUT), (alC, SUPP_OUT), (al6, SUPP_MID)):
        for s in range(8):
            if s not in supp: a[s] = 0.0
    WB = np.diag(np.exp(1j * ph)) @ VBs.conj().T @ M0
    return dict(X1=QAs @ np.diag(np.exp(1j * phA)), X2=VBs, X3=WB, X4=np.diag(np.exp(1j * phC)) @ QCs.conj().T,
                alA=alA, al6=al6, alC=alC, g=d["g"].conj().T, Delta=np.concatenate([np.ones(8), np.conj(d["D"])])), drop
def explicit_circuit(b, U):
    """Gate-level circuit on GenMux_PureD_82; three-qubit blocks by the PureD_16 compiler, diagonals pushed left."""
    blocks, carry = [], np.ones(8, complex)
    for X in (b["X4"], b["X3"], b["X2"], b["X1"]):                  # execution order
        gl, dl = BB.compile_fixed_skeleton(X @ np.diag(carry), 3, "PureD_16")
        blocks.append(BB.shift_wires(gl, 1)); carry = np.asarray(dl)
    def walk(al, verts):
        out = [("U1", 0, BB.rz_2x2(2 * al[verts[0]]))]; seen = {verts[0]}
        for u, v in zip(verts[:-1], verts[1:]):
            out.append(("CNOT", {4: 1, 2: 2, 1: 3}[u ^ v], 0))
            if v not in seen: out.append(("U1", 0, BB.rz_2x2(2 * al[v]))); seen.add(v)
        return out
    vR = [4 * a + 2 * b_ + c for a, b_, c in BB.punctured_open_gray_walk(3)]
    v6 = [4 * a + 2 * b_ + c for a, b_, c in BB.CLOSED_6CYCLE_Q3]
    gates = ([("U1", 0, b["g"])] + blocks[0] + walk(b["alC"], vR) + blocks[1] + [("U1", 0, Hd)] + walk(b["al6"], v6)
             + [("U1", 0, Hd)] + blocks[2] + walk(b["alA"], vR[::-1]) + blocks[3])
    C, cn = rebuild(gates, 4)
    Delta = b["Delta"] * np.kron(np.ones(2), carry)
    skel = tuple(tuple(c) for c in BB.DECLARED_SKELETON[(4, "GenMux_PureD_82")])
    return np.abs(np.diag(Delta) @ C - U).max(), tuple(cn) == skel, len(cn)

# ================================================================== (E) exact Newton-Kantorovich certificate
class GQ:
    """Gaussian-rational matrix (re + i im) / den; re, im integer object arrays, den a positive int."""
    def __init__(s, re, im, den): s.re, s.im, s.den = re, im, den
    @staticmethod
    def from_pairs(P):
        den = 1
        for row in P:
            for a, b in row: den = math.lcm(den, Fr(a).denominator, Fr(b).denominator)
        re = np.array([[int(Fr(a) * den) for a, b in row] for row in P], dtype=object)
        im = np.array([[int(Fr(b) * den) for a, b in row] for row in P], dtype=object)
        return GQ(re, im, den)
    def __matmul__(s, o): return GQ(s.re.dot(o.re) - s.im.dot(o.im), s.re.dot(o.im) + s.im.dot(o.re), s.den * o.den)
    def H(s): return GQ(s.re.T.copy(), (-s.im).T.copy(), s.den)
    def to_float(s):
        f = np.vectorize(lambda n: n / s.den, otypes=[float]); return f(s.re) + 1j * f(s.im)
def gq_int(M):          # exact integer (complex) numpy matrix -> GQ
    M = np.asarray(M)
    return GQ(np.array(np.round(M.real).astype(np.int64), dtype=object), np.array(np.round(M.imag).astype(np.int64), dtype=object), 1)
def gq_kron_I2(X):      # I_2 x X
    n = X.re.shape[0]; Z = np.zeros((n, n), dtype=object)
    return GQ(np.block([[X.re, Z], [Z, X.re]]), np.block([[X.im, Z], [Z, X.im]]), X.den)
def gq_kron_I8(g):      # g x I_8
    return GQ(np.kron(g.re, np.eye(8, dtype=int)).astype(object), np.kron(g.im, np.eye(8, dtype=int)).astype(object), g.den)
def unit_rational(psi, bits=52):
    """exact (re, im) Fractions on the unit circle within ~2^-bits of e^{i psi}."""
    psi = math.remainder(psi, 2 * math.pi)
    if abs(psi) > math.pi / 2:
        a, b = unit_rational(psi - math.copysign(math.pi, psi), bits); return (-a, -b)
    t = Fr(round(math.tan(psi / 2) * 2 ** bits), 2 ** bits)
    return ((1 - t * t) / (1 + t * t), 2 * t / (1 + t * t))
def ex_solve(A, B):     # exact Gauss-Jordan over Gaussian rationals: A^-1 B
    n, m = len(A), len(B[0]); M = [list(A[i]) + list(B[i]) for i in range(n)]
    for c in range(n):
        p = next(r for r in range(c, n) if M[r][c] != (0, 0)); M[c], M[p] = M[p], M[c]
        a0, a1 = M[c][c]; nn = a0 * a0 + a1 * a1; inv = (a0 / nn, -a1 / nn)
        M[c] = [cm(inv, v) for v in M[c]]
        for r in range(n):
            if r != c and M[r][c] != (0, 0):
                f = M[r][c]; M[r] = [ca(M[r][j], cm((-f[0], -f[1]), M[c][j])) for j in range(n + m)]
    return [row[n:] for row in M]
def cayley_exact(Xf, bits=52):
    """exactly unitary Gaussian-rational matrix omega (I - K)(I + K)^-1 within ~1e-15 of the float unitary Xf."""
    n = Xf.shape[0]; ev = np.sort(np.mod(np.angle(np.linalg.eigvals(Xf)), 2 * np.pi))
    gaps = np.diff(np.concatenate([ev, [ev[0] + 2 * np.pi]])); k = int(np.argmax(gaps))
    om = unit_rational(ev[k] + gaps[k] / 2 + np.pi, 30); omf = complex(float(om[0]), float(om[1]))
    Z = Xf / omf; K = (np.eye(n) - Z) @ np.linalg.inv(np.eye(n) + Z)
    sc = 2 ** bits; Kr = [[(Fr(round(K[i, j].real * sc), sc), Fr(round(K[i, j].imag * sc), sc)) for j in range(n)] for i in range(n)]
    Ks = [[((Kr[i][j][0] - Kr[j][i][0]) / 2, (Kr[i][j][1] + Kr[j][i][1]) / 2) for j in range(n)] for i in range(n)]
    Ip = [[ca(ex_eye(n)[i][j], Ks[i][j]) for j in range(n)] for i in range(n)]
    Im = [[ca(ex_eye(n)[i][j], (-Ks[i][j][0], -Ks[i][j][1])) for j in range(n)] for i in range(n)]
    Y = ex_solve(Ip, Im)
    return GQ.from_pairs([[cm(om, Y[i][j]) for j in range(n)] for i in range(n)])
def diag_exact(units):
    n = len(units); P = [[units[i] if i == j else (Fr(0), Fr(0)) for j in range(n)] for i in range(n)]
    return GQ.from_pairs(P)
def mux_exact(al, supp):
    """exact mux with e^{-i al_s} replaced by unit rationals; returns (GQ, list of exact unit factors)."""
    us = {s: unit_rational(-al[s]) for s in supp}
    ent = []
    for x0 in (0, 1):
        for y in range(8):
            z = (Fr(1), Fr(0))
            for s in supp:
                e = (-1) ** (x0 + POP[s & y]); z = cm(z, us[s] if e > 0 else cconj(us[s]))
            ent.append(z)
    return diag_exact(ent)
def sqrt_ub(q):
    q = Fr(q); n, d = q.numerator, q.denominator; return Fr(math.isqrt(n * d) + 1, d)
def kantorovich(b, U_ex, label):
    """Exact certificate for U = Phi(p) near the float word b.  U_ex: exact GQ target."""
    t0 = time.time()
    Hbar = gq_int(np.kron(np.array([[1, 1], [1, -1]]), np.eye(8)))
    RESq = gq_int(RES)
    Xq = {k: cayley_exact(b[k]) for k in ("X1", "X2", "X3", "X4")}
    gq = cayley_exact(b["g"])
    Dq = diag_exact([unit_rational(float(np.angle(z))) for z in b["Delta"]])
    C = [Dq, gq_kron_I2(Xq["X1"]), mux_exact(b["alA"], SUPP_OUT), RESq @ gq_kron_I2(Xq["X2"]),
         Hbar @ mux_exact(b["al6"], SUPP_MID), Hbar @ gq_kron_I2(Xq["X3"]), RESq @ mux_exact(b["alC"], SUPP_OUT),
         gq_kron_I2(Xq["X4"]), gq_kron_I8(gq)]
    # generators after each factor (integer complex 16x16 matrices); norms: a = Frobenius, b = spectral (per unit param)
    gens = [[], [], [], [], [], [], [], [], []]
    for x in range(16):
        G = np.zeros((16, 16), complex); G[x, x] = 1j; gens[0].append(G)
    E8 = []
    for a in range(8):
        G = np.zeros((8, 8), complex); G[a, a] = 1j; E8.append(G)
    for a in range(8):
        for c in range(a + 1, 8):
            G = np.zeros((8, 8), complex); G[a, c], G[c, a] = 1, -1; E8.append(G)
            G = np.zeros((8, 8), complex); G[a, c], G[c, a] = 1j, 1j; E8.append(G)
    for j in (1, 3, 5, 7): gens[j] = [np.kron(I2, G) for G in E8]
    zpat = lambda s: np.diag(np.concatenate([-1j * WAL[s], 1j * WAL[s]]))       # d/d al_s of mux at al = 0
    gens[2] = [zpat(s) for s in SUPP_OUT]; gens[4] = [zpat(s) for s in SUPP_MID]; gens[6] = [zpat(s) for s in SUPP_OUT]
    paul = [np.eye(2), np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1, -1])]
    gens[8] = [np.kron(1j * P, I8) for P in paul]
    # a_j, b_j per parameter block: Delta (1, 1); u(8) blocks (2, sqrt2); muxes (4, sqrt(#supp)); u(2) (4, sqrt2)
    a2 = 1 + 4 * 4 + 3 * 16 + 16; b2 = 1 + 4 * 2 + 7 + 6 + 7 + 2
    Lip = sqrt_ub(Fr(a2 * b2)); L1 = sqrt_ub(Fr(a2))
    # prefix / suffix products
    Udag = U_ex.H(); pre = [C[0]]
    for j in range(1, 9): pre.append(pre[-1] @ C[j])
    suf = [None] * 9; suf[8] = Udag
    for j in range(7, -1, -1): suf[j] = C[j + 1] @ suf[j + 1]
    Dtot = pre[8].den * Udag.den                                             # common denominator of every product below
    assert all(pre[j].den * suf[j].den == Dtot for j in range(9))
    iu = [(a, c) for a in range(16) for c in range(a + 1, 16)]
    def ycoords(re, im):      # numerators of y(S(M)) over 2 * den: [2 Im M_aa, Re M_ac - Re M_ca, Im M_ac + Im M_ca]
        return ([2 * im[a, a] for a in range(16)] + [re[a, c] - re[c, a] for a, c in iu] + [im[a, c] + im[c, a] for a, c in iu])
    # residual: (1/2) Phi_hat U^dag (the 1/2 from the two Hbar = sqrt2 HH)
    M = pre[8] @ Udag
    y0 = ycoords(M.re, M.im)                                                 # over 2 * 2 * Dtot
    DEN = 4 * Dtot
    dI = [M.re[a, c] - (2 * Dtot if a == c else 0) for a in range(16) for c in range(16)]
    resI_F2 = Fr(sum(v * v for v in dI) + sum(v * v for v in M.im.flatten()), (2 * Dtot) ** 2)   # |Phi_hat U^dag - I|_F^2
    cols = []
    for j in range(9):
        P, S = pre[j], suf[j]
        for G in gens[j]:
            nz = np.argwhere(np.abs(G) > 0)
            re = np.zeros((16, 16), dtype=object); im = np.zeros((16, 16), dtype=object)
            for r, c in nz:
                gr, gi = int(round(G[r, c].real)), int(round(G[r, c].imag))
                pr, pi_ = P.re[:, r], P.im[:, r]; sr, si = S.re[c, :], S.im[c, :]
                orr = np.outer(pr, sr) - np.outer(pi_, si); oii = np.outer(pr, si) + np.outer(pi_, sr)
                if gr: re = re + gr * orr; im = im + gr * oii
                if gi: re = re - gi * oii; im = im + gi * orr
            cols.append(ycoords(re, im))
    NJ = np.array(cols, dtype=object).T                                      # 256 x 296, over DEN
    t_jac = time.time() - t0
    Jf = np.vectorize(lambda n: n / DEN, otypes=[float])(NJ)
    sv = np.linalg.svd(Jf, compute_uv=False)
    Rf = np.linalg.pinv(Jf)
    RB = 40; RI = np.array([[int(round(v * 2 ** RB)) for v in row] for row in Rf], dtype=object)
    A_num = NJ.dot(RI)                                                       # J R = A_num / (DEN 2^RB)
    Dd = DEN * 2 ** RB
    for i in range(256): A_num[i, i] -= Dd
    E_F2 = Fr(sum(v * v for v in A_num.flatten()), Dd * Dd)
    G0_2 = Fr(sum(v * v for v in y0), DEN * DEN)
    R_F2 = Fr(sum(v * v for v in RI.flatten()), 2 ** (2 * RB))
    eps = sqrt_ub(E_F2); ok = eps < 1
    beta = 1 / (1 - eps) if ok else None
    out = dict(label=label, npar=NJ.shape[1], sv_min=sv[-1], sv_max=sv[0], eps=float(eps), G0=float(sqrt_ub(G0_2)),
               R=float(sqrt_ub(R_F2)), resI=float(sqrt_ub(resI_F2)), time_jac=t_jac)
    if ok:
        eta = beta * sqrt_ub(G0_2); gam = Lip * R_F2; alpha = beta * gam * eta
        out.update(alpha=float(alpha), ok=alpha <= Fr(1, 2))
        if alpha <= Fr(1, 2):
            tstar = 2 * eta; dp = sqrt_ub(R_F2) * tstar
            out.update(tstar=float(tstar), dp=float(dp), unit_ok=sqrt_ub(resI_F2) + L1 * dp < 2)
            out["ok"] = out["ok"] and out["unit_ok"]
    else:
        out["ok"] = False
    out["time"] = time.time() - t0
    return out

# ================================================================== main
def main():
    rng = np.random.default_rng(2026)
    print(f"{stamp()} (A) exact data", flush=True)
    U3, AJx, Ux = ckm_exact()
    U3u = ex_mm(ex_dag(U3), U3) == ex_eye(3); Uu = ex_mm(ex_dag(Ux), Ux) == ex_eye(16)
    J = cm(cm(U3[0][0], U3[1][1]), cm(cconj(U3[0][1]), cconj(U3[1][0])))[1]
    print(f"    U_3 unitary (exact): {U3u}; J(U_3) = {J} (= 20736/274625: {J == Fr(20736, 274625)}); "
          f"16x16 target U = (I + A_J) U_mux exactly unitary: {Uu}", flush=True)
    U = ex_float(Ux); AJ = ex_float(AJx); ck = CKM(AJ, U)
    print(f"{stamp()} (B) block-ZXZ with channel signs", flush=True)
    w1 = w2 = 0.0
    for _ in range(20):
        g = g_of(rng.uniform(0, np.pi), rng.uniform(0, 2 * np.pi)); s = rng.choice([-1.0, 1.0], 8)
        w1 = max(w1, np.abs(zxz(*factor(U, g, s)) - U @ np.kron(g, I8)).max())
        f = ck.sides(g, s)
        w2 = max(w2, np.abs(zxz(f["A"], np.diag(f["B1"]), np.diag(f["B2"]), np.diag(f["Cd"])) - U @ np.kron(g, I8)).max())
    print(f"    CSD-based factors, 20 random (g, s): {w1:.1e}; closed-form CKM factors: {w2:.1e}", flush=True)
    e0 = np.array([0.142316044, 6.00564414]); v0 = restricted_spectrum_defect(ck, e0)
    r = minimize(lambda e: restricted_spectrum_defect(ck, e), e0, method="Nelder-Mead",
                 options=dict(xatol=1e-12, fatol=1e-18, maxiter=400))
    print(f"    restricted fixed-spectrum model W*: defect {v0:.6e} at initial point, "
          f"{r.fun:.6e} after local refinement (3 conditions for 2 unknowns)", flush=True)

    print(f"{stamp()} (C)+(D) restricted CKM system (g_in in CP^1, gauge on a two-torus): roots and S_82 circuits", flush=True)
    roots = []
    for trial in range(6):
        res = ckm_solve(ck, rng)
        if res is None: print(f"    trial {trial}: no root"); continue
        x, rr, br, QA = res; dat = ckm_root_to_data(ck, x, br, QA)
        b, drop = root_to_word(dat); werr = np.abs(word_float(b) - U).max()
        cerr, skel_ok, ncn = explicit_circuit(b, U)
        roots.append((x, b))
        print(f"    trial {trial}: root (beta, phi, eta1, eta2) = {np.round(x, 6)}, |r| = {np.linalg.norm(rr):.1e}, "
              f"signs {br.sg.astype(int)}; dropped Walsh weights {drop:.1e}; |word - U| = {werr:.1e}; explicit circuit: "
              f"{ncn} CNOTs, skeleton = GenMux_PureD_82: {skel_ok}, |Delta C - U| = {cerr:.1e}", flush=True)

    print(f"{stamp()} (E) Newton-Kantorovich certificates in exact rational arithmetic", flush=True)
    allok = True
    certs = []
    if roots:
        certs.append(("CKM target, root 0", roots[0][1], GQ.from_pairs(Ux)))
    for k in range(2):
        rr_ = np.random.default_rng(100 + k)
        n = 16; Kp = [[(Fr(0), Fr(0))] * n for _ in range(n)]
        for i in range(n):
            Kp[i][i] = (Fr(0), Fr(int(rr_.integers(-6, 7)), 4))
            for j in range(i + 1, n):
                a, c = Fr(int(rr_.integers(-6, 7)), 4), Fr(int(rr_.integers(-6, 7)), 4)
                Kp[i][j] = (a, c); Kp[j][i] = (-a, c)
        Ip = [[ca(ex_eye(n)[i][j], Kp[i][j]) for j in range(n)] for i in range(n)]
        Im = [[ca(ex_eye(n)[i][j], (-Kp[i][j][0], -Kp[i][j][1])) for j in range(n)] for i in range(n)]
        Ur = ex_solve(Ip, Im); assert ex_mm(ex_dag(Ur), Ur) == ex_eye(n)
        Urf = ex_float(Ur); sol = gen_solve(Urf, rr_)
        if sol is None: print(f"    random rational target {k}: no root found"); allok = False; continue
        x, rrr, dat, att = sol; b, drop = root_to_word(dat)
        print(f"    random rational target {k} (Cayley of a random skew-Hermitian with entries in Z/4 + iZ/4): root found at "
              f"attempt {att}, |word - U| = {np.abs(word_float(b) - Urf).max():.1e}", flush=True)
        certs.append((f"random rational target {k}", b, GQ.from_pairs(Ur)))
    for label, b, Uq in certs:
        c = kantorovich(b, Uq, label)
        allok &= c["ok"]
        print(f"    {label}: {c['npar']} parameters, sigma(J) in [{c['sv_min']:.1e}, {c['sv_max']:.2f}]; "
              f"|JR - I| <= {c['eps']:.1e}; |F(p0)| <= {c['G0']:.1e}; |R| <= {c['R']:.2f}; "
              f"h = beta gamma eta <= {c.get('alpha', float('nan')):.1e}; exact solution within "
              f"{c.get('dp', float('nan')):.1e} of the float point; certificate {'VALID' if c['ok'] else 'FAILED'} "
              f"({c['time']:.0f}s, Jacobian {c['time_jac']:.0f}s)", flush=True)

    print(f"{stamp()} (F) Haar-random U(16): one-sided route (g_out = I) with the general solver", flush=True)
    NH = 100; solved = 0; worst = 0.0; worst_c = 0.0; skel_all = True; atts = []
    for t in range(NH):
        Uh = haar(16, rng); sol = gen_solve(Uh, rng)
        if sol is None: print(f"    target {t}: NOT solved"); continue
        x, rrr, dat, att = sol; b, drop = root_to_word(dat)
        werr = np.abs(word_float(b) - Uh).max(); cerr, skel_ok, ncn = explicit_circuit(b, Uh)
        if werr < 1e-10 and cerr < 1e-10 and skel_ok: solved += 1
        worst, worst_c, skel_all = max(worst, werr), max(worst_c, cerr), skel_all and skel_ok; atts.append(att)
    print(f"    {solved}/{NH} Haar targets compiled on GenMux_PureD_82 with g_out = I; worst |word - U| = {worst:.1e}, "
          f"worst |Delta C - U| = {worst_c:.1e}; skeleton always GenMux_PureD_82: {skel_all}; "
          f"Newton restarts needed: {np.bincount(atts) if atts else []}", flush=True)
    ok = allok and len(roots) > 0 and solved == NH
    print(f"{stamp()} SUMMARY: one-sided route succeeds on CKM target and tested U(16) targets"
          f"{' (certified)' if allok else ''}: {'ALL PASS' if ok else 'SOME CHECKS FAILED'}")

if __name__ == "__main__":
    main()
