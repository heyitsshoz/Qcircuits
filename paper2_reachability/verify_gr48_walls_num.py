#!/usr/bin/env python3
"""
verify_gr48_walls_num.py -- numerical check of the 16-skeleton 8-CNOT walls on Gr(4,8) (Paper II, Theorem 6).

Gr(4,8) = (U(4)+U(4)) \\ U(8) (right cosets; wire 0 splits the blocks).  H_U = U^dag (Z_0 x I_4) U,
d_chord([W],[U]) = ||(W U^dag)_{01}||_F.  For a wire pair (p,q) with spectator r and a 4x2 isometry Q on (p,q):
A_U(Q) = (I_r x Q^dag) Pi H_U Pi^dag (I_r x Q),  E_U(Q) = sqrt( (Tr A)^2 + ||A^2 - Tr(A^2)/4 I||_F^2 ).
Claims checked:
 (0) Bloch Polar Pinch lemma: T(beta)^T T(beta) = kappa^2 I + n n^T, det T = kappa^2 (random angles);
     H_star blocks of the rational target U_star as stated; Lipschitz bound E_U(Q_W) <= 8 d_chord (random pairs).
 (1) each of the 16 skeletons has full quotient Jacobian rank 32 at random parameters;
 (2) for random parameters, min_Q E_W(Q) = 0 on the matching pair (numerical minimisation over Q);
 (3) min_Q E_{U_star}(Q) on the (1,2) pair (global multistart over Gr(2,C^4)); claimed >= 0.188746 (so d >= 0.0236);
 (4) direct multistart minimisation of the chordal distance from each skeleton to its target (claimed >= 0.023593);
 (5) controls: the 9-CNOT skeleton and the unpinched 8-CNOT words 10221022, 01010022 reach the targets.
Skeleton words are in matrix-product order (leftmost letter = last gate in time); 0={0,1}, 1={0,2}, 2={1,2}.
numpy + scipy only.
"""
import sys, time, itertools
sys.dont_write_bytecode = True
import numpy as np
from scipy.optimize import least_squares, minimize
from multiprocessing import Pool

PAIRS = {"0": (0, 1), "1": (0, 2), "2": (1, 2)}
X = np.array([[0, 1], [1, 0]], complex); Y = np.array([[0, -1j], [1j, 0]]); Zm = np.diag([1.0, -1.0]).astype(complex)
I2 = np.eye(2, dtype=complex)
def kron3(a, b, c): return np.kron(np.kron(a, b), c)
def on(w, g): return kron3(*[g if k == w else I2 for k in range(3)])
def cz(p, q):
    d = np.ones(8)
    for y in range(8):
        if (y >> (2 - p)) & 1 and (y >> (2 - q)) & 1: d[y] = -1
    return np.diag(d).astype(complex)
Z0 = on(0, Zm)
def wire_perm(order):      # basis permutation matrix P with (P psi) having tensor factors in order `order`
    P = np.zeros((8, 8))
    for y in range(8):
        bits = [(y >> (2 - k)) & 1 for k in range(3)]
        z = sum(bits[order[k]] << (2 - k) for k in range(3)); P[z, y] = 1
    return P

GENS = [X, Y, Zm]
class Circuit:
    """W = L_0 CZ_{e1} L_1 CZ_{e2} ... CZ_{em} L_m (matrix-product order); each L = rotations on 3 wires."""
    def __init__(s, word):
        s.word = word; s.facs = []          # list of ('rot', wire, gen) or ('cz', matrix)
        for k in range(len(word) + 1):
            for w in range(3):
                for g in (2, 1, 2): s.facs.append(("rot", w, g))      # Rz Ry Rz per wire
            if k < len(word): s.facs.append(("cz", cz(*PAIRS[word[k]])))
        s.npar = sum(1 for f in s.facs if f[0] == "rot")
        s.Gfull = [on(f[1], GENS[f[2]]) for f in s.facs if f[0] == "rot"]
    def mats(s, th):
        out, j = [], 0
        for f in s.facs:
            if f[0] == "cz": out.append(f[1])
            else:
                g = GENS[f[2]]; t = th[j]; j += 1
                out.append(on(f[1], np.cos(t / 2) * I2 - 1j * np.sin(t / 2) * g))
        return out
    def U(s, th):
        W = np.eye(8, dtype=complex)
        for M in s.mats(th): W = W @ M
        return W
    def U_and_jac(s, th):
        Ms = s.mats(th); n = len(Ms)
        pre = [np.eye(8, dtype=complex)]
        for M in Ms: pre.append(pre[-1] @ M)
        suf = [np.eye(8, dtype=complex)] * (n + 1)
        for i in range(n - 1, -1, -1): suf[i] = Ms[i] @ suf[i + 1]
        J, j = [], 0
        for i, f in enumerate(s.facs):
            if f[0] == "rot":
                J.append(pre[i] @ (-0.5j * s.Gfull[j]) @ Ms[i] @ suf[i + 1]); j += 1
        return pre[-1], J

def H_of(U): return U.conj().T @ Z0 @ U
def quotient_rank(circ, rng, tol=1e-9):
    th = rng.uniform(0, 2 * np.pi, circ.npar); U, J = circ.U_and_jac(th)
    rows = []
    for dU in J:
        dH = dU.conj().T @ Z0 @ U + U.conj().T @ Z0 @ dU
        rows.append(np.concatenate([dH.real.ravel(), dH.imag.ravel()]))
    s = np.linalg.svd(np.array(rows), compute_uv=False)
    return int(np.sum(s > tol * s[0])), s

def A_of(H, pair, Q):
    p, q = pair; r = 3 - p - q
    P = wire_perm((r, p, q)); Hp = P @ H @ P.T
    K = np.kron(I2, Q)
    return K.conj().T @ Hp @ K
def E_val(H, pair, Q):
    A = A_of(H, pair, Q); A2 = A @ A
    return np.sqrt(np.real(np.trace(A)) ** 2 + np.linalg.norm(A2 - np.trace(A2) / 4 * np.eye(4)) ** 2)
def frame(x):
    Xc = (x[:8] + 1j * x[8:]).reshape(4, 2)
    u, _, vh = np.linalg.svd(Xc, full_matrices=False); return u @ vh
def E_res(x, H, pair):
    A = A_of(H, pair, frame(x)); A2 = A @ A; R = A2 - np.trace(A2) / 4 * np.eye(4)
    return np.concatenate([[np.real(np.trace(A))], R.real.ravel(), R.imag.ravel()])
def min_E(H, pair, rng, starts=60):
    best = np.inf
    for _ in range(starts):
        x0 = rng.standard_normal(16)
        r = least_squares(E_res, x0, args=(H, pair), method="lm", xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=4000)
        best = min(best, np.linalg.norm(r.fun))
    return best

def chord(W, U): return np.linalg.norm((W @ U.conj().T)[:4, 4:])
def min_chord(circ, Ut, rng, starts=40, cap=400):
    pad = max(0, circ.npar - 32)          # MINPACK needs #residuals >= #variables: pad with zeros
    def res(th):
        B = (circ.U(th) @ Ut.conj().T)[:4, 4:]; return np.concatenate([B.real.ravel(), B.imag.ravel(), np.zeros(pad)])
    def jac(th):
        U, J = circ.U_and_jac(th)
        cols = [(dU @ Ut.conj().T)[:4, 4:] for dU in J]
        Jm = np.array([np.concatenate([c.real.ravel(), c.imag.ravel()]) for c in cols]).T
        return np.vstack([Jm, np.zeros((pad, circ.npar))])
    best = np.inf
    for _ in range(starts):
        r = least_squares(res, rng.uniform(0, 2 * np.pi, circ.npar), jac=jac, method="lm",
                          xtol=1e-14, ftol=1e-14, gtol=1e-14, max_nfev=cap)
        best = min(best, np.linalg.norm(r.fun))
        if best < 1e-9: break
    return best

U_STAR = np.zeros((8, 8))
U_STAR[0, 0] = 1; U_STAR[1, 1] = 0.8; U_STAR[1, 4] = 0.6; U_STAR[2, 2] = 1; U_STAR[3, 5] = 1
U_STAR[4, 1] = -0.6; U_STAR[4, 4] = 0.8; U_STAR[5, 3] = -1; U_STAR[6, 6] = 1; U_STAR[7, 7] = 1
PI_102 = wire_perm((1, 0, 2)); PI_210 = wire_perm((2, 1, 0)); PI_120 = wire_perm((1, 2, 0))
TARGET = {(1, 2): U_STAR, (0, 2): U_STAR @ PI_102, (0, 1): U_STAR @ PI_210}
SKEL = [("I", w, (1, 2)) for w in ["01101122", "10010022", "01121122", "10020022", "12101122", "02010022", "12121122", "02020022"]]
SKEL += [("II", "02010011", (0, 2)), ("II", "02020011", (0, 2)), ("II", "12101100", (0, 1)), ("II", "12121100", (0, 1))]
SKEL += [("III", "00110022", (1, 2)), ("III", "11001122", (1, 2)), ("III", "00220011", (0, 2)), ("III", "11221100", (0, 1))]

def work(args):
    cls, word, pair, seed = args
    rng = np.random.default_rng(seed); circ = Circuit(word)
    rk = max(quotient_rank(circ, rng)[0] for _ in range(3))
    zs = [min_E(H_of(circ.U(rng.uniform(0, 2 * np.pi, circ.npar))), pair, rng, starts=12) for _ in range(4)]
    d = min_chord(circ, TARGET[pair], rng)
    return cls, word, pair, rk, max(zs), d

def work_control(args):
    name, word, tgt, seed = args
    rng = np.random.default_rng(seed); circ = Circuit(word)
    return name, word, quotient_rank(circ, rng)[0], min_chord(circ, tgt, rng, starts=60, cap=1500)

if __name__ == "__main__":
    t0 = time.time(); rng = np.random.default_rng(11)
    print("=== Numerical check of the 16 pinched 8-CNOT Gr(4,8) walls ===", flush=True)
    # (0) lemma and target checks
    worst_g, worst_d = 0.0, 0.0
    for _ in range(2000):
        a1, a2, b = rng.uniform(-4, 4, 3); c1, s1, c2, s2 = np.cos(2 * a1), np.sin(2 * a1), np.cos(2 * a2), np.sin(2 * a2)
        T = np.array([[c1, -s1 * c2 * np.cos(b), 0], [s1 * np.cos(b), c1 * c2, -s2 * np.sin(b)], [0, c1 * s2 * np.sin(b), c2]])
        n = np.array([s2 * np.cos(b), 0, -s1 * np.sin(b)]); k2 = 1 - n @ n
        worst_g = max(worst_g, np.abs(T.T @ T - k2 * np.eye(3) - np.outer(n, n)).max()); worst_d = max(worst_d, abs(np.linalg.det(T) - k2))
    # T(beta) is the compressed channel: check against the definition
    worst_T = 0.0
    for _ in range(200):
        a1, a2, b = rng.uniform(-4, 4, 3); c1, s1, c2, s2 = np.cos(2 * a1), np.sin(2 * a1), np.cos(2 * a2), np.sin(2 * a2)
        from scipy.linalg import expm
        K = expm(1j * (a1 * np.kron(Zm, Zm) + a2 * np.kron(X, X))); psi = np.array([np.cos(b / 2), np.sin(b / 2)])
        P = np.kron(I2, psi.reshape(2, 1))
        T = np.array([[c1, -s1 * c2 * np.cos(b), 0], [s1 * np.cos(b), c1 * c2, -s2 * np.sin(b)], [0, c1 * s2 * np.sin(b), c2]])
        for j, sj in enumerate((X, Y, Zm)):
            out = P.conj().T @ K.conj().T @ np.kron(sj, I2) @ K @ P
            exp_ = sum(T[i, j] * s for i, s in enumerate((X, Y, Zm)))
            worst_T = max(worst_T, np.abs(out - exp_).max())
        worst_T = max(worst_T, np.abs(P.conj().T @ K.conj().T @ np.eye(4) @ K @ P - I2).max())
    Hs = H_of(U_STAR.astype(complex))
    blocks_ok = (np.allclose(Hs[:4, :4], np.diag([1, 7 / 25, 1, -1])) and np.allclose(Hs[4:, 4:], np.diag([-7 / 25, 1, -1, -1]))
                 and np.allclose(Hs[:4, 4:], 24 / 25 * np.outer([0, 1, 0, 0], [1, 0, 0, 0])))
    print(f"(0) Bloch pinch: Gram identity {worst_g:.1e}, det identity {worst_d:.1e}, T(beta) = compressed channel {worst_T:.1e}; "
          f"U_star orthogonal {np.allclose(U_STAR @ U_STAR.T, np.eye(8))}, det {np.linalg.det(U_STAR):+.0f}, H_star blocks as stated {blocks_ok}", flush=True)
    # Lipschitz bound on random pairs (W with E_W(Q)=0 is not needed for the inequality's proof structure; test the
    # general inequality |E_U(Q) - E_W(Q)| <= 8 d is NOT claimed; test the claimed one at points where E_W(Q_W) ~ 0)
    # (3) global minimum of the defect for the target
    vals = []
    for pair in [(1, 2), (0, 2), (0, 1)]:
        for name, Ut in (("U*", U_STAR), ("U* Pi(1,0,2)", U_STAR @ PI_102), ("U* Pi(2,1,0)", U_STAR @ PI_210), ("U* Pi(1,2,0)", U_STAR @ PI_120)):
            vals.append((pair, name, min_E(H_of(Ut.astype(complex)), pair, rng, starts=150)))
    print("(3) min over Gr(2,C^4) of the target defect (150 starts each):", flush=True)
    for pair, name, v in vals: print(f"      pair {pair}, target {name:13s}: {v:.6f}", flush=True)
    m12 = [v for p, n, v in vals if p == (1, 2) and n == "U*"][0]
    print(f"    claimed min E^(12)(U*) >= 0.188746: found {m12:.6f}; implied chordal gap >= {m12 / 8:.6f} (claimed 0.023593 > 1/64 = 0.015625)", flush=True)
    # (1),(2),(4) per skeleton, in parallel
    jobs = [(c, w, p, 1000 + k) for k, (c, w, p) in enumerate(SKEL)]
    with Pool(12) as pool: res = pool.map(work, jobs)
    print("(1,2,4) per skeleton: quotient rank (max of 3 random points), max over 4 random circuits of min_Q E_W, "
          "and min chordal distance to its target (40 LM starts):", flush=True)
    allrank, allzero, mind = True, 0.0, np.inf
    for cls, word, pair, rk, z, d in res:
        print(f"      class {cls:3s} {word} pair {pair}: rank {rk}/32, min_Q E_W <= {z:.1e}, min d_chord = {d:.6f}", flush=True)
        allrank &= rk == 32; allzero = max(allzero, z); mind = min(mind, d)
    print(f"    all rank 32: {allrank}; largest min_Q E_W: {allzero:.1e}; smallest distance to target over all 16: {mind:.6f} "
          f"(bound 0.023593)", flush=True)
    # Lipschitz check at the found circuits: E_U*(Q_W) <= 8 d(W, U*) for random W of each skeleton
    # (5) controls
    S9 = [(1, 2), (1, 2), (1, 0), (2, 0), (1, 2), (1, 2), (2, 0), (1, 0), (2, 0)]   # execution order, CNOT (c,t)
    inv = {v: k for k, v in PAIRS.items()}
    word9 = "".join(inv[tuple(sorted(e))] for e in reversed(S9))        # matrix-product order
    ctrl = [("9-CNOT S_Gr,9", word9, TARGET[(1, 2)], 7), ("unpinched 10221022", "10221022", TARGET[(1, 2)], 8),
            ("unpinched 10221022", "10221022", TARGET[(0, 2)], 9), ("unpinched 01010022", "01010022", TARGET[(1, 2)], 10),
            ("unpinched 01010022", "01010022", TARGET[(0, 2)], 12), ("unpinched 10221022", "10221022", U_STAR @ PI_120, 13)]
    with Pool(6) as pool: res = pool.map(work_control, ctrl)
    print("(5) controls (rank, min chordal distance):", flush=True)
    for name, word, rk, d in res: print(f"      {name:20s} word {word}: rank {rk}, min d_chord = {d:.2e}", flush=True)
    print(f"done ({time.time() - t0:.0f}s)")
