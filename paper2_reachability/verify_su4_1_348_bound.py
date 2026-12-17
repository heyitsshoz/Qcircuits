"""
verify_su4_1_348_bound.py: rational check of the two-qubit SU(4) wall in Paper II.

Circuit (time order right to left), CZt = e^{i pi/4} CZ in SU(4):
  F(th) = (I x Rz15 Ry14) CZt (Ry11 x Rz13 Ry12) CZt (Rz8 Ry7 x Rz10 Ry9) CZt (Rz3 Ry2 Rz1 x Rz6 Ry5 Rz4)
Target V (entries in Z[i]/250).  Makhlin map W(U) = U (Y x Y) U^T (Y x Y).
  (1) Lemma: W(CZ (A x B) CZ) = CZ (R_A x R_B) CZ, R_A = -i Y conj(A) Z A^T X in SU(2) with real equal diagonal.
  (2) EXACT closed forms (Gaussian rationals, fractions module) on grids larger than the trigonometric degree,
      which proves them as identities of trigonometric polynomials:
        Tr M = -(1152/625) cos a sin b + (448/625) i cos b                      (all a, b, t)
        1/2 ||M00 - M00~||^2 = k1 L1^2,  Im Tr(M00^dag M01) = k2 L2            (b = sigma pi/2)
      for the Clifford-free circuit (k1 = 25636/5^12, k2 = 1008/5^12) and for the variant with a final S gate
      (k1 = 410176/5^12, k2 = -168/5^12); plus the two Cramer identities, exactly.
  (3) The constant chain of the paper in rational arithmetic using outward rational bounds for pi, sqrt2, sqrt.
  (4) Haar-random targets with an analytic-Jacobian Levenberg-Marquardt (fraction of targets reached).
numpy + scipy + python standard library only.
"""
import sys, time, math
sys.dont_write_bytecode = True
from fractions import Fraction as Fr
import numpy as np
from scipy.optimize import least_squares

# ------------------------------------------------------------------------------------- Gaussian-rational algebra
def g(re, im=0): return (Fr(re), Fr(im))
def gm(a, b): return (a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0])
def ga(a, b): return (a[0] + b[0], a[1] + b[1])
def gs(a, b): return (a[0] - b[0], a[1] - b[1])
def gc(a): return (a[0], -a[1])
def gabs2(a): return a[0] * a[0] + a[1] * a[1]
def mm(A, B):
    return [[_dot(A[i], [B[l][j] for l in range(len(B))]) for j in range(len(B[0]))] for i in range(len(A))]
def _dot(r, c):
    s = g(0)
    for x, y in zip(r, c):
        if x != (0, 0) and y != (0, 0): s = ga(s, gm(x, y))
    return s
def _trace(A):
    s = g(0)
    for i in range(len(A)): s = ga(s, A[i][i])
    return s
def T_(A): return [[A[j][i] for j in range(len(A))] for i in range(len(A[0]))]
def dag(A): return [[gc(A[j][i]) for j in range(len(A))] for i in range(len(A[0]))]
def kron(A, B):
    return [[gm(A[i // len(B)][j // len(B[0])], B[i % len(B)][j % len(B[0])]) for j in range(len(A[0]) * len(B[0]))]
            for i in range(len(A) * len(B))]
def scal(c, A): return [[gm(c, x) for x in row] for row in A]
def eye(n): return [[g(1) if i == j else g(0) for j in range(n)] for i in range(n)]
I2 = eye(2)
YE = [[g(0), g(0, -1)], [g(0, 1), g(0)]]
YYE = kron(YE, YE)
CZE = eye(4); CZE[3][3] = g(-1)
SDAG = [[g(1), g(0)], [g(0), g(0, -1)]]
VR = [[(180, -60), (-117, -81), (-27, 39), (20, 60)], [(-15, -45), (36, -52), (156, 108), (-135, 45)],
      [(81, 117), (-60, 180), (60, 20), (-39, 27)], [(-52, 36), (45, 15), (-45, 135), (108, 156)]]
VE = [[(Fr(re, 250), Fr(im, 250)) for re, im in row] for row in VR]
def What(U): return mm(mm(mm(U, YYE), T_(U)), YYE)
def half(u):                       # cos(x/2), sin(x/2) for u = tan(x/4)
    u = Fr(u); return (1 - u * u) / (1 + u * u), 2 * u / (1 + u * u)
def ryE(c, s): return [[g(c), g(-s)], [g(s), g(c)]]
def rzE(c, s): return [[(c, -s), g(0)], [g(0), (c, s)]]
def blk(M, r, c): return [[M[2 * r + i][2 * c + j] for j in range(2)] for i in range(2)]
def tilde(A): return [[gc(A[1][1]), (-A[1][0][0], A[1][0][1])], [(-A[0][1][0], A[0][1][1]), gc(A[0][0])]]

def M_exact(ua, ub, ut, variant, sigma=None):
    """M = W(W0(a,b,t)); if sigma is given, b = sigma*pi/2 (using sqrt2 * Ry(b) = [[1,-s],[s,1]] and the factor 1/2)."""
    ca, sa = half(ua); ct, st = half(ut)
    if sigma is None:
        cb, sb = half(ub); RB = ryE(cb, sb); fac = g(1)
    else:
        RB = [[g(1), g(-sigma)], [g(sigma), g(1)]]; fac = g(Fr(1, 2))
    left = SDAG if variant == "S" else I2
    W0 = mm(kron(ryE(ct, -st), I2), mm(CZE, mm(kron(left, mm(RB, rzE(ca, sa))), VE)))
    M = scal(fac, What(W0))
    if variant == "pure": M = scal(g(0, -1), M)       # W(e^{-i pi/4} X) = -i W(X)
    return M, (ca, sa, ct, st)

def trig(ca, sa):                  # cos x, sin x from half-angle values
    return ca * ca - sa * sa, 2 * sa * ca

CONST = {"pure": dict(k1=Fr(25636, 5 ** 12), k2=Fr(1008, 5 ** 12), L1=(100, 21), L2=(40100, 29925, 38454), cr=(401, 75)),
         "S": dict(k1=Fr(410176, 5 ** 12), k2=Fr(-168, 5 ** 12), L1=(25, 18), L2=(70175, 179550, 230724), cr=(2807, 450))}

def check_exact():
    ok = True
    grid5 = [Fr(0), Fr(1, 2), Fr(-1, 3), Fr(2, 5), Fr(-3, 4), Fr(1, 7)]
    # unitarity / det of V
    VV = mm(VE, dag(VE)); ok &= all(VV[i][j] == (g(1) if i == j else g(0)) for i in range(4) for j in range(4))
    for variant in ("pure", "S"):
        n = 0
        for ua in grid5:
            for ub in grid5:
                for ut in grid5[:5]:
                    M, (ca, sa, ct, st) = M_exact(ua, ub, ut, variant)
                    cb, sb = half(ub); cos_a, sin_a = trig(ca, sa); cos_b, sin_b = trig(cb, sb)
                    rhs = (Fr(-1152, 625) * cos_a * sin_b, Fr(448, 625) * cos_b)
                    ok &= _trace(M) == rhs; n += 1
        print(f"  [{variant}] Tr M closed form exact on {n} grid points (degree <= 2 per variable, 5+ nodes each): {ok}", flush=True)
    grid10 = [Fr(0), Fr(1, 2), Fr(-1, 2), Fr(1, 3), Fr(-1, 3), Fr(2, 3), Fr(-2, 3), Fr(1, 5), Fr(-3, 5), Fr(3, 7)]
    for variant in ("pure", "S"):
        C = CONST[variant]; n = 0; ok1 = ok2 = okc = True
        for sigma in (1, -1):
            for ua in grid10:
                for ut in grid10:
                    M, (ca, sa, ct, st) = M_exact(ua, None, ut, variant, sigma)
                    cos_a, sin_a = trig(ca, sa); cos_t, sin_t = trig(ct, st)
                    M00, M01 = blk(M, 0, 0), blk(M, 0, 1)
                    D = [[gs(M00[i][j], tilde(M00)[i][j]) for j in range(2)] for i in range(2)]
                    lhs1 = Fr(1, 2) * sum(gabs2(D[i][j]) for i in range(2) for j in range(2))
                    s = sigma * sin_a
                    L1 = C["L1"][0] * cos_t + C["L1"][1] * s * sin_t
                    L2 = C["L2"][0] * s * cos_t - (C["L2"][1] + C["L2"][2] * s * s) * sin_t
                    lhs2 = _trace(mm(dag(M00), M01))[1]
                    ok1 &= lhs1 == C["k1"] * L1 * L1
                    ok2 &= lhs2 == C["k2"] * L2
                    okc &= C["cr"][0] * s * L1 - L2 == C["cr"][1] * (399 + 625 * s * s) * sin_t
                    n += 1
        print(f"  [{variant}] at b = sigma pi/2, {n} grid points (degree <= 4 per variable, 10 nodes each): "
              f"1/2||M00-M00~||^2 = k1 L1^2: {ok1};  Im Tr(M00^dag M01) = k2 L2: {ok2};  Cramer identity: {okc}", flush=True)
        ok &= ok1 and ok2 and okc
    return ok

# ------------------------------------------------------------------------------------- constant chain (rational bounds)
def sqrt_lo(x, digits=12):   # rational lower bound of sqrt(x) for rational x >= 0
    x = Fr(x); s = 10 ** digits
    return Fr(math.isqrt(x.numerator * s * s // x.denominator), s)
def sqrt_hi(x, digits=12): return sqrt_lo(x, digits) + Fr(1, 10 ** digits)

def chain(variant, delta0=Fr(1, 300)):
    C = CONST[variant]
    PI_HI = Fr(355, 113); SQ2_HI = sqrt_hi(2)
    K0 = 2 + Fr(625, 112) * PI_HI                                 # ||E*|| <= K0 delta
    eta0 = K0 * delta0                                             # assume delta < delta0
    alpha = sqrt_hi(Fr(2) / C["k1"])                               # |L1| <= alpha eta
    beta = 1 / abs(C["k2"]) * (SQ2_HI + eta0 / 2)                  # |L2| <= beta eta
    p, q = C["L1"]; r, c = C["cr"]
    # Cramer: |sin t| <= (r A + B) / (c * 399);  L1: |cos t| <= (A + q |sin t|)/p;  1 <= |cos t| + |sin t|
    Cc = alpha / p + Fr(p + q, p) * (r * alpha + beta) / (c * 399)
    bound = 1 / (Cc * K0)
    return K0, alpha, beta, Cc, bound, bound < delta0

# ------------------------------------------------------------------------------------- Haar test (analytic Jacobian)
Xn = np.array([[0, 1], [1, 0]], complex); Yn = np.array([[0, -1j], [1j, 0]]); Zn = np.diag([1.0, -1.0]).astype(complex)
CZt = np.exp(1j * np.pi / 4) * np.diag([1, 1, 1, -1]).astype(complex)
GATES = [(0, "Z", 0), (1, "Y", 0), (2, "Z", 0), (3, "Z", 1), (4, "Y", 1), (5, "Z", 1), "CZ",
         (6, "Y", 0), (7, "Z", 0), (8, "Y", 1), (9, "Z", 1), "CZ",
         (10, "Y", 0), (11, "Y", 1), (12, "Z", 1), "CZ", (13, "Y", 1), (14, "Z", 1)]
PAULI = {"Y": Yn, "Z": Zn}
def gens():
    out = []
    for gt in GATES:
        if gt == "CZ": out.append(None); continue
        k, ax, w = gt
        P = np.kron(PAULI[ax], np.eye(2)) if w == 0 else np.kron(np.eye(2), PAULI[ax])
        out.append((k, P))
    return out
GEN = gens()
def gate_mats(th):
    mats = []
    for gt in GEN:
        if gt is None: mats.append(CZt); continue
        k, P = gt; mats.append(np.cos(th[k] / 2) * np.eye(4) - 1j * np.sin(th[k] / 2) * P)
    return mats
def F_and_J(th):
    mats = gate_mats(th); n = len(mats)
    pre = [np.eye(4, dtype=complex)]
    for m in mats: pre.append(m @ pre[-1])
    suf = [None] * n                                  # suf[j] = mats[n-1] ... mats[j+1]
    suf[n - 1] = np.eye(4, dtype=complex)
    for j in range(n - 2, -1, -1): suf[j] = suf[j + 1] @ mats[j + 1]
    F = pre[n]; J = np.zeros((4, 4, 15), complex)
    for j, gt in enumerate(GEN):
        if gt is None: continue
        k, P = gt
        J[:, :, k] = suf[j] @ (-0.5j * P) @ pre[j + 1]
    return F, J
def haar_su4(rng):
    Q, R = np.linalg.qr((rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))) / np.sqrt(2))
    Q = Q * (np.diag(R) / np.abs(np.diag(R))); return Q / np.linalg.det(Q) ** 0.25
def solve(V, rng, starts=10):
    best = (np.inf, None)
    for w in (1, 1j, -1, -1j):
        T = w * V
        def f(x, T=T):
            D = F_and_J(x)[0] - T; return np.concatenate([D.real.ravel(), D.imag.ravel()])
        def jac(x):
            J = F_and_J(x)[1].reshape(16, 15); return np.vstack([J.real, J.imag])
        for _ in range(starts):
            r = least_squares(f, rng.uniform(0, 4 * np.pi, 15), jac=jac, method="lm", xtol=1e-15, ftol=1e-15, max_nfev=3000)
            d = np.linalg.norm(F_and_J(r.x)[0] - T)
            if d < best[0]: best = (d, r.x)
            if d < 1e-10: return True, d, None
    J = F_and_J(best[1])[1]
    # left-trivialised 15 x 15 Jacobian in the Pauli basis -> smallest singular value at the best point
    F = F_and_J(best[1])[0]
    basis = [np.kron(a, b) for a in (np.eye(2), Xn, Yn, Zn) for b in (np.eye(2), Xn, Yn, Zn)][1:]
    Jl = np.array([[-0.5 * np.trace(P @ F.conj().T @ J[:, :, k]).imag for k in range(15)] for P in basis])
    return False, best[0], np.linalg.svd(Jl, compute_uv=False)[-1]
def haar_worker(seed):
    rng = np.random.default_rng(seed); V = haar_su4(rng); return solve(V, rng)

if __name__ == "__main__":
    t0 = time.time()
    print("=== Exact rational check of the two-qubit SU(4) wall (Paper II) ===", flush=True)
    rng = np.random.default_rng(7)
    # (1) lemma
    def su2():
        q = rng.normal(size=4); q /= np.linalg.norm(q)
        return np.array([[q[0] + 1j * q[3], q[2] + 1j * q[1]], [-q[2] + 1j * q[1], q[0] - 1j * q[3]]])
    YY = np.kron(Yn, Yn); CZ = np.diag([1, 1, 1, -1]).astype(complex); err = 0; derr = 0
    for _ in range(2000):
        A, B = su2(), su2()
        RA = -1j * Yn @ A.conj() @ Zn @ A.T @ Xn; RB = -1j * Yn @ B.conj() @ Zn @ B.T @ Xn
        U = CZ @ np.kron(A, B) @ CZ
        err = max(err, np.linalg.norm(U @ YY @ U.T @ YY - CZ @ np.kron(RA, RB) @ CZ))
        derr = max(derr, abs(RA[0, 0] - RA[1, 1]), abs(RA[0, 0].imag), abs(np.linalg.det(RA) - 1))
    print(f"(1) lemma W(CZ(AxB)CZ) = CZ(R_A x R_B)CZ: max err {err:.1e}; R_A in SU(2) with real equal diagonal: {derr:.1e}", flush=True)
    # (2) exact closed forms
    print("(2) exact closed forms:", flush=True)
    okx = check_exact()
    print(f"    all exact identities hold: {okx}  ({time.time() - t0:.0f}s)", flush=True)
    # (3) constant chain
    for variant in ("pure", "S"):
        K0, alpha, beta, Cc, bound, consistent = chain(variant)
        print(f"(3) [{variant}] K0 <= {float(K0):.4f}, alpha <= {float(alpha):.4f}, beta <= {float(beta):.1f}, "
              f"C <= {float(Cc):.4f}  =>  min_th,w ||F - w V||_F >= 1/{float(1 / bound):.2f}  (self-consistent: {consistent});  "
              f"projective (any phase) >= 1/{float((1 / bound) * (1 + Fr(355, 113) / 2)):.1f}", flush=True)
    # (4) Haar test
    from multiprocessing import Pool
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    with Pool(int(sys.argv[2]) if len(sys.argv) > 2 else 6) as pool:
        res = pool.map(haar_worker, range(1000, 1000 + N))
    miss = [(d, s) for ok, d, s in res if not ok]
    print(f"(4) Haar: {N - len(miss)}/{N} SU(4) targets reached up to the centre (4 phases x 10 LM starts, analytic Jacobian); "
          f"missed {len(miss)} ({100 * len(miss) / N:.1f}%)", flush=True)
    if miss:
        ds = np.array([m[0] for m in miss]); ss = np.array([m[1] for m in miss])
        print(f"    missed targets: best distance range {ds.min():.4f} - {ds.max():.4f}; smallest singular value at the best "
              f"point: max {ss.max():.1e} (singular => boundary of the image)", flush=True)
    print(f"done ({time.time() - t0:.0f}s)", flush=True)
