#!/usr/bin/env python3
"""
verify_fold_interior_exact.py -- Paper II, Sec. VI: checks that the fold values of the WKK Table-I circuits
are interior points of their images, so these folds are interior caustics rather than walls.

Setting.  F: T^d -> SU(N) is a WKK Table-I circuit (N = 8, d = 63, or N = 16, d = 255). Every non-pivot angle is
fixed at a rational t_k = tan(theta_k / 4) (seed 2026, prime p = 536870879) where only the Jacobian column `dep`
depends on the pivot angle theta, as a first harmonic; J without that column has rank d - 1; and each zero
theta* of det J(theta) = a cos(theta) + b sin(theta) is a corank-one Whitney fold.
Claim: F(theta*) lies in the interior of F(T^d).  An explicit ball around it consists of targets that are reached
exactly, so the critical values near F(theta*) bound nothing: the fold is an interior caustic.
 1. Fold angle.  With c(theta) = cos(theta) c_A + sin(theta) c_B the dep column, multilinearity of det gives
    tan(theta*) = -r with r = det[J_rest | c_A] / det[J_rest | c_B], the dep component of the solution z of M z = c_A,
    M = [J_rest | c_B] (Cramer).  A floating-point right inverse X with e = |M X - I|_F < 1 gives |M^-1| <= |X|_F/(1-e).
    Two refinement steps in exact arithmetic give z2 with residual s2 and |r - r~| <= |X|_F |s2| / (1 - e).
    With t~ a 52-bit dyadic and theta~ = 4 arctan(t~) in (-pi/2, pi/2), the mean value theorem for arctan gives
    |theta~ - theta*| <= (|tan(theta~) + r~| + |r - r~|) / (1 + m^2), m = min(|tan theta~|, |r~| - |r - r~|) when
    tan(theta~) and -r have the same sign (else m = 0), and |F(theta*) - F(theta~)|_F <= sqrt(N)/2 |theta* - theta~|
    (only the pivot gate differs, and P has eigenvalues +-1).
 2. Second preimage.  Levenberg-Marquardt from random starts finds theta' with F(theta') = y~ := F(theta~), an exact
    Gaussian-rational target, at a well-conditioned Jacobian: another sheet of the image, not the fold.
 3. Ball of targets.  G_y(z) = coords S(F(theta0 + R z) y^dag) with S(M) = (M - M^dag)/2 and coords = (Im S_kk,
    k < N-1; Re S_ij, Im S_ij, i < j) in R^d.  Uniformly for y in SU(N) with |y - y~|_F <= rho:
      |G_y(0)| <= |G_y~(0)| + rho                   (coords o S is a contraction in the Frobenius norm),
      |J_y R - I|_F <= eps + sqrt(d)/2 rho |R|_F      (|dF/dtheta_k|_op = 1/2),
      |DG_y(z) - DG_y(z')| <= L |R|_F^2 |z - z'|,     L = (sum_k |P_k/2|_F^2 sum_k |P_k/2|^2)^(1/2) = d sqrt(N)/4.
    Newton-Kantorovich: h = beta L |R|_F^2 eta <= 1/2, with beta = 1/(1 - eps_rho) and eta = beta (|G_y~(0)| + rho),
    gives a zero theta of G_y with |theta - theta0| <= 2 |R|_F eta.  There M = F(theta) y^dag lies in SU(N) with
    |M - I| < 2 and S(M) = diag(0, ..., 0, i phi).  M commutes with S(M), so M = M1 (+) m with M1 Hermitian unitary
    near I, hence M1 = I, and m = det M = 1.  So M = I, i.e. F(theta) = y.
 Since |F(theta*) - y~|_F < rho, the ball of radius rho - |F(theta*) - y~|_F around F(theta*) lies in the image.
All certificate quantities are exact rationals (numpy object arrays of Python ints). Circuits come from verify_folds_num
and the fold angles and exact structure check from verify_folds_exact. numpy + scipy + standard library.
"""
import os, sys, time, math, random
sys.dont_write_bytecode = True
from fractions import Fraction as Fr
import numpy as np
from scipy.optimize import least_squares
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import verify_folds_num as v12      # noqa: E402
import verify_folds_exact as v21              # noqa: E402

BITS, RB, SEED, P0 = 52, 40, 2026, 536870879
T0 = time.time()
def stamp(): return f"[{time.time() - T0:5.0f}s]"
def sqrt_ub(q):
    q = Fr(q); return Fr(math.isqrt(q.numerator * q.denominator) + 1, q.denominator)
CIRCS = {"SU(8)": v12.build_su8_tabI, "SU(16)": lambda: v12.build_su16_tabI(1), "SU(16)'": lambda: v12.build_su16_tabI(0)}

# ---------------------------------------------------------------- exact Gaussian-rational circuits
class GQ:
    """Gaussian-rational matrix (re + i im) / den, re and im integer object arrays."""
    def __init__(s, re, im, den): s.re, s.im, s.den = re, im, den
    def __matmul__(s, o): return GQ(s.re.dot(o.re) - s.im.dot(o.im), s.re.dot(o.im) + s.im.dot(o.re), s.den * o.den)
    def H(s): return GQ(s.re.T.copy(), (-s.im).T.copy(), s.den)
    def to_float(s):
        f = np.vectorize(lambda v: v / s.den, otypes=[float]); return f(s.re) + 1j * f(s.im)
def rot_cs(t):        # t = tan(theta/4), a Fraction -> integers (c, s, den): cos(theta/2) = c/den, sin(theta/2) = s/den
    a, b = t.numerator, t.denominator; return (b * b - a * a, 2 * a * b, a * a + b * b)
def float_cs(theta):  # a float angle -> 52-bit rational gate; exp(-i th P/2) = -exp(-i (th -+ 2pi) P/2) for |th| > pi
    th = math.remainder(theta, 4 * math.pi); sg = 1
    if abs(th) > math.pi: th -= math.copysign(2 * math.pi, th); sg = -1
    T = round(math.tan(th / 4) * 2 ** BITS); q = 2 ** (2 * BITS)
    return (sg * (q - T * T), sg * 2 * T * 2 ** BITS, q + T * T)
def gate_exact(n, g, cs=None):
    N = 2 ** n; re = np.zeros((N, N), dtype=object); im = np.zeros((N, N), dtype=object)
    if g[0] == "cz":
        for y in range(N): re[y, y] = -1 if (y >> (n - 1 - g[1])) & 1 and (y >> (n - 1 - g[2])) & 1 else 1
        return GQ(re, im, 1)
    c, s, den = cs; w = g[2]
    for y in range(N):
        bit = (y >> (n - 1 - w)) & 1; y2 = y ^ (1 << (n - 1 - w))
        if g[1] == "Z": re[y, y] = c; im[y, y] = -s if bit == 0 else s
        else: re[y, y] = c; re[y, y2] = -s if bit == 0 else s
    return GQ(re, im, den)
def omega_exact(n, g):   # -i P / 2 = (re + i im) / 2
    N = 2 ** n; re = np.zeros((N, N), dtype=object); im = np.zeros((N, N), dtype=object); w = g[2]
    for y in range(N):
        bit = (y >> (n - 1 - w)) & 1; y2 = y ^ (1 << (n - 1 - w))
        if g[1] == "Z": im[y, y] = -1 if bit == 0 else 1
        else: re[y, y2] = -1 if bit == 0 else 1
    return GQ(re, im, 2)
def circuit_exact(circ, cs):   # F = G_m ... G_1 in the time order of v12.Brick
    U, j = None, 0
    for g in circ.gates:
        if g[0] == "cz": G = gate_exact(circ.n, g)
        else: G = gate_exact(circ.n, g, cs[j]); j += 1
        U = G if U is None else G @ U
    return U
def left_cols_exact(circ, cs, need):   # Y_a = U_<=a^dag (-i P_a/2) U_<=a for a in need (den 2 D_a^2); final den
    U, j, out = None, 0, {}
    for g in circ.gates:
        G = gate_exact(circ.n, g) if g[0] == "cz" else gate_exact(circ.n, g, cs[j])
        U = G if U is None else G @ U
        if g[0] != "cz":
            if j in need: out[j] = U.H() @ omega_exact(circ.n, g) @ U
            j += 1
    return out, U.den
def su_coords(Y, N):   # integer numerators: Im Y_kk (k < N-1); Re Y_ij, Im Y_ij (i < j)
    iu = list(zip(*np.triu_indices(N, 1)))
    return [Y.im[k, k] for k in range(N - 1)] + [Y.re[i, j] for i, j in iu] + [Y.im[i, j] for i, j in iu]
def v21_angles(d, seed, p):   # identical to the draw in v21.certify
    rnd = random.Random(seed)
    def draw():
        while True:
            t = Fr(rnd.choice([-1, 1]) * rnd.randint(1, 19), rnd.randint(1, 17))
            if abs(t) != 1 and (t.numerator ** 2 + t.denominator ** 2) % p != 0: return t
    return [draw() for _ in range(d)]

# ---------------------------------------------------------------- 1. the fold angle, with an exact rational enclosure
def fold_root(circ, ts, piv, dep):
    N, d = 2 ** circ.n, circ.npar
    cs0 = [rot_cs(t) for t in ts]; cs0[piv] = (1, 0, 1)                   # pivot at theta = 0
    Y0, D0 = left_cols_exact(circ, cs0, set(range(d)))
    cs1 = list(cs0); cs1[piv] = rot_cs(Fr(1, 2))                          # theta_1 = 4 arctan(1/2): cos -7/25, sin 24/25
    Y1, D1 = left_cols_exact(circ, cs1, {dep})
    assert D1 == 5 * D0
    DEN0 = 2 * D0 * D0; cols = []
    for a in range(d):
        assert DEN0 % Y0[a].den == 0; k = DEN0 // Y0[a].den; cols.append([k * v for v in su_coords(Y0[a], N)])
    nA = cols[dep]
    assert (2 * D1 * D1) % Y1[dep].den == 0; k1 = (2 * D1 * D1) // Y1[dep].den
    n1 = [k1 * v for v in su_coords(Y1[dep], N)]                          # c_1 = n1 / (25 DEN0)
    # c_A = nA/DEN0, c_B = (25 c_1 + 7 c_A)/24 = (n1 + 7 nA)/(24 DEN0).  M' = [cols_rest | n1 + 7 nA] = DEN0 M diag(.., 24, ..)
    # so M' z' = nA with z'_dep = z_dep / 24 = r / 24.  Work with M_s = M'/DEN0, c_s = nA/DEN0 (same z').
    Mc = list(cols); Mc[dep] = [x + 7 * y for x, y in zip(n1, nA)]
    Mi = np.array(Mc, dtype=object).T
    rhs = np.array(nA, dtype=object)
    Mf = np.vectorize(lambda v: v / DEN0, otypes=[float])(Mi)
    sv = np.linalg.svd(Mf, compute_uv=False)
    Xi = np.array([[int(round(v * 2 ** RB)) for v in row] for row in np.linalg.inv(Mf)], dtype=object)
    Q = DEN0 * 2 ** RB
    En = Mi.dot(Xi)
    for i in range(d): En[i, i] -= Q
    e2 = Fr(sum(v * v for v in En.flatten()), Q * Q); e = sqrt_ub(e2)
    X2 = Fr(sum(v * v for v in Xi.flatten()), 2 ** (2 * RB)); Xn = sqrt_ub(X2)
    K1 = 2 ** RB * DEN0
    u1 = Xi.dot(rhs); w1 = rhs * K1 - Mi.dot(u1)                         # z1 = u1/K1, s1 = w1/(DEN0 K1)
    u2 = u1 * K1 + Xi.dot(w1); K2 = K1 * K1                               # z2 = u2/K2
    w2 = rhs * K2 - Mi.dot(u2)                                            # s2 = w2/(DEN0 K2)
    s2 = sqrt_ub(Fr(sum(v * v for v in w2), (DEN0 * K2) ** 2))
    assert e < 1
    r = 24 * Fr(u2[dep], K2); dr = 24 * Xn * s2 / (1 - e)
    return dict(r=r, dr=dr, e=e, Xn=Xn, svmin=sv[-1], svmax=sv[0])

# ---------------------------------------------------------------- 2. second preimage (floating point)
def _lm_worker(args):
    key, Yt, seed, starts, cap = args
    circ = CIRCS[key](); rng = np.random.default_rng(seed); out = []
    def res(th):
        F, _ = circ.left_columns(th); D = F - Yt; return np.concatenate([D.real.ravel(), D.imag.ravel()])
    def jacf(th):
        F, Ys = circ.left_columns(th); cols = [F @ Yk for Yk in Ys]
        return np.array([np.concatenate([C.real.ravel(), C.imag.ravel()]) for C in cols]).T
    for _ in range(starts):
        r = least_squares(res, rng.uniform(0, 2 * np.pi, circ.npar), jac=jacf, method="lm", xtol=1e-15, ftol=1e-15,
                          gtol=1e-15, max_nfev=cap)
        if np.linalg.norm(r.fun) < 1e-12: out.append(r.x)
    return out
def sigma_min(circ, th):
    co = v12.su_basis_coords(2 ** circ.n); _, Ys = circ.left_columns(th)
    s = np.linalg.svd(np.array([co(Y) for Y in Ys]).T, compute_uv=False); return s[-1], s[0]

# ---------------------------------------------------------------- 3. Kantorovich for a whole ball of targets
def kantorovich_ball(circ, theta, Yex, dist_fold):
    t0 = time.time(); n, N, d = circ.n, 2 ** circ.n, circ.npar
    tf, tg, j = [], [], 0
    for g in circ.gates:
        if g[0] == "cz": tf.append(gate_exact(n, g)); tg.append(None)
        else: tf.append(gate_exact(n, g, float_cs(theta[j]))); tg.append(omega_exact(n, g)); j += 1
    facs, gens = tf[::-1], tg[::-1]; m = len(facs)                          # F = facs[0] @ ... @ facs[m-1]
    Ud = Yex.H(); suf = [None] * m; suf[m - 1] = Ud
    for i in range(m - 2, -1, -1): suf[i] = facs[i + 1] @ suf[i + 1]
    Dtot = Ud.den
    for f in facs: Dtot *= f.den
    iu = list(zip(*np.triu_indices(N, 1)))
    def ycoords(M):    # numerators of coords S(M) over 2 M.den
        return ([2 * M.im[k, k] for k in range(N - 1)] + [M.re[i, j] - M.re[j, i] for i, j in iu]
                + [M.im[i, j] + M.im[j, i] for i, j in iu])
    cols, pre = [], None
    for i in range(m):
        pre = facs[i] if pre is None else pre @ facs[i]
        if gens[i] is not None:
            Mi = pre @ gens[i] @ suf[i]; assert Mi.den == 2 * Dtot; cols.append(ycoords(Mi))
        suf[i] = None
    cols = cols[::-1]                                                       # parameter (time) order
    Mfull = pre @ Ud; assert Mfull.den == Dtot
    DEN = 4 * Dtot
    y0 = [2 * v for v in ycoords(Mfull)]                                    # over DEN
    resI2 = Fr(sum((Mfull.re[a, b] - (Dtot if a == b else 0)) ** 2 + Mfull.im[a, b] ** 2
                   for a in range(N) for b in range(N)), Dtot * Dtot)       # |F(theta0) y~^dag - I|_F^2
    NJ = np.array(cols, dtype=object).T
    Jf = np.vectorize(lambda v: v / DEN, otypes=[float])(NJ)
    sv = np.linalg.svd(Jf, compute_uv=False)
    RI = np.array([[int(round(v * 2 ** RB)) for v in row] for row in np.linalg.inv(Jf)], dtype=object)
    A = NJ.dot(RI); Dd = DEN * 2 ** RB
    for i in range(d): A[i, i] -= Dd
    eps = sqrt_ub(Fr(sum(v * v for v in A.flatten()), Dd * Dd))
    R2 = Fr(sum(v * v for v in RI.flatten()), 2 ** (2 * RB)); Rn = sqrt_ub(R2)
    F0 = sqrt_ub(Fr(sum(v * v for v in y0), DEN * DEN)); resI = sqrt_ub(resI2)
    Lip = sqrt_ub(Fr(d * d * N, 16)); hd = sqrt_ub(Fr(d, 4))
    rho_c = 1 / (4 * Lip * R2); k = 0
    while Fr(1, 10 ** k) > rho_c: k += 1
    rho = Fr(1, 10 ** k)
    out = dict(svmin=sv[-1], svmax=sv[0], eps=float(eps), R=float(Rn), F0=float(F0), L=float(Lip), rho=rho, ok=False)
    eps_r = eps + hd * rho * Rn
    if eps_r < 1:
        beta = 1 / (1 - eps_r); eta = beta * (F0 + rho); h = beta * Lip * R2 * eta; disp = Rn * 2 * eta
        unit = resI + rho + hd * disp
        out.update(eps_r=float(eps_r), h=float(h), disp=float(disp), unit=float(unit),
                   ok=(h <= Fr(1, 2)) and unit < 2 and rho > dist_fold, margin=float(rho - dist_fold))
    out["time"] = time.time() - t0
    return out

# ---------------------------------------------------------------- driver
def selftest():
    """exact circuits vs v12 floating point, at rational and at 52-bit rounded float angles."""
    circ = v12.build_su8_tabI(); rng = np.random.default_rng(5); ok = True
    ts = v21_angles(circ.npar, 11, P0)
    F = circuit_exact(circ, [rot_cs(t) for t in ts]).to_float()
    Ff, _ = circ.left_columns(np.array([4 * math.atan(float(t)) for t in ts]))
    d1 = np.abs(F - Ff).max()
    th = rng.uniform(-9, 9, circ.npar)
    d2 = np.abs(circuit_exact(circ, [float_cs(x) for x in th]).to_float() - circ.left_columns(th)[0]).max()
    print(f"  self-test (SU(8)): exact circuit vs v12 float at rational tan(theta/4): {d1:.1e}; at 52-bit rounded "
          f"angles in (-9, 9) (sign trick for |theta| > pi): {d2:.1e}", flush=True)
    return d1 < 1e-13 and d2 < 1e-13

def run_case(name, piv, dep, nproc, starts):
    circ = CIRCS[name](); N, d = 2 ** circ.n, circ.npar
    ts = v21_angles(d, SEED, P0)
    struct = v21.structure_exact(circ, ts, piv, dep)
    fr = fold_root(circ, ts, piv, dep)
    r, dr = fr["r"], fr["dr"]
    th_star = -math.atan(float(r))
    tt = Fr(round(math.tan(th_star / 4) * 2 ** BITS), 2 ** BITS)
    T = 2 * tt / (1 - tt * tt); assert abs(T) < 1                           # theta~ in (-pi/2, pi/2)
    tan_t = 2 * T / (1 - T * T)
    # mean value theorem: |arctan x - arctan y| = |x - y| / (1 + xi^2), xi between x = tan(theta~) and y = -r; when x
    # and y have the same sign, |xi| >= m := min(|x|, |r~| - dr)  (this matters when theta* is close to +-pi/2)
    m = min(abs(tan_t), abs(r) - dr) if (tan_t * (-r) > 0 and abs(r) > dr) else Fr(0)
    dth = (abs(tan_t + r) + dr) / (1 + m * m)
    dist_fold = sqrt_ub(Fr(N, 4) * dth * dth)
    print(f"  [{name}] {stamp()} v21 structure (only column {dep} depends on theta_{piv}, first harmonic): {struct}; "
          f"fold angle: M = [J_rest | c_B] has sigma in [{fr['svmin']:.1e}, {fr['svmax']:.1f}], |MX - I|_F <= "
          f"{float(fr['e']):.1e}; r = tan(-theta*) = {float(r):.15f} +- {float(dr):.1e}; theta* = {th_star:.15f}; "
          f"|theta~ - theta*| <= {float(dth):.1e}; |F(theta*) - F(theta~)|_F <= {float(dist_fold):.1e}", flush=True)
    cs = [rot_cs(t) for t in ts]; cs[piv] = rot_cs(tt)
    Yex = circuit_exact(circ, cs); Yf = Yex.to_float()
    th_t = np.array([4 * math.atan(float(t)) for t in ts]); th_t[piv] = 4 * math.atan(float(tt))
    s_fold = sigma_min(circ, th_t)
    print(f"  [{name}] {stamp()} at theta~ the Jacobian is singular to machine precision: sigma_min/sigma_max = "
          f"{s_fold[0] / s_fold[1]:.1e}", flush=True)
    with Pool(nproc) as pool:
        sols = sum(pool.map(_lm_worker, [(name, Yf, 7000 + k, starts, 3000) for k in range(nproc)]), [])
    if not sols:
        print(f"  [{name}] no second preimage found"); return False
    sig = [sigma_min(circ, x) for x in sols]
    best = int(np.argmax([s[0] for s in sig])); thp = sols[best]
    sep = np.abs(np.remainder(thp - th_t + 2 * np.pi, 4 * np.pi) - 2 * np.pi).max()
    print(f"  [{name}] {stamp()} {len(sols)} solutions of F(theta) = F(theta~) from {nproc * starts} random starts; "
          f"sigma_min/sigma_max from {min(s[0] / s[1] for s in sig):.1e} to {max(s[0] / s[1] for s in sig):.1e}; using "
          f"the best one, at max-angle distance {sep:.2f} from theta~ (mod 4 pi)", flush=True)
    c = kantorovich_ball(circ, thp, Yex, dist_fold)
    print(f"  [{name}] {stamp()} exact certificate at theta': sigma(J) in [{c['svmin']:.1e}, {c['svmax']:.1f}]; "
          f"|JR - I|_F <= {c['eps']:.1e}; |G(0)| <= {c['F0']:.1e}; |R|_F <= {c['R']:.1f}; L = {c['L']:.1f}; "
          f"target ball rho = {float(c['rho']):.0e}: eps_rho <= {c.get('eps_r', float('nan')):.1e}, "
          f"h <= {c.get('h', float('nan')):.1e}, |M - I| <= {c.get('unit', float('nan')):.1e}; "
          f"{'every target in SU(N) within ' + format(float(c['rho']), '.0e') + ' of F(theta~) is reached, so the ball of radius ' + format(c['margin'], '.1e') + ' around the fold value F(theta*) lies in the image: INTERIOR' if c['ok'] else 'FAILED'} "
          f"({c['time']:.0f}s)", flush=True)
    return struct and c["ok"]

def control_fold_point(name, piv, dep):
    """negative control: at the fold point itself the same certificate must fail."""
    circ = CIRCS[name](); d = circ.npar; ts = v21_angles(d, SEED, P0)
    r = fold_root(circ, ts, piv, dep)["r"]; th = np.array([4 * math.atan(float(t)) for t in ts])
    th[piv] = -math.atan(float(r))
    Yex = circuit_exact(circ, [float_cs(x) for x in th])
    c = kantorovich_ball(circ, th, Yex, Fr(0))
    print(f"  control [{name}]: the same certificate at the fold point itself: sigma_min(J) = {c['svmin']:.1e}, "
          f"|JR - I|_F <= {c['eps']:.1e}, |R|_F <= {c['R']:.1e} -> {'certified (unexpected!)' if c['ok'] else 'fails, as it must'}",
          flush=True)
    return not c["ok"]

def main():
    print("=== Exact interiority checks for the WKK Table-I fold values ===", flush=True)
    nproc = min(12, os.cpu_count() or 4)
    allok = selftest()
    allok &= control_fold_point("SU(8)", 60, 61)
    for name, piv, dep, starts in (("SU(8)", 60, 61, 2), ("SU(16)", 249, 254, 2), ("SU(16)'", 241, 252, 2)):
        allok &= run_case(name, piv, dep, nproc, starts)
    print(f"SUMMARY ({time.time() - T0:.0f}s): {'ALL PASS' if allok else 'FAILED'} -- each certified Whitney fold of v21 "
          f"has its fold value in the interior of the image, so these folds are not walls")

if __name__ == "__main__":
    main()
