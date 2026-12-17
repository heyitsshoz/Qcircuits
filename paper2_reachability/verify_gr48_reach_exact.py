#!/usr/bin/env python3
"""
verify_gr48_reach_exact.py -- Paper II, Sec. VII: how the unpinched eight-CZ words 10221022, 01010022 and the nine-CZ
layout 101221022 of Paper I reach [U*] in Gr(4,8).
 (a) Eight-CZ words: every solution found (dozens of Levenberg-Marquardt runs) is a critical point of the quotient
     map (sigma_32 ~ 1e-16), so Newton-Kantorovich cannot certify an exact hit.  What Paper II needs is weaker: an
     explicit circuit within chordal distance 0.07 of [U*] rules out a pinch on the pair (1,2) by Theorem thm:gr.
     We round the angles to rational tan(theta/4) and compute the chordal distance squared EXACTLY (rational).
 (b) Numerically, targets U* perturbed by 0.02 in random directions are all reached: [U*] looks like an interior
     critical value of these layouts.
 (c) Nine-CZ layout: at a regular solution, the certificate below proves an exact hit [W] = [U*].

For each word, Levenberg-Marquardt finds angles theta* with d([W(theta*)], [U*]) ~ 1e-15 (the circuit convention of
v11: Rz Ry Rz on every wire in every layer, words in matrix-product order).  Every tan(theta_k / 4) is rounded to a
dyadic rational, which gives a base circuit W0 with Gaussian-rational entries.  Newton-Kantorovich is applied to
    F(p) = (W(theta0 + p) U*^dag)_{01}  in R^32  (real and imaginary parts of the off-diagonal 4x4 block),
whose zeros are exactly the circuits with [W] = [U*] (a unitary with one vanishing off-diagonal block is block
diagonal).  With a floating-point right inverse R of the exact Jacobian J and G(z) = F(theta0 + R z):
    |DF(p) - DF(q)| <= L |p - q|,  L = sqrt(sum_k a_k^2 * sum_k b_k^2),  a_k = |G_k/2 (x) I_4|_F = sqrt2, b_k = 1/2,
    eps >= |J R - I|_F,  beta = 1/(1 - eps),  eta = beta |F(theta0)|,  h = beta (L |R|_F^2) eta <= 1/2
imply a zero z* with |z*| <= 2 eta (Kantorovich), i.e. an exact circuit W(theta0 + R z*) with [W] = [U*].
All of J, F(theta0), J R, the norms and the bounds are computed in exact rational arithmetic.
numpy + scipy + fractions; v11 (Circuit class, U_STAR) is imported read-only.
"""
import os, sys, time, math
sys.dont_write_bytecode = True
from fractions import Fraction as Fr
import numpy as np
from scipy.optimize import least_squares
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import verify_gr48_walls_num as v11          # noqa: E402

BITS = 52
def sqrt_ub(q):
    q = Fr(q); return Fr(math.isqrt(q.numerator * q.denominator) + 1, q.denominator)

class GQ:
    """Gaussian-rational matrix (re + i im) / den with integer object arrays."""
    def __init__(s, re, im, den): s.re, s.im, s.den = re, im, den
    def __matmul__(s, o): return GQ(s.re.dot(o.re) - s.im.dot(o.im), s.re.dot(o.im) + s.im.dot(o.re), s.den * o.den)
    def H(s): return GQ(s.re.T.copy(), (-s.im).T.copy(), s.den)
def gq_int(re, im=None, den=1):
    re = np.array(np.asarray(re, dtype=np.int64), dtype=object)
    im = np.zeros_like(re) if im is None else np.array(np.asarray(im, dtype=np.int64), dtype=object)
    return GQ(re, im, den)
def embed(w, m):   # 2x2 integer matrix on wire w of three (wire 0 = most significant)
    out = np.array([[1]], dtype=object)
    for k in range(3): out = np.kron(out, m if k == w else np.eye(2, dtype=np.int64).astype(object))
    return out

def exact_rotation(theta, gen, w):
    """sign * exp(-i theta' G / 2) with tan(theta'/4) = T / 2^BITS; returns GQ (den = 2^(2 BITS) + T^2)."""
    th = math.remainder(theta, 4 * math.pi); sign = 1
    if abs(th) > math.pi: th -= math.copysign(2 * math.pi, th); sign = -1
    T = round(math.tan(th / 4) * 2 ** BITS); q = 2 ** (2 * BITS)
    c, s, den = q - T * T, 2 * T * 2 ** BITS, q + T * T       # cos(theta'/2) = c/den, sin(theta'/2) = s/den
    c, s = sign * c, sign * s
    if gen == 2:     # Z: diag(c - i s, c + i s)
        re = embed(w, np.array([[c, 0], [0, c]], dtype=object)); im = embed(w, np.array([[-s, 0], [0, s]], dtype=object))
    else:            # Y: [[c, -s], [s, c]]
        re = embed(w, np.array([[c, -s], [s, c]], dtype=object)); im = embed(w, np.zeros((2, 2), dtype=object))
    return GQ(re, im, den)
def generator(gen, w):   # -i G / 2 on wire w, as GQ with den 2
    if gen == 2: return GQ(embed(w, np.zeros((2, 2), dtype=object)), embed(w, np.array([[-1, 0], [0, 1]], dtype=object)), 2)
    return GQ(embed(w, np.array([[0, -1], [1, 0]], dtype=object)), embed(w, np.zeros((2, 2), dtype=object)), 2)

def solve_float(circ, Ut, rng, starts=80, cap=2000):
    pad = max(0, circ.npar - 32)
    def res(th):
        B = (circ.U(th) @ Ut.conj().T)[:4, 4:]; return np.concatenate([B.real.ravel(), B.imag.ravel(), np.zeros(pad)])
    def jac(th):
        U, J = circ.U_and_jac(th)
        cols = [(dU @ Ut.conj().T)[:4, 4:] for dU in J]
        Jm = np.array([np.concatenate([c.real.ravel(), c.imag.ravel()]) for c in cols]).T
        return np.vstack([Jm, np.zeros((pad, circ.npar))])
    best = (np.inf, None)
    for k in range(starts):
        r = least_squares(res, rng.uniform(0, 2 * np.pi, circ.npar), jac=jac, method="lm", xtol=1e-15, ftol=1e-15,
                          gtol=1e-15, max_nfev=cap)
        if np.linalg.norm(r.fun) < best[0]: best = (np.linalg.norm(r.fun), r.x, k)
        if best[0] < 1e-13: break
    return best

def certificate(circ, theta, Ux):
    t0 = time.time()
    facs, gens, j = [], [], 0
    for f in circ.facs:
        if f[0] == "cz":
            facs.append(gq_int(np.round(f[1].real).astype(np.int64))); gens.append(None)
        else:
            facs.append(exact_rotation(theta[j], f[2], f[1])); gens.append(generator(f[2], f[1])); j += 1
    n = len(facs)
    pre = [facs[0]]
    for M in facs[1:]: pre.append(pre[-1] @ M)
    Ud = Ux.H(); suf = [None] * n; suf[n - 1] = Ud
    for i in range(n - 2, -1, -1): suf[i] = facs[i + 1] @ suf[i + 1]
    Dtot = pre[-1].den * Ud.den
    assert all(pre[i].den * suf[i].den == Dtot for i in range(n))
    DEN = 2 * Dtot
    def coords(M, mult):   # 32 numerators of (M)_{01} over DEN
        B_re, B_im = M.re[:4, 4:], M.im[:4, 4:]
        return [mult * v for v in list(B_re.flatten()) + list(B_im.flatten())]
    F0 = coords(pre[-1] @ Ud, 2)
    cols = [coords(pre[i] @ gens[i] @ suf[i], 1) for i in range(n) if gens[i] is not None]
    NJ = np.array(cols, dtype=object).T                                     # 32 x npar over DEN
    Jf = np.vectorize(lambda v: v / DEN, otypes=[float])(NJ)
    sv = np.linalg.svd(Jf, compute_uv=False); Rf = np.linalg.pinv(Jf)
    RB = 40; RI = np.array([[int(round(v * 2 ** RB)) for v in row] for row in Rf], dtype=object)
    A = NJ.dot(RI); Dd = DEN * 2 ** RB
    for i in range(32): A[i, i] -= Dd
    E_F2 = Fr(sum(v * v for v in A.flatten()), Dd * Dd)
    F0_2 = Fr(sum(v * v for v in F0), DEN * DEN)
    R_F2 = Fr(sum(v * v for v in RI.flatten()), 2 ** (2 * RB))
    npar = NJ.shape[1]; Lip = sqrt_ub(Fr(2 * npar) * Fr(npar, 4))
    eps = sqrt_ub(E_F2); out = dict(npar=npar, svmin=sv[-1], svmax=sv[0], eps=float(eps), F0=float(sqrt_ub(F0_2)),
                                    R=float(sqrt_ub(R_F2)), L=float(Lip), ok=False)
    if eps < 1:
        beta = 1 / (1 - eps); eta = beta * sqrt_ub(F0_2); h = beta * Lip * R_F2 * eta
        out.update(h=float(h))
        if h <= Fr(1, 2):
            out.update(ok=True, dist=float(sqrt_ub(R_F2) * 2 * eta))
    out["time"] = time.time() - t0
    return out

def exact_distance2(circ, theta, Ux):
    """exact chordal distance squared d([W0],[U*])^2 = |(W0 U*^dag)_01|_F^2 of the rational base circuit W0."""
    W = None
    j = 0
    for f in circ.facs:
        M = gq_int(np.round(f[1].real).astype(np.int64)) if f[0] == "cz" else exact_rotation(theta[j], f[2], f[1])
        if f[0] != "cz": j += 1
        W = M if W is None else W @ M
    B = W @ Ux.H()
    return Fr(sum(v * v for v in list(B.re[:4, 4:].flatten()) + list(B.im[:4, 4:].flatten())), B.den ** 2)
def sigma32(circ, th, Ut):
    W, J = circ.U_and_jac(th); cols = [(dU @ Ut.conj().T)[:4, 4:] for dU in J]
    Jm = np.array([np.concatenate([c.real.ravel(), c.imag.ravel()]) for c in cols]).T
    return np.linalg.svd(Jm, compute_uv=False)[31]
def main():
    from scipy.linalg import expm
    t0 = time.time(); rng = np.random.default_rng(20)
    Ux = gq_int(np.round(v11.U_STAR * 5).astype(np.int64), None, 5)          # U* has entries in {0, +-1, +-4/5, +-3/5}
    assert np.abs(np.vectorize(lambda v: v / 5, otypes=[float])(Ux.re) - v11.U_STAR).max() == 0
    U0 = v11.U_STAR.astype(complex)
    print("=== Unpinched 8-CZ and 9-CZ reachability of [U*] in Gr(4,8) ===", flush=True)
    allok = True
    for word in ("10221022", "01010022"):
        circ = v11.Circuit(word); sig, first = [], None
        while len(sig) < 30:
            d, th, k = solve_float(circ, U0, rng, starts=1)
            if d < 1e-12:
                sig.append(sigma32(circ, th, U0)); first = th if first is None else first
        d2 = exact_distance2(circ, first, Ux); ok = d2 < Fr(7, 100) ** 2; allok &= ok
        print(f"  (a) {word}: 30 solutions, sigma_32 of the quotient Jacobian at all of them <= {max(sig):.1e} (critical); "
              f"exact rational circuit at distance^2 = {float(d2):.2e} from [U*] (< 0.07^2: {ok}) -> no pinch on (1,2)", flush=True)
        reached = 0
        for jdir in range(6):
            K = rng.standard_normal((8, 8)) + 1j * rng.standard_normal((8, 8)); K = (K - K.conj().T) / 2; K /= np.linalg.norm(K)
            Ut = expm(0.02 * K) @ U0
            d, th, k = solve_float(circ, Ut, rng, starts=25)
            reached += d < 1e-12
        print(f"  (b) {word}: targets exp(0.02 K) U* for 6 random unit K reached: {reached}/6", flush=True)
    circ = v11.Circuit("101221022"); found = None
    for k in range(60):
        d, th, kk = solve_float(circ, U0, rng, starts=1)
        if d < 1e-12 and sigma32(circ, th, U0) > 1e-3: found = th; break
    if found is None:
        print("  (c) 101221022: no regular solution in 60 runs"); allok = False
    else:
        c = certificate(circ, found, Ux); allok &= c["ok"]
        print(f"  (c) nine-CZ layout 101221022: regular solution after {k + 1} runs; sigma(J) in [{c['svmin']:.1e}, "
              f"{c['svmax']:.2f}]; |JR - I| <= {c['eps']:.1e}; |F(theta0)| <= {c['F0']:.1e}; |R| <= {c['R']:.1f}; "
              f"L = {c['L']:.1f}; h <= {c.get('h', float('nan')):.1e}; "
              f"{'exact circuit with [W] = [U*] within ' + format(c['dist'], '.1e') + ' of theta0' if c['ok'] else 'FAILED'}",
              flush=True)
    print(f"SUMMARY ({time.time() - t0:.0f}s): {'ALL PASS' if allok else 'FAILED'}")

if __name__ == "__main__":
    main()
