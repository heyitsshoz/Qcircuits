#!/usr/bin/env python3
"""
verify_gr48_rank_exact.py -- exact full-rank check on Gr(4,8) for the sixteen pinched eight-CZ layouts of
Paper II (Proposition prop:gr, Theorem thm:gr), plus the unpinched controls.

Math.  Gr(4,8) = (U(4)+U(4)) \\ U(8), [U] = {BU}.  Along dU = X U (X = dU U^dag, anti-Hermitian) the reflection
H_U = U^dag (Z x I_4) U moves by U^dag [Z x I_4, X] U, and [Z x I_4, X] = 2 [[0, X_01], [X_01^dag, 0]].  So the
differential of U -> [U] is X -> X_01, the off-diagonal 4x4 block (32 real coordinates).  For the rotation
R_G(th) = cos(th/2) I - i sin(th/2) G at position i of W = F_0 F_1 ... (matrix-product order),
dW/dth = P_i (-i/2 G) R_G F_{i+1}..., hence X = P_i (-i/2 G) P_i^dag with the prefix P_i = F_0 ... F_{i-1}.

Exactness.  With t = tan(th/4) rational, cos(th/2) = (1-t^2)/(1+t^2) and sin(th/2) = 2t/(1+t^2) are rational, all
matrices have Gaussian-rational entries, and the real 32 x npar Jacobian is rational.  Its rank is computed with
Fractions.  Rank 32 at one point means some 32 x 32 minor is nonzero there.  Minors are trigonometric polynomials
in the angles, so the rank is 32 outside a proper analytic subset, i.e. almost everywhere.

Circuits are those of v11: every layer has Rz Ry Rz on each of the three wires (arbitrary single-qubit gates).
Cross-check: the exact Jacobian is compared entrywise with v11's independent floating-point implementation at the
same angles, and v11's floating-point rank (via dH) is recomputed there.
"""
import sys, time, random
sys.dont_write_bytecode = True
from fractions import Fraction as Fr
import numpy as np

import verify_gr48_walls_num as v11     # float reference implementation (guarded by __main__, safe to import)

PAIRS = {"0": (0, 1), "1": (0, 2), "2": (1, 2)}
BIT = lambda w: 1 << (2 - w)            # qubit w <-> bit (2-w) of the basis index (qubit 0 most significant)
ZERO, ONE = Fr(0), Fr(1)

# ---------- Gaussian-rational 8x8 matrices as lists of rows of (re, im) pairs ----------
def ident():
    return [[(ONE if a == b else ZERO, ZERO) for b in range(8)] for a in range(8)]

def right_rot(P, w, g, c, s):
    """P @ on(w, c I - i s g), g in 'XYZ', exact."""
    bit = BIT(w); out = [row[:] for row in P]
    # R = c I - i s g  as 2x2 with entries (re, im):  R[z][y]
    if g == "Z":   R = {(0, 0): (c, -s), (1, 1): (c, s), (0, 1): (ZERO, ZERO), (1, 0): (ZERO, ZERO)}
    elif g == "Y": R = {(0, 0): (c, ZERO), (1, 1): (c, ZERO), (0, 1): (-s, ZERO), (1, 0): (s, ZERO)}
    else:          R = {(0, 0): (c, ZERO), (1, 1): (c, ZERO), (0, 1): (ZERO, -s), (1, 0): (ZERO, -s)}
    for a in range(8):
        row = P[a]
        for y in range(8):
            by = 1 if y & bit else 0; yz = y ^ bit
            d = R[(by, by)]; o = R[(1 - by, by)]
            p, q = row[y], row[yz]
            out[a][y] = (p[0] * d[0] - p[1] * d[1] + q[0] * o[0] - q[1] * o[1],
                         p[0] * d[1] + p[1] * d[0] + q[0] * o[1] + q[1] * o[0])
    return out

def right_cz(P, pq):
    p, q = pq; out = [row[:] for row in P]
    for y in range(8):
        if (y & BIT(p)) and (y & BIT(q)):
            for a in range(8): out[a][y] = (-P[a][y][0], -P[a][y][1])
    return out

def right_pauli(P, w, g):
    """P @ on(w, g), exact (a signed / phased column permutation)."""
    bit = BIT(w); out = [[None] * 8 for _ in range(8)]
    for a in range(8):
        for y in range(8):
            by = 1 if y & bit else 0
            if g == "Z":
                v = P[a][y]; out[a][y] = v if by == 0 else (-v[0], -v[1])
            elif g == "X":
                out[a][y] = P[a][y ^ bit]
            else:  # Y[z][y]: Y[1][0] = i, Y[0][1] = -i
                v = P[a][y ^ bit]
                out[a][y] = (-v[1], v[0]) if by == 0 else (v[1], -v[0])
    return out

def block01_of_PGPdag(P, w, g):
    """(-i/2) (P G P^dag)_{01}: rows 0..3, cols 4..7, as 16 complex numbers (row-major)."""
    PG = right_pauli(P, w, g); res = []
    for a in range(4):
        for b in range(4, 8):
            re = im = ZERO
            for k in range(8):
                x = PG[a][k]; yb = P[b][k]          # (P G)(a,k) * conj(P(b,k))
                re += x[0] * yb[0] + x[1] * yb[1]
                im += x[1] * yb[0] - x[0] * yb[1]
            res.append((im / 2, -re / 2))           # times -i/2
    return res

def exact_rank(rows):
    M = [r[:] for r in rows]; rank = 0; ncol = len(M[0]) if M else 0
    for col in range(ncol):
        piv = next((i for i in range(rank, len(M)) if M[i][col] != 0), None)
        if piv is None: continue
        M[rank], M[piv] = M[piv], M[rank]
        pv = M[rank][col]
        for i in range(len(M)):
            if i != rank and M[i][col] != 0:
                f = M[i][col] / pv
                M[i] = [a - f * b for a, b in zip(M[i], M[rank])]
        rank += 1
    return rank

def layout(word):
    """factor list of v11.Circuit: per layer Rz Ry Rz on wires 0,1,2, then CZ."""
    facs = []
    for k in range(len(word) + 1):
        for w in range(3):
            for g in ("Z", "Y", "Z"): facs.append(("rot", w, g))
        if k < len(word): facs.append(("cz", PAIRS[word[k]]))
    return facs

def certificate(word, ts):
    facs = layout(word); P = ident(); rows = []; j = 0; zero_cols = 0
    for f in facs:
        if f[0] == "cz":
            P = right_cz(P, f[1]); continue
        _, w, g = f; t = ts[j]; j += 1
        c = (1 - t * t) / (1 + t * t); s = 2 * t / (1 + t * t)
        col = block01_of_PGPdag(P, w, g)
        row = [z[0] for z in col] + [z[1] for z in col]
        if all(v == 0 for v in row): zero_cols += 1
        rows.append(row)
        P = right_rot(P, w, g, c, s)
    # unitarity of the final product (exact)
    unit = all(sum((P[a][k][0] * P[b][k][0] + P[a][k][1] * P[b][k][1]) for k in range(8)) == (1 if a == b else 0)
               and sum((P[a][k][1] * P[b][k][0] - P[a][k][0] * P[b][k][1]) for k in range(8)) == 0
               for a in range(8) for b in range(8))
    return exact_rank(rows), rows, zero_cols, unit, P

def float_crosscheck(word, ts, rows_exact, P_exact):
    circ = v11.Circuit(word)
    th = np.array([4 * np.arctan(float(t)) for t in ts])
    U, J = circ.U_and_jac(th)
    err_U = np.abs(U - np.array([[float(z[0]) + 1j * float(z[1]) for z in row] for row in P_exact])).max()
    err_J = 0.0; rows_dH = []
    for k, dU in enumerate(J):
        X01 = (dU @ U.conj().T)[:4, 4:].ravel()
        ex = np.array([float(v) for v in rows_exact[k]])
        err_J = max(err_J, np.abs(np.concatenate([X01.real, X01.imag]) - ex).max())
        dH = dU.conj().T @ v11.Z0 @ U + U.conj().T @ v11.Z0 @ dU
        rows_dH.append(np.concatenate([dH.real.ravel(), dH.imag.ravel()]))
    sv = np.linalg.svd(np.array(rows_dH), compute_uv=False)
    return err_U, err_J, int(np.sum(sv > 1e-9 * sv[0])), sv[31] / sv[0], (sv[32] / sv[0] if len(sv) > 32 else 0.0)

if __name__ == "__main__":
    t0 = time.time()
    print("=== Exact full-rank check on Gr(4,8) at angles with rational tan(theta/4) ===", flush=True)
    WORDS = [("I", w) for w in ["01101122", "10010022", "01121122", "10020022", "12101122", "02010022", "12121122", "02020022"]]
    WORDS += [("II", w) for w in ["02010011", "02020011", "12101100", "12121100"]]
    WORDS += [("III", w) for w in ["00110022", "11001122", "00220011", "11221100"]]
    WORDS += [("ctrl", "10221022"), ("ctrl", "01010022"), ("ctrl9", "101221022")]
    rnd = random.Random(2026)
    allok = True
    def draw(npar):
        # generic rationals: t = 0 and t = +-1 give rotations by 0 and pi (Clifford points), where the rank drops
        ts = []
        while len(ts) < npar:
            t = Fr(rnd.choice((-1, 1)) * rnd.randint(1, 19), rnd.randint(1, 17))
            if abs(t) != 1: ts.append(t)
        return ts
    # A certificate needs one point of rank 32.  If a draw lands on the critical set, draw again and say so.
    # (This happens for 00110022 at the first draw: angles 28 and 34, the RY gates between the two CZs of the middle
    # block, get t = 6/5 and t = 11, so tan(th28/4 + th34/4) = -1 and th28 + th34 = 3 pi.  The hyperplanes
    # th28 +- th34 = pi (mod 2 pi) lie in the critical set; this is checked at the end.)
    first_fail = {}
    for cls, word in WORDS:
        npar = 9 * (len(word) + 1); tried = []
        for attempt in range(4):
            ts = draw(npar)
            rk, rows, zc, unit, P = certificate(word, ts)
            tried.append(rk)
            if rk == 32: break
            first_fail.setdefault(word, ts)
        eU, eJ, frk, r32, r33 = float_crosscheck(word, ts, rows, P)
        ok = rk == 32 and unit and eU < 1e-12 and eJ < 1e-12 and frk == 32
        allok &= ok
        note = "" if len(tried) == 1 else f" (exact ranks of the draws: {tried})"
        print(f"  [{'PASS' if ok else 'FAIL'}] {cls:5s} {word}: {npar} angles, exact rank {rk}/32{note}, exact zero columns "
              f"{zc}, W exactly unitary {unit}; float: |W-W_ex| {eU:.1e}, |J-J_ex| {eJ:.1e}, rank via dH {frk}, "
              f"s32/s1 {r32:.1e}", flush=True)
    # explain the rejected draw(s): rank 31 on the hyperplanes th28 +- th34 = pi (mod 2 pi) of 00110022
    if "00110022" in first_fail:
        ts = first_fail["00110022"]
        rel = (ts[28] + ts[34]) / (1 - ts[28] * ts[34])
        rng = np.random.default_rng(18); circ = v11.Circuit("00110022")
        def frank(th):
            U, J = circ.U_and_jac(th)
            rows = [np.concatenate([(dU @ U.conj().T)[:4, 4:].real.ravel(), (dU @ U.conj().T)[:4, 4:].imag.ravel()])
                    for dU in J]
            sv = np.linalg.svd(np.array(rows), compute_uv=False); return int(np.sum(sv > 1e-9 * sv[0]))
        on_h, off_h = set(), set()
        for _ in range(30):
            th = rng.uniform(0, 2 * np.pi, 81); th[34] = 3 * np.pi - th[28]; on_h.add(frank(th))
            th[34] += 0.2; off_h.add(frank(th))
        expl = rel == -1 and on_h == {31} and off_h == {32}
        allok &= expl
        print(f"  [{'PASS' if expl else 'FAIL'}] rejected draw for 00110022 explained: t28 = {ts[28]}, t34 = {ts[34]}, "
              f"tan(th28/4 + th34/4) = {rel} (so th28 + th34 = 3 pi); float rank on that hyperplane at 30 random points "
              f"{sorted(on_h)}, after shifting th34 by 0.2 {sorted(off_h)}", flush=True)
    if allok:
        print(f"ALL PASS -- all sixteen pinched layouts (and the controls) have exact Jacobian rank 32 on Gr(4,8) at a "
              f"point with rational tan(theta/4), hence rank 32 almost everywhere ({time.time() - t0:.0f}s)", flush=True)
    else:
        print(f"SOME FAIL -- see the lines marked FAIL ({time.time() - t0:.0f}s)", flush=True)
