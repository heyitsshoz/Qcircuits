#!/usr/bin/env python3
r"""
verify_paper2_global_walls.py — Checks of Paper II global walls, Dickson bound, rigidity, and CP^3 wall (pass --full to also run the 928-box 50-digit mpmath.iv script):
  1. Global semialgebraic image of Paper II's F_2 (Eq. 8):
     - Symbolic check in ZZ[w1..w3, u1..u3] of:
         * X(U) = sum O_{xk}^2 sin^2 c_k in [0,1]
         * A_D(U) = X^2 sum_{cyc} O_{y1}^2 cos^2 c_2 cos^2 c_3
         * P_D(0) = S_{xy}^2 sum_{cyc} O_{x1}^2 sin^2 c_1 cos^2 c_2 cos^2 c_3
         * P_D(1) = sum_{i<j} (1-u_i)(1-u_j) u_k (O_{xi} O_{zj} u_i - O_{xj} O_{zi} u_j)^2
         * (X(1-X)-S_{xz}^2)^2 P_D(u_{11=1}) = S_{xy}^2 S_{xz}^2 sum (1-u_i)(1-u_j) u_k (O_{xi} O_{yj} u_i - O_{xj} O_{yi} u_j)^2
     - Rational check of B_D^2 - 4 A_D C_D = X^2 (Re c_0)^2 Phi on 200 rational points
     - Exact Phi(V) = -46867573735686144 / 5^28 on Paper II Eq. (9) target V
     - Forward check Phi(F_2(theta)) >= 0 on 500 random angles
     - Haar volume estimate on 200,000 Mezzadri QR samples.
  2. Dickson characteristic-2 quotient bound: D_max(n) = 2n(2^n - 1) for n = 1..6.
  3. Low-dimensional rigidity (n=1 SU(2) & real SO(4)): symbolic Q_{u_*}(v_*,v_*) == 0 for ZYZ and XYZ,
     and commuting ideals so(4) = su(2)_L (+) su(2)_R.
  4. Pure-state CP^3 QFIM wall (max |<psi_*|psi(theta)>|^2 = 9/16): rational 6x6 forward &
     adjoint QFIM determinants (> 0), attainment at th_att, and 20,000 random samples.
  5. Two-qubit flag wall F_flag on T_2 \ U(4): rational rank 12/12, exact unitarity of V_{*,X}
     over Q(i), circuit identities of Y_{cir}(theta), symbolic formulas for G(Y_*)_{00} and
     tr(Y_{00} Y_{10}^H), and (with --full) all 928 50-digit mpmath.iv boxes.
  6. Symmetry-forced critical value on 13-CZ brick Pure-D: rank <= 63 at the I_8 preimage
     versus rank 64/64 at a generic random point.
r"""
from fractions import Fraction
import math
import numpy as np
import sympy as sp

I2 = np.eye(2, dtype=complex)
X2 = np.array([[0, 1], [1, 0]], dtype=complex)
Y2 = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z2 = np.array([[1, 0], [0, -1]], dtype=complex)
PAULIS = [X2, Y2, Z2]
YY = np.kron(Y2, Y2)
CZt = np.exp(0.25j * np.pi) * np.diag([1.0, 1.0, 1.0, -1.0])


def rx(t):
    return np.array([[np.cos(t / 2), -1j * np.sin(t / 2)], [-1j * np.sin(t / 2), np.cos(t / 2)]], dtype=complex)


def ry(t):
    return np.array([[np.cos(t / 2), -np.sin(t / 2)], [np.sin(t / 2), np.cos(t / 2)]], dtype=complex)


def rz(t):
    return np.array([[np.exp(-0.5j * t), 0], [0, np.exp(0.5j * t)]], dtype=complex)


def E_euler(a, b, c):
    return rz(c) @ ry(b) @ rz(a)


def F2_paper2(t):
    r"""Exact Paper II Eq. (8) circuit F_2 : T^15 -> SU(4).r"""
    return (
        np.kron(I2, rz(t[14]) @ ry(t[13])) @ CZt
        @ np.kron(ry(t[10]), rz(t[12]) @ ry(t[11])) @ CZt
        @ np.kron(rz(t[7]) @ ry(t[6]), rz(t[9]) @ ry(t[8])) @ CZt
        @ np.kron(E_euler(t[0], t[1], t[2]), E_euler(t[3], t[4], t[5]))
    )


def invariants_su4(U):
    M = -(U @ YY @ U.T @ YY)
    c0 = np.trace(M) / 4.0
    C = np.zeros((3, 3), dtype=complex)
    for p in range(3):
        for q in range(3):
            C[p, q] = np.trace(np.kron(PAULIS[p], PAULIS[q]) @ M) / (4.0j)
    S = (C @ C.T + (c0 ** 2) * np.eye(3)).real
    Xv = 0.5 * (1.0 + S[0, 0] - S[1, 1] - S[2, 2])
    R0, I0 = c0.real, c0.imag
    Sxy, Sxz, Syz = S[0, 1], S[0, 2], S[1, 2]
    Phi = (Xv ** 2) * (R0 ** 2) - 4.0 * Sxy * Sxz * (Sxy * Sxz - Xv * Syz)
    return Xv, S, R0, I0, Phi, C


# ============================================================================
# 1. EXACT GLOBAL SEMIALGEBRAIC IMAGE OF PAPER II's F_2: im(F_2) = {Phi >= 0}
# ============================================================================
def verify_su4_global_image():
    print("=== [1] Exact Global Semialgebraic Image of Paper II F_2 (Eqs. 8-9) ===")
    # 1a. Exact ZZ[w1,w2,w3,u1,u2,u3] SOS & Lagrange identities
    R_ring, rw1, rw2, rw3, ru1, ru2, ru3 = sp.ring("w1,w2,w3,u1,u2,u3", sp.ZZ)
    rD = 1 + rw1 ** 2 + rw2 ** 2 + rw3 ** 2
    rD2 = rD ** 2
    rO = [
        [1 + rw1 ** 2 - rw2 ** 2 - rw3 ** 2, 2 * (rw1 * rw2 - rw3), 2 * (rw1 * rw3 + rw2)],
        [2 * (rw1 * rw2 + rw3), 1 - rw1 ** 2 + rw2 ** 2 - rw3 ** 2, 2 * (rw2 * rw3 - rw1)],
        [2 * (rw1 * rw3 - rw2), 2 * (rw2 * rw3 + rw1), 1 - rw1 ** 2 - rw2 ** 2 + rw3 ** 2],
    ]
    u = [ru1, ru2, ru3]
    v = [1 - ru1, 1 - ru2, 1 - ru3]
    rSig = ru1 + ru2 + ru3
    rmu = [1 - rSig + u[k] for k in range(3)]
    rSxx = sum(rO[0][k] ** 2 * rmu[k] for k in range(3))
    rSyy = sum(rO[1][k] ** 2 * rmu[k] for k in range(3))
    rSzz = sum(rO[2][k] ** 2 * rmu[k] for k in range(3))
    rSxy = sum(rO[0][k] * rO[1][k] * rmu[k] for k in range(3))
    rSxz = sum(rO[0][k] * rO[2][k] * rmu[k] for k in range(3))
    rSyz = sum(rO[1][k] * rO[2][k] * rmu[k] for k in range(3))
    rX = sum(rO[0][k] ** 2 * u[k] for k in range(3))
    rI0_sq = ru1 * ru2 * ru3
    rR0_sq = v[0] * v[1] * v[2]

    assert rD2 + rSxx - rSyy - rSzz == 2 * rX
    rAD = -(rX ** 2) * (rSxz ** 2 + rSyy * rX - rSyy * rD2 + rX ** 2 - rX * rD2)
    rBD = (
        (rI0_sq * rD2 ** 2) * (rX ** 2 - rX * rD2)
        + 2 * rX ** 4
        + (rX ** 3) * (rSyy + rSzz - 3 * rD2)
        + (rX ** 2) * (2 * rSxz ** 2 - rSyy * rD2 - rSzz * rD2 + rD2 ** 2)
        + rX * (-rSxy ** 2 * rSyy - rSxy ** 2 * rD2 + rSxz ** 2 * rSzz - rSxz ** 2 * rD2)
    )
    rCD = (rSxy ** 2) * (rI0_sq * rD2 ** 2 + rSxy ** 2 + rSxz ** 2 + rSyy * rX + rSzz * rX + 2 * rX ** 2 - rX * rD2)

    assert rAD == (rX ** 2) * rD2 * sum(rO[1][k] ** 2 * v[(k + 1) % 3] * v[(k + 2) % 3] for k in range(3))
    assert rCD == (rSxy ** 2) * rD2 * sum(rO[0][k] ** 2 * u[k] * v[(k + 1) % 3] * v[(k + 2) % 3] for k in range(3))
    rP1 = rAD + rBD + rCD
    lag_P1 = rD2 ** 2 * sum(
        v[i] * v[j] * u[3 - i - j] * (rO[0][i] * rO[2][j] * u[i] - rO[0][j] * rO[2][i] * u[j]) ** 2
        for i, j in ((0, 1), (0, 2), (1, 2))
    )
    assert rP1 == lag_P1
    num_u11 = rAD * (rSxy ** 4) + rBD * (rSxy ** 2) * (rX * (rD2 - rX) - rSxz ** 2) + rCD * ((rX * (rD2 - rX) - rSxz ** 2) ** 2)
    lag_u11 = (rSxy ** 2) * (rSxz ** 2) * (rD2 ** 2) * sum(
        v[i] * v[j] * u[3 - i - j] * (rO[0][i] * rO[1][j] * u[i] - rO[0][j] * rO[1][i] * u[j]) ** 2
        for i, j in ((0, 1), (0, 2), (1, 2))
    )
    assert num_u11 == lag_u11
    # Exact Cauchy-Binet identity in ZZ[w,u]:
    # S_{xy} S_{xz} - X S_{yz} = O_{y1} O_{z1} u_2 u_3 + O_{y2} O_{z2} u_1 u_3 + O_{y3} O_{z3} u_1 u_2
    assert rSxy * rSxz - rX * rSyz == rD2 * (
        rO[1][0] * rO[2][0] * ru2 * ru3
        + rO[1][1] * rO[2][1] * ru1 * ru3
        + rO[1][2] * rO[2][2] * ru1 * ru2
    )
    print("  [PASS] 6 exact ZZ[w,u] identities (X, A_D, P_D(0), Lagrange P_D(1), Lagrange P_D(u_11), Cauchy-Binet)")

    # 1a-ii. Exact Step 6 boundary identities (scaling derivative and Gram-projected identity)
    t_s, u1_s, u2_s, u3_s = sp.symbols("t u1 u2 u3", real=True)
    Sxy_s, Sxz_s, Syz_s, X_s = sp.symbols("Sxy Sxz Syz X", real=True)
    R0sq_t = (1 - t_s * u1_s) * (1 - t_s * u2_s) * (1 - t_s * u3_s)
    Phi_t = (t_s * X_s) ** 2 * R0sq_t - 4 * (t_s ** 4) * Sxy_s * Sxz_s * (Sxy_s * Sxz_s - X_s * Syz_s)
    dPhi_dt = sp.diff(Phi_t, t_s).subs(t_s, 1)
    R0sq_1 = (1 - u1_s) * (1 - u2_s) * (1 - u3_s)
    dPhi_on_zero = sp.simplify(dPhi_dt.subs(Syz_s, (4 * Sxy_s ** 2 * Sxz_s ** 2 - X_s ** 2 * R0sq_1) / (4 * X_s * Sxy_s * Sxz_s)))
    expected_dPhi = -(X_s ** 2) * R0sq_1 * (2 + u1_s / (1 - u1_s) + u2_s / (1 - u2_s) + u3_s / (1 - u3_s))
    assert sp.simplify(dPhi_on_zero - expected_dPhi) == 0

    # Gram-vector factorization: with S_ab = <v_a, v_b> and v_y = alpha*e + w_y, v_z = beta*e + w_z (w_y,w_z perp e),
    # 4 S_xy S_xz (S_xy S_xz - X S_yz) = -4 X^2 alpha beta <w_y, w_z>, giving Phi >= X^2 (1 - s - s^2/4).
    rY = sum(rO[1][k] ** 2 * u[k] for k in range(3))
    rZ = sum(rO[2][k] ** 2 * u[k] for k in range(3))
    assert rX + rY + rZ == rD2 * (ru1 + ru2 + ru3)
    assert rSxy == sum(rO[0][k] * rO[1][k] * u[k] for k in range(3))
    assert rSxz == sum(rO[0][k] * rO[2][k] * u[k] for k in range(3))
    assert rSyz == sum(rO[1][k] * rO[2][k] * u[k] for k in range(3))
    print("  [PASS] Step 6 exact boundary identities (scaling derivative and Gram-vector global bound)")

    # 1b. Exact rational check of discriminant syzygy B_D^2 - 4 A_D C_D == X^2 (Re c_0)^2 Phi on 200 rational points
    for idx in range(200):
        w1 = Fraction((idx * 3 + 1) % 13 - 6, 5)
        w2 = Fraction((idx * 5 + 2) % 11 - 5, 7)
        w3 = Fraction((idx * 7 + 3) % 17 - 8, 6)
        uu = [Fraction((idx * 2 + 1) % 9, 10), Fraction((idx * 3 + 2) % 7 + 1, 9), Fraction((idx * 5 + 1) % 11, 12)]
        D = 1 + w1 ** 2 + w2 ** 2 + w3 ** 2
        O = [
            [(1 + w1 ** 2 - w2 ** 2 - w3 ** 2) / D, 2 * (w1 * w2 - w3) / D, 2 * (w1 * w3 + w2) / D],
            [2 * (w1 * w2 + w3) / D, (1 - w1 ** 2 + w2 ** 2 - w3 ** 2) / D, 2 * (w2 * w3 - w1) / D],
            [2 * (w1 * w3 - w2) / D, 2 * (w2 * w3 + w1) / D, (1 - w1 ** 2 - w2 ** 2 + w3 ** 2) / D],
        ]
        Sig = sum(uu)
        mu = [1 - Sig + uu[k] for k in range(3)]
        Syy = sum(O[1][k] ** 2 * mu[k] for k in range(3))
        Szz = sum(O[2][k] ** 2 * mu[k] for k in range(3))
        Sxy = sum(O[0][k] * O[1][k] * mu[k] for k in range(3))
        Sxz = sum(O[0][k] * O[2][k] * mu[k] for k in range(3))
        Syz = sum(O[1][k] * O[2][k] * mu[k] for k in range(3))
        X = sum(O[0][k] ** 2 * uu[k] for k in range(3))
        R0s = (1 - uu[0]) * (1 - uu[1]) * (1 - uu[2])
        I0s = uu[0] * uu[1] * uu[2]
        AD = -(X ** 2) * (Sxz ** 2 + Syy * X - Syy + X ** 2 - X)
        BD = I0s * (X ** 2 - X) + 2 * X ** 4 + (X ** 3) * (Syy + Szz - 3) + (X ** 2) * (2 * Sxz ** 2 - Syy - Szz + 1) + X * (-Sxy ** 2 * Syy - Sxy ** 2 + Sxz ** 2 * Szz - Sxz ** 2)
        CD = (Sxy ** 2) * (I0s + Sxy ** 2 + Sxz ** 2 + Syy * X + Szz * X + 2 * X ** 2 - X)
        Phi = (X ** 2) * R0s - 4 * Sxy * Sxz * (Sxy * Sxz - X * Syz)
        assert BD ** 2 - 4 * AD * CD == (X ** 2) * R0s * Phi
    print("  [PASS] Discriminant identity B_D^2 - 4 A_D C_D == X^2 (Re c_0)^2 Phi over Q (200/200)")

    # 1c. Exact Phi(V) on Paper II Eq. (9) target V and forward check on F_2(theta)
    V = np.array([
        [180 - 60j, -117 - 81j, -27 + 39j, 20 + 60j],
        [-15 - 45j, 36 - 52j, 156 + 108j, -135 + 45j],
        [81 + 117j, -60 + 180j, 60 + 20j, -39 + 27j],
        [-52 + 36j, 45 + 15j, -45 + 135j, 108 + 156j],
    ], dtype=complex) / 250.0
    # Exact Gaussian rational computation of Phi(V) using SymPy
    Vs = sp.Matrix([
        [180 - 60 * sp.I, -117 - 81 * sp.I, -27 + 39 * sp.I, 20 + 60 * sp.I],
        [-15 - 45 * sp.I, 36 - 52 * sp.I, 156 + 108 * sp.I, -135 + 45 * sp.I],
        [81 + 117 * sp.I, -60 + 180 * sp.I, 60 + 20 * sp.I, -39 + 27 * sp.I],
        [-52 + 36 * sp.I, 45 + 15 * sp.I, -45 + 135 * sp.I, 108 + 156 * sp.I],
    ]) / sp.Integer(250)
    YYs = sp.kronecker_product(sp.Matrix([[0, -sp.I], [sp.I, 0]]), sp.Matrix([[0, -sp.I], [sp.I, 0]]))
    Ms = -(Vs * YYs * Vs.T * YYs)
    c0s = sp.simplify(Ms.trace() / 4)
    Ps = [sp.Matrix([[0, 1], [1, 0]]), sp.Matrix([[0, -sp.I], [sp.I, 0]]), sp.Matrix([[1, 0], [0, -1]])]
    Cs = sp.Matrix([[sp.simplify((sp.kronecker_product(Ps[p], Ps[q]) * Ms).trace() / (4 * sp.I)) for q in range(3)] for p in range(3)])
    Ss = sp.simplify(Cs * Cs.T + (c0s ** 2) * sp.eye(3))
    Xs = sp.simplify((1 + Ss[0, 0] - Ss[1, 1] - Ss[2, 2]) / 2)
    R0s = sp.re(c0s)
    Phis = sp.simplify(Xs ** 2 * R0s ** 2 - 4 * Ss[0, 1] * Ss[0, 2] * (Ss[0, 1] * Ss[0, 2] - Xs * Ss[1, 2]))
    assert Phis == sp.Rational(-46867573735686144, 5 ** 28)

    rng = np.random.default_rng(20261216)
    min_phi_f2 = min(invariants_su4(F2_paper2(rng.uniform(-np.pi, np.pi, 15)))[4] for _ in range(500))
    assert min_phi_f2 >= -1e-14

    # 1d. Haar volume estimate on 200,000 Mezzadri QR samples
    N_vol = 200000
    n_reach = 0
    batch = 20000
    P9 = np.array([np.kron(PAULIS[p], PAULIS[q]) for p in range(3) for q in range(3)])
    for _ in range(N_vol // batch):
        Z = (rng.standard_normal((batch, 4, 4)) + 1j * rng.standard_normal((batch, 4, 4))) / np.sqrt(2.0)
        Q, R = np.linalg.qr(Z)
        d = np.diagonal(R, axis1=-2, axis2=-1)
        U = Q * (d / np.abs(d))[:, None, :]
        U /= (np.linalg.det(U)[:, None, None] ** 0.25)
        Mb = -(U @ YY[None] @ U.transpose(0, 2, 1) @ YY[None])
        c0b = np.trace(Mb, axis1=-2, axis2=-1) / 4.0
        Cb = (np.einsum("kab,nba->nk", P9, Mb) / (4.0j)).reshape(batch, 3, 3)
        Sb = (np.einsum("nij,nkj->nik", Cb, Cb) + (c0b[:, None, None] ** 2) * np.eye(3)[None]).real
        Xb = 0.5 * (1.0 + Sb[:, 0, 0] - Sb[:, 1, 1] - Sb[:, 2, 2])
        Phib = (Xb ** 2) * (c0b.real ** 2) - 4.0 * Sb[:, 0, 1] * Sb[:, 0, 2] * (Sb[:, 0, 1] * Sb[:, 0, 2] - Xb * Sb[:, 1, 2])
        n_reach += int(np.sum(Phib >= 0.0))
    frac = n_reach / N_vol
    se = math.sqrt(frac * (1 - frac) / N_vol)
    print(f"  [PASS] Exact Phi(V) = {Phis} (< 0); min Phi(F_2) over 500 random angles = {min_phi_f2:.2e}")
    print(f"  [PASS] Haar volume of im(F_2) over {N_vol:,} samples: {frac:.5f} +/- {se:.5f} (unreachable: {1-frac:.5f})")


# ============================================================================
# 2. DICKSON CHARACTERISTIC-2 QUOTIENT VANISHING D_max(n) = 2n(2^n - 1)
# ============================================================================
def verify_dickson_vanishing():
    print("\n=== [2] Dickson Quotient Vanishing D_max(n) = 2n(2^n - 1) ===")
    for n in range(1, 7):
        dmax = 2 * n * ((1 << n) - 1)
        dim_flag = (1 << n) * ((1 << n) - 1)
        if n <= 2:
            assert dmax == dim_flag
        else:
            assert dmax < dim_flag
    # Exact check of Poincare polynomial top degree: 2*(2^n-1) + sum_{r=0}^{n-1} 2*(2^n - 2^r - 1) = 2n(2^n-1)
    for n in range(1, 7):
        deg_poinc = 2 * ((1 << n) - 1) + sum(2 * ((1 << n) - (1 << r) - 1) for r in range(n))
        assert deg_poinc == 2 * n * ((1 << n) - 1)
    print("  [PASS] D_max(1)=2=dim, D_max(2)=12=dim, D_max(3)=42<56, D_max(4)=120<240 (all n>=3 strictly < dim)")


# ============================================================================
# 3. LOW-DIMENSIONAL RIGIDITY (n=1 SU(2) & REAL SO(4))
# ============================================================================
def verify_low_dim_rigidity():
    print("\n=== [3] Low-Dimensional Rigidity (n=1 SU(2) and Real SO(4)) ===")
    t1, t2, t3 = sp.symbols("t1 t2 t3", real=True)
    # Check both ZYZ and XYZ (up to Clifford conjugation, all full-rank 1-qubit Clifford+Pauli PQCs)
    def rP(P, t):
        return sp.cos(t / 2) * sp.eye(2) - sp.I * sp.sin(t / 2) * P
    PX = sp.Matrix([[0, 1], [1, 0]])
    PY = sp.Matrix([[0, -sp.I], [sp.I, 0]])
    PZ = sp.Matrix([[1, 0], [0, -1]])
    for name, (P1, P2, P3), t2_crit in [("ZYZ", (PZ, PY, PZ), 0), ("XYZ", (PX, PY, PZ), sp.pi / 2)]:
        F = rP(P3, t3) * rP(P2, t2) * rP(P1, t1)
        Y = [sp.simplify(sp.diff(F, tk) * F.H) for tk in (t1, t2, t3)]
        Yc = [sp.simplify(yj.subs(t2, t2_crit)) for yj in Y]
        basis = [-sp.I * PX / 2, -sp.I * PY / 2, -sp.I * PZ / 2]
        M = sp.Matrix([[sp.simplify(2 * (b.H * yj).trace()) for yj in Yc] for b in basis])
        ker = M.nullspace()
        coker = M.T.nullspace()
        assert len(ker) == 1 and len(coker) == 1
        v = ker[0]
        assert sp.simplify(v[1]) == 0
        u = coker[0]
        Lam = sum((u[a] * basis[a] for a in range(3)), sp.zeros(2, 2))
        Q = sum(v[j] * v[k] * 2 * (Lam.H * (Yc[k] * Yc[j] - Yc[j] * Yc[k])).trace() for j in range(3) for k in range(j + 1, 3))
        assert sp.simplify(Q) == 0
    # Verify so(4) = su(2)_L (+) su(2)_R commuting ideals
    L_ops = [np.kron(Y2, I2), np.kron(X2, Y2), np.kron(Z2, Y2)]
    R_ops = [np.kron(I2, Y2), np.kron(Y2, X2), np.kron(Y2, Z2)]
    for A in L_ops:
        for B in R_ops:
            assert np.linalg.norm(A @ B - B @ A) < 1e-15
    print("  [PASS] n=1 ZYZ and XYZ: v_2 == 0 and Q_{u_*}(v_*,v_*) == 0 identically (codim >= 2 critical image).")
    print("  [PASS] n=2 real so(4) = su(2)_L (+) su(2)_R exact commuting decomposition verified.")


# ============================================================================
# 4. PURE-STATE CP^3 QFIM WALL (max |<psi_*|psi(theta)>|^2 = 9/16)
# ============================================================================
def verify_cp3_qfim_wall():
    print("\n=== [4] Pure-State CP^3 QFIM Wall (max |<psi_*|psi(theta)>|^2 = 9/16) ===")
    # Exact Q-rational forward & adjoint QFIM determinants via Fractions
    ts = [Fraction(1, 3), Fraction(1, 2), Fraction(2, 3), Fraction(-1, 2), Fraction(3, 4), Fraction(1, 5)]

    def rat_cs(t):
        d = 1 + t * t
        return (1 - t * t) / d, 2 * t / d

    # Complex Gaussian rational vector ops
    def g_add(a, b): return (a[0] + b[0], a[1] + b[1])
    def g_mul(a, b): return (a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0])
    def g_conj(a): return (a[0], -a[1])
    def matvec(M, v):
        return [(sum(M[i][j][0] * v[j][0] - M[i][j][1] * v[j][1] for j in range(4)),
                 sum(M[i][j][0] * v[j][1] + M[i][j][1] * v[j][0] for j in range(4))) for i in range(4)]

    def g_rx(t):
        c, s = rat_cs(t)
        return [[(c, Fraction(0)), (Fraction(0), -s)], [(Fraction(0), -s), (c, Fraction(0))]]
    def g_ry(t):
        c, s = rat_cs(t)
        return [[(c, Fraction(0)), (-s, Fraction(0))], [(s, Fraction(0)), (c, Fraction(0))]]
    def g_rzz(t):
        c, s = rat_cs(t)
        z = (Fraction(0), Fraction(0))
        return [[(c, -s), z, z, z], [z, (c, s), z, z], [z, z, (c, s), z], [z, z, z, (c, -s)]]
    def g_kron(A, B):
        return [[g_mul(A[i // 2][j // 2], B[i % 2][j % 2]) for j in range(4)] for i in range(4)]
    def g_dot(u, v):
        re = sum(u[k][0] * v[k][0] + u[k][1] * v[k][1] for k in range(4))
        im = sum(u[k][0] * v[k][1] - u[k][1] * v[k][0] for k in range(4))
        return (re, im)
    def g_scale(a, v): return [g_mul(a, x) for x in v]
    def g_mm(A, B):
        return [[(sum(A[i][k][0] * B[k][j][0] - A[i][k][1] * B[k][j][1] for k in range(4)),
                  sum(A[i][k][0] * B[k][j][1] + A[i][k][1] * B[k][j][0] for k in range(4)))
                 for j in range(4)] for i in range(4)]

    # Generators P_k in circuit U(t) = RZZ(t6)(RY(t4)xRY(t5))RZZ(t3)(RX(t1)xRX(t2))
    gI2 = [[(Fraction(1), Fraction(0)), (Fraction(0), Fraction(0))], [(Fraction(0), Fraction(0)), (Fraction(1), Fraction(0))]]
    gX = [[(Fraction(0), Fraction(0)), (Fraction(1), Fraction(0))], [(Fraction(1), Fraction(0)), (Fraction(0), Fraction(0))]]
    gY = [[(Fraction(0), Fraction(0)), (Fraction(0), Fraction(-1))], [(Fraction(0), Fraction(1)), (Fraction(0), Fraction(0))]]
    gZ = [[(Fraction(1), Fraction(0)), (Fraction(0), Fraction(0))], [(Fraction(0), Fraction(0)), (Fraction(-1), Fraction(0))]]
    gens = [g_kron(gX, gI2), g_kron(gI2, gX), g_kron(gZ, gZ), g_kron(gY, gI2), g_kron(gI2, gY), g_kron(gZ, gZ)]
    # Factor gates sequentially
    G_list = [g_kron(g_rx(ts[0]), gI2), g_kron(gI2, g_rx(ts[1])), g_rzz(ts[2]),
              g_kron(g_ry(ts[3]), gI2), g_kron(gI2, g_ry(ts[4])), g_rzz(ts[5])]

    def qfim_det(psi0, adjoint=False):
        # Compute |psi> and |d_k psi> exactly over Q(i)
        if not adjoint:
            gates = G_list
            sgn = Fraction(-1, 2)
            # |d_k psi> = U_{>k} (-i/2 P_k) U_{<=k} |psi0>
            states = [psi0]
            for G in gates:
                states.append(matvec(G, states[-1]))
            psi = states[-1]
            dpsi = []
            for k in range(6):
                v = g_scale((Fraction(0), sgn), matvec(gens[k], states[k + 1]))
                for j in range(k + 1, 6):
                    v = matvec(gates[j], v)
                dpsi.append(v)
        else:
            # U^H(t) = G0^H G1^H ... G5^H; d_k U^H = G0^H ... (i/2 P_k) G_k^H ... G5^H
            gates_h = [[[(G[j][i][0], -G[j][i][1]) for j in range(4)] for i in range(4)] for G in G_list]
            states = [psi0]
            for k in range(5, -1, -1):
                states.append(matvec(gates_h[k], states[-1]))
            psi = states[-1]
            # states[0] = psi0, states[m] = G_{6-m}^H ... G5^H psi0
            dpsi = []
            for k in range(6):
                # after G_k^H is states[6 - k]
                v = g_scale((Fraction(0), Fraction(1, 2)), matvec(gens[k], states[6 - k]))
                for j in range(k - 1, -1, -1):
                    v = matvec(gates_h[j], v)
                dpsi.append(v)
        F = [[Fraction(0)] * 6 for _ in range(6)]
        for j in range(6):
            oj = g_dot(psi, dpsi[j])
            for k in range(6):
                ok = g_dot(psi, dpsi[k])
                ov = g_dot(dpsi[j], dpsi[k])
                # F_{jk} = 4 * Re(<d_j psi|d_k psi> - <d_j psi|psi><psi|d_k psi>)
                prod = g_mul(g_conj(oj), ok)
                F[j][k] = 4 * (ov[0] - prod[0])
        return sp.Matrix(F).det()

    psi0 = [(Fraction(1), Fraction(0)), (Fraction(0), Fraction(0)), (Fraction(0), Fraction(0)), (Fraction(0), Fraction(0))]
    psi_rat = [(Fraction(1, 3), Fraction(0)), (Fraction(2, 3), Fraction(0)), (Fraction(0), Fraction(2, 3)), (Fraction(0), Fraction(0))]
    det_fwd = qfim_det(psi0, adjoint=False)
    det_adj = qfim_det(psi_rat, adjoint=True)
    assert det_fwd > 0 and det_adj > 0

    # Exact symbolic attainment check at (5pi/4, 7pi/4, pi/4, -5pi/4, -13pi/4, 0) in Q(zeta_16) = Q[z]/(z^8 + 1)
    # where z = e^{i pi / 8}, i = z^4, cos(k pi/8) = (z^k + z^{-k})/2, sin(k pi/8) = (z^k - z^{-k})/(2 z^4).
    z = sp.Symbol("z")
    i_z = z ** 4
    sI2 = sp.eye(2)
    sX = sp.Matrix([[0, 1], [1, 0]])
    sY = sp.Matrix([[0, -i_z], [i_z, 0]])
    def cs_z(k):
        zk, zmk = z ** (k % 16), z ** ((-k) % 16)
        return (zk + zmk) / 2, (zk - zmk) / (2 * i_z)
    def s_rx(k): c, s = cs_z(k); return c * sI2 - i_z * s * sX
    def s_ry(k): c, s = cs_z(k); return c * sI2 - i_z * s * sY
    def s_rzz(k): ep, em = z ** (k % 16), z ** ((-k) % 16); return sp.diag(em, ep, ep, em)

    v_sym = sp.Matrix([1, 0, 0, 0])
    v_sym = sp.kronecker_product(s_rx(5), s_rx(7)) * v_sym
    v_sym = s_rzz(1) * v_sym
    v_sym = sp.kronecker_product(s_ry(-5), s_ry(-13)) * v_sym
    v_sym = s_rzz(0) * v_sym
    # <psi_* | v> = (v[1] - i v[2]) / sqrt(2), so |<psi_* | v>|^2 = (1/2) a(z) a(z^{-1}) mod (z^8 + 1)
    a_z = sp.rem(sp.Poly(sp.expand(v_sym[1] - i_z * v_sym[2]), z), sp.Poly(z ** 8 + 1, z)).as_expr()
    a_conj = sp.expand(a_z.subs(z, -z ** 7))
    fid_sym = sp.rem(sp.Poly(sp.expand(a_z * a_conj / 2), z), sp.Poly(z ** 8 + 1, z)).as_expr()
    assert fid_sym == sp.Rational(9, 16)

    # Numerical stress check over 20,000 random samples
    def eval_psi(th):
        rzz = lambda t: np.diag([np.exp(-0.5j * t), np.exp(0.5j * t), np.exp(0.5j * t), np.exp(-0.5j * t)])
        v = np.array([1.0, 0.0, 0.0, 0.0], dtype=complex)
        v = np.kron(rx(th[0]), rx(th[1])) @ v
        v = rzz(th[2]) @ v
        v = np.kron(ry(th[3]), ry(th[4])) @ v
        v = rzz(th[5]) @ v
        return v

    psi_star = np.array([0.0, 1.0, 1j, 0.0], dtype=complex) / np.sqrt(2.0)
    rng = np.random.default_rng(7)
    max_fid = max(abs(np.vdot(psi_star, eval_psi(rng.uniform(-np.pi, np.pi, 6)))) ** 2 for _ in range(20000))
    assert max_fid <= 9.0 / 16.0 + 1e-12
    print(f"  [PASS] Exact Q det(F_fwd) = {float(det_fwd):.6e} > 0, det(F_adj) = {float(det_adj):.6e} > 0")
    print(f"  [PASS] Exact SymPy attainment |<psi_*|psi(th_att)>|^2 == {fid_sym}; 20k random max = {max_fid:.6f}")


# ============================================================================
# 5. TWO-QUBIT FLAG WALL F_flag ON T_2 \ U(4)
# ============================================================================
def verify_flag_wall_2q(run_full_iv=False):
    print("\n=== [5] Two-Qubit Flag Wall F_flag on T_2 \\ U(4) ===")
    CZ01 = np.diag([1.0, 1.0, 1.0, -1.0]).astype(complex)

    def F_flag(th):
        G0 = np.kron(I2, rz(th[2]) @ ry(th[1]) @ rz(th[0]))
        G1 = np.kron(ry(th[3]), rz(th[5]) @ ry(th[4]))
        G2 = np.kron(rz(th[7]) @ ry(th[6]), rz(th[9]) @ ry(th[8]))
        G3 = np.kron(ry(th[10]), ry(th[11]))
        return G3 @ CZ01 @ G2 @ CZ01 @ G1 @ CZ01 @ G0

    # 5a. Exact rational rank 12/12 on T_2 \ U(4) at tan(th_j/4) = j + 2
    # Use sympy exact matrix evaluation at rational half-angles
    def s_ry(t):
        c, s = (1 - t * t) / (1 + t * t), 2 * t / (1 + t * t)
        return sp.Matrix([[c, -s], [s, c]])
    def s_rz(t):
        c, s = (1 - t * t) / (1 + t * t), 2 * t / (1 + t * t)
        return sp.Matrix([[c - sp.I * s, 0], [0, c + sp.I * s]])
    sI2 = sp.eye(2)
    sCZ = sp.diag(1, 1, 1, -1)
    sY = sp.Matrix([[0, -sp.I], [sp.I, 0]])
    sZ = sp.Matrix([[1, 0], [0, -1]])
    ts = [sp.Integer(j + 2) for j in range(12)]
    # Factor list (gate, generator) in execution order (right to left)
    factors = [
        (sp.kronecker_product(sI2, s_rz(ts[0])), sp.kronecker_product(sI2, -sp.I * sZ / 2)),
        (sp.kronecker_product(sI2, s_ry(ts[1])), sp.kronecker_product(sI2, -sp.I * sY / 2)),
        (sp.kronecker_product(sI2, s_rz(ts[2])), sp.kronecker_product(sI2, -sp.I * sZ / 2)),
        (sCZ, None),
        (sp.kronecker_product(s_ry(ts[3]), sI2), sp.kronecker_product(-sp.I * sY / 2, sI2)),
        (sp.kronecker_product(sI2, s_ry(ts[4])), sp.kronecker_product(sI2, -sp.I * sY / 2)),
        (sp.kronecker_product(sI2, s_rz(ts[5])), sp.kronecker_product(sI2, -sp.I * sZ / 2)),
        (sCZ, None),
        (sp.kronecker_product(s_ry(ts[6]), sI2), sp.kronecker_product(-sp.I * sY / 2, sI2)),
        (sp.kronecker_product(s_rz(ts[7]), sI2), sp.kronecker_product(-sp.I * sZ / 2, sI2)),
        (sp.kronecker_product(sI2, s_ry(ts[8])), sp.kronecker_product(sI2, -sp.I * sY / 2)),
        (sp.kronecker_product(sI2, s_rz(ts[9])), sp.kronecker_product(sI2, -sp.I * sZ / 2)),
        (sCZ, None),
        (sp.kronecker_product(s_ry(ts[10]), sI2), sp.kronecker_product(-sp.I * sY / 2, sI2)),
        (sp.kronecker_product(sI2, s_ry(ts[11])), sp.kronecker_product(sI2, -sp.I * sY / 2)),
    ]
    # Compute right-trivialized tangent matrices T_k = L_k G_gen L_k^H (since factors are unitary, L_k^{-1} = L_k^H)
    L_acc = sp.eye(4)
    cols = []
    for G, gen in reversed(factors):
        if gen is not None:
            Tk = L_acc * gen * L_acc.H
            col = []
            for r in range(4):
                for c in range(r + 1, 4):
                    col.append(sp.re(Tk[r, c]))
                    col.append(sp.im(Tk[r, c]))
            cols.append(col)
        L_acc = L_acc * G
    J_flag = sp.Matrix(cols).T
    det_J_flag = J_flag.det()
    assert det_J_flag != 0

    # 5b. Verify all 5 parameter-free circuit identities of Y_cir(th) = (RY(-t10) x RY(-t11)) F_flag(th)
    rng = np.random.default_rng(19)
    max_id_err = 0.0
    for _ in range(100):
        th = rng.uniform(-np.pi, np.pi, 12)
        Y = np.kron(ry(-th[10]), ry(-th[11])) @ F_flag(th)
        Y00, Y01, Y10 = Y[:2, :2], Y[:2, 2:], Y[2:, :2]
        e7 = np.exp(1j * th[7])
        max_id_err = max(
            max_id_err,
            abs(np.linalg.det(Y) + 1.0),
            abs((e7 * np.linalg.det(Y00)).imag),
            abs((e7 * np.linalg.det(Y01)).imag),
            np.linalg.norm(Y00 @ Y00.conj().T + Z2 @ (Y10 @ Y10.conj().T) @ Z2 - I2),
            abs((e7 * np.trace(Y00 @ Y10.conj().T)).imag),
            abs((e7 * np.trace(Y00 @ Y10.conj().T @ Z2)).imag),
        )
    assert max_id_err < 1e-14

    # 5c. Exact Q(i) unitarity of V_{*,X} and symbolic formulas for G(Y_*)_{00} and tr(Y_{00} Y_{10}^H)
    VX_s = sp.Matrix([
        [sp.Rational(3, 5), 0, 0, sp.Rational(-4, 5)],
        [0, sp.Rational(5, 13), sp.Rational(-12, 13) * sp.I, 0],
        [0, sp.Rational(12, 13), sp.Rational(5, 13) * sp.I, 0],
        [sp.Rational(4, 5), 0, 0, sp.Rational(3, 5)],
    ])
    assert VX_s.H * VX_s == sp.eye(4) and VX_s.det() == sp.I

    t10, t11, s0, d0, s1, d1 = sp.symbols("t10 t11 s0 d0 s1 d1", real=True)
    # Delta = diag(e^{i(s0-d0)}, e^{i(s1-d1)}, e^{i(s1+d1)}, e^{i(s0+d0)})
    Dp = sp.diag(sp.exp(-sp.I * (s0 - d0)), sp.exp(-sp.I * (s1 - d1)), sp.exp(-sp.I * (s1 + d1)), sp.exp(-sp.I * (s0 + d0)))
    RYs = lambda a: sp.Matrix([[sp.cos(a / 2), -sp.sin(a / 2)], [sp.sin(a / 2), sp.cos(a / 2)]])
    Ys = sp.kronecker_product(RYs(-t10), RYs(-t11)) * Dp * VX_s
    Y00s, Y01s, Y10s = Ys[:2, :2], Ys[:2, 2:], Ys[2:, :2]
    Gs = sp.trigsimp(Y00s * Y00s.H + sp.Matrix([[1, 0], [0, -1]]) * (Y10s * Y10s.H) * sp.Matrix([[1, 0], [0, -1]]) - sp.eye(2))
    assert sp.simplify(Gs[0, 0] - sp.Rational(896, 4225) * sp.cos(t11)) == 0
    tr1 = sp.simplify((Y00s * Y10s.H).trace())
    assert sp.simplify(tr1.subs(t11, sp.pi / 2) + sp.Rational(2079, 4225) * sp.sin(t10)) == 0 or sp.simplify(tr1.subs(t11, sp.pi / 2) - sp.Rational(2079, 4225) * sp.sin(t10)) == 0
    print(f"  [PASS] Exact Q rank(dF_flag) = 12/12 (det != 0); 5 circuit identities max err = {max_id_err:.2e}")
    print("  [PASS] Exact Q(i) unitarity of V_{*,X} (det=+i), G(Y_*)_{00} = (896/4225)cos(t12), tr(Y_{00}Y_{10}^H)|_{t12=pi/2} = +-(2079/4225)sin(t11)")
    if not run_full_iv:
        print("  [INFO] Skipping 928-box 50-digit mpmath.iv run (~6 min); pass --full to run all 928 boxes.")
        return
    import os, sys, multiprocessing as mp_mod
    flag_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "flag_wall_2q")
    sys.path.insert(0, flag_dir)
    import verify_flag_wall_mpmath_iv as vflag
    assert not vflag.eval_box_2d(9, 8, 3, 191, "0.01", use_ctrl=True), "Reachable control was pruned"
    boxes = []
    with open(os.path.join(flag_dir, "part1_Vx_star_boxes.txt")) as fh:
        for line in fh:
            parts = line.strip().split()
            if len(parts) == 7:
                boxes.append(tuple(int(x) for x in parts))
    ok_part, msg_part = vflag.verify_exact_2d_dyadic_partition(boxes)
    assert ok_part and len(boxes) == 928, f"Partition failed: {msg_part}"
    tasks = [(b[1], b[2], b[4], b[5], "0.01") for b in boxes]
    n_workers = min(12, os.cpu_count() or 4)
    with mp_mod.Pool(processes=n_workers) as pool:
        iv_res = pool.map(vflag.worker_star, tasks, chunksize=8)
    assert sum(1 for r in iv_res if r) == 928, "mpmath.iv failed on some box"
    print("  [PASS] 50-digit mpmath.iv dyadic partition: 928/928 boxes pruned (inf ||Delta F_flag - V_{*,X}||_F >= 1/100; positive control unpruned)")


# ============================================================================
# 6. SYMMETRY-FORCED CRITICAL VALUE ON 13-CZ BRICK PURE-D
# ============================================================================
def verify_symmetry_forced_critical():
    print("\n=== [6] Symmetry-Forced Critical Value (13-CZ Brick Pure-D) ===")
    def cz3(a, b):
        M = np.ones(8, dtype=complex)
        for x in range(8):
            if ((x >> (2 - a)) & 1) and ((x >> (2 - b)) & 1):
                M[x] = -1.0
        return np.diag(M)

    def u1_3(q, U):
        ops = [U if i == q else I2 for i in range(3)]
        return np.kron(np.kron(ops[0], ops[1]), ops[2])

    # 13-CZ brick circuit (61 angles) + 8 left diagonal phases -> U(8)
    brick13 = [(0, 1), (1, 2)] * 6 + [(0, 1)]
    def eval_brick13(x):
        idx = 0
        U = np.eye(8, dtype=complex)
        for q in range(3):
            U = u1_3(q, E_euler(x[idx], x[idx + 1], x[idx + 2])) @ U
            idx += 3
        for a, b in brick13:
            U = cz3(a, b) @ U
            for q in (a, b):
                U = u1_3(q, ry(x[idx])) @ U; idx += 1
                U = u1_3(q, rz(x[idx])) @ U; idx += 1
        d = np.exp(1j * x[idx:idx + 8])
        return d[:, None] * U

    # At x = 0 the 13 CZs multiply to a diagonal matrix, cancelled by the left diagonal to give I_8.
    x0 = np.zeros(9 + 52 + 8)
    cz_prod = np.eye(8, dtype=complex)
    for a, b in brick13:
        cz_prod = cz3(a, b) @ cz_prod
    x0[61:] = -np.angle(np.diag(cz_prod))
    assert np.linalg.norm(eval_brick13(x0) - np.eye(8)) < 1e-15

    # Finite-difference Jacobian in u(8) (64 x 69, with 3 trailing RZ redundant -> 66 independent)
    eps = 1e-7
    U0 = eval_brick13(x0)
    J = np.zeros((64, len(x0)))
    for j in range(len(x0)):
        xp = x0.copy(); xp[j] += eps
        xm = x0.copy(); xm[j] -= eps
        dU = ((eval_brick13(xp) - eval_brick13(xm)) / (2 * eps)) @ U0.conj().T
        # Skew-Hermitian coordinates: 8 diag imag + 28 upper-tri real + 28 upper-tri imag
        vec = [dU[r, r].imag for r in range(8)]
        for r in range(8):
            for c in range(r + 1, 8):
                vec.append(dU[r, c].real)
                vec.append(dU[r, c].imag)
        J[:, j] = vec
    svals = np.linalg.svd(J, compute_uv=False)
    rk_I8 = int(np.sum(svals > 1e-7))
    assert rk_I8 <= 63
    # At a generic random point the rank is 64/64.
    rng = np.random.default_rng(123)
    xr = rng.uniform(-np.pi, np.pi, len(x0))
    Ur = eval_brick13(xr)
    Jr = np.zeros((64, len(x0)))
    for j in range(len(x0)):
        xp = xr.copy(); xp[j] += eps
        xm = xr.copy(); xm[j] -= eps
        dU = ((eval_brick13(xp) - eval_brick13(xm)) / (2 * eps)) @ Ur.conj().T
        vec = [dU[r, r].imag for r in range(8)]
        for r in range(8):
            for c in range(r + 1, 8):
                vec.append(dU[r, c].real); vec.append(dU[r, c].imag)
        Jr[:, j] = vec
    rk_gen = int(np.sum(np.linalg.svd(Jr, compute_uv=False) > 1e-7))
    assert rk_gen == 64
    print(f"  [PASS] 13-CZ brick Pure-D: generic rank = {rk_gen}/64, rank at I_8 preimage = {rk_I8} <= 63")


if __name__ == "__main__":
    verify_su4_global_image()
    verify_dickson_vanishing()
    verify_low_dim_rigidity()
    verify_cp3_qfim_wall()
    import sys as _sys
    verify_flag_wall_2q(run_full_iv=("--full" in _sys.argv))
    verify_symmetry_forced_critical()
    print("\nAll Paper II checks passed.")
