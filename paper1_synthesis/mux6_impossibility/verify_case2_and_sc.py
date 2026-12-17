"""Symbolic SymPy check for Case 2 (704 layouts) and Orbit 1 (S_C) of Paper I, Theorem 5.

Checks symbolically without floating-point arithmetic:
1. Case 2 (k_0 = 2, 48 rank-deficient layouts; k_0 in {3,4,5,6}, 656 layouts):
   - All six right-end (0,1)-block differentials of C_core^dag dC_core on wire 0 and wire q_{a+1},
     and the norm-sum identity |z_1|^2 + |z_2 / sin(theta_{a+1})|^2 = 1 + cos^2(theta_a).
   - The r = 1 core (0,1)-block identity (showing r = 1 is empty).
   - The r = 2 core non-commutative factorization
       s_b e^{i phi/2} R_2 (conj(beta) s I_4 - conj(alpha) c R_1)
         = c_b e^{-i phi/2} (conj(beta) c I_4 + conj(alpha) s R_1).
   - The k_0 = 2 (c = 0) two-parameter diagonal gauge invariance
       g = exp(i psi_0) exp(i psi_1 Z_{q2_bar}) commuting with R_y(beta) Z_{q2} R_y(-beta).
2. Case 3, Orbit 1 (S_C = ((1,2),(0,1),(1,2)^2,(0,1),(1,2))) on SWAP_{12} (+) C_4:
   - Reversal isometry (X_1 x X_2) (SWAP_{12} (+) C_4)^T (X_1 x X_2) = SWAP_{12} (+) C_4
     (linking Orbits 0, 3 to Orbits 4, 5).
   - Exact Makhlin invariant R(V_1) = -4 < 0 across all 8 Case 2 branches (outside [0, 16]).
   - Zero Case 1 Hermitian branches satisfying H_{00} + H_{22} = 0.
"""
import itertools
import sympy as sp

I_s = sp.I
I2 = sp.eye(2)
X2 = sp.Matrix([[0, 1], [1, 0]])
Y2 = sp.Matrix([[0, -I_s], [I_s, 0]])
Z2 = sp.Matrix([[1, 0], [0, -1]])


def ry(t):
    return sp.cos(t / 2) * I2 - I_s * sp.sin(t / 2) * Y2


def rz(t):
    return sp.diag(sp.exp(-I_s * t / 2), sp.exp(I_s * t / 2))


def k3(A, B, C):
    return sp.kronecker_product(A, sp.kronecker_product(B, C))


def verify_case2_identities():
    print("=== [1] Symbolic Case 2 Identities (704 Lower-Rank Layouts) ===")
    ga, ta, pa, ea, psa, ta1, pa1, tb = sp.symbols("ga ta pa ea psa ta1 pa1 tb", real=True)
    CZ01 = sp.diag(1, 1, 1, 1, 1, 1, -1, -1)
    G_a = k3(rz(pa) * ry(ta) * rz(ga), I2, I2)
    A_right = CZ01 * G_a

    X1 = sp.kronecker_product(X2, I2)
    Y1 = sp.kronecker_product(Y2, I2)
    Z1 = sp.kronecker_product(Z2, I2)

    def blk01(M):
        return sp.simplify(M[:4, 4:])

    # Six right-end (0,1)-block differentials of C_core^dag dC_core (for q_{a+1} = 1; q = 2 follows by wire swap)
    X_ta = k3(rz(-ga), I2, I2) * k3(-I_s * Y2 / 2, I2, I2) * k3(rz(ga), I2, I2)
    X_pa = k3((ry(ta) * rz(ga)).H * (-I_s * Z2 / 2) * (ry(ta) * rz(ga)), I2, I2)
    X_ea = A_right.H * k3(I2, -I_s * Y2 / 2, I2) * A_right
    A_psi = k3(I2, ry(ea), I2) * A_right
    X_psa = A_psi.H * k3(I2, -I_s * Z2 / 2, I2) * A_psi
    X_ta1 = A_right.H * k3(-I_s * Y2 / 2, I2, I2) * A_right
    A_pa1 = k3(ry(ta1), I2, I2) * A_right
    X_pa1 = A_pa1.H * k3(-I_s * Z2 / 2, I2, I2) * A_pa1

    checks = [
        ("theta_a", X_ta, [(sp.eye(4), -sp.exp(I_s * ga) / 2)]),
        ("phi_a", X_pa, [(sp.eye(4), I_s * sp.exp(I_s * ga) * sp.sin(ta) / 2)]),
        ("eta_{a+1}", X_ea, [(Y1, I_s * sp.exp(I_s * ga) * sp.sin(ta) / 2)]),
        ("psi_{a+1}", X_psa, [(X1, -I_s * sp.exp(I_s * ga) * sp.sin(ea) * sp.sin(ta) / 2)]),
        ("theta_{a+1}", X_ta1, [(Z1, -(sp.cos(pa) + I_s * sp.sin(pa) * sp.cos(ta)) * sp.exp(I_s * ga) / 2)]),
        ("phi_{a+1}", X_pa1, [
            (sp.eye(4), I_s * sp.exp(I_s * ga) * sp.sin(ta) * sp.cos(ta1) / 2),
            (Z1, I_s * (sp.cos(pa) * sp.cos(ta) + I_s * sp.sin(pa)) * sp.exp(I_s * ga) * sp.sin(ta1) / 2),
        ]),
    ]
    for name, M, terms in checks:
        target = sum((c * P for P, c in terms), sp.zeros(4, 4))
        assert sp.simplify((blk01(M) - target).rewrite(sp.exp)) == sp.zeros(4, 4), f"Mismatch for {name}"

    z1 = -(sp.cos(pa) + I_s * sp.sin(pa) * sp.cos(ta))
    z2 = I_s * (sp.cos(pa) * sp.cos(ta) + I_s * sp.sin(pa)) * sp.sin(ta1)
    norm_sum = sp.trigsimp(sp.expand(z1 * sp.conjugate(z1) + (z2 / sp.sin(ta1)) * sp.conjugate(z2 / sp.sin(ta1))))
    assert sp.simplify(norm_sum - (1 + sp.cos(ta) ** 2)) == 0
    print("  [PASS] Six right-end (0,1)-block differentials and |z1|^2 + |z2/sin(ta1)|^2 = 1 + cos^2(ta)")

    # r = 1 core (0,1)-block identity
    C_r1 = k3(ry(tb), I2, I2) * CZ01 * G_a
    B01_r1 = blk01(C_r1)
    exp_r1 = (
        -sp.exp(I_s * (ga - pa) / 2) * sp.sin(ta / 2) * sp.cos(tb / 2) * sp.eye(4)
        - sp.exp(I_s * (ga + pa) / 2) * sp.sin(tb / 2) * sp.cos(ta / 2) * Z1
    )
    assert sp.simplify(B01_r1 - exp_r1) == sp.zeros(4, 4)
    print("  [PASS] r = 1 core (0,1)-block identity (forces sin(tb/2) = cos(tb/2) = 0, hence empty)")

    # r = 2 core matrix identity built directly from 8x8 gates for a general 16-entry symbolic 4x4 matrix W
    al, be, alb, beb = sp.symbols("al be alb beb")
    cb, sb, c, s, phi = sp.symbols("cb sb c s phi", real=True)
    W_sym = sp.Matrix(4, 4, sp.symbols("w0:16"))
    ga_mat = sp.Matrix([[al, -beb], [be, alb]])
    gb_mat = sp.Matrix([[cb, -sb], [sb, cb]])
    rmid_mat = rz(phi) * sp.Matrix([[c, -s], [s, c]])
    Z2_wire = sp.kronecker_product(I2, Z2)
    CZ02 = sp.diag(1, 1, 1, 1, 1, -1, 1, -1)
    for label, CZ_left, Z_left in [("q1=q2=1", CZ01, Z1), ("q1=1, q2=2", CZ02, Z2_wire)]:
        C_r2 = (
            sp.kronecker_product(gb_mat, sp.eye(4))
            * CZ_left
            * sp.kronecker_product(rmid_mat, W_sym)
            * CZ01
            * sp.kronecker_product(ga_mat, sp.eye(4))
        )
        # Right-multiplying (C_r2)_01 = 0 by W^{-1} gives s_b e^{i phi/2} Z_left (beb s I - alb c W Z1 W^{-1})
        #   = c_b e^{-i phi/2} (beb c I + alb s W Z1 W^{-1}); equivalently before multiplying by W^{-1}:
        lhs_mat = C_r2[:4, 4:]
        rhs_mat = (
            sb * sp.exp(I_s * phi / 2) * Z_left * (beb * s * W_sym - alb * c * W_sym * Z1)
            - cb * sp.exp(-I_s * phi / 2) * (beb * c * W_sym + alb * s * W_sym * Z1)
        )
        assert sp.simplify(lhs_mat - rhs_mat) == sp.zeros(4, 4), f"r=2 matrix mismatch ({label})"
    print("  [PASS] r = 2 exact 8x8 matrix factorization for arbitrary 4x4 W (both q1=q2 and q1!=q2)")

    # k_0 = 2 (c = 0) two-parameter diagonal gauge invariance
    psi0, psi1, beta = sp.symbols("psi0 psi1 beta", real=True)
    P_beta = sp.kronecker_product(ry(beta) * Z2 * ry(-beta), I2)
    g_sym = sp.exp(I_s * psi0) * sp.kronecker_product(I2, rz(-2 * psi1))
    assert sp.simplify(g_sym * P_beta - P_beta * g_sym) == sp.zeros(4, 4)
    print("  [PASS] k_0 = 2 (c = 0) two-parameter diagonal gauge commutes with R_y(beta) Z_{q2} R_y(-beta)")


def verify_orbit1_sc_and_reversal():
    print("\n=== [2] Symbolic Check of Orbit 1 (S_C) and Reversal Isometry on SWAP_{12} (+) C_4 ===")
    u, v = sp.symbols("u v", nonzero=True)
    u_inv, v_inv = sp.symbols("u_inv v_inv")

    def conj_uv(M):
        return M.applyfunc(
            lambda expr: expr.replace(I_s, -I_s)
            .subs({u: u_inv, v: v_inv})
            .subs({u_inv: 1 / u, v_inv: 1 / v})
        )

    def dag_uv(M):
        return conj_uv(M.T)

    SWAP2 = sp.Matrix([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]])
    C4 = sp.Matrix([[0, 0, 0, 1], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]])
    YY = sp.kronecker_product(Y2, Y2)
    XX = sp.kronecker_product(X2, X2)
    Z1I2 = sp.kronecker_product(Z2, I2)
    CZ12 = sp.diag(1, 1, 1, -1)
    c8, s8 = sp.cos(sp.pi / 8), sp.sin(sp.pi / 8)
    RY_p4 = sp.Matrix([[c8, -s8], [s8, c8]])
    RY_m4 = sp.Matrix([[c8, s8], [-s8, c8]])

    assert XX * SWAP2.T * XX == SWAP2
    assert XX * C4.T * XX == C4
    print("  [PASS] Reversal isometry (X_1 x X_2) (SWAP_{12} (+) C_4)^T (X_1 x X_2) == SWAP_{12} (+) C_4")

    # Orbit 1 (S_C), Case 2: R(V_1) == -4 across all 8 branches
    n_branches = 0
    for eps in [1, -1]:
        A_mat = sp.Rational(1, 2) * sp.Matrix([[eps, u], [1 / u, eps]])
        B_mat = sp.Rational(1, 2) * v * sp.Matrix([[1, -eps * u], [-eps / u, 1]])
        PR = sp.BlockMatrix([[A_mat, B_mat], [dag_uv(B_mat), -A_mat]]).as_explicit()
        U2 = sp.Matrix([[1, -eps * u], [eps / u, 1]]) / sp.sqrt(2)
        U1 = sp.Matrix([[1, 0], [0, 1 / v]]) * (I2 if eps == 1 else X2) * Z2 * RY_m4
        V0d = sp.simplify(sp.kronecker_product(U1, U2) * CZ12 * sp.kronecker_product(RY_p4, I2))
        assert sp.trigsimp(sp.simplify(V0d * Z1I2 * dag_uv(V0d) - PR)) == sp.zeros(4, 4)
        K = sp.simplify(SWAP2 * PR * C4.T)
        for s_vec in itertools.product([1, -1], repeat=4):
            if sum(s_vec) != 0 or s_vec[0] + s_vec[2] != 0:
                continue
            Dd = sp.diag(*[sp.simplify(2 * s_vec[x] * conj_uv(sp.Matrix([[K[x, x]]]))[0, 0]) for x in range(4)])
            H = sp.simplify(K * Dd)
            if sp.simplify(H - dag_uv(H)) != sp.zeros(4, 4):
                continue
            u_unit_sym = sp.simplify(-H[0, 1] * conj_uv(sp.Matrix([[H[2, 3]]]))[0, 0] * 4)
            assert u_unit_sym == 1
            for w2_s in [sp.Integer(1), sp.Integer(-1)]:
                d_td = sp.diag(1, w2_s, w2_s, 1)
                d_td_inv = sp.diag(1, 1 / w2_s, 1 / w2_s, 1)
                PL = sp.simplify(d_td * H * d_td_inv)
                epsL = int(sp.simplify(2 * PL[0, 0]))
                assert sp.simplify(2 * PL[1, 1] - epsL) == 0
                uL = sp.simplify(2 * PL[0, 1])
                vL = sp.simplify(2 * PL[0, 2])
                U2L = sp.Matrix([[1, -epsL * uL], [epsL / uL, 1]]) / sp.sqrt(2)
                U1L = sp.Matrix([[1, 0], [0, 1 / vL]]) * (I2 if epsL == 1 else X2) * Z2 * RY_m4
                V2 = sp.simplify(sp.kronecker_product(U1L, U2L) * CZ12 * sp.kronecker_product(RY_p4, I2))
                assert sp.trigsimp(sp.simplify(V2 * Z1I2 * dag_uv(V2) - PL)) == sp.zeros(4, 4)
                V1 = sp.trigsimp(sp.simplify(dag_uv(V2) * d_td * SWAP2 * V0d))
                tr_g = sp.trigsimp(sp.simplify(sp.trace(V1.T * YY * V1 * YY)))
                det_V1 = sp.trigsimp(sp.simplify(V1.det()))
                R_sym = sp.trigsimp(sp.simplify((tr_g ** 2) / det_V1))
                assert R_sym == -4
                n_branches += 1
    assert n_branches == 8
    print(f"  [PASS] Orbit 1 (S_C) Case 2: R(V_1) == -4 < 0 on all {n_branches} branches (outside [0, 16])")

    # Orbit 1 (S_C), Case 1: 0 Hermitian branches satisfy H_{00} + H_{22} == 0
    n_c1 = 0
    for eps0 in [1, -1]:
        A_mat = sp.Rational(1, 2) * sp.Matrix([[eps0, u], [1 / u, -eps0]])
        PR = sp.BlockMatrix([[A_mat, v * A_mat], [(1 / v) * A_mat, -A_mat]]).as_explicit()
        K = sp.simplify(SWAP2 * PR * C4.T)
        for s_vec in itertools.product([1, -1], repeat=4):
            if sum(s_vec) != 0 or s_vec[0] + s_vec[2] != 0:
                continue
            Dd = sp.diag(*[sp.simplify(2 * s_vec[x] * conj_uv(sp.Matrix([[K[x, x]]]))[0, 0]) for x in range(4)])
            H = sp.simplify(K * Dd)
            if sp.simplify(H - dag_uv(H)) == sp.zeros(4, 4):
                n_c1 += 1
    assert n_c1 == 0
    print("  [PASS] Orbit 1 (S_C) Case 1: 0 Hermitian branches satisfy H_{00} + H_{22} == 0")


if __name__ == "__main__":
    verify_case2_identities()
    verify_orbit1_sc_and_reversal()
