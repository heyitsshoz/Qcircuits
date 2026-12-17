"""Symbolic SymPy check of the four (2,1,1) and (1,1,2) 6-CNOT multiplexor orbits
on V_perm = SWAP_{12} (+) C_4 (Paper I, Theorem 5 and Appendix D).

In execution order (first gate first), the six layouts in these four orbits are:
- Orbit 0:   ((1,2),(0,1),(1,2),(0,1),(1,2)^2) and its wire-1<->2 mirror
- Orbit 3a:  ((1,2),(0,1),(1,2),(0,2),(1,2)^2)
- Orbit 3b:  ((1,2),(0,2),(1,2),(0,1),(1,2)^2) (conjugated by SWAP_{12} to Orbit 3a on C4_sw)
- Orbits 4,5: time reversals ((1,2)^2,(0,q_1),(1,2),(0,q_2),(1,2)) (equivalent by transpose
  and conjugation by X_1 x X_2, which fixes SWAP_{12} (+) C_4 and maps right to left diagonals)

Checks symbolically across the entire exhaustive solution set of P_R in I_1 and
H = SWAP_{12} P_R M_1^T D_delta in Gr(2,4):
  1. General (r, s, u, v) family with 3 r^2 + s^2 = 1 (r > 0, s > 0, cos(alpha) != 0):
     ||tr_1(P_mid)||_F^2 = 3/D = 3/2 + 3(r + sigma s)^2 / (2D) >= 3/2,
     ||tr_2(P_mid)||_F^2 = (1 + 4r^2 - 4 sigma r s)/D = 1/2 + (3r - sigma s)^2 / (2D) >= 1/2,
     where D = 1 + 2r^2 - 2 sigma r s = 2 - (r + sigma s)^2 = 2/3 + (3r - sigma s)^2/3 in [2/3, 2].
  2. Degenerate Case 1 slice (r = s = 1/2, eps0 = -eps1, cos(alpha) = 0, full S^1 stabilizer w):
     ||tr_1(P_mid)||_F^2 = 3/2 + 6 t^2 / (1 + t^2)^2 >= 3/2,
     ||tr_2(P_mid)||_F^2 = 1 + (1 - t^2)^2 / (2(1 + t^2)^2) >= 1, and 3/2 at w = -1.
  3. Boundary endpoints (r = 0, s = 1) giving (3, 1), and (r = 1/sqrt(3), s = 0) giving (9/5, 7/5).
"""
import itertools
import sympy as sp

I_s = sp.I
r, s, t = sp.symbols("r s t", real=True)
r_pos, s_pos, nw = sp.symbols("r_pos s_pos nw", positive=True)
u, v, d0, b0 = sp.symbols("u v d0 b0", nonzero=True)
u_inv, v_inv, d0_inv, b0_inv = sp.symbols("u_inv v_inv d0_inv b0_inv")

I2 = sp.eye(2)
X = sp.Matrix([[0, 1], [1, 0]])
Z = sp.Matrix([[1, 0], [0, -1]])
H2 = sp.Matrix([[1, 1], [1, -1]]) / sp.sqrt(2)
CZ12 = sp.diag(1, 1, 1, -1)
Z1I2 = sp.kronecker_product(Z, I2)
SWAP2 = sp.Matrix([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]])
C4 = sp.Matrix([[0, 0, 0, 1], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]])
C4_sw = SWAP2 * C4 * SWAP2

c8 = sp.cos(sp.pi / 8)
s8 = sp.sin(sp.pi / 8)
RY_p4 = sp.Matrix([[c8, -s8], [s8, c8]])
RY_m4 = sp.Matrix([[c8, s8], [-s8, c8]])
RY_p2 = sp.Matrix([[1, -1], [1, 1]]) / sp.sqrt(2)


def conj_torus(M):
    return M.applyfunc(
        lambda expr: expr.replace(I_s, -I_s)
        .subs({u: u_inv, v: v_inv, d0: d0_inv, b0: b0_inv})
        .subs({u_inv: 1 / u, v_inv: 1 / v, d0_inv: 1 / d0, b0_inv: 1 / b0})
    )


def dag_torus(M):
    return conj_torus(M.T)


def tr1_mat(P):
    return P[:2, :2] + P[2:, 2:]


def tr2_mat(P):
    return sp.Matrix([
        [P[0, 0] + P[1, 1], P[0, 2] + P[1, 3]],
        [P[2, 0] + P[3, 1], P[2, 2] + P[3, 3]],
    ])


def frob_sq(M, subs_dict=None):
    Md = dag_torus(M)
    acc = sum(M[i, j] * Md[j, i] for i in range(M.rows) for j in range(M.cols))
    if subs_dict:
        acc = sp.expand(acc).subs(subs_dict)
    return sp.factor(sp.together(sp.trigsimp(sp.simplify(acc))))


def verify_sos_identities():
    print("=== [1] Polynomial Sum-of-Squares Lower Bounds (3 r^2 + s^2 = 1) ===")
    r_t = 2 * t / (3 + t ** 2)
    s_t = (3 - t ** 2) / (3 + t ** 2)
    assert sp.simplify(3 * r_t ** 2 + s_t ** 2 - 1) == 0
    for sig in (1, -1):
        D = 1 + 2 * r ** 2 - 2 * sig * r * s
        N1 = sp.Integer(3)
        N2 = 1 + 4 * r ** 2 - 4 * sig * r * s
        assert sp.simplify((2 - D - (r + sig * s) ** 2).subs({r: r_t, s: s_t})) == 0
        assert sp.simplify((D - sp.Rational(2, 3) - sp.Rational(1, 3) * (3 * r - sig * s) ** 2).subs({r: r_t, s: s_t})) == 0
        assert sp.simplify((N1 / D - sp.Rational(3, 2) - sp.Rational(3, 2) * (r + sig * s) ** 2 / D).subs({r: r_t, s: s_t})) == 0
        assert sp.simplify((N2 / D - sp.Rational(1, 2) - sp.Rational(1, 2) * (3 * r - sig * s) ** 2 / D).subs({r: r_t, s: s_t})) == 0
        print(f"  [PASS] sigma={sig:+d}: D in [2/3, 2], ||tr_1||_F^2 >= 3/2, ||tr_2||_F^2 >= 1/2")


def verify_general_rs_family(label, M1_perm, swapped=False):
    print(f"\n=== [2] Complete (r, s, u, v) Family on {label} ===")
    for eps0, eps1 in itertools.product((1, -1), repeat=2):
        sig = eps0 * eps1
        if not swapped:
            A_s = sp.Matrix([[eps0 * r_pos, r_pos * u], [r_pos / u, eps1 * s_pos]])
            B_s = v * sp.Matrix([[-eps1 * s_pos, r_pos * u], [r_pos / u, -eps0 * r_pos]])
            d_diff = (eps0 * r_pos - eps1 * s_pos) / 2
        else:
            A_s = sp.Matrix([[eps0 * s_pos, r_pos * u], [r_pos / u, eps1 * r_pos]])
            B_s = v * sp.Matrix([[-eps1 * r_pos, r_pos * u], [r_pos / u, -eps0 * s_pos]])
            d_diff = (eps0 * s_pos - eps1 * r_pos) / 2

        PR = sp.BlockMatrix([[A_s, B_s], [dag_torus(B_s), -A_s]]).as_explicit()
        assert sp.simplify((PR * PR - sp.eye(4)).subs({s_pos ** 2: 1 - 3 * r_pos ** 2})) == sp.zeros(4, 4)
        assert tr1_mat(PR) == sp.zeros(2, 2)

        K = sp.simplify(SWAP2 * PR * M1_perm.T)
        Dv = sp.Matrix([[1, 0], [0, 1 / v]])
        U1_base = Dv * RY_m4
        nw_sq = sp.expand(d_diff ** 2 + r_pos ** 2)
        W2 = sp.Matrix([[d_diff, r_pos * u], [r_pos / u, -d_diff]]) / nw
        CZ_W2 = sp.BlockMatrix([[I2, sp.zeros(2, 2)], [sp.zeros(2, 2), W2]]).as_explicit()

        # Verify PR decomposition matches U1_base and W2:
        # 1/2 tr_2(PR) = cos(alpha) (U1_base Z U1_base^dag), remainder = sin(alpha) (U1_base X U1_base^dag) x W2.
        tr2_half = sp.simplify(tr2_mat(PR) / 2)
        e1_op = sp.trigsimp(sp.simplify(U1_base * Z * dag_torus(U1_base)))
        f1_op = sp.trigsimp(sp.simplify(U1_base * X * dag_torus(U1_base)))
        cos_a = (eps0 * r_pos + eps1 * s_pos) / sp.sqrt(2) if not swapped else (eps0 * s_pos + eps1 * r_pos) / sp.sqrt(2)
        assert sp.trigsimp(sp.simplify(tr2_half - cos_a * e1_op)) == sp.zeros(2, 2)
        rem = sp.simplify(PR - sp.kronecker_product(tr2_half, I2))
        assert sp.trigsimp(sp.simplify(rem - sp.sqrt(2) * nw * sp.kronecker_product(f1_op, W2))) == sp.zeros(4, 4)

        D_exp = 1 + 2 * r_pos ** 2 - 2 * sig * r_pos * s_pos
        n1_exp = (sp.Rational(3) / D_exp).subs({s_pos: sp.sqrt(1 - 3 * r_pos ** 2)})
        n2_exp = ((1 + 4 * r_pos ** 2 - 4 * sig * r_pos * s_pos) / D_exp).subs({s_pos: sp.sqrt(1 - 3 * r_pos ** 2)})

        # Enumerate all trace-zero Hermitian D_delta solutions (s0, s1)
        valid_H = 0
        for s_vec in itertools.product((1, -1), repeat=4):
            if not swapped:
                if s_vec[0] + s_vec[3] != 0 or s_vec[1] + s_vec[2] != 0:
                    continue
                Dd = sp.diag(s_vec[0] / (u * v), s_vec[1] * (-eps1 * v), s_vec[2] * eps1, s_vec[3] * (-u))
            else:
                if s_vec[0] + s_vec[2] != 0 or s_vec[1] + s_vec[3] != 0:
                    continue
                Dd = sp.diag(s_vec[0] / (u * v), s_vec[1] * (-eps0), s_vec[2] * u, s_vec[3] * (-eps0 * v))
            H = sp.simplify(K * Dd)
            if sp.simplify(H - dag_torus(H)) != sp.zeros(4, 4):
                continue
            valid_H += 1
            Q = SWAP2 * H * SWAP2
            for flip in (1, -1):
                U1 = U1_base if flip == 1 else (U1_base * X)
                M_core = CZ_W2 * sp.kronecker_product(dag_torus(U1), I2) * Q * sp.kronecker_product(U1, I2) * CZ_W2
                subs_d = {nw ** 2: nw_sq, s_pos ** 2: 1 - 3 * r_pos ** 2}
                n1 = frob_sq(tr1_mat(M_core), {nw ** 2: nw_sq}).subs({s_pos ** 2: 1 - 3 * r_pos ** 2})
                n2 = frob_sq(tr2_mat(M_core), {nw ** 2: nw_sq}).subs({s_pos ** 2: 1 - 3 * r_pos ** 2})
                assert sp.simplify(n1 - n1_exp) == 0, f"n1 mismatch: {n1} vs {n1_exp}"
                assert sp.simplify(n2 - n2_exp) == 0, f"n2 mismatch: {n2} vs {n2_exp}"
        assert valid_H == 2
        print(f"  [PASS] eps0={eps0:+d}, eps1={eps1:+d} ({valid_H} H branches): ||tr_1||^2 = 3/D, ||tr_2||^2 = (1+4r^2-4*sig*r*s)/D")


def build_U2_W2(u_sym, eps0_val):
    Du = sp.Matrix([[1, 0], [0, (1 if eps0_val == 1 else -1) / u_sym]])
    return Du * RY_p4 if eps0_val == 1 else Du * RY_p4 * X


def build_V0dag_Case1(u_sym, v_sym, eps0_val, w_sym, eta_val):
    U2_base = build_U2_W2(u_sym, eps0_val)
    U2 = U2_base if eta_val == 1 else (U2_base * X)
    U1_0 = build_U2_W2(v_sym, 1) * H2
    rot_X = H2 * sp.Matrix([[1, 0], [0, w_sym]]) * H2
    flip_X = I2 if eta_val == 1 else Z
    U1 = U1_0 * flip_X * rot_X
    return sp.simplify(sp.kronecker_product(U1, U2) * CZ12 * sp.kronecker_product(RY_p2, I2))


def verify_case1_s1(label, M1_perm):
    print(f"\n=== [3] Degenerate Case 1 Slice (r = s = 1/2, cos(alpha) = 0, full S^1) on {label} ===")
    w_t = (1 - t ** 2 + 2 * I_s * t) / (1 + t ** 2)
    for eps0 in (1, -1):
        A_mat = sp.Rational(1, 2) * sp.Matrix([[eps0, u], [1 / u, -eps0]])
        B_mat = v * A_mat
        PR = sp.BlockMatrix([[A_mat, B_mat], [dag_torus(B_mat), -A_mat]]).as_explicit()
        K = sp.simplify(SWAP2 * PR * M1_perm.T)
        valid_H = 0
        for s_vec in itertools.product((1, -1), repeat=4):
            if sum(s_vec) != 0:
                continue
            Dd = sp.diag(*[sp.simplify(2 * s_vec[x] * conj_torus(sp.Matrix([[K[x, x]]]))[0, 0]) for x in range(4)])
            H = sp.simplify(K * Dd)
            if sp.simplify(H - dag_torus(H)) != sp.zeros(4, 4):
                continue
            valid_H += 1
            Q = SWAP2 * H * SWAP2
            for eta in (1, -1):
                for w_val, is_t in ((w_t, True), (sp.Integer(-1), False)):
                    V0d = build_V0dag_Case1(u, v, eps0, w_val, eta)
                    assert sp.trigsimp(sp.simplify(V0d * Z1I2 * dag_torus(V0d) - PR)) == sp.zeros(4, 4)
                    P_mid = sp.trigsimp(sp.simplify(dag_torus(V0d) * Q * V0d))
                    n1 = frob_sq(tr1_mat(P_mid))
                    n2 = frob_sq(tr2_mat(P_mid))
                    if is_t:
                        assert sp.simplify(n1 - sp.Rational(3, 2) - 6 * t ** 2 / (1 + t ** 2) ** 2) == 0
                        assert sp.simplify(n2 - 1 - (1 - t ** 2) ** 2 / (2 * (1 + t ** 2) ** 2)) == 0
                    else:
                        assert n1 == sp.Rational(3, 2) and n2 == sp.Rational(3, 2)
        assert valid_H == 2
        print(f"  [PASS] eps0={eps0:+d} ({valid_H} H branches, both eta, full S^1): ||tr_1||^2 >= 3/2, ||tr_2||^2 >= 1")


def verify_endpoints():
    print("\n=== [4] Boundary Endpoints (r = 0, s = 1) and (r = 1/sqrt(3), s = 0) ===")
    # 4a. r = 0, s = 1 on C4
    for eps1 in (1, -1):
        PR = sp.Matrix([[0, 0, b0, 0], [0, eps1, 0, 0], [1 / b0, 0, 0, 0], [0, 0, 0, -eps1]])
        Db = sp.Matrix([[1, 0], [0, 1 / b0]])
        U1 = Db * (X if eps1 == 1 else I2) * H2 * RY_m4
        V0d = sp.simplify(sp.kronecker_product(U1, I2) * CZ12 * sp.kronecker_product(RY_p4, I2))
        assert sp.trigsimp(sp.simplify(V0d * Z1I2 * dag_torus(V0d) - PR)) == sp.zeros(4, 4)
        K = SWAP2 * PR * C4.T
        for s1 in (1, -1):
            Dd = sp.diag(d0, s1 * b0, -s1 * eps1, -eps1 / (b0 * d0))
            H = sp.simplify(K * Dd)
            assert sp.simplify(H - dag_torus(H)) == sp.zeros(4, 4) and sp.simplify(H.trace()) == 0
            P_mid = sp.trigsimp(sp.simplify(dag_torus(V0d) * (SWAP2 * H * SWAP2) * V0d))
            assert frob_sq(tr1_mat(P_mid)) == 3 and frob_sq(tr2_mat(P_mid)) == 1
    print("  [PASS] C4 endpoint (r = 0, s = 1): ||tr_1||^2 = 3, ||tr_2||^2 = 1 for all (b0, d0) in T^2")

    # 4b. r = 0, s = 1 on C4_sw
    for eps0 in (1, -1):
        PR = sp.Matrix([[eps0, 0, 0, 0], [0, 0, 0, b0], [0, 0, -eps0, 0], [0, 1 / b0, 0, 0]])
        Db = sp.Matrix([[1, 0], [0, 1 / b0]])
        U1 = Db * (I2 if eps0 == 1 else X) * Z * RY_m4
        V0d = sp.simplify(sp.kronecker_product(U1, I2) * CZ12 * sp.kronecker_product(RY_p4, I2))
        assert sp.trigsimp(sp.simplify(V0d * Z1I2 * dag_torus(V0d) - PR)) == sp.zeros(4, 4)
        K = SWAP2 * PR * C4_sw.T
        for s1 in (1, -1):
            Dd = sp.diag(d0, -s1 * eps0, eps0 / (b0 * d0), -s1 * b0)
            H = sp.simplify(K * Dd)
            assert sp.simplify(H - dag_torus(H)) == sp.zeros(4, 4) and sp.simplify(H.trace()) == 0
            P_mid = sp.trigsimp(sp.simplify(dag_torus(V0d) * (SWAP2 * H * SWAP2) * V0d))
            assert frob_sq(tr1_mat(P_mid)) == 3 and frob_sq(tr2_mat(P_mid)) == 1
    print("  [PASS] C4_sw endpoint (r = 0, s = 1): ||tr_1||^2 = 3, ||tr_2||^2 = 1 for all (b0, d0) in T^2")

    # 4c. r = 1/sqrt(3), s = 0 on C4 and C4_sw (off-diagonal Hermiticity still fixes all D_delta phases)
    r0 = 1 / sp.sqrt(3)
    Dv = sp.Matrix([[1, 0], [0, 1 / v]])
    U1 = Dv * RY_m4
    for name, M1, swapped in (("C4", C4, False), ("C4_sw", C4_sw, True)):
        for eps in (1, -1):
            if not swapped:
                A = sp.Matrix([[eps * r0, r0 * u], [r0 / u, 0]])
                B = v * sp.Matrix([[0, r0 * u], [r0 / u, -eps * r0]])
                W2 = sp.Matrix([[eps / sp.Integer(2), u], [1 / u, -eps / sp.Integer(2)]]) / (sp.sqrt(5) / 2)
            else:
                A = sp.Matrix([[0, r0 * u], [r0 / u, eps * r0]])
                B = v * sp.Matrix([[-eps * r0, r0 * u], [r0 / u, 0]])
                W2 = sp.Matrix([[-eps / sp.Integer(2), u], [1 / u, eps / sp.Integer(2)]]) / (sp.sqrt(5) / 2)
            PR = sp.BlockMatrix([[A, B], [dag_torus(B), -A]]).as_explicit()
            assert sp.simplify(PR * PR - sp.eye(4)) == sp.zeros(4, 4)
            K = sp.simplify(SWAP2 * PR * M1.T)
            CZ_W2 = sp.BlockMatrix([[I2, sp.zeros(2, 2)], [sp.zeros(2, 2), W2]]).as_explicit()
            for s0 in (1, -1):
                d0v = s0 / (u * v)
                if not swapped:
                    d3v = s0 * u
                    d1v = sp.simplify(conj_torus(sp.Matrix([[K[1, 0] * d0v]]))[0, 0] / K[0, 1])
                    d2v = sp.simplify(conj_torus(sp.Matrix([[K[2, 0] * d0v]]))[0, 0] / K[0, 2])
                else:
                    d2v = -s0 * u
                    d1v = sp.simplify(conj_torus(sp.Matrix([[K[1, 0] * d0v]]))[0, 0] / K[0, 1])
                    d3v = sp.simplify(conj_torus(sp.Matrix([[K[3, 0] * d0v]]))[0, 0] / K[0, 3])
                H = sp.simplify(K * sp.diag(d0v, d1v, d2v, d3v))
                assert sp.simplify(H - dag_torus(H)) == sp.zeros(4, 4) and sp.simplify(H.trace()) == 0
                Q = SWAP2 * H * SWAP2
                Mc = CZ_W2 * sp.kronecker_product(dag_torus(U1), I2) * Q * sp.kronecker_product(U1, I2) * CZ_W2
                assert frob_sq(tr1_mat(Mc)) == sp.Rational(9, 5)
                assert frob_sq(tr2_mat(Mc)) == sp.Rational(7, 5)
        print(f"  [PASS] {name} endpoint (r = 1/sqrt(3), s = 0): ||tr_1||^2 = 9/5, ||tr_2||^2 = 7/5")


if __name__ == "__main__":
    verify_sos_identities()
    verify_general_rs_family("Orbits 0 & 3a (C_4)", C4, swapped=False)
    verify_general_rs_family("Orbit 3b (SWAP * C_4 * SWAP)", C4_sw, swapped=True)
    verify_case1_s1("Orbits 0 & 3a (C_4)", C4)
    verify_case1_s1("Orbit 3b (SWAP * C_4 * SWAP)", C4_sw)
    verify_endpoints()
    print("\nALL FIVE-ORBIT SYMBOLIC CHECKS PASSED (||tr_1||_F^2 >= 3/2, ||tr_2||_F^2 >= 1/2).")
