"""Symbolic SymPy check of the rational witness V_{*,mux} (Paper I, Theorem 5 / Paper II, Theorem 7(ii)).

Checks over Q(i) without floating-point arithmetic:
1. Unitarity of M_{1,*}^{(C)} and M_{1,*}^{(D)} = SWAP_{12} M_{1,*}^{(C)} built via
   Cayley transform from 20 A_* = A_r + i A_i, and entry-by-entry equality with the
   integer table M1C_R, M1C_I (denominator D = 666,317,427) in prove_sd_wall_bnb.c.
2. Positivity of all four leading principal minors of
      S_* = (3/4) I_4 - (M_{1,*}^{(C)} - DCNOT)^dag (M_{1,*}^{(C)} - DCNOT),
   showing ||M_{1,*}^{(C)} - DCNOT||_op < sqrt(3)/2 (which excludes non-block circuits on S_D).
3. Characteristic polynomial of e^{i*phi} SWAP_{12} D_L C_4 over Q[d_0, d_1, d_2, d_3],
   factoring as (lambda - d_2)(lambda^3 - d_0 d_1 d_3) (excluding non-block circuits on the other orbits).
"""
import sympy as sp

I_s = sp.I

# 1. Sparse Cayley generator 20 * A_* = A_r + i * A_i (A_*^dag = -A_*)
A_r = sp.Matrix([
    [ 0,  2, -2,  0],
    [-2,  0,  4,  1],
    [ 2, -4,  0, -1],
    [ 0, -1,  1,  0],
])
A_i = sp.Matrix([
    [0,  0,  0, 0],
    [0,  0, -4, 2],
    [0, -4,  0, 1],
    [0,  2,  1, 0],
])
A_star = (A_r + I_s * A_i) / sp.Integer(20)
assert A_star.H == -A_star, "A_* must be skew-Hermitian"

SWAP12 = sp.Matrix([
    [1, 0, 0, 0],
    [0, 0, 1, 0],
    [0, 1, 0, 0],
    [0, 0, 0, 1],
])
CNOT12 = sp.Matrix([
    [1, 0, 0, 0],
    [0, 1, 0, 0],
    [0, 0, 0, 1],
    [0, 0, 1, 0],
])
DCNOT = CNOT12 * SWAP12
I4 = sp.eye(4)

print("=== [1] Constructing Exact Gaussian-Rational Witness M_{1,*}^{(C)} & M_{1,*}^{(D)} ===")
Cayley = (I4 - A_star) * (I4 + A_star).inv()
M1_C = sp.simplify(Cayley * DCNOT)
M1_D = sp.simplify(SWAP12 * M1_C)

assert sp.simplify(M1_C * M1_C.H) == I4, "M1_C unitarity failed"
assert sp.simplify(M1_D * M1_D.H) == I4, "M1_D unitarity failed"
print("  [PASS] M_{1,*}^{(C)} and M_{1,*}^{(D)} unitary over Q(i)")

# Verify entry-by-entry match with the integer table in prove_sd_wall_bnb.c.
D_INT = sp.Integer(666317427)
M1C_R_TABLE = sp.Matrix([
    [ 642178773,   13114640,  -96396580,  144989960],
    [ 144095780,  -59090400,  543806173, -230834200],
    [ -97290760,   72056000,  246157800,  552747973],
    [  10794160,  645172173,   60389600,  -47552000],
])
M1C_I_TABLE = sp.Matrix([
    [   4639520,      70400,   22433820,  -23961380],
    [ -23966180,  -97487560,    6496000,  246157800],
    [  22429020,  -96783560,  230834200,    6544000],
    [ -11864800,    2271040, -144537160,  -25889160],
])
assert sp.simplify(D_INT * M1_C - (M1C_R_TABLE + I_s * M1C_I_TABLE)) == sp.zeros(4, 4), "C integer table mismatch"
print(f"  [PASS] 64-bit integer numerator table matches with denominator D = {D_INT}")

# 2. Sylvester positivity check for ||M_{1,*}^{(C)} - DCNOT||_op < sqrt(3)/2
print("\n=== [2] Rational Sylvester Check for Non-Block Exclusion on S_D ===")
Delta_M = M1_C - DCNOT
S_mat = sp.Rational(3, 4) * I4 - sp.simplify(Delta_M.H * Delta_M)
assert S_mat.H == S_mat, "S_mat must be Hermitian"

expected_minors = [
    sp.Rational(601947683, 888423236),
    sp.Rational(1647307321, 3553692944),
    sp.Rational(2371267227, 14214771776),
    sp.Rational(3487009249, 56859087104),
]
for k in range(1, 5):
    mk = sp.simplify(S_mat[:k, :k].det())
    assert mk.is_rational and mk > 0, f"Minor {k} not positive rational: {mk}"
    assert mk == expected_minors[k - 1], f"Minor {k} mismatch: got {mk}, expected {expected_minors[k-1]}"
    print(f"  [PASS] Leading principal minor Delta_{k} = {mk}  (~ {float(mk):.6f} > 0)")

print("  [PASS] (3/4) I_4 - (M_{1,*}^{(C)} - DCNOT)^H (M_{1,*}^{(C)} - DCNOT) > 0 by Sylvester's criterion")
print("         ||M_{1,*}^{(C)} - DCNOT||_op < sqrt(3)/2, so |spec(e^{i*phi} D_L M_{1,*}^{(C)})| >= 3 for all D_L in T_2")

# 3. Characteristic polynomial for SWAP_{12} (+) C_4
print("\n=== [3] Monomial 3-Cycle Spectrum Check for SWAP_{12} (+) C_4 ===")
C4 = sp.Matrix([
    [0, 0, 0, 1],
    [1, 0, 0, 0],
    [0, 1, 0, 0],
    [0, 0, 1, 0],
])
d0, d1, d2, d3, lam = sp.symbols('d0 d1 d2 d3 lam')
DL_sym = sp.diag(d0, d1, d2, d3)
char_dcnot = sp.factor(sp.det(lam * I4 - DL_sym * DCNOT))
expected_dcnot = (lam - d0) * (lam**3 - d1 * d2 * d3)
assert sp.expand(char_dcnot - expected_dcnot) == 0, f"Unexpected DCNOT charpoly: {char_dcnot}"
print(f"  [PASS] det(lambda I_4 - D_L DCNOT) = {char_dcnot}")
W_mon = SWAP12 * DL_sym * C4
char_poly = sp.factor(sp.det(lam * I4 - W_mon))
expected_poly = (lam - d2) * (lam**3 - d0 * d1 * d3)
assert sp.expand(char_poly - expected_poly) == 0, f"Unexpected charpoly: {char_poly}"
print(f"  [PASS] det(lambda I_4 - SWAP_12 D_L C_4) = {char_poly}")
print("         Three distinct cube roots (separated by sqrt(3)) for all (d0, d1, d2, d3) in (S^1)^4.")
