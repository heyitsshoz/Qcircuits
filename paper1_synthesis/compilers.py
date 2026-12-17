#!/usr/bin/env python3
"""
Fixed-skeleton quantum unitary compilers for Paper I (n = 3, 4, 5).

Unified Fixed-Skeleton Compiler Suite (20 Fixed-Skeleton Modes):
  - Self-contained (`numpy` and `scipy` ONLY; zero project imports).
  - Clean under `python3 -B -W error` (zero warnings, zero overflow/underflow even at n=5, N_8=6435).
  - Every compiler `compile_fixed_skeleton(U, n, mode)` returns `(gates, delta_vec)` in execution order
    (`gates[0]` acts first on ket `|psi>`, `gates[-1]` acts last: `C = G_{L-1} ... G_1 G_0`), where:
      * Every `gates` entry is strictly `("U1", wire, U2_2x2)` or `("CNOT", ctrl, targ)`.
      * The extracted CNOT tuple `tuple((c, t) for (k, c, t) in gates if k == "CNOT")` matches the
        pre-declared skeleton `DECLARED_SKELETON[(n, mode)]` across all target unitaries `U`.
      * In Exact modes (and `SO8_real_13`), `delta_vec = np.ones(2**n)` and `||C - U||_F < 1e-11`.
      * In Pure-Left-D modes, `|delta_vec| == 1` (`P = I_{2^n}`) and `||diag(delta_vec) @ C - U||_F < 1e-11`.
      * In `(3, "Gr48_9")` right-coset Grassmannian mode `Gr(4,8) = (U(4)(+)U(4)) \\ U(8)`, `delta_vec`
        is `np.ones(8)` and `U @ C^H` is block-diagonal `L_0 (+) L_1` in `U(4) (+) U(4)` (`9` CNOTs).

Implemented Fixed-Skeleton Modes (20 total):
  - (3, "SO8_real_13")       : 13 CNOTs + 28 strictly-real R_Y gates (0 H, 0 Z, 0 complex), closed-form
  - (3, "Mux_PureD_7")       :  7 CNOTs Pure Left-D (P = I_8) on U(4)(+)U(4), closed-form (0 optimization)
  - (3, "Mux_Exact_8")       :  8 CNOTs Strict Exact (Delta = P = I_8) on U(4)(+)U(4), closed-form (0 opt)
  - (3, "Gr48_9")            :  9 CNOTs into Gr(4,8) = (U(4)(+)U(4))\\U(8), closed-form (0 optimization)
  - (3, "PureD_16")          : 16 CNOTs Pure Left-D (P = I_8), closed-form (0 optimization)
  - (3, "Exact_17_zopt")     : 17 CNOTs Strict Exact (Delta = P = I_8), 9+8 Gr(4,8)+Mux_Exact_8 (0 opt)
  - (3, "Exact_18_1sided")   : 18 CNOTs Strict Exact (Delta = P = I_8), closed-form (0 optimization)
  - (3, "Exact_17_2sided")   : 17 CNOTs Strict Exact (Delta = P = I_8), 2-sided QZ + Lemma E2 handler
  - (4, "PureD_84")          : 84 CNOTs Pure Left-D (P = I_16), closed-form (0 optimization)
  - (4, "Exact_86_zopt")     : 86 CNOTs Strict Exact (Delta = P = I_16), all-level closed-form (0 opt)
  - (4, "Exact_86_1sided")   : 86 CNOTs Strict Exact (Delta = P = I_16), 1-sided 4Q QZ + 3Q Exact_17_2sided
  - (4, "Exact_87_all1sided"): 87 CNOTs Strict Exact (Delta = P = I_16), all-level 1-sided QZ (0 opt)
  - (4, "Exact_85_2sided")   : 85 CNOTs Strict Exact (Delta = P = I_16), 2-sided 4Q QZ + Lemma E2 handler
  - (4, "GenMux_PureD_82")   : 82 CNOTs Pure Left-D generalized 4Q multiplexors (all 5 Halmos strata)
  - (4, "GenMux_Exact_83")   : 83 CNOTs Strict Exact generalized 4Q multiplexors (all 5 Halmos strata)
  - (5, "PureD_380")         : 380 CNOTs Pure Left-D (P = I_32), closed-form (0 optimization)
  - (5, "Exact_383_zopt")    : 383 CNOTs Strict Exact (Delta = P = I_32), all-level closed-form (0 opt!)
  - (5, "Exact_382_1sided")  : 382 CNOTs Strict Exact (Delta = P = I_32), 1-sided 5Q QZ + 4Q Exact_85_2sided
  - (5, "Exact_384_all1sided"): 384 CNOTs Strict Exact (Delta = P = I_32), all-level 1-sided QZ (0 opt)
  - (5, "Exact_381")         : 381 CNOTs Strict Exact (Delta = P = I_32), 2-sided 5Q QZ + Lemma E2 handler
"""

import itertools
import math
import numpy as np
from scipy.linalg import cossin, eigh, qz, schur, svd
from scipy.optimize import least_squares, linear_sum_assignment

# ============================================================================
# 1. Elementary Single-Qubit Matrices & Wire Remapping
# ============================================================================

I2 = np.eye(2, dtype=complex)
X2 = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
Y2 = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=complex)
Z2 = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)
H2 = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=complex) / math.sqrt(2.0)
S2 = np.array([[1.0, 0.0], [0.0, 1.0j]], dtype=complex)

B_MAGIC = np.array([
    [1.0, 0.0,  0.0,  1.0j],
    [0.0, 1.0j, 1.0,  0.0],
    [0.0, 1.0j, -1.0, 0.0],
    [1.0, 0.0,  0.0, -1.0j],
], dtype=complex) / math.sqrt(2.0)


def rx_2x2(theta: float) -> np.ndarray:
    half = 0.5 * float(theta)
    c, s = math.cos(half), math.sin(half)
    return np.array([[c, -1.0j * s], [-1.0j * s, c]], dtype=complex)


def ry_2x2(theta: float) -> np.ndarray:
    half = 0.5 * float(theta)
    c, s = math.cos(half), math.sin(half)
    return np.array([[c, -s], [s, c]], dtype=complex)


def ry_real_2x2(theta: float) -> np.ndarray:
    """Strictly real float64 SO(2) matrix R_Y(theta) (zero complex entries)."""
    half = 0.5 * float(theta)
    c, s = math.cos(half), math.sin(half)
    return np.array([[c, -s], [s, c]], dtype=np.float64)


def rz_2x2(theta: float) -> np.ndarray:
    half = 0.5 * float(theta)
    c, s = math.cos(half), math.sin(half)
    return np.array([[c - 1.0j * s, 0.0], [0.0, c + 1.0j * s]], dtype=complex)


def su2_from_first_row(w0: complex, w1: complex) -> np.ndarray:
    nrm = math.hypot(abs(w0), abs(w1))
    if nrm < 1e-15:
        return I2.copy()
    a, b = w0 / nrm, w1 / nrm
    return np.array([[a, b], [-np.conj(b), np.conj(a)]], dtype=complex)


def su2_from_first_col(v0: complex, v1: complex) -> np.ndarray:
    nrm = math.hypot(abs(v0), abs(v1))
    if nrm < 1e-15:
        return I2.copy()
    a, b = v0 / nrm, v1 / nrm
    return np.array([[a, -np.conj(b)], [b, np.conj(a)]], dtype=complex)


def shift_wires(gates: list, offset: int) -> list:
    out = []
    for g in gates:
        if g[0] == "U1":
            out.append(("U1", g[1] + offset, g[2]))
        else:
            out.append(("CNOT", g[1] + offset, g[2] + offset))
    return out


# ============================================================================
# 2. Lemma E3: Punctured-Hypercube BRGC Gray Paths & Combinatorial Skeletons
# ============================================================================

def brgc_tuples(M: int) -> list:
    """Standard M-bit Binary-Reflected Gray Code from (0,...,0) to e_1 = (1,0,...,0) (MSB at index 0)."""
    out = []
    for k in range(1 << M):
        g = k ^ (k >> 1)
        out.append(tuple((g >> (M - 1 - b)) & 1 for b in range(M)))
    return out


def ham_path_adjacent_tuples(M: int, u: tuple, v: tuple) -> list:
    """Hamiltonian path on Q_M = {0,1}^M between adjacent vertices u and v (differing in 1 bit)."""
    diffs = [idx for idx in range(M) if u[idx] != v[idx]]
    assert len(diffs) == 1
    r = diffs[0]
    base = brgc_tuples(M)  # starts at 0^M, ends at (1, 0, ..., 0)
    path = []
    for g in base:
        gl = list(g)
        gl[0], gl[r] = gl[r], gl[0]
        path.append(tuple(u[i] ^ gl[i] for i in range(M)))
    assert path[0] == u and path[-1] == v
    return path


def punctured_open_gray_walk(N: int) -> list:
    """
    Lemma E3(1): Explicit inductive (2^N - 2)-step open Gray walk on Q_N \\ {e_2} (N = n - 1 >= 2)
    starting at p_0 = (0, 0, ..., 0), omitting strictly e_2 = (0, 1, 0, ..., 0), and terminating at
    weight-2 vertex p_{2^N - 2} = e_1 (+) e_2 = (1, 1, 0, ..., 0).
    """
    assert N >= 2
    if N == 2:
        return [(0, 0), (1, 0), (1, 1)]
    prev = punctured_open_gray_walk(N - 1)
    q_penult, q_last = prev[-2], prev[-1]
    top_facet = ham_path_adjacent_tuples(N - 1, q_penult, q_last)
    path = (
        [q + (0,) for q in prev[:-1]]
        + [h + (1,) for h in top_facet]
        + [q_last + (0,)]
    )
    e2 = tuple(1 if i == 1 else 0 for i in range(N))
    assert len(path) == (1 << N) - 1 and len(set(path)) == (1 << N) - 1 and e2 not in path
    assert path[0] == (0,) * N and path[-1] == (1, 1) + (0,) * (N - 2)
    return path


def punctured_right_cnot_wires(N: int, offset: int = 0) -> tuple:
    """Execution-order CNOTs for right punctured gadget E_R (traversing p_0 -> ... -> p_{2^N-2}).
    E_R = Rz(p_L) CNOT_{j_L->0} ... CNOT_{j_1->0} Rz(p_0), so execution order is j_1, ..., j_L."""
    walk = punctured_open_gray_walk(N)
    cnots = []
    for r in range(1, len(walk)):
        j = next(b + 1 for b in range(N) if walk[r][b] != walk[r - 1][b])
        cnots.append((offset + j, offset))
    return tuple(cnots)


def punctured_left_cnot_wires(N: int, offset: int = 0) -> tuple:
    """Execution-order CNOTs for left punctured gadget E_L (reverse of E_R: j_L, ..., j_1)."""
    return tuple(reversed(punctured_right_cnot_wires(N, offset)))


def standard_open_left_cnot_wires(N: int, offset: int = 0) -> tuple:
    """Execution-order CNOTs (2^N - 1 gates) for unpunctured 1-sided left gadget R_L:
    Matrix: R_L CNOT_{1->0} = exp(-i sum_{s in Q_N} alpha_s Z_0 Z^s),
    so R_L traverses p_{2^N-1} = e_1 -> ... -> p_0 = 0^N in execution order!"""
    e1 = (1,) + (0,) * (N - 1)
    z0 = (0,) * N
    walk = ham_path_adjacent_tuples(N, e1, z0)  # e_1 -> ... -> 0^N
    cnots = []
    for r in range(1, len(walk)):
        j = next(b + 1 for b in range(N) if walk[r][b] != walk[r - 1][b])
        cnots.append((offset + j, offset))
    return tuple(cnots)


def standard_open_right_cnot_wires(N: int, offset: int = 0) -> tuple:
    """Execution-order CNOTs (2^N - 1 gates) for open-left-absorbed middle gadget in Gr(4,8):
    Matrix: CNOT_{1->0} R_open = exp(-i sum_{s in Q_N} alpha_s Z_0 Z^s),
    so R_open traverses 0^N -> ... -> e_1 in execution order!"""
    return tuple(reversed(standard_open_left_cnot_wires(N, offset)))


def full_ucrz_cnot_wires(N: int, offset: int = 0) -> tuple:
    """Execution-order CNOTs (2^N gates) for full cyclic BRGC UCG(R_{Z_0}) on Q_N."""
    cyc = brgc_tuples(N) + [(0,) * N]
    cnots = []
    for r in range(1, len(cyc)):
        j = next(b + 1 for b in range(N) if cyc[r][b] != cyc[r - 1][b])
        cnots.append((offset + j, offset))
    return tuple(cnots)


CLOSED_6CYCLE_Q3 = [
    (0, 0, 0),
    (1, 0, 0),
    (1, 1, 0),
    (1, 1, 1),
    (0, 1, 1),
    (0, 0, 1),
    (0, 0, 0),
]


def closed_6cycle_cnot_wires(offset: int = 0) -> tuple:
    cnots = []
    for r in range(1, len(CLOSED_6CYCLE_Q3)):
        j = next(b + 1 for b in range(3) if CLOSED_6CYCLE_Q3[r][b] != CLOSED_6CYCLE_Q3[r - 1][b])
        cnots.append((offset + j, offset))
    return tuple(cnots)


def _decl_pured_skel(n: int, offset: int = 0) -> tuple:
    if n == 2:
        return ((offset, offset + 1), (offset, offset + 1))
    N = n - 1
    sub = _decl_pured_skel(N, offset + 1)
    return (
        sub
        + punctured_right_cnot_wires(N, offset)
        + sub
        + full_ucrz_cnot_wires(N, offset)
        + sub
        + punctured_left_cnot_wires(N, offset)
        + sub
    )


def _decl_exact_2sided_skel(n: int, offset: int = 0) -> tuple:
    if n == 2:
        return ((offset, offset + 1), (offset, offset + 1), (offset, offset + 1))
    N = n - 1
    sub_d = _decl_pured_skel(N, offset + 1)
    sub_e = _decl_exact_2sided_skel(N, offset + 1)
    return (
        sub_d
        + punctured_right_cnot_wires(N, offset)
        + sub_d
        + full_ucrz_cnot_wires(N, offset)
        + sub_d
        + punctured_left_cnot_wires(N, offset)
        + sub_e
    )


def _decl_exact_top1sided_skel(n: int, offset: int = 0) -> tuple:
    """1-sided QZ at top level n (c_n + 2 CNOTs: 18 at n=3, 86 at n=4, 382 at n=5)."""
    assert n >= 3
    N = n - 1
    sub_d = _decl_pured_skel(N, offset + 1)
    sub_e = _decl_exact_2sided_skel(N, offset + 1)
    return (
        sub_d
        + punctured_right_cnot_wires(N, offset)
        + sub_d
        + full_ucrz_cnot_wires(N, offset)
        + sub_d
        + standard_open_left_cnot_wires(N, offset)
        + sub_e
    )


def _decl_exact_all1sided_skel(n: int, offset: int = 0) -> tuple:
    """All-level 1-sided QZ (c_n + n - 1 CNOTs: 18 at n=3, 87 at n=4, 384 at n=5)."""
    if n == 2:
        return ((offset, offset + 1), (offset, offset + 1), (offset, offset + 1))
    N = n - 1
    sub_d = _decl_pured_skel(N, offset + 1)
    sub_e1 = _decl_exact_all1sided_skel(N, offset + 1)
    return (
        sub_d
        + punctured_right_cnot_wires(N, offset)
        + sub_d
        + full_ucrz_cnot_wires(N, offset)
        + sub_d
        + standard_open_left_cnot_wires(N, offset)
        + sub_e1
    )


def _decl_mux_pured_7_skel(offset: int = 0) -> tuple:
    base = ((1, 2), (1, 2), (0, 2), (1, 2), (0, 2), (1, 2), (1, 2))
    return tuple((offset + c, offset + t) for c, t in base)


def _decl_mux_exact_8_skel(offset: int = 0) -> tuple:
    base = ((0, 1), (1, 2), (0, 1), (1, 2), (1, 2), (0, 1), (1, 2), (1, 2))
    return tuple((offset + c, offset + t) for c, t in base)


def _decl_gr48_9_skel(offset: int = 0) -> tuple:
    return (
        _decl_pured_skel(2, offset + 1)
        + punctured_right_cnot_wires(2, offset)
        + _decl_pured_skel(2, offset + 1)
        + standard_open_right_cnot_wires(2, offset)
    )


def _decl_exact_zopt_skel(n: int, offset: int = 0) -> tuple:
    """All-level zero-optimization Strict Exact synthesis (c_n + n - 2 CNOTs: 17 at n=3, 86 at n=4, 383 at n=5)."""
    assert n >= 3
    if n == 3:
        return _decl_gr48_9_skel(offset) + _decl_mux_exact_8_skel(offset)
    N = n - 1
    sub_d = _decl_pured_skel(N, offset + 1)
    sub_ez = _decl_exact_zopt_skel(N, offset + 1)
    return (
        sub_d
        + punctured_right_cnot_wires(N, offset)
        + sub_d
        + full_ucrz_cnot_wires(N, offset)
        + sub_d
        + standard_open_left_cnot_wires(N, offset)
        + sub_ez
    )


DECLARED_SKELETON = {
    (3, "SO8_real_13"): (
        (0, 1), (2, 1), (2, 1), (0, 1), (0, 1), (2, 1), (2, 1),
        (0, 1), (0, 1), (2, 1), (2, 1), (0, 1), (0, 1),
    ),
    (3, "Mux_PureD_7"): _decl_mux_pured_7_skel(0),
    (3, "Mux_Exact_8"): _decl_mux_exact_8_skel(0),
    (3, "Gr48_9"): _decl_gr48_9_skel(0),
    (3, "PureD_16"): _decl_pured_skel(3, 0),
    (3, "Exact_17_zopt"): _decl_exact_zopt_skel(3, 0),
    (3, "Exact_18_1sided"): _decl_exact_top1sided_skel(3, 0),
    (3, "Exact_17_2sided"): _decl_exact_2sided_skel(3, 0),
    (4, "PureD_84"): _decl_pured_skel(4, 0),
    (4, "Exact_86_zopt"): _decl_exact_zopt_skel(4, 0),
    (4, "Exact_86_1sided"): _decl_exact_top1sided_skel(4, 0),
    (4, "Exact_87_all1sided"): _decl_exact_all1sided_skel(4, 0),
    (4, "Exact_85_2sided"): _decl_exact_2sided_skel(4, 0),
    (4, "GenMux_PureD_82"): (
        _decl_pured_skel(3, 1)
        + punctured_right_cnot_wires(3, 0)
        + _decl_pured_skel(3, 1)
        + closed_6cycle_cnot_wires(0)
        + _decl_pured_skel(3, 1)
        + punctured_left_cnot_wires(3, 0)
        + _decl_pured_skel(3, 1)
    ),
    (4, "GenMux_Exact_83"): (
        _decl_pured_skel(3, 1)
        + punctured_right_cnot_wires(3, 0)
        + _decl_pured_skel(3, 1)
        + closed_6cycle_cnot_wires(0)
        + _decl_pured_skel(3, 1)
        + punctured_left_cnot_wires(3, 0)
        + _decl_exact_zopt_skel(3, 1)
    ),
    (5, "PureD_380"): _decl_pured_skel(5, 0),
    (5, "Exact_383_zopt"): _decl_exact_zopt_skel(5, 0),
    (5, "Exact_382_1sided"): _decl_exact_top1sided_skel(5, 0),
    (5, "Exact_384_all1sided"): _decl_exact_all1sided_skel(5, 0),
    (5, "Exact_381"): _decl_exact_2sided_skel(5, 0),
}

EXPECTED_CNOT_COUNTS = {
    (3, "SO8_real_13"): 13,
    (3, "Mux_PureD_7"): 7,
    (3, "Mux_Exact_8"): 8,
    (3, "Gr48_9"): 9,
    (3, "PureD_16"): 16,
    (3, "Exact_17_zopt"): 17,
    (3, "Exact_18_1sided"): 18,
    (3, "Exact_17_2sided"): 17,
    (4, "PureD_84"): 84,
    (4, "Exact_86_zopt"): 86,
    (4, "Exact_86_1sided"): 86,
    (4, "Exact_87_all1sided"): 87,
    (4, "Exact_85_2sided"): 85,
    (4, "GenMux_PureD_82"): 82,
    (4, "GenMux_Exact_83"): 83,
    (5, "PureD_380"): 380,
    (5, "Exact_383_zopt"): 383,
    (5, "Exact_382_1sided"): 382,
    (5, "Exact_384_all1sided"): 384,
    (5, "Exact_381"): 381,
}

for _key, _cnt in EXPECTED_CNOT_COUNTS.items():
    assert len(DECLARED_SKELETON[_key]) == _cnt, f"Skeleton count mismatch on {_key}"


# ============================================================================
# 3. Theorem I: Closed-Form Strictly-Real 13-CNOT + 28-R_Y SO(8) Compiler
# ============================================================================

def _init_so8_triality_architecture():
    p1 = {
        "I": np.eye(2, dtype=complex),
        "X": np.array([[0, 1], [1, 0]], dtype=complex),
        "Y": np.array([[0, -1j], [1j, 0]], dtype=complex),
        "Z": np.array([[1, 0], [0, -1]], dtype=complex),
    }
    odd_y = [
        a + b + c
        for a, b, c in itertools.product("IXYZ", repeat=3)
        if ((a == "Y") + (b == "Y") + (c == "Y")) in (1, 3)
    ]
    p_mats = {
        lbl: (-1j * np.kron(np.kron(p1[lbl[0]], p1[lbl[1]]), p1[lbl[2]])).real.copy()
        for lbl in odd_y
    }
    adj = {l1: set() for l1 in odd_y}
    for l1, l2 in itertools.combinations(odd_y, 2):
        if np.allclose(p_mats[l1] @ p_mats[l2] + p_mats[l2] @ p_mats[l1], 0.0):
            adj[l1].add(l2)
            adj[l2].add(l1)

    cliques7 = []
    def _find_cl(curr, cand):
        if len(curr) == 7:
            cliques7.append(tuple(curr))
            return
        if len(curr) + len(cand) < 7:
            return
        for idx, v in enumerate(cand):
            _find_cl(curr + [v], [u for u in cand[idx + 1:] if u in adj[v]])

    _find_cl([], odd_y)
    c8_lbls = ["YII", "ZYI", "IZY", "IYI", "YZI", "IYZ", "IIY", "ZYZ"]
    stars = {}
    for i in range(8):
        ep, en = c8_lbls[(i - 1) % 8], c8_lbls[i]
        m = [cl for cl in cliques7 if ep in cl and en in cl]
        stars[i] = set(m[0])

    pauli_to_edge, edge_to_pauli = {}, {}
    for lbl in odd_y:
        u, v = [i for i in range(8) if lbl in stars[i]]
        pauli_to_edge[lbl] = (u, v)
        edge_to_pauli[(u, v)] = lbl

    e_cliff = {a: p_mats[edge_to_pauli[(0, a)]].copy() for a in range(1, 8)}
    y_spin, edge_sign = {}, {}
    for a in range(1, 8):
        y_spin[(0, a)] = 0.5 * e_cliff[a]
        edge_sign[(0, a)] = +1
    for a in range(1, 8):
        for b in range(a + 1, 8):
            M = -e_cliff[a] @ e_cliff[b]
            P = p_mats[edge_to_pauli[(a, b)]]
            edge_sign[(a, b)] = +1 if np.allclose(M, P) else -1
            y_spin[(a, b)] = 0.5 * M

    pairs28 = [(u, v) for u in range(8) for v in range(u + 1, 8)]
    y_spin_arr = np.array([y_spin[p] for p in pairs28], dtype=np.float64)

    def cz_3q(a, b):
        d = np.ones(8, dtype=np.float64)
        for x in range(8):
            if ((x >> (2 - a)) & 1) and ((x >> (2 - b)) & 1):
                d[x] = -1.0
        return np.diag(d)

    cz_mats = {(0, 1): cz_3q(0, 1), (1, 2): cz_3q(1, 2)}
    pair_codes = (0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0)
    pair_wires = {0: (0, 1), 1: (1, 2)}
    pairs = [pair_wires[c] for c in pair_codes]
    drop_slot = 27

    raw_spec = []
    r_idx = 0
    for q in range(3):
        raw_spec.append(("R", q, r_idx))
        r_idx += 1
    for a, b in pairs:
        raw_spec.append(("CZ", a, b))
        raw_spec.append(("R", a, r_idx)); r_idx += 1
        raw_spec.append(("R", b, r_idx)); r_idx += 1

    m_raw = len(raw_spec)
    cz_left = [None] * (m_raw + 1)
    cz_left[m_raw] = np.eye(8, dtype=np.float64)
    for j in range(m_raw - 1, -1, -1):
        g = raw_spec[j]
        cz_left[j] = cz_left[j + 1] @ cz_mats[(g[1], g[2])] if g[0] == "CZ" else cz_left[j + 1]
    W_tot = cz_left[0]

    q_lbl = {0: "YII", 1: "IYI", 2: "IIY"}
    gseq28, spec_cz, spec_cnot, w1_idx = [], [], [], []
    new_k = 0
    for j, g in enumerate(raw_spec):
        if g[0] == "R":
            _, q, old_k = g
            if old_k == drop_slot:
                continue
            M = cz_left[j + 1] @ p_mats[q_lbl[q]] @ cz_left[j + 1].T
            sgn, lbl_m = None, None
            for lbl, P in p_mats.items():
                if np.allclose(M, P):
                    sgn, lbl_m = +1, lbl; break
                if np.allclose(M, -P):
                    sgn, lbl_m = -1, lbl; break
            edge = pauli_to_edge[lbl_m]
            gseq28.append((new_k, old_k, q, edge, sgn * edge_sign[edge]))
            spec_cz.append(("RY", q, new_k))
            spec_cnot.append(("RY", q, new_k))
            if q == 1:
                w1_idx.append(new_k)
            new_k += 1
        else:
            _, a, b = g
            spec_cz.append(("CZ", a, b))
            ctrl = 0 if (a, b) == (0, 1) else 2
            spec_cnot.append(("CNOT", ctrl, 1))

    edges28 = [x[3] for x in gseq28]
    eff_signs28 = [x[4] for x in gseq28]
    adj_p = {v: [] for v in range(8)}
    for u, v in set(edges28):
        adj_p[u].append(v); adj_p[v].append(u)
    leaves = sorted(v for v in range(8) if len(adj_p[v]) == 1)
    p8_order = [leaves[0]]
    while len(p8_order) < 8:
        nxt = [w for w in adj_p[p8_order[-1]] if len(p8_order) < 2 or w != p8_order[-2]]
        p8_order.append(nxt[0])
    pos_of = {v: i for i, v in enumerate(p8_order)}
    orient_local = [+1.0 if p8_order[i] < p8_order[i + 1] else -1.0 for i in range(7)]
    w_circ_lr = tuple(min(pos_of[u], pos_of[v]) for (u, v) in reversed(edges28))
    w_reck_lr = tuple(i for c in range(7) for i in range(6, c - 1, -1))

    def _apply_mv(word, pos, kind):
        w = list(word)
        if kind == "comm":
            w[pos], w[pos + 1] = w[pos + 1], w[pos]
        else:
            a, b = w[pos], w[pos + 1]
            w[pos], w[pos + 1], w[pos + 2] = b, a, b
        return tuple(w)

    def _bring_front(U_w, t):
        if U_w[0] == t:
            return U_w, []
        pos_val = list(range(8))
        p = list(range(8))
        k_found = None
        for idx, s in enumerate(U_w):
            v1, v2 = p[s], p[s + 1]
            p[s], p[s + 1] = v2, v1
            pos_val[v1], pos_val[v2] = s + 1, s
            if pos_val[t] > pos_val[t + 1]:
                k_found = idx; break
        u0 = U_w[0]
        cur, mvs = U_w, []
        if abs(t - u0) >= 2:
            _, sub1 = _bring_front(cur[1:k_found + 1], t)
            for mk, mp in sub1:
                cur = _apply_mv(cur, mp + 1, mk); mvs.append((mk, mp + 1))
            cur = _apply_mv(cur, 0, "comm"); mvs.append(("comm", 0))
            return cur, mvs
        _, sub1 = _bring_front(cur[1:k_found + 1], t)
        for mk, mp in sub1:
            cur = _apply_mv(cur, mp + 1, mk); mvs.append((mk, mp + 1))
        _, sub2 = _bring_front(cur[2:k_found + 1], u0)
        for mk, mp in sub2:
            cur = _apply_mv(cur, mp + 2, mk); mvs.append((mk, mp + 2))
        cur = _apply_mv(cur, 0, "braid"); mvs.append(("braid", 0))
        return cur, mvs

    cur_w = w_reck_lr
    moves = []
    for p_i in range(len(cur_w)):
        _, sub = _bring_front(cur_w[p_i:], w_circ_lr[p_i])
        for mk, mp in sub:
            cur_w = _apply_mv(cur_w, p_i + mp, mk); moves.append((mk, p_i + mp))

    return {
        "pairs28": pairs28,
        "y_spin_arr": y_spin_arr,
        "cz_mats": cz_mats,
        "W_tot": W_tot,
        "spec_cz": spec_cz,
        "spec_cnot": spec_cnot,
        "w1_first": w1_idx[0],
        "w1_last": w1_idx[-1],
        "p8_order": p8_order,
        "orient_local": orient_local,
        "eff_signs28": eff_signs28,
        "w_circ_lr": w_circ_lr,
        "w_reck_lr": w_reck_lr,
        "moves": moves,
    }


_SO8_DATA = _init_so8_triality_architecture()


def _braid_convert_real(alpha: float, beta: float, gamma: float) -> tuple:
    hp = 0.5 * (alpha + gamma)
    hm = 0.5 * (alpha - gamma)
    hb = 0.5 * beta
    cb, sb = math.cos(hb), math.sin(hb)
    A_c = math.cos(hp) * cb
    A_s = math.cos(hm) * sb
    B_c = math.sin(hp) * cb
    B_s = -math.sin(hm) * sb
    c_half = math.hypot(A_c, A_s)
    s_half = math.hypot(B_c, B_s)
    beta_p = 2.0 * math.atan2(s_half, c_half)
    phi_p = math.atan2(A_s, A_c) if (A_c != 0.0 or A_s != 0.0) else 0.0
    phi_m = math.atan2(B_s, B_c) if (B_c != 0.0 or B_s != 0.0) else 0.0
    return phi_p + phi_m, beta_p, phi_p - phi_m


def _compile_so8_real_13(V: np.ndarray) -> tuple:
    assert np.max(np.abs(np.imag(V))) < 1e-12, "SO(8) input must be real!"
    Vr = np.real(V).astype(np.float64)
    assert Vr.shape == (8, 8)
    assert np.linalg.norm(Vr.T @ Vr - np.eye(8)) < 1e-11, "Input V is not orthogonal!"
    assert abs(float(np.linalg.det(Vr)) - 1.0) < 1e-11, "Input V has det != +1!"

    D = _SO8_DATA
    U_pauli = Vr @ D["W_tot"].T
    UYU = np.einsum("ar,jrs,bs->jab", U_pauli, D["y_spin_arr"], U_pauli)
    M28 = 0.5 * np.einsum("iab,jab->ij", D["y_spin_arr"], UYU)

    C_all = np.zeros((8, 8, 8, 8), dtype=np.float64)
    for idx, (u, v) in enumerate(D["pairs28"]):
        col = M28[:, idx]
        M = np.zeros((8, 8), dtype=np.float64)
        for (r, c), val in zip(D["pairs28"], col):
            M[r, c] = val; M[c, r] = -val
        C_all[u, v] = M; C_all[v, u] = -M

    P_diag = np.zeros((8, 8, 8), dtype=np.float64)
    best_piv, u0, a0 = -1.0, 0, 0
    I8 = np.eye(8, dtype=np.float64)
    for u in range(8):
        S = np.zeros((8, 8), dtype=np.float64)
        for w in range(8):
            if w != u:
                S += C_all[u, w] @ C_all[u, w]
        Pu = -(I8 + S) / 6.0
        P_diag[u] = Pu
        for a in range(8):
            if Pu[a, a] > best_piv:
                best_piv, u0, a0 = float(Pu[a, a]), u, a

    scale = math.sqrt(best_piv)
    U_hat = np.zeros((8, 8), dtype=np.float64)
    U_hat[:, u0] = P_diag[u0][:, a0] / scale
    for v in range(8):
        if v != u0:
            S_uv = np.zeros((8, 8), dtype=np.float64)
            for w in range(8):
                if w != u0 and w != v:
                    S_uv += C_all[u0, w] @ C_all[w, v]
            U_hat[:, v] = (S_uv[a0, :] / 6.0) / scale

    idx_p8 = np.array(D["p8_order"], dtype=int)
    M_rk = U_hat[np.ix_(idx_p8, idx_p8)].copy()
    ang_lr = []
    for c in range(7):
        for i in range(6, c - 1, -1):
            x, y = float(M_rk[i, c]), float(M_rk[i + 1, c])
            alpha = math.atan2(y, x) if (x != 0.0 or y != 0.0) else 0.0
            ca, sa = math.cos(alpha), math.sin(alpha)
            ri = ca * M_rk[i, :] + sa * M_rk[i + 1, :]
            rip1 = -sa * M_rk[i, :] + ca * M_rk[i + 1, :]
            M_rk[i, :], M_rk[i + 1, :] = ri, rip1
            ang_lr.append(-alpha)

    for mk, pos in D["moves"]:
        if mk == "comm":
            ang_lr[pos], ang_lr[pos + 1] = ang_lr[pos + 1], ang_lr[pos]
        else:
            ap, bp, gp = _braid_convert_real(ang_lr[pos], ang_lr[pos + 1], ang_lr[pos + 2])
            ang_lr[pos], ang_lr[pos + 1], ang_lr[pos + 2] = ap, bp, gp

    theta_cz = np.zeros(28, dtype=np.float64)
    for r in range(28):
        j = 27 - r
        loc_i = D["w_circ_lr"][r]
        theta_cz[j] = D["eff_signs28"][j] * D["orient_local"][loc_i] * ang_lr[r]

    # Evaluate CZ circuit sign on Spin(8) -> SO(8) 2:1 cover
    U_try = np.eye(8, dtype=np.float64)
    for g in D["spec_cz"]:
        if g[0] == "RY":
            ops = [np.eye(2, dtype=np.float64) for _ in range(3)]
            ops[g[1]] = ry_real_2x2(theta_cz[g[2]])
            U_try = np.kron(np.kron(ops[0], ops[1]), ops[2]) @ U_try
        else:
            U_try = D["cz_mats"][(g[1], g[2])] @ U_try
    if float(np.trace(Vr.T @ U_try)) < 0.0:
        theta_cz[0] += 2.0 * math.pi

    theta_cnot = theta_cz.copy()
    theta_cnot[D["w1_first"]] += 0.5 * math.pi
    theta_cnot[D["w1_last"]] -= 0.5 * math.pi

    gates = []
    for g in D["spec_cnot"]:
        if g[0] == "RY":
            gates.append(("U1", g[1], ry_real_2x2(theta_cnot[g[2]])))
        else:
            gates.append(("CNOT", g[1], g[2]))
    return gates, np.ones(8, dtype=np.float64)


# ============================================================================
# 4. Closed-Form 2-Qubit Base Compilers: Pure-D (2 CNOTs) & Exact (3 CNOTs)
# ============================================================================

def _factor_su2_kron(W: np.ndarray) -> tuple:
    T = W.reshape(2, 2, 2, 2).transpose(0, 2, 1, 3).reshape(4, 4)
    u, s, vh = svd(T)
    A = u[:, 0].reshape(2, 2) * math.sqrt(float(s[0]))
    B = vh[0, :].reshape(2, 2) * math.sqrt(float(s[0]))
    detB = np.linalg.det(B)
    nb = np.sqrt(detB + 0.0j)
    if abs(nb) > 1e-12:
        B = B / nb
        A = A * nb
    return A, B


def _kak_su4(U: np.ndarray) -> tuple:
    detU = np.linalg.det(U)
    phi = float(np.angle(detU)) / 4.0
    phase = np.exp(1.0j * phi)
    Uhat = U / phase
    for k in range(1, 4):
        if abs(np.linalg.det(Uhat) - 1.0) < 1e-12:
            break
        cand = np.exp(1.0j * (phi + 0.5 * k * math.pi))
        if abs(np.linalg.det(U / cand) - 1.0) < 1e-12:
            phase = cand
            Uhat = U / phase
            break

    M = B_MAGIC.conj().T @ Uhat @ B_MAGIC
    S_sym = M.T @ M
    SR = 0.5 * np.real(S_sym + S_sym.T)
    SI = 0.5 * np.imag(S_sym + S_sym.T)
    # 7-angle Pigeonhole simultaneous real-symmetric diagonalization (zero clustering threshold!):
    # At most C(4,2)=6 midpoint collision angles exist mod pi, so at least one m*pi/7 separates every
    # pair (phi_j, phi_k) by >= sin(pi/14) * |e^{i*phi_j} - e^{i*phi_k}|, giving uniform O(eps_mach) error!
    O2, best_off = None, 1e300
    for m_ang in range(7):
        ang = m_ang * math.pi / 7.0
        _, Q_cand = eigh(math.cos(ang) * SR + math.sin(ang) * SI)
        D_cand = Q_cand.T @ S_sym @ Q_cand
        off = float(np.linalg.norm(D_cand - np.diag(np.diag(D_cand))))
        if off < best_off:
            best_off, O2 = off, Q_cand
            if off < 1e-14:
                break
    if float(np.linalg.det(O2)) < 0.0:
        O2 = O2.copy()
        O2[:, 0] *= -1.0

    D2_diag = np.diag(O2.T @ S_sym @ O2)
    deltas = 0.5 * np.angle(D2_diag)
    deltas[0] -= round(float(np.sum(deltas)) / math.pi) * math.pi
    D = np.diag(np.exp(1.0j * deltas))
    O1 = np.real(M @ O2 @ D.conj())
    u1, _, vh1 = svd(O1)
    O1 = u1 @ vh1
    if float(np.linalg.det(O1)) < 0.0:
        deltas[0] += math.pi
        D = np.diag(np.exp(1.0j * deltas))
        O1 = np.real(M @ O2 @ D.conj())
        u1, _, vh1 = svd(O1)
        O1 = u1 @ vh1

    k2pi = round(float(np.sum(deltas)) / (2.0 * math.pi))
    deltas[0] -= k2pi * 2.0 * math.pi
    H_c = B_MAGIC @ np.diag(deltas) @ B_MAGIC.conj().T
    cx = 0.25 * float(np.real(np.trace(H_c @ np.kron(X2, X2))))
    cy = 0.25 * float(np.real(np.trace(H_c @ np.kron(Y2, Y2))))
    cz = 0.25 * float(np.real(np.trace(H_c @ np.kron(Z2, Z2))))

    L0, L1 = _factor_su2_kron(B_MAGIC @ O1 @ B_MAGIC.conj().T)
    R0, R1 = _factor_su2_kron(B_MAGIC @ O2.T @ B_MAGIC.conj().T)
    return phase, (L0, L1), (cx, cy, cz), (R0, R1)


def _compile_2q_exact(U: np.ndarray) -> list:
    """Exact 2-qubit synthesis on fixed 3-CNOT skeleton ((0,1), (0,1), (0,1)) in execution order."""
    phase, (L0, L1), (cx, cy, cz), (R0, R1) = _kak_su4(U)
    alpha = 0.5 * math.pi - 2.0 * cz
    beta = 0.5 * math.pi - 2.0 * cx
    gamma = 2.0 * cy - 0.5 * math.pi
    return [
        ("U1", 0, H2 @ rz_2x2(0.5 * math.pi) @ R0),
        ("U1", 1, H2 @ R1),
        ("CNOT", 0, 1),
        ("U1", 0, H2.copy()),
        ("U1", 1, ry_2x2(gamma) @ H2),
        ("CNOT", 0, 1),
        ("U1", 0, H2 @ rz_2x2(alpha)),
        ("U1", 1, H2 @ ry_2x2(beta)),
        ("CNOT", 0, 1),
        ("U1", 0, (phase * np.exp(0.25j * math.pi)) * (L0 @ H2)),
        ("U1", 1, L1 @ rz_2x2(-0.5 * math.pi) @ H2),
    ]


def _compile_2q_pured(U: np.ndarray) -> tuple:
    """Closed-form 2-qubit Pure Left-D synthesis on fixed 2-CNOT skeleton ((0,1), (0,1))."""
    detU = np.linalg.det(U)
    phi = float(np.angle(detU)) / 4.0
    phase = np.exp(1.0j * phi)
    Uhat = U / phase
    for k in range(4):
        cand = np.exp(1.0j * (phi + 0.5 * k * math.pi))
        if abs(np.linalg.det(U / cand) - 1.0) < 1e-12:
            phase = cand
            Uhat = U / phase
            break

    M = B_MAGIC.conj().T @ Uhat @ B_MAGIC
    MMt = M @ M.T
    A0 = MMt[0, 0] + MMt[3, 3]
    A1 = MMt[1, 1] + MMt[2, 2]
    diff = A1 - np.conj(A0)
    psi = 0.0 if abs(diff) < 1e-15 else -0.5 * float(np.angle(diff))

    def _eval_psi(p_val: float):
        dl = phase * np.array(
            [np.exp(1.0j * p_val), np.exp(-1.0j * p_val), np.exp(-1.0j * p_val), np.exp(1.0j * p_val)],
            dtype=complex,
        )
        wp, Ls, cs_t, Rs = _kak_su4(np.diag(np.conj(dl)) @ U)
        s_signed = [math.sin(2.0 * c) for c in cs_t]
        s_abs = [abs(s) for s in s_signed]
        j_min = int(np.argmin(s_abs))
        return dl, wp, Ls, cs_t, Rs, s_signed[0] * s_signed[1] * s_signed[2], s_abs[j_min], j_min

    best_pack = _eval_psi(psi)
    if best_pack[6] > 1e-14:
        # Weyl-invariant odd-monodromy bracketed bisection on g(psi) = sin(2 cx) sin(2 cy) sin(2 cz),
        # satisfying g(psi + pi/2) == -g(psi) identically across all multi-axis near-zero KAK necks:
        lo, hi = psi - 0.25 * math.pi, psi + 0.25 * math.pi
        glo = best_pack[5]
        pk_lo0 = _eval_psi(lo)
        glo = pk_lo0[5]
        if pk_lo0[6] < best_pack[6]:
            best_pack = pk_lo0
        for w in (1e-6, 1e-3, 0.25 * math.pi):
            pk_l = _eval_psi(psi - w)
            pk_h = _eval_psi(psi + w)
            if pk_l[6] < best_pack[6]:
                best_pack = pk_l
            if pk_h[6] < best_pack[6]:
                best_pack = pk_h
            if (pk_l[5] < 0.0 < pk_h[5]) or (pk_h[5] < 0.0 < pk_l[5]):
                lo, hi, glo = psi - w, psi + w, pk_l[5]
                break
        for _ in range(56):
            if best_pack[6] < 1e-15:
                break
            mid = 0.5 * (lo + hi)
            pk_m = _eval_psi(mid)
            if pk_m[6] < best_pack[6]:
                best_pack = pk_m
            gm = pk_m[5]
            if gm == 0.0:
                break
            if (glo < 0.0 and gm > 0.0) or (glo > 0.0 and gm < 0.0):
                hi = mid
            else:
                lo, glo = mid, gm
    d_left, w_phase, (L0, L1), (cx, cy, cz), (R0, R1), _, _, idx = best_pack
    if idx == 0:
        L0, L1 = L0 @ S2.conj().T, L1 @ S2.conj().T
        R0, R1 = S2 @ R0, S2 @ R1
        cx, cy = cy, cx
    elif idx == 2:
        K = rx_2x2(0.5 * math.pi)
        L0, L1 = L0 @ K.conj().T, L1 @ K.conj().T
        R0, R1 = K @ R0, K @ R1
        cy, cz = cz, cy

    ky = int(round(2.0 * cy / math.pi))
    if ky % 2 != 0:
        s_sign = 1.0 if (ky % 4 == 1) else -1.0
        L0 = L0 @ (1.0j * s_sign * Y2)
        L1 = L1 @ Y2
    elif (ky // 2) % 2 != 0:
        w_phase = -w_phase

    gates = [
        ("U1", 0, R0),
        ("U1", 1, R1),
        ("CNOT", 0, 1),
        ("U1", 0, rx_2x2(-2.0 * cx)),
        ("U1", 1, rz_2x2(-2.0 * cz)),
        ("CNOT", 0, 1),
        ("U1", 0, w_phase * L0),
        ("U1", 1, L1),
    ]
    return d_left, gates


# ============================================================================
# 5. Lemma E1: Krylov-Free Unitary Schur & Overflow-Free Kummer Monodromy
# ============================================================================

def unitary_schur_eig(M: np.ndarray) -> tuple:
    """
    Lemma E1: Strictly orthonormal eigendecomposition M = Q @ diag(evals) @ Q^H (Q in U(d))
    across ALL degenerate & arbitrarily-clustered spectra (zero Krylov subspaces, zero clustering
    thresholds, uniform O(eps_mach) backward error via complex Schur + Pigeonhole Hermitian pencil).
    """
    d = M.shape[0]
    T, Q = schur(M, output="complex")
    ev = np.diag(T).copy()
    ev = ev / np.abs(ev)
    if float(np.linalg.norm(M - (Q * ev[None, :]) @ Q.conj().T)) > 1e-13:
        H1 = 0.5 * (M + M.conj().T)
        H2 = -0.5j * (M - M.conj().T)
        n_pigeon = (d * (d - 1)) // 2 + 1
        best_err = float(np.linalg.norm(M - (Q * ev[None, :]) @ Q.conj().T))
        for m_ang in range(n_pigeon):
            ang = m_ang * math.pi / float(n_pigeon)
            _, Q_cand = eigh(math.cos(ang) * H1 + math.sin(ang) * H2)
            ev_cand = np.diag(Q_cand.conj().T @ M @ Q_cand).copy()
            ev_cand = ev_cand / np.abs(ev_cand)
            err_cand = float(np.linalg.norm(M - (Q_cand * ev_cand[None, :]) @ Q_cand.conj().T))
            if err_cand < best_err:
                best_err, Q, ev = err_cand, Q_cand, ev_cand
                if err_cand < 1e-14:
                    break
    return ev, Q


_COMB_TABLES = {}


def _get_comb_tables(d: int) -> tuple:
    if d not in _COMB_TABLES:
        m = d // 2
        I_idx = np.array([(0,) + c for c in itertools.combinations(range(1, d), m - 1)], dtype=int)
        Ic_idx = np.array([tuple(j for j in range(d) if j not in set(s)) for s in I_idx], dtype=int)
        mh = np.full((len(I_idx), d), -0.5, dtype=np.float64)
        for r in range(len(I_idx)):
            mh[r, I_idx[r]] = 0.5
        _COMB_TABLES[d] = (I_idx, Ic_idx, mh)
    return _COMB_TABLES[d]


def f_hat_kummer(M: np.ndarray, delta: float) -> float:
    """
    Lemma E1 bounded continuous Kummer balancing function f_hat(M, delta) in [-1, 1]
    satisfying f_hat(M, delta + 2*pi) == -f_hat(M, delta) identically for ALL M in U(d)
    and f_hat(M, delta) == 0 <=> P_d(M) == 0, with ZERO float64 overflow/underflow and
    first-order magnitude min_I |sin(theta_I - delta/2)| across ALL d >= 4 (n = 3, 4, 5+).
    """
    d = M.shape[0]
    _, _, mh = _get_comb_tables(d)
    ev = np.linalg.eigvals(M)
    th = np.empty(d, dtype=np.float64)
    th[:-1] = np.angle(ev[:-1])
    th[-1] = delta - float(np.sum(th[:-1]))
    s_I = np.sin(mh @ th)
    min_abs = float(np.min(np.abs(s_I)))
    if min_abs == 0.0:
        return 0.0
    neg_cnt = int(np.sum(s_I < 0.0))
    parity = (((len(s_I) - 1) // 2) + neg_cnt) & 1
    return -min_abs if parity else min_abs


def min_half_product_err(M: np.ndarray) -> float:
    d = M.shape[0]
    I_idx, Ic_idx, _ = _get_comb_tables(d)
    ev = np.linalg.eigvals(M)
    ev = ev / np.abs(ev)
    return float(np.min(np.abs(np.prod(ev[I_idx], axis=1) - np.prod(ev[Ic_idx], axis=1))))


def solve_kummer_monodromy_col0(U0: np.ndarray, n_iter: int = 60) -> float:
    """
    Lemma E1: Krylov-free 1D Intermediate-Value bisection on [0, 2*pi] returning xi_* in [0, 2*pi)
    such that M(xi_*) = U0 @ diag(e^{i*xi_*}, 1, ..., 1) satisfies P_d(M(xi_*)) = 0.
    Runs all n_iter bisection steps (default 60 => width 2*pi * 2^-60 = 5.45e-18) with zero premature tolerance exit!
    """
    if min_half_product_err(U0) < 1e-14:
        return 0.0
    d = U0.shape[0]
    del0 = float(np.angle(np.linalg.det(U0)))
    flo = f_hat_kummer(U0, del0)
    if flo == 0.0:
        return 0.0
    lo, hi = 0.0, 2.0 * math.pi
    D = np.ones(d, dtype=complex)
    for _ in range(n_iter):
        mid = 0.5 * (lo + hi)
        D[0] = np.exp(1.0j * mid)
        fm = f_hat_kummer(U0 * D[None, :], del0 + mid)
        if fm == 0.0:
            return mid
        if (flo > 0.0 and fm < 0.0) or (flo < 0.0 and fm > 0.0):
            hi = mid
        else:
            lo, flo = mid, fm
    return 0.5 * (lo + hi)


# ============================================================================
# 6. Lemma E3 Wire-0 Gadget Emitters (Execution Order: gates[0] acts FIRST)
# ============================================================================

def fwht_walsh_alphas(theta_vec: np.ndarray, N: int) -> dict:
    """Compute alpha_s = (1 / 2^{N+1}) sum_{y=0}^{2^N-1} (-1)^{s . y} theta_y for s in {0,1}^N."""
    d = 1 << N
    vec = np.asarray(theta_vec, dtype=np.float64).copy()
    h = 1
    while h < d:
        for i in range(0, d, h * 2):
            x = vec[i:i + h].copy()
            y = vec[i + h:i + 2 * h].copy()
            vec[i:i + h] = x + y
            vec[i + h:i + 2 * h] = x - y
        h *= 2
    vec /= (2.0 * d)
    out = {}
    for s_int in range(d):
        s_tup = tuple((s_int >> (N - 1 - b)) & 1 for b in range(N))
        out[s_tup] = float(vec[s_int])
    return out


def order_balanced_eigenbasis(M_bal: np.ndarray, N: int) -> tuple:
    """
    Lemma E3: Orthonormal Schur diagonalization M_bal = Q @ diag(lam) @ Q^H ordered so
    prod_{y_2=0} lam_y == prod_{y_2=1} lam_y, with pre-square-root -2*pi*K shift on theta_0
    ensuring alpha_{e_2} == 0 identically! Returns (Q, D_prime_vec, theta_vec).
    """
    d = 1 << N
    ev, Q_raw = unitary_schur_eig(M_bal)
    I_idx, Ic_idx, _ = _get_comb_tables(d)
    diffs = np.abs(np.prod(ev[I_idx], axis=1) - np.prod(ev[Ic_idx], axis=1))
    best_r = int(np.argmin(diffs))
    assert float(diffs[best_r]) < 1e-9, f"Matrix not balanced: err={diffs[best_r]:.3e}"
    S_list = list(I_idx[best_r])
    Sc_list = list(Ic_idx[best_r])

    y2_zero = [y for y in range(d) if ((y >> (N - 2)) & 1) == 0]
    y2_one = [y for y in range(d) if ((y >> (N - 2)) & 1) == 1]
    perm = np.zeros(d, dtype=int)
    for dst, src in zip(y2_zero, S_list):
        perm[dst] = src
    for dst, src in zip(y2_one, Sc_list):
        perm[dst] = src

    Q = Q_raw[:, perm]
    lam = ev[perm]
    theta = np.angle(lam).astype(np.float64)
    diff_sum = float(np.sum(theta[y2_zero]) - np.sum(theta[y2_one]))
    K_int = int(round(diff_sum / (2.0 * math.pi)))
    theta[0] -= 2.0 * math.pi * K_int
    d_prime = np.exp(0.5j * theta)
    return Q, d_prime, theta


def emit_punctured_right_exec(N: int, theta_vec: np.ndarray, offset: int = 0) -> list:
    """Execution order for E_R (2^N - 2 CNOTs): CNOT_{1->0} CNOT_{2->0} @ E_R == (D')^H (+) D'."""
    alphas = fwht_walsh_alphas(theta_vec, N)
    e2 = tuple(1 if b == 1 else 0 for b in range(N))
    assert abs(alphas[e2]) < 1e-10, f"Non-zero alpha_{{e_2}} = {alphas[e2]}"
    walk = punctured_open_gray_walk(N)  # p_0 = 0^N -> ... -> p_L = e_1 (+) e_2
    gates = [("U1", offset, rz_2x2(2.0 * alphas[walk[0]]))]
    for r in range(1, len(walk)):
        j = next(b + 1 for b in range(N) if walk[r][b] != walk[r - 1][b])
        gates.append(("CNOT", offset + j, offset))
        gates.append(("U1", offset, rz_2x2(2.0 * alphas[walk[r]])))
    return gates


def emit_punctured_left_exec(N: int, theta_vec: np.ndarray, offset: int = 0) -> list:
    """Execution order for E_L (2^N - 2 CNOTs): E_L @ CNOT_{1->0} CNOT_{2->0} == (D')^H (+) D'."""
    alphas = fwht_walsh_alphas(theta_vec, N)
    e2 = tuple(1 if b == 1 else 0 for b in range(N))
    assert abs(alphas[e2]) < 1e-10, f"Non-zero alpha_{{e_2}} = {alphas[e2]}"
    walk = list(reversed(punctured_open_gray_walk(N)))  # e_1 (+) e_2 -> ... -> 0^N
    gates = [("U1", offset, rz_2x2(2.0 * alphas[walk[0]]))]
    for r in range(1, len(walk)):
        j = next(b + 1 for b in range(N) if walk[r][b] != walk[r - 1][b])
        gates.append(("CNOT", offset + j, offset))
        gates.append(("U1", offset, rz_2x2(2.0 * alphas[walk[r]])))
    return gates


def emit_standard_open_left_exec(N: int, theta_vec: np.ndarray, offset: int = 0) -> list:
    """Execution order for unpunctured R_L (2^N - 1 CNOTs): R_L @ CNOT_{1->0} == (D')^H (+) D'."""
    alphas = fwht_walsh_alphas(theta_vec, N)
    walk = ham_path_adjacent_tuples(N, (1,) + (0,) * (N - 1), (0,) * N)  # e_1 -> ... -> 0^N
    gates = [("U1", offset, rz_2x2(2.0 * alphas[walk[0]]))]
    for r in range(1, len(walk)):
        j = next(b + 1 for b in range(N) if walk[r][b] != walk[r - 1][b])
        gates.append(("CNOT", offset + j, offset))
        gates.append(("U1", offset, rz_2x2(2.0 * alphas[walk[r]])))
    return gates


def emit_standard_open_right_exec(N: int, theta_vec: np.ndarray, offset: int = 0) -> list:
    """Execution order for R_open (2^N - 1 CNOTs): CNOT_{1->0} @ R_open == (D')^H (+) D'."""
    alphas = fwht_walsh_alphas(theta_vec, N)
    walk = list(reversed(ham_path_adjacent_tuples(N, (1,) + (0,) * (N - 1), (0,) * N)))  # 0^N -> ... -> e_1
    gates = [("U1", offset, rz_2x2(2.0 * alphas[walk[0]]))]
    for r in range(1, len(walk)):
        j = next(b + 1 for b in range(N) if walk[r][b] != walk[r - 1][b])
        gates.append(("CNOT", offset + j, offset))
        gates.append(("U1", offset, rz_2x2(2.0 * alphas[walk[r]])))
    return gates


def emit_full_ucrz_exec(N: int, theta_vec: np.ndarray, offset: int = 0) -> list:
    """Execution order for full cyclic 2^N-CNOT UCG(R_{Z_0}) == (D')^H (+) D'."""
    alphas = fwht_walsh_alphas(theta_vec, N)
    cyc = brgc_tuples(N) + [(0,) * N]
    gates = [("U1", offset, rz_2x2(2.0 * alphas[cyc[0]]))]
    for r in range(1, len(cyc)):
        j = next(b + 1 for b in range(N) if cyc[r][b] != cyc[r - 1][b])
        gates.append(("CNOT", offset + j, offset))
        if r < len(cyc) - 1:
            gates.append(("U1", offset, rz_2x2(2.0 * alphas[cyc[r]])))
    return gates


def emit_closed_6cycle_exec(theta_vec: np.ndarray, offset: int = 0) -> list:
    """Execution order for closed 6-cycle on Q_3 \\ {010, 101} (6 CNOTs, 0 residual CNOTs)."""
    alphas = fwht_walsh_alphas(theta_vec, 3)
    assert abs(alphas[(0, 1, 0)]) < 1e-10 and abs(alphas[(1, 0, 1)]) < 1e-10
    gates = [("U1", offset, rz_2x2(2.0 * alphas[CLOSED_6CYCLE_Q3[0]]))]
    for r in range(1, len(CLOSED_6CYCLE_Q3)):
        j = next(b + 1 for b in range(3) if CLOSED_6CYCLE_Q3[r][b] != CLOSED_6CYCLE_Q3[r - 1][b])
        gates.append(("CNOT", offset + j, offset))
        if r < len(CLOSED_6CYCLE_Q3) - 1:
            gates.append(("U1", offset, rz_2x2(2.0 * alphas[CLOSED_6CYCLE_Q3[r]])))
    return gates


# ============================================================================
# 7. Closed-Form 1-Sided QZ & Lemma E2 Constructive 2-Sided Balanced QZ
# ============================================================================

def find_1sided_qz_gate(U00: np.ndarray, U01: np.ndarray) -> np.ndarray:
    """
    Constructive 1-sided QZ input gate g_in in SU(2) ensuring det((U @ (g_in x I_d))_00) == 0.
    Handles ALL singular & near-singular pencils by selecting the best-conditioned QZ sheet
    followed by 3 Rayleigh-quotient nullvector polish steps (driving sigma_min < 1e-15).
    """
    d = U00.shape[0]
    svals = svd(U00, compute_uv=False)
    if float(np.min(svals)) < 1e-15:
        return I2.copy()
    S_q, T_q, _, _ = qz(U00, U01, output="complex")
    best_g = I2.copy()
    best_s = float(np.min(svals))
    for k in range(d):
        if abs(S_q[k, k]) + abs(T_q[k, k]) < 1e-13:
            continue
        gk = su2_from_first_col(-T_q[k, k], S_q[k, k])
        sk = float(np.min(svd(gk[0, 0] * U00 + gk[1, 0] * U01, compute_uv=False)))
        if sk < best_s:
            best_s, best_g = sk, gk
    for _ in range(3):
        u0s, s0s, vh0s = svd(best_g[0, 0] * U00 + best_g[1, 0] * U01)
        if float(s0s[-1]) < 1e-15 or float(s0s[-2]) < 1e-12:
            break
        vks, wks = u0s[:, -1], vh0s[-1, :].conj()
        av, bv = np.vdot(vks, U00 @ wks), np.vdot(vks, U01 @ wks)
        if abs(av) + abs(bv) < 1e-15:
            break
        g_try = su2_from_first_col(-bv, av)
        s_try = float(np.min(svd(g_try[0, 0] * U00 + g_try[1, 0] * U01, compute_uv=False)))
        if s_try <= float(s0s[-1]):
            best_g = g_try
    return best_g


def one_sided_qz_factor(U: np.ndarray, balance_left_pured: bool = True) -> tuple:
    """
    1-sided QZ + Lemma E1 Krylov-free Kummer monodromy (0 optimization!).
    Returns (g_in, dA_vec, A_eff, B1, B2, C_bal).
    """
    d = U.shape[0] // 2
    g_in = find_1sided_qz_gate(U[:d, :d], U[:d, d:])
    Ut = U @ np.kron(g_in, np.eye(d))
    (V0, V1), th_cs, (W0h, W1h) = cossin(Ut, p=d, q=d, separate=True)
    idx = np.argsort(-th_cs)
    V0, V1, th_cs = V0[:, idx], V1[:, idx], th_cs[idx]
    W0, W1 = W0h[idx, :].conj().T, W1h[idx, :].conj().T
    assert abs(math.cos(float(th_cs[0]))) < 1e-10
    th_cs[0] = 0.5 * math.pi

    # C(xi) = -i W0 diag(e^{i*xi}, 1..1) W1^H = W1 (-i W1^H W0 diag(e^{i*xi}, 1..1)) W1^H
    U0_C = -1.0j * (W1.conj().T @ W0)
    xi_star = solve_kummer_monodromy_col0(U0_C)
    Dxi = np.ones(d, dtype=complex)
    Dxi[0] = np.exp(1.0j * xi_star)
    V1_xi = V1 * Dxi[None, :]
    W0_xi = W0 * Dxi[None, :]
    A_raw = 1.0j * (V1_xi @ V0.conj().T)
    C_bal = -1.0j * (W0_xi @ W1.conj().T)
    B1 = V0 @ np.diag(np.exp(-1.0j * th_cs)) @ W0_xi.conj().T
    B2 = V0 @ np.diag(np.exp(+1.0j * th_cs)) @ W0_xi.conj().T

    if not balance_left_pured:
        return g_in, np.ones(d, dtype=complex), A_raw, B1, B2, C_bal

    # spec(diag(e^{i*eta}, 1..1) @ A_raw) == spec(A_raw @ diag(e^{i*eta}, 1..1))!
    eta_star = solve_kummer_monodromy_col0(A_raw)
    dA_vec = np.ones(d, dtype=complex)
    dA_vec[0] = np.exp(1.0j * eta_star)
    A_bal = dA_vec[:, None] * A_raw
    return g_in, dA_vec, A_bal, B1, B2, C_bal


def _su2_align_bloch_to_z(n_vec: np.ndarray, target_sign: float = 1.0) -> np.ndarray:
    """Return g in SU(2) such that g (n . sigma) g^H == target_sign * Z2."""
    nx, ny, nz = float(n_vec[0]), float(n_vec[1]), float(n_vec[2])
    H_n = nx * X2 + ny * Y2 + nz * Z2
    ev, Q = eigh(H_n)  # ev[0] <= ev[1], i.e. ev = [-1, +1]
    if target_sign > 0.0:
        # Want g H_n g^H = diag(+1, -1) => columns of g^H are [Q[:, 1], Q[:, 0]]
        Gh = np.column_stack([Q[:, 1], Q[:, 0]])
    else:
        Gh = np.column_stack([Q[:, 0], Q[:, 1]])
    det_g = np.linalg.det(Gh.conj().T)
    g = Gh.conj().T / np.sqrt(det_g + 0.0j)
    return g


def _detect_corank_d_wire0_gates(U: np.ndarray) -> tuple:
    """
    Lemma E2 Tier 1: Closed-form 3x3 wire-0 Pauli transfer SVD detector.
    Finds (g_out, g_in) in SU(2)^2 achieving Ut[:d, :d] == 0_d (corank r == d)
    if and only if U lies in the wire-0 local orbit of a generalized multiplexor or tensor product!
    """
    d = U.shape[0] // 2
    sigmas = [X2, Y2, Z2]
    R3 = np.zeros((3, 3), dtype=np.float64)
    for b in range(3):
        Ub = U @ np.kron(sigmas[b], np.eye(d)) @ U.conj().T
        for a in range(3):
            Pa = np.kron(sigmas[a], np.eye(d))
            R3[a, b] = float(np.real(np.sum(Pa * Ub.T))) / (2.0 * d)
    O_out, s3, O_in_T = svd(R3)
    if 1.0 - float(s3[0]) > 1e-11:
        return None
    n_out = O_out[:, 0]
    n_in = O_in_T[0, :]
    # We have U (n_in . sigma x I_d) U^H == +(n_out . sigma x I_d) (since s3[0] = +1 > 0).
    # Rotate n_in . sigma -> +Z_0 via g_in^H (n_in . sigma) g_in = +Z_0 (i.e. g_in^H aligns to +Z_0!),
    # and n_out . sigma -> -Z_0 via g_out (n_out . sigma) g_out^H = -Z_0!
    g_out = _su2_align_bloch_to_z(n_out, target_sign=-1.0)
    g_in = _su2_align_bloch_to_z(n_in, target_sign=+1.0).conj().T
    Ut = np.kron(g_out, np.eye(d)) @ U @ np.kron(g_in, np.eye(d))
    if np.linalg.norm(Ut[:d, :d]) < 1e-10:
        return g_out, g_in, Ut
    return None


def solve_two_sided_qz_lemma_e2(U: np.ndarray) -> tuple:
    """
    Lemma E2 Constructive All-Strata 2-Sided Balanced QZ Solver (n >= 3, d = 2^{n-1} >= 4):
    Finds (g_out, g_in) in SU(2)^2 and (A_bal, B1, B2, C_bal) in U(d)^4 such that
      (g_out x I_d) U (g_in x I_d) = (I_d (+) A_bal) (H_0 x I_d) (B1 (+) B2) (H_0 x I_d) (I_d (+) C_bal)
    with P_d(A_bal) == 0 and P_d(C_bal) == 0 deterministically across:
      - Tier 1 (corank r == d): 0-iteration closed-form Pauli-transfer SVD + 2x2 linear phase split
      - Tier 2 (singular pencils F_U == 0 & higher-corank r >= 2 or r,s >= 1): constructive subbundle solver
      - Tier 3 (regular pencils F_U != 0, corank r == 1): Fibonacci QZ + overflow-free polar TRF polish.
    """
    d = U.shape[0] // 2
    m = d // 2
    I_idx, Ic_idx, _ = _get_comb_tables(d)

    # --- TIER 1: Closed-form corank r == d (block-diag, hollow, I_{2d}, diag, g_0 x W_d, gen-mux) ---
    t1 = _detect_corank_d_wire0_gates(U)
    if t1 is not None:
        g_out, g_in, Ut = t1
        U01, U10 = Ut[:d, d:], Ut[d:, :d]
        Z_rel = U01 @ U10.conj().T
        ev_z, Q_z = unitary_schur_eig(Z_rel)
        gam = np.angle(ev_z)
        delta_gam = float(np.sum(gam[:m]) - np.sum(gam[m:]))
        alpha = np.zeros(d, dtype=np.float64)
        alpha[0] = -0.5 * delta_gam
        alpha[1] = -0.5 * delta_gam
        A_bal = (Q_z * np.exp(1.0j * alpha)[None, :]) @ Q_z.conj().T
        V0 = np.eye(d, dtype=complex)
        V1 = -1.0j * A_bal
        W0 = U10.conj().T @ V1
        W1 = -U01.conj().T
        C_bal = -1.0j * (W0 @ W1.conj().T)
        B1 = -1.0j * (V0 @ W0.conj().T)
        B2 = +1.0j * (V0 @ W0.conj().T)
        Ut_rec = 0.5 * np.block([[B1 + B2, (B1 - B2) @ C_bal], [A_bal @ (B1 - B2), A_bal @ (B1 + B2) @ C_bal]])
        if (
            min_half_product_err(A_bal) < 1e-11
            and min_half_product_err(C_bal) < 1e-11
            and np.linalg.norm(Ut_rec - Ut) < 4e-12
        ):
            return g_out, g_in, A_bal, B1, B2, C_bal

    # --- TIER 1B: Cancellation-free rescaled solver for near-tensor-products (g_0 x V_d) + O(eps) ---
    U_kp = U.reshape(2, d, 2, d).transpose(0, 2, 1, 3).reshape(4, d * d)
    u4_kp, s_kp, vh_kp = svd(U_kp, full_matrices=False)
    if math.sqrt(2.0 * d) - float(s_kp[0]) < 5e-2 * math.sqrt(2.0 * d):
        ug_tp, _, vhg_tp = svd(u4_kp[:, 0].reshape(2, 2))
        G0_tp = ug_tp @ vhg_tp
        G0_tp = G0_tp / np.sqrt(np.linalg.det(G0_tp) + 0.0j)
        uv_tp, _, vhv_tp = svd(vh_kp[0, :].reshape(d, d))
        Vd_tp = uv_tp @ vhv_tp
        U_hat_tp = np.kron(G0_tp.conj().T, np.eye(d)) @ U
        ov_tp = np.sum(np.kron(I2, Vd_tp).conj() * U_hat_tp)
        if abs(ov_tp) > 1e-12:
            Vd_tp = Vd_tp * (ov_tp / abs(ov_tp))
        dU_tp = U_hat_tp - np.kron(I2, Vd_tp)
        eps_tp = float(np.linalg.norm(dU_tp, ord=2))
        if 1e-15 < eps_tp < 5e-2:
            J0_tp = np.array([[0.0, -1.0], [1.0, 0.0]], dtype=complex)

            def _gi_from_z(go_h: np.ndarray, z_val: complex) -> np.ndarray:
                if abs(z_val) > 0.7:
                    z_val = 0.7 * (z_val / abs(z_val))
                c_e = math.sqrt(max(0.0, 1.0 - abs(z_val) ** 2))
                dh = np.array([[c_e, np.conj(z_val)], [-z_val, c_e]], dtype=complex)
                return go_h.conj().T @ (J0_tp @ dh)

            for m_tp in range(1, 7):
                go_base_tp = ry_2x2(0.43 * m_tp) @ rz_2x2(0.79 * m_tp)
                gi0_tp = _gi_from_z(go_base_tp, 0.0j)
                M0_tp = (np.kron(go_base_tp, np.eye(d)) @ dU_tp @ np.kron(gi0_tp, np.eye(d)))[:d, :d]
                evs_tp = np.linalg.eigvals(Vd_tp.conj().T @ M0_tp)
                for sh_tp in range(d):
                    z0_tp = -complex(evs_tp[sh_tp])
                    gi_s0 = _gi_from_z(go_base_tp, z0_tp)
                    Ms0 = (np.kron(go_base_tp, np.eye(d)) @ dU_tp @ np.kron(gi_s0, np.eye(d)))[:d, :d]
                    u0_tp0, s0_tp0, vh0_tp0 = svd(z0_tp * Vd_tp + Ms0)
                    for _ in range(4):
                        vks, wks = u0_tp0[:, -1], vh0_tp0[-1, :].conj()
                        den = complex(np.vdot(vks, Vd_tp @ wks))
                        if abs(den) < 1e-8:
                            break
                        z0_tp = -complex(np.vdot(vks, Ms0 @ wks)) / den
                        gi_s0 = _gi_from_z(go_base_tp, z0_tp)
                        Ms0 = (np.kron(go_base_tp, np.eye(d)) @ dU_tp @ np.kron(gi_s0, np.eye(d)))[:d, :d]
                        u0_tp0, s0_tp0, vh0_tp0 = svd(z0_tp * Vd_tp + Ms0)
                    if float(s0_tp0[-1]) > 1e-10 * eps_tp or float(s0_tp0[-2]) < 50.0 * max(float(s0_tp0[-1]), 1e-16 * eps_tp):
                        continue
                    vkr_tp, wkr_tp = u0_tp0[:, -1].copy(), vh0_tp0[-1, :].conj().copy()

                    def _eval_tp_meridian(t_ang: float, z_prev: complex, A_prev, dA_prev, n_kummer: int = 60, reseed: bool = False):
                        go_h = ry_2x2(t_ang) @ go_base_tp
                        z_c = z_prev
                        if reseed:
                            gi_0 = _gi_from_z(go_h, 0.0j)
                            M_0 = (np.kron(go_h, np.eye(d)) @ dU_tp @ np.kron(gi_0, np.eye(d)))[:d, :d]
                            z_cands = -np.linalg.eigvals(Vd_tp.conj().T @ M_0)
                            z_c = complex(z_cands[int(np.argmin(np.abs(z_cands - z_prev)))])
                        for _ in range(5):
                            gi_h = _gi_from_z(go_h, z_c)
                            M_c = (np.kron(go_h, np.eye(d)) @ dU_tp @ np.kron(gi_h, np.eye(d)))[:d, :d]
                            u0s, s0s, vh0s = svd(z_c * Vd_tp + M_c)
                            vks, wks = u0s[:, -1], vh0s[-1, :].conj()
                            den = complex(np.vdot(vks, Vd_tp @ wks))
                            if abs(den) < 1e-8:
                                return None
                            z_c = -complex(np.vdot(vks, M_c @ wks)) / den
                        gi_h = _gi_from_z(go_h, z_c)
                        M_c = (np.kron(go_h, np.eye(d)) @ dU_tp @ np.kron(gi_h, np.eye(d)))[:d, :d]
                        Ut00_ex = z_c * Vd_tp + M_c
                        u0_t, s0_t, vh0_t = svd(Ut00_ex)
                        if float(s0_t[-1]) > 1e-10 * eps_tp or float(s0_t[-2]) < 30.0 * max(float(s0_t[-1]), 1e-16 * eps_tp):
                            return None
                        Ut_full = np.kron(go_h, np.eye(d)) @ U_hat_tp @ np.kron(gi_h, np.eye(d))
                        vk_t, wk_t = u0_t[:, -1], vh0_t[-1, :].conj()
                        ov_v = np.vdot(vkr_tp, vk_t)
                        if abs(ov_v) > 1e-12:
                            vk_t = vk_t * np.conj(ov_v / abs(ov_v))
                        ov_w = np.vdot(wkr_tp, wk_t)
                        if abs(ov_w) > 1e-12:
                            wk_t = wk_t * np.conj(ov_w / abs(ov_w))
                        Q00p = vh0_t[:-1, :].conj().T @ u0_t[:, :-1].conj().T
                        u10_t, s10_t, vh10_t = svd(Ut_full[d:, :d])
                        if float(s10_t[-1]) < 0.2:
                            return None
                        Q10 = u10_t @ vh10_t
                        u01_t, _, vh01_t = svd(-Ut_full[:d, d:])
                        Q01 = u01_t @ vh01_t
                        u_w, _, _ = svd(np.outer(wk_t, wk_t.conj()))
                        Cb = -1.0j * (Q00p + np.outer(wk_t, vk_t.conj())) @ Q01
                        xi_t = solve_kummer_monodromy_col0((u_w.conj().T @ Cb @ u_w).T, n_iter=n_kummer)
                        Phi = Q00p + np.exp(1.0j * xi_t) * np.outer(wk_t, vk_t.conj())
                        Am_t = 1.0j * (Q10 @ Phi)
                        dA_t = (
                            float(np.angle(np.linalg.det(Am_t)))
                            if A_prev is None
                            else (dA_prev + float(np.angle(np.linalg.det(A_prev.conj().T @ Am_t))))
                        )
                        return f_hat_kummer(Am_t, dA_t), z_c, Am_t, dA_t, go_h, gi_h, u0_t, s0_t, vh0_t, Ut_full

                    p0_tp = _eval_tp_meridian(0.0, z0_tp, None, 0.0, n_kummer=12, reseed=False)
                    if p0_tp is None:
                        continue
                    fp_tp, zp_tp, Ap_tp, dAp_tp = p0_tp[0], p0_tp[1], p0_tp[2], p0_tp[3]
                    ts_tp = np.linspace(0.0, 2.0 * math.pi, 25)
                    for tv_tp in ts_tp[1:]:
                        pc_tp = _eval_tp_meridian(float(tv_tp), zp_tp, Ap_tp, dAp_tp, n_kummer=12, reseed=True)
                        if pc_tp is None:
                            break
                        fc_tp, zc_tp, Ac_tp, dAc_tp = pc_tp[0], pc_tp[1], pc_tp[2], pc_tp[3]
                        if (fp_tp <= 0.0 <= fc_tp) or (fc_tp <= 0.0 <= fp_tp):
                            lo_t, hi_t = float(tv_tp - ts_tp[1]), float(tv_tp)
                            plo_60 = _eval_tp_meridian(lo_t, zp_tp, Ap_tp, dAp_tp, n_kummer=53, reseed=False)
                            phi_60 = _eval_tp_meridian(hi_t, zc_tp, Ac_tp, dAc_tp, n_kummer=53, reseed=False)
                            if plo_60 is None or phi_60 is None:
                                fp_tp, zp_tp, Ap_tp, dAp_tp = fc_tp, zc_tp, Ac_tp, dAc_tp
                                continue
                            flo_t, zl_t, Al_t, dAl_t = plo_60[0], plo_60[1], plo_60[2], plo_60[3]
                            pm_tp = phi_60
                            if not ((flo_t <= 0.0 <= pm_tp[0]) or (pm_tp[0] <= 0.0 <= flo_t)):
                                fp_tp, zp_tp, Ap_tp, dAp_tp = fc_tp, zc_tp, Ac_tp, dAc_tp
                                continue
                            for b_step in range(47):
                                mid_t = 0.5 * (lo_t + hi_t)
                                pm_try = _eval_tp_meridian(mid_t, zl_t, Al_t, dAl_t, n_kummer=53, reseed=(b_step < 2))
                                if pm_try is None:
                                    break
                                pm_tp = pm_try
                                if (flo_t <= 0.0 <= pm_tp[0]) or (flo_t >= 0.0 >= pm_tp[0]):
                                    hi_t = mid_t
                                else:
                                    lo_t, flo_t, zl_t, Al_t, dAl_t = mid_t, pm_tp[0], pm_tp[1], pm_tp[2], pm_tp[3]
                            _, _, _, _, go_hm, gi_hm, u0_m, s0_m, vh0_m, Ut_m = pm_tp
                            idx_rev = np.arange(d - 1, -1, -1)
                            V0_m = u0_m[:, idx_rev]
                            W0_m = vh0_m[idx_rev, :].conj().T
                            c_th = np.clip(s0_m[idx_rev], 0.0, 1.0)
                            c_th[0] = 0.0
                            th_m = np.arccos(c_th)
                            s_th = np.sin(th_m)
                            uv1, _, vhv1 = svd((Ut_m[d:, :d] @ W0_m) / s_th[None, :])
                            V1_m = uv1 @ vhv1
                            uw1, _, vhw1 = svd((-Ut_m[:d, d:].conj().T @ V0_m) / s_th[None, :])
                            W1_m = uw1 @ vhw1
                            u_w0, _, _ = svd(np.outer(W0_m[:, 0], W0_m[:, 0].conj()))
                            Cb_m = -1.0j * (W0_m @ W1_m.conj().T)
                            xi_m = solve_kummer_monodromy_col0((u_w0.conj().T @ Cb_m @ u_w0).T, n_iter=60)
                            Dxi_m = np.ones(d, dtype=complex)
                            Dxi_m[0] = np.exp(1.0j * xi_m)
                            W0x_m = W0_m * Dxi_m[None, :]
                            V1x_m = V1_m * Dxi_m[None, :]
                            Am_f = 1.0j * (V1x_m @ V0_m.conj().T)
                            Cm_f = -1.0j * (W0x_m @ W1_m.conj().T)
                            if min_half_product_err(Am_f) < 1e-11 and min_half_product_err(Cm_f) < 1e-11:
                                B1_f = V0_m @ np.diag(np.exp(-1.0j * th_m)) @ W0x_m.conj().T
                                B2_f = V0_m @ np.diag(np.exp(+1.0j * th_m)) @ W0x_m.conj().T
                                go_f = go_hm @ G0_tp.conj().T
                                gi_f = gi_hm
                                Ut_true = np.kron(go_f, np.eye(d)) @ U @ np.kron(gi_f, np.eye(d))
                                Ut_rec = 0.5 * np.block(
                                    [[B1_f + B2_f, (B1_f - B2_f) @ Cm_f], [Am_f @ (B1_f - B2_f), Am_f @ (B1_f + B2_f) @ Cm_f]]
                                )
                                if np.linalg.norm(Ut_rec - Ut_true) < 5e-12:
                                    return go_f, gi_f, Am_f, B1_f, B2_f, Cm_f
                        fp_tp, zp_tp, Ap_tp, dAp_tp = fc_tp, zc_tp, Ac_tp, dAc_tp

    # --- TIER 2A: Canonical 1-sided direct check (solves SWAP_{0,1} x W_{d/2} in 0 iterations!) ---
    U00, U01, U10, U11 = U[:d, :d], U[:d, d:], U[d:, :d], U[d:, d:]
    gi_try = find_1sided_qz_gate(U00, U01)
    Ut_try = U @ np.kron(gi_try, np.eye(d))
    (V0, V1), th_cs, (W0h, W1h) = cossin(Ut_try, p=d, q=d, separate=True)
    idx = np.argsort(-th_cs)
    V0, V1, th_cs = V0[:, idx], V1[:, idx], th_cs[idx]
    W0, W1 = W0h[idx, :].conj().T, W1h[idx, :].conj().T
    if abs(math.cos(float(th_cs[0]))) < 1e-13:
        th_cs[0] = 0.5 * math.pi
        for xi_cand in (0.0, solve_kummer_monodromy_col0(-1.0j * (W1.conj().T @ W0))):
            Dxi = np.ones(d, dtype=complex); Dxi[0] = np.exp(1.0j * xi_cand)
            V1x = V1 * Dxi[None, :]; W0x = W0 * Dxi[None, :]
            Am = 1.0j * (V1x @ V0.conj().T)
            Cm = -1.0j * (W0x @ W1.conj().T)
            if min_half_product_err(Am) < 1e-11 and min_half_product_err(Cm) < 1e-11:
                B1 = V0 @ np.diag(np.exp(-1.0j * th_cs)) @ W0x.conj().T
                B2 = V0 @ np.diag(np.exp(+1.0j * th_cs)) @ W0x.conj().T
                Ut_rec = 0.5 * np.block([[B1 + B2, (B1 - B2) @ Cm], [Am @ (B1 - B2), Am @ (B1 + B2) @ Cm]])
                if np.linalg.norm(Ut_rec - Ut_try) < 1e-12:
                    return I2.copy(), gi_try, Am, B1, B2, Cm

    # --- TIER 2B: Singular QZ Pencil Detector & Subbundle Solver (F_U == 0 everywhere, incl. r=1, s=1!) ---
    ga = math.pi * (3.0 - math.sqrt(5.0))
    is_singular_pencil = True
    for t_idx in (1, 2, 3):
        go_t = ry_2x2(0.41 * t_idx) @ rz_2x2(0.73 * t_idx)
        gi_t = rz_2x2(-0.53 * t_idx) @ ry_2x2(0.67 * t_idx)
        Ut_t = np.kron(go_t, np.eye(d)) @ U @ np.kron(gi_t, np.eye(d))
        s00_min = float(np.min(svd(Ut_t[:d, :d], compute_uv=False)))
        s10_min = float(np.min(svd(Ut_t[d:, :d], compute_uv=False)))
        if s00_min > 5e-13 or s10_min > 5e-13:
            is_singular_pencil = False
            break

    def _try_subbundle_solver(go0, gi0, V0_0, V1_0, W0_0, W1_0, r, s, k_seed, mode_vars="both"):
        xi0 = 0.37 * k_seed
        eta0 = -0.59 * k_seed
        DA0 = np.ones(d, dtype=complex); DA0[0] = np.exp(1.0j * xi0); DA0[-1] = np.exp(1.0j * eta0)
        DC0 = np.ones(d, dtype=complex); DC0[0] = np.exp(1.0j * xi0); DC0[-1] = np.exp(-1.0j * eta0)
        Ar = 1.0j * ((V1_0 * DA0[None, :]) @ V0_0.conj().T)
        Cr = -1.0j * ((W0_0 * DC0[None, :]) @ W1_0.conj().T)
        dAr = float(np.angle(np.linalg.det(Ar)))
        dCr = float(np.angle(np.linalg.det(Cr)))
        evAr = np.linalg.eigvals(Ar); evCr = np.linalg.eigvals(Cr)
        iA = I_idx[int(np.argmin(np.abs(np.prod(evAr[I_idx], axis=1) - np.prod(evAr[Ic_idx], axis=1))))]
        iC = I_idx[int(np.argmin(np.abs(np.prod(evCr[I_idx], axis=1) - np.prod(evCr[Ic_idx], axis=1))))]

        def _eval_sub(x):
            if mode_vars == "both":
                go = (rx_2x2(x[0]) @ ry_2x2(x[1])) @ go0
                gi = gi0 @ (rx_2x2(x[2]) @ ry_2x2(x[3]))
                d_xi, d_eta = x[4], x[5]
            elif mode_vars == "out_only":
                go = (rx_2x2(x[0]) @ ry_2x2(x[1])) @ go0
                gi = gi0
                d_xi, d_eta = x[2], x[3]
            else:
                go = go0
                gi = gi0 @ (rx_2x2(x[0]) @ ry_2x2(x[1]))
                d_xi, d_eta = x[2], x[3]
            Ut = np.kron(go, np.eye(d)) @ U @ np.kron(gi, np.eye(d))
            u0, _, vh0 = svd(Ut[:d, :d])
            u10, _, vh10 = svd(Ut[d:, :d])
            u01, _, vh01 = svd(-Ut[:d, d:])
            Wk_raw = vh0[-r:, :].conj().T
            uk_w, _, vhk_w = svd(W0_0[:, :r].conj().T @ Wk_raw)
            W0_k = Wk_raw @ (vhk_w.conj().T @ uk_w.conj().T)
            V1_k = Ut[d:, :d] @ W0_k
            Vk_raw = u0[:, -r:]
            uk_v, _, vhk_v = svd(V0_0[:, :r].conj().T @ Vk_raw)
            V0_k = Vk_raw @ (vhk_v.conj().T @ uk_v.conj().T)
            W1_k = -Ut[:d, d:].conj().T @ V0_k

            Wz0_raw = vh10[-s:, :].conj().T
            uz0, _, vhz0 = svd(W0_0[:, -s:].conj().T @ Wz0_raw)
            W0_z = Wz0_raw @ (vhz0.conj().T @ uz0.conj().T)
            V0_z = Ut[:d, :d] @ W0_z
            Wz1_raw = vh01[-s:, :].conj().T
            uz1, _, vhz1 = svd(W1_0[:, -s:].conj().T @ Wz1_raw)
            W1_z = Wz1_raw @ (vhz1.conj().T @ uz1.conj().T)
            V1_z = Ut[d:, d:] @ W1_z

            Q00_M = (u0[:, :-r] @ vh0[:-r, :]) - (V0_z @ W0_z.conj().T)
            Q10_M = (u10[:, :-s] @ vh10[:-s, :]) - (V1_k @ W0_k.conj().T)
            Q01_M = (u01[:, :-s] @ vh01[:-s, :]) - (V0_k @ W1_k.conj().T)
            Gk = np.eye(r, dtype=complex); Gk[0, 0] = np.exp(1.0j * (xi0 + d_xi))
            Hz = np.eye(s, dtype=complex); Hz[-1, -1] = np.exp(1.0j * (eta0 + d_eta))
            Am = 1.0j * (Q10_M @ Q00_M.conj().T + V1_k @ Gk @ V0_k.conj().T + V1_z @ Hz @ V0_z.conj().T)
            Cm = -1.0j * (Q00_M.conj().T @ Q01_M + W0_k @ Gk @ W1_k.conj().T + W0_z @ Hz.conj().T @ W1_z.conj().T)
            return Am, Cm, go, gi, Ut

        def _res_sub(x):
            Am, Cm, _, _, _ = _eval_sub(x)
            dA = dAr + float(np.angle(np.linalg.det(Ar.conj().T @ Am)))
            dC = dCr + float(np.angle(np.linalg.det(Cr.conj().T @ Cm)))
            evA = np.linalg.eigvals(Am); _, cA = linear_sum_assignment(np.abs(evAr[:, None] - evA[None, :])); evA = evA[cA]
            evC = np.linalg.eigvals(Cm); _, cC = linear_sum_assignment(np.abs(evCr[:, None] - evC[None, :])); evC = evC[cC]
            return np.array([
                float(np.imag(np.exp(-0.5j * dA) * np.prod(evA[iA]))),
                float(np.imag(np.exp(-0.5j * dC) * np.prod(evC[iC]))),
            ], dtype=np.float64)

        n_vars = 6 if mode_vars == "both" else 4
        sol = least_squares(_res_sub, np.zeros(n_vars), method="trf", xtol=1e-14, ftol=1e-14, gtol=1e-14, max_nfev=65)
        if float(np.linalg.norm(sol.fun)) < 1e-12:
            Am, Cm, go, gi, Ut = _eval_sub(sol.x)
            if (
                np.linalg.norm(Am.conj().T @ Am - np.eye(d)) < 1e-11
                and np.linalg.norm(Cm.conj().T @ Cm - np.eye(d)) < 1e-11
                and min_half_product_err(Am) < 1e-11
                and min_half_product_err(Cm) < 1e-11
            ):
                B1 = Ut[:d, :d] + Am.conj().T @ Ut[d:, :d]
                B2 = Ut[:d, :d] - Am.conj().T @ Ut[d:, :d]
                Ut_rec = 0.5 * np.block([[B1 + B2, (B1 - B2) @ Cm], [Am @ (B1 - B2), Am @ (B1 + B2) @ Cm]])
                if (
                    np.linalg.norm(B1.conj().T @ B1 - np.eye(d)) < 1e-10
                    and np.linalg.norm(B2.conj().T @ B2 - np.eye(d)) < 1e-10
                    and np.linalg.norm(Ut_rec - Ut) < 4e-12
                ):
                    return go, gi, Am, B1, B2, Cm
        return None

    if is_singular_pencil:
        for k_pt in range(1, 25):
            go0 = ry_2x2(math.acos(1.0 - 2.0 * k_pt / 25.0)) @ rz_2x2(k_pt * ga)
            gi0 = rz_2x2(-k_pt * 1.6180339887) @ ry_2x2(math.acos(1.0 - 2.0 * ((k_pt * 7) % 24 + 0.5) / 25.0))
            Ut0 = np.kron(go0, np.eye(d)) @ U @ np.kron(gi0, np.eye(d))
            (V0_0, V1_0), th0, (W0h_0, W1h_0) = cossin(Ut0, p=d, q=d, separate=True)
            idx0 = np.argsort(-th0)
            V0_0, V1_0, th0 = V0_0[:, idx0], V1_0[:, idx0], th0[idx0]
            W0_0, W1_0 = W0h_0[idx0, :].conj().T, W1h_0[idx0, :].conj().T
            r = int(np.sum(np.abs(np.cos(th0)) < 1e-9))
            s = int(np.sum(np.abs(np.sin(th0)) < 1e-9))
            if r == 0 or s == 0:
                continue
            ans = _try_subbundle_solver(go0, gi0, V0_0, V1_0, W0_0, W1_0, r, s, k_pt, mode_vars="both")
            if ans is not None:
                return ans

    # --- TIER 3 (with Tier 2C higher-corank & ruling fallback): Unconditional QZ + Polar TRF Polish ---
    # Always run Moler-Stewart QZ unconditionally on (Aw, Bw) even when Aw is singular (vertical rulings v_1 | F_U)!
    n_pre = 4 if d == 4 else 6
    n_fib = 48
    candidates = []
    for k_pt in range(1, n_pre + 1):
        z = 1.0 - 2.0 * k_pt / (n_pre + 1.0)
        th_w = math.acos(z)
        ph_w = k_pt * ga
        w0, w1 = math.cos(0.5 * th_w), np.exp(1.0j * ph_w) * math.sin(0.5 * th_w)
        go0 = su2_from_first_row(w0, w1)
        Aw = w0 * U00 + w1 * U10
        Bw = w0 * U01 + w1 * U11
        Sq, Tq, _, _ = qz(Aw, Bw, output="complex")
        gis = [
            su2_from_first_col(-Tq[sh, sh], Sq[sh, sh])
            for sh in range(min(d, 6))
            if abs(Sq[sh, sh]) + abs(Tq[sh, sh]) > 1e-13
        ]
        if not gis and float(np.min(svd(Aw, compute_uv=False))) < 1e-12:
            gis = [I2.copy()]
        for gi0 in gis:
            Ut0 = np.kron(go0, np.eye(d)) @ U @ np.kron(gi0, np.eye(d))
            u0r, s0r, vh0r = svd(Ut0[:d, :d])
            if float(s0r[-1]) > 1e-7:
                continue
            s10r = svd(Ut0[d:, :d], compute_uv=False)
            if float(s0r[-2]) < 1e-3 or float(s10r[-1]) < 1e-4:
                # Higher-corank or s >= 1 point (score 0.5 so clean regular sheets < 0.5 run first, else inspect!)
                candidates.append((0.5, go0, gi0))
                continue
            vkr, wkr = u0r[:, -1].copy(), vh0r[-1, :].conj().copy()
            Q00p0 = vh0r[:-1, :].conj().T @ u0r[:, :-1].conj().T
            u10_0, _, vh10_0 = svd(Ut0[d:, :d]); Q10_0 = u10_0 @ vh10_0
            u01_0, _, vh01_0 = svd(-Ut0[:d, d:]); Q01_0 = u01_0 @ vh01_0
            u_w, _, _ = svd(np.outer(wkr, wkr.conj()))
            C_base = -1.0j * (Q00p0 + np.outer(wkr, vkr.conj())) @ Q01_0
            xi0 = solve_kummer_monodromy_col0((u_w.conj().T @ C_base @ u_w).T)
            Phi0 = Q00p0 + np.exp(1.0j * xi0) * np.outer(wkr, vkr.conj())
            A0 = 1.0j * (Q10_0 @ Phi0)
            score = min_half_product_err(A0)
            candidates.append((score, go0, gi0))

    candidates.sort(key=lambda item: item[0])
    # Append backup Fibonacci points (unconditional QZ across all sheets) if needed
    for k_pt in range(1, n_fib + 1):
        z = 1.0 - 2.0 * k_pt / (n_fib + 1.0)
        th_w = math.acos(z)
        ph_w = (k_pt + n_pre) * ga
        w0, w1 = math.cos(0.5 * th_w), np.exp(1.0j * ph_w) * math.sin(0.5 * th_w)
        go0 = su2_from_first_row(w0, w1)
        Aw = w0 * U00 + w1 * U10
        Bw = w0 * U01 + w1 * U11
        Sq, Tq, _, _ = qz(Aw, Bw, output="complex")
        added_any = False
        for sh in range(min(d, 6)):
            if abs(Sq[sh, sh]) + abs(Tq[sh, sh]) > 1e-13:
                candidates.append((2.0, go0, su2_from_first_col(-Tq[sh, sh], Sq[sh, sh])))
                added_any = True
        if not added_any and float(np.min(svd(Aw, compute_uv=False))) < 1e-12:
            candidates.append((2.0, go0, I2.copy()))

    for _, go0, gi0 in candidates[:18]:
        Ut0 = np.kron(go0, np.eye(d)) @ U @ np.kron(gi0, np.eye(d))
        (V0_c, V1_c), th_c, (W0h_c, W1h_c) = cossin(Ut0, p=d, q=d, separate=True)
        idxc = np.argsort(-th_c)
        V0_c, V1_c, th_c = V0_c[:, idxc], V1_c[:, idxc], th_c[idxc]
        W0_c, W1_c = W0h_c[idxc, :].conj().T, W1h_c[idxc, :].conj().T
        r_c = int(np.sum(np.abs(np.cos(th_c)) < 1e-13))
        s_c = int(np.sum(np.abs(np.sin(th_c)) < 1e-13))

        # Tier 2C: Higher-corank isotropy (r >= 2 or (r >= 1 and s >= 1), incl. Toffoli/Fredkin/C^kX & rulings)!
        if r_c >= 2 or (r_c >= 1 and s_c >= 1):
            if r_c == 1 and s_c == 1:
                # Check vertical ruling (gi fixed, go varies) and horizontal ruling (go fixed, gi varies)
                Ut_v = np.kron(ry_2x2(0.31) @ go0, np.eye(d)) @ U @ np.kron(gi0, np.eye(d))
                if float(np.min(svd(Ut_v[:d, :d], compute_uv=False))) < 1e-13 and float(np.min(svd(Ut_v[d:, :d], compute_uv=False))) < 1e-13:
                    for t_seed in range(1, 5):
                        ans = _try_subbundle_solver(go0, gi0, V0_c, V1_c, W0_c, W1_c, 1, 1, t_seed, mode_vars="out_only")
                        if ans is not None:
                            return ans
                Ut_h = np.kron(go0, np.eye(d)) @ U @ np.kron(gi0 @ ry_2x2(0.31), np.eye(d))
                if float(np.min(svd(Ut_h[:d, :d], compute_uv=False))) < 1e-13 and float(np.min(svd(Ut_h[d:, :d], compute_uv=False))) < 1e-13:
                    for t_seed in range(1, 5):
                        ans = _try_subbundle_solver(go0, gi0, V0_c, V1_c, W0_c, W1_c, 1, 1, t_seed, mode_vars="in_only")
                        if ans is not None:
                            return ans
            for t_seed in range(6):
                if r_c >= 2:
                    p_init = np.array([0.5 * t_seed, 0.7 * t_seed + 0.3, -0.4 * t_seed, 0.2 * t_seed])
                    G0 = np.exp(1.0j * p_init[3]) * (rz_2x2(p_init[0]) @ ry_2x2(p_init[1]) @ rz_2x2(p_init[2]))
                    V1r = V1_c.copy(); W0r = W0_c.copy()
                    V1r[:, :2] = V1_c[:, :2] @ G0; W0r[:, :2] = W0_c[:, :2] @ G0
                    Ar = 1.0j * (V1r @ V0_c.conj().T); Cr = -1.0j * (W0r @ W1_c.conj().T)
                    dAr, dCr = float(np.angle(np.linalg.det(Ar))), float(np.angle(np.linalg.det(Cr)))
                    evAr, evCr = np.linalg.eigvals(Ar), np.linalg.eigvals(Cr)
                    iA = I_idx[int(np.argmin(np.abs(np.prod(evAr[I_idx], 1) - np.prod(evAr[Ic_idx], 1))))]
                    iC = I_idx[int(np.argmin(np.abs(np.prod(evCr[I_idx], 1) - np.prod(evCr[Ic_idx], 1))))]

                    def _r_u2(dp):
                        p = p_init + dp
                        G2 = np.exp(1.0j * p[3]) * (rz_2x2(p[0]) @ ry_2x2(p[1]) @ rz_2x2(p[2]))
                        V1g = V1_c.copy(); W0g = W0_c.copy()
                        V1g[:, :2] = V1_c[:, :2] @ G2; W0g[:, :2] = W0_c[:, :2] @ G2
                        Am = 1.0j * (V1g @ V0_c.conj().T); Cm = -1.0j * (W0g @ W1_c.conj().T)
                        dA = dAr + float(np.angle(np.linalg.det(Ar.conj().T @ Am)))
                        dC = dCr + float(np.angle(np.linalg.det(Cr.conj().T @ Cm)))
                        evA = np.linalg.eigvals(Am); _, cA = linear_sum_assignment(np.abs(evAr[:, None] - evA[None, :])); evA = evA[cA]
                        evC = np.linalg.eigvals(Cm); _, cC = linear_sum_assignment(np.abs(evCr[:, None] - evC[None, :])); evC = evC[cC]
                        return np.array([
                            float(np.imag(np.exp(-0.5j * dA) * np.prod(evA[iA]))),
                            float(np.imag(np.exp(-0.5j * dC) * np.prod(evC[iC]))),
                        ], dtype=np.float64)

                    sol = least_squares(_r_u2, np.zeros(4), method="trf", xtol=1e-14, ftol=1e-14, gtol=1e-14, max_nfev=65)
                    if float(np.linalg.norm(sol.fun)) < 1e-12:
                        p = p_init + sol.x
                        G2 = np.exp(1.0j * p[3]) * (rz_2x2(p[0]) @ ry_2x2(p[1]) @ rz_2x2(p[2]))
                        V1g = V1_c.copy(); W0g = W0_c.copy()
                        V1g[:, :2] = V1_c[:, :2] @ G2; W0g[:, :2] = W0_c[:, :2] @ G2
                        Am = 1.0j * (V1g @ V0_c.conj().T); Cm = -1.0j * (W0g @ W1_c.conj().T)
                        if min_half_product_err(Am) < 1e-11 and min_half_product_err(Cm) < 1e-11:
                            th_cl = th_c.copy(); th_cl[:r_c] = 0.5 * math.pi
                            B1 = V0_c @ np.diag(np.exp(-1.0j * th_cl)) @ W0g.conj().T
                            B2 = V0_c @ np.diag(np.exp(+1.0j * th_cl)) @ W0g.conj().T
                            Ut_rec = 0.5 * np.block([[B1 + B2, (B1 - B2) @ Cm], [Am @ (B1 - B2), Am @ (B1 + B2) @ Cm]])
                            if np.linalg.norm(Ut_rec - Ut0) < 1e-12:
                                return go0, gi0, Am, B1, B2, Cm
                elif s_c >= 2:
                    p_init = np.array([0.4 * t_seed, 0.5 * t_seed, 0.6 * t_seed + 0.3, -0.3 * t_seed, 0.2 * t_seed])
                    H0_s = np.exp(1.0j * p_init[4]) * (rz_2x2(p_init[1]) @ ry_2x2(p_init[2]) @ rz_2x2(p_init[3]))
                    V1r = V1_c.copy(); W0r = W0_c.copy(); W1r = W1_c.copy()
                    V1r[:, 0] *= np.exp(1.0j * p_init[0]); W0r[:, 0] *= np.exp(1.0j * p_init[0])
                    V1r[:, -2:] = V1_c[:, -2:] @ H0_s; W1r[:, -2:] = W1_c[:, -2:] @ H0_s
                    Ar = 1.0j * (V1r @ V0_c.conj().T); Cr = -1.0j * (W0r @ W1r.conj().T)
                    dAr, dCr = float(np.angle(np.linalg.det(Ar))), float(np.angle(np.linalg.det(Cr)))
                    evAr, evCr = np.linalg.eigvals(Ar), np.linalg.eigvals(Cr)
                    iA = I_idx[int(np.argmin(np.abs(np.prod(evAr[I_idx], 1) - np.prod(evAr[Ic_idx], 1))))]
                    iC = I_idx[int(np.argmin(np.abs(np.prod(evCr[I_idx], 1) - np.prod(evCr[Ic_idx], 1))))]

                    def _r_rs(dp):
                        p = p_init + dp
                        H2_s = np.exp(1.0j * p[4]) * (rz_2x2(p[1]) @ ry_2x2(p[2]) @ rz_2x2(p[3]))
                        V1g = V1_c.copy(); W0g = W0_c.copy(); W1g = W1_c.copy()
                        V1g[:, 0] *= np.exp(1.0j * p[0]); W0g[:, 0] *= np.exp(1.0j * p[0])
                        V1g[:, -2:] = V1_c[:, -2:] @ H2_s; W1g[:, -2:] = W1_c[:, -2:] @ H2_s
                        Am = 1.0j * (V1g @ V0_c.conj().T); Cm = -1.0j * (W0g @ W1g.conj().T)
                        dA = dAr + float(np.angle(np.linalg.det(Ar.conj().T @ Am)))
                        dC = dCr + float(np.angle(np.linalg.det(Cr.conj().T @ Cm)))
                        evA = np.linalg.eigvals(Am); _, cA = linear_sum_assignment(np.abs(evAr[:, None] - evA[None, :])); evA = evA[cA]
                        evC = np.linalg.eigvals(Cm); _, cC = linear_sum_assignment(np.abs(evCr[:, None] - evC[None, :])); evC = evC[cC]
                        return np.array([
                            float(np.imag(np.exp(-0.5j * dA) * np.prod(evA[iA]))),
                            float(np.imag(np.exp(-0.5j * dC) * np.prod(evC[iC]))),
                        ], dtype=np.float64)

                    sol = least_squares(_r_rs, np.zeros(5), method="trf", xtol=1e-14, ftol=1e-14, gtol=1e-14, max_nfev=65)
                    if float(np.linalg.norm(sol.fun)) < 1e-12:
                        p = p_init + sol.x
                        H2_s = np.exp(1.0j * p[4]) * (rz_2x2(p[1]) @ ry_2x2(p[2]) @ rz_2x2(p[3]))
                        V1g = V1_c.copy(); W0g = W0_c.copy(); W1g = W1_c.copy()
                        V1g[:, 0] *= np.exp(1.0j * p[0]); W0g[:, 0] *= np.exp(1.0j * p[0])
                        V1g[:, -2:] = V1_c[:, -2:] @ H2_s; W1g[:, -2:] = W1_c[:, -2:] @ H2_s
                        Am = 1.0j * (V1g @ V0_c.conj().T); Cm = -1.0j * (W0g @ W1g.conj().T)
                        if min_half_product_err(Am) < 1e-11 and min_half_product_err(Cm) < 1e-11:
                            th_cl = th_c.copy(); th_cl[0] = 0.5 * math.pi; th_cl[-s_c:] = 0.0
                            B1 = V0_c @ np.diag(np.exp(-1.0j * th_cl)) @ W0g.conj().T
                            B2 = V0_c @ np.diag(np.exp(+1.0j * th_cl)) @ W0g.conj().T
                            Ut_rec = 0.5 * np.block([[B1 + B2, (B1 - B2) @ Cm], [Am @ (B1 - B2), Am @ (B1 + B2) @ Cm]])
                            if np.linalg.norm(Ut_rec - Ut0) < 1e-12:
                                return go0, gi0, Am, B1, B2, Cm

        # Tier 3: Regular simple corank-1 smooth polar TRF polish
        u0r, s0r, vh0r = svd(Ut0[:d, :d])
        s10r = svd(Ut0[d:, :d], compute_uv=False)
        if float(s0r[-1]) > 1e-6 or float(s0r[-2]) < 1e-7 or float(s10r[-1]) < 1e-4:
            continue
        vkr, wkr = u0r[:, -1].copy(), vh0r[-1, :].conj().copy()
        Q00p0 = vh0r[:-1, :].conj().T @ u0r[:, :-1].conj().T
        u10_0, _, vh10_0 = svd(Ut0[d:, :d]); Q10_0 = u10_0 @ vh10_0
        u01_0, _, vh01_0 = svd(-Ut0[:d, d:]); Q01_0 = u01_0 @ vh01_0
        u_w, _, _ = svd(np.outer(wkr, wkr.conj()))
        C_base = -1.0j * (Q00p0 + np.outer(wkr, vkr.conj())) @ Q01_0
        xi0 = solve_kummer_monodromy_col0((u_w.conj().T @ C_base @ u_w).T)
        Phi0 = Q00p0 + np.exp(1.0j * xi0) * np.outer(wkr, vkr.conj())
        A_ref = 1.0j * (Q10_0 @ Phi0)
        C_ref = -1.0j * (Phi0 @ Q01_0)
        delA_ref = float(np.angle(np.linalg.det(A_ref)))
        delC_ref = float(np.angle(np.linalg.det(C_ref)))
        evA_ref = np.linalg.eigvals(A_ref)
        evC_ref = np.linalg.eigvals(C_ref)
        sA_idx = I_idx[int(np.argmin(np.abs(np.prod(evA_ref[I_idx], axis=1) - np.prod(evA_ref[Ic_idx], axis=1))))]
        sC_idx = I_idx[int(np.argmin(np.abs(np.prod(evC_ref[I_idx], axis=1) - np.prod(evC_ref[Ic_idx], axis=1))))]

        def _res5(x):
            go = (rx_2x2(x[0]) @ ry_2x2(x[1])) @ go0
            gi = gi0 @ (rx_2x2(x[2]) @ ry_2x2(x[3]))
            Ut = np.kron(go, np.eye(d)) @ U @ np.kron(gi, np.eye(d))
            Ut00 = Ut[:d, :d]
            u0, _, vh0 = svd(Ut00)
            vk, wk = u0[:, -1], vh0[-1, :].conj()
            ov_v = np.vdot(vkr, vk)
            if abs(ov_v) > 1e-12:
                vk = vk * np.conj(ov_v / abs(ov_v))
            ov_w = np.vdot(wkr, wk)
            if abs(ov_w) > 1e-12:
                wk = wk * np.conj(ov_w / abs(ov_w))
            z_ker = np.vdot(vk, Ut00 @ wk)
            Q00p = vh0[:-1, :].conj().T @ u0[:, :-1].conj().T
            Phi = Q00p + np.exp(1.0j * (xi0 + x[4])) * np.outer(wk, vk.conj())
            u10, _, vh10 = svd(Ut[d:, :d]); Q10 = u10 @ vh10
            u01, _, vh01 = svd(-Ut[:d, d:]); Q01 = u01 @ vh01
            Am = 1.0j * (Q10 @ Phi)
            Cm = -1.0j * (Phi @ Q01)
            dA = delA_ref + float(np.angle(np.linalg.det(A_ref.conj().T @ Am)))
            dC = delC_ref + float(np.angle(np.linalg.det(C_ref.conj().T @ Cm)))
            evA = np.linalg.eigvals(Am); _, cA = linear_sum_assignment(np.abs(evA_ref[:, None] - evA[None, :])); evA = evA[cA]
            evC = np.linalg.eigvals(Cm); _, cC = linear_sum_assignment(np.abs(evC_ref[:, None] - evC[None, :])); evC = evC[cC]
            rA = float(np.imag(np.exp(-0.5j * dA) * np.prod(evA[sA_idx])))
            rC = float(np.imag(np.exp(-0.5j * dC) * np.prod(evC[sC_idx])))
            return np.array([z_ker.real, z_ker.imag, rA, rC], dtype=np.float64)

        sol = least_squares(_res5, np.zeros(5), method="trf", xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=75)
        if float(np.linalg.norm(sol.fun)) < 1e-13:
            x = sol.x
            go = (rx_2x2(x[0]) @ ry_2x2(x[1])) @ go0
            gi = gi0 @ (rx_2x2(x[2]) @ ry_2x2(x[3]))
            Ut = np.kron(go, np.eye(d)) @ U @ np.kron(gi, np.eye(d))
            (V0, V1), th_cs, (W0h, W1h) = cossin(Ut, p=d, q=d, separate=True)
            idx = np.argsort(-th_cs)
            V0, V1, th_cs = V0[:, idx], V1[:, idx], th_cs[idx]
            W0, W1 = W0h[idx, :].conj().T, W1h[idx, :].conj().T
            if abs(math.cos(float(th_cs[0]))) < 1e-13:
                th_cs[0] = 0.5 * math.pi
                u0, _, vh0 = svd(Ut[:d, :d])
                vk, wk = u0[:, -1], vh0[-1, :].conj()
                ov_v = np.vdot(vkr, vk); vk = vk * np.conj(ov_v / abs(ov_v))
                ov_w = np.vdot(wkr, wk); wk = wk * np.conj(ov_w / abs(ov_w))
                Q00p = vh0[:-1, :].conj().T @ u0[:, :-1].conj().T
                Phi = Q00p + np.exp(1.0j * (xi0 + x[4])) * np.outer(wk, vk.conj())
                u10, _, vh10 = svd(Ut[d:, :d]); Q10 = u10 @ vh10
                Am_target = 1.0j * (Q10 @ Phi)
                e_xi = np.vdot(V1[:, 0], (-1.0j * Am_target) @ V0[:, 0])
                e_xi = e_xi / abs(e_xi)
                Dxi = np.ones(d, dtype=complex); Dxi[0] = e_xi
                V1_xi = V1 * Dxi[None, :]; W0_xi = W0 * Dxi[None, :]; W1_xi = W1.copy()
                Am = 1.0j * (V1_xi @ V0.conj().T)
                Cm = -1.0j * (W0_xi @ W1_xi.conj().T)
                if (min_half_product_err(Am) >= 1e-11 or min_half_product_err(Cm) >= 1e-11) and math.sin(float(th_cs[-1])) < 1e-3:
                    e_eta = np.vdot(V1_xi[:, -1], (-1.0j * Am_target) @ V0[:, -1])
                    if abs(e_eta) > 1e-12:
                        ph_eta = e_eta / abs(e_eta)
                        V1_xi[:, -1] *= ph_eta
                        W1_xi[:, -1] *= ph_eta
                        Am = 1.0j * (V1_xi @ V0.conj().T)
                        Cm = -1.0j * (W0_xi @ W1_xi.conj().T)
                if min_half_product_err(Am) < 1e-11 and min_half_product_err(Cm) < 1e-11:
                    B1 = V0 @ np.diag(np.exp(-1.0j * th_cs)) @ W0_xi.conj().T
                    B2 = V0 @ np.diag(np.exp(+1.0j * th_cs)) @ W0_xi.conj().T
                    Ut_rec = 0.5 * np.block([[B1 + B2, (B1 - B2) @ Cm], [Am @ (B1 - B2), Am @ (B1 + B2) @ Cm]])
                    if np.linalg.norm(Ut_rec - Ut) < 4e-12:
                        return go, gi, Am, B1, B2, Cm

    # --- TIER 3B: Unwrapped 1D QZ-Sheet Meridian Bisection + cossin Micro-eta Polish ---
    # Pass 1 (s2_floor=1e-3) selects O(1)-regular sheets immediately and avoids near-colliding rulings;
    # Pass 2 (s2_floor=3e-13) runs only when all sheets have s0[-2] = O(eps) (e.g. near-repeated-eig multiplexors).
    for s2_floor in (1e-3, 3e-13):
        for m_idx in range(1, 9):
            go_base = ry_2x2(0.41 * m_idx) @ rz_2x2(0.73 * m_idx)
            wa, wb = go_base[0, 0], go_base[0, 1]
            Sq_b, Tq_b, _, _ = qz(wa * U00 + wb * U10, wa * U01 + wb * U11, output="complex")
            sh_cands = []
            for sh in range(d):
                if abs(Sq_b[sh, sh]) + abs(Tq_b[sh, sh]) < 1e-13:
                    continue
                gi_b0 = su2_from_first_col(-Tq_b[sh, sh], Sq_b[sh, sh])
                Ut_b0 = np.kron(go_base, np.eye(d)) @ U @ np.kron(gi_b0, np.eye(d))
                u0_b, s0_b, vh0_b = svd(Ut_b0[:d, :d])
                s10_b = svd(Ut_b0[d:, :d], compute_uv=False)
                if float(s0_b[-1]) > 1e-10 or float(s0_b[-2]) < max(s2_floor, 50.0 * float(s0_b[-1])) or float(s10_b[-1]) < 1e-15:
                    continue
                sh_cands.append((float(s0_b[-2]), gi_b0, u0_b, vh0_b))
            sh_cands.sort(key=lambda item: -item[0])

            for _, gi_b0, u0_b, vh0_b in sh_cands:
                vkr_b, wkr_b = u0_b[:, -1].copy(), vh0_b[-1, :].conj().copy()

                def _align_su2_col0(g_cand, g_ref):
                    ov_g = np.vdot(g_ref[:, 0], g_cand[:, 0])
                    if abs(ov_g) > 1e-12:
                        ph_g = ov_g / abs(ov_g)
                        return g_cand @ np.array([[np.conj(ph_g), 0.0], [0.0, ph_g]], dtype=complex)
                    return g_cand

                def _eval_meridian(t_ang, gi_prev, A_prev, dA_prev, n_kummer=54, use_qz=True):
                    go_t = ry_2x2(t_ang) @ go_base
                    Aw_t = go_t[0, 0] * U00 + go_t[0, 1] * U10
                    Bw_t = go_t[0, 0] * U01 + go_t[0, 1] * U11
                    best_gi = gi_prev
                    if use_qz:
                        S1_t, T1_t, _, _ = qz(Aw_t, Bw_t, output="complex")
                        cands_g = []
                        for j in range(d):
                            if abs(S1_t[j, j]) + abs(T1_t[j, j]) < 1e-14:
                                continue
                            gc = _align_su2_col0(su2_from_first_col(-T1_t[j, j], S1_t[j, j]), gi_prev)
                            cands_g.append((abs(np.vdot(gi_prev[:, 0], gc[:, 0])), gc))
                        cands_g.sort(key=lambda item: -item[0])
                        for _, gc in cands_g:
                            sc = svd(gc[0, 0] * Aw_t + gc[1, 0] * Bw_t, compute_uv=False)
                            if float(sc[-1]) < 1e-5 and float(sc[-2]) > max(0.3 * s2_floor, 30.0 * float(sc[-1])):
                                best_gi = gc
                                break
                        else:
                            for _, gc in cands_g:
                                sc = svd(gc[0, 0] * Aw_t + gc[1, 0] * Bw_t, compute_uv=False)
                                if float(sc[-1]) < 1e-5 and float(sc[-2]) > max(3e-13, 30.0 * float(sc[-1])):
                                    best_gi = gc
                                    break
                    for _ in range(4):
                        u0s, s0s, vh0s = svd(best_gi[0, 0] * Aw_t + best_gi[1, 0] * Bw_t)
                        if float(s0s[-2]) < 3e-13:
                            return None
                        if float(s0s[-1]) < 1e-14:
                            break
                        vks, wks = u0s[:, -1], vh0s[-1, :].conj()
                        av, bv = np.vdot(vks, Aw_t @ wks), np.vdot(vks, Bw_t @ wks)
                        if abs(av) + abs(bv) < 1e-16:
                            break
                        best_gi = _align_su2_col0(su2_from_first_col(-bv, av), gi_prev)
                    Ut_t = np.kron(go_t, np.eye(d)) @ U @ np.kron(best_gi, np.eye(d))
                    u0_t, s0_t, vh0_t = svd(Ut_t[:d, :d])
                    if float(s0_t[-1]) > 1e-11 or float(s0_t[-2]) < max(3e-13, 50.0 * float(s0_t[-1])):
                        return None
                    vk_t, wk_t = u0_t[:, -1], vh0_t[-1, :].conj()
                    ov_v = np.vdot(vkr_b, vk_t)
                    if abs(ov_v) > 1e-12:
                        vk_t = vk_t * np.conj(ov_v / abs(ov_v))
                    ov_w = np.vdot(wkr_b, wk_t)
                    if abs(ov_w) > 1e-12:
                        wk_t = wk_t * np.conj(ov_w / abs(ov_w))
                    Q00p = vh0_t[:-1, :].conj().T @ u0_t[:, :-1].conj().T
                    u10_t, s10_t, vh10_t = svd(Ut_t[d:, :d])
                    if float(s10_t[-1]) < 1e-15:
                        return None
                    Q10 = u10_t @ vh10_t
                    u01_t, _, vh01_t = svd(-Ut_t[:d, d:])
                    Q01 = u01_t @ vh01_t
                    u_w, _, _ = svd(np.outer(wk_t, wk_t.conj()))
                    Cb = -1.0j * (Q00p + np.outer(wk_t, vk_t.conj())) @ Q01
                    xi_t = solve_kummer_monodromy_col0((u_w.conj().T @ Cb @ u_w).T, n_iter=n_kummer)
                    Phi = Q00p + np.exp(1.0j * xi_t) * np.outer(wk_t, vk_t.conj())
                    Am_t = 1.0j * (Q10 @ Phi)
                    dA_t = (
                        float(np.angle(np.linalg.det(Am_t)))
                        if A_prev is None
                        else (dA_prev + float(np.angle(np.linalg.det(A_prev.conj().T @ Am_t))))
                    )
                    return f_hat_kummer(Am_t, dA_t), best_gi, Am_t, dA_t, go_t, Ut_t

                p0_m = _eval_meridian(0.0, gi_b0, None, 0.0, n_kummer=54, use_qz=True)
                if p0_m is None:
                    continue
                f_p, gi_p, A_p, dA_p = p0_m[0], p0_m[1], p0_m[2], p0_m[3]
                ts = np.linspace(0.0, 2.0 * math.pi, 49)
                for tv in ts[1:]:
                    pc = _eval_meridian(float(tv), gi_p, A_p, dA_p, n_kummer=54, use_qz=True)
                    if pc is None:
                        break
                    f_c, gi_c, A_c, dA_c = pc[0], pc[1], pc[2], pc[3]
                    if (f_p <= 0.0 <= f_c) or (f_c <= 0.0 <= f_p):
                        lo_t, hi_t = float(tv - ts[1]), float(tv)
                        flo_t, gi_l, A_l, dA_l = f_p, gi_p, A_p, dA_p
                        pm = pc
                        for b_step in range(48):
                            mid_t = 0.5 * (lo_t + hi_t)
                            pm_try = _eval_meridian(
                                mid_t,
                                gi_l,
                                A_l,
                                dA_l,
                                n_kummer=54,
                                use_qz=(b_step < 2),
                            )
                            if pm_try is None:
                                break
                            pm = pm_try
                            if (flo_t <= 0.0 <= pm[0]) or (flo_t >= 0.0 >= pm[0]):
                                hi_t = mid_t
                            else:
                                lo_t, flo_t, gi_l, A_l, dA_l = mid_t, pm[0], pm[1], pm[2], pm[3]
                        _, gi_m, _, _, go_m, Ut_m = pm
                        (V0, V1), th_cs, (W0h, W1h) = cossin(Ut_m, p=d, q=d, separate=True)
                        idx = np.argsort(-th_cs)
                        V0, V1, th_cs = V0[:, idx], V1[:, idx], th_cs[idx]
                        W0, W1 = W0h[idx, :].conj().T, W1h[idx, :].conj().T
                        if abs(math.cos(float(th_cs[0]))) > 1e-10:
                            f_p, gi_p, A_p, dA_p = f_c, gi_c, A_c, dA_c
                            continue
                        th_cs[0] = 0.5 * math.pi
                        u_w0, _, _ = svd(np.outer(W0[:, 0], W0[:, 0].conj()))

                        def _eval_eta(d_eta, A_ref_e=None, dA_ref_e=0.0, n_kummer=54):
                            V1e, W1e = V1.copy(), W1.copy()
                            if d_eta != 0.0:
                                ph_e = np.exp(1.0j * d_eta)
                                V1e[:, -1] *= ph_e
                                W1e[:, -1] *= ph_e
                            Cb_e = -1.0j * (W0 @ W1e.conj().T)
                            xi_e = solve_kummer_monodromy_col0((u_w0.conj().T @ Cb_e @ u_w0).T, n_iter=n_kummer)
                            Dxi = np.ones(d, dtype=complex)
                            Dxi[0] = np.exp(1.0j * xi_e)
                            W0x = W0 * Dxi[None, :]
                            Am_e = 1.0j * ((V1e * Dxi[None, :]) @ V0.conj().T)
                            Cm_e = -1.0j * (W0x @ W1e.conj().T)
                            dA_e = (
                                float(np.angle(np.linalg.det(Am_e)))
                                if A_ref_e is None
                                else (dA_ref_e + float(np.angle(np.linalg.det(A_ref_e.conj().T @ Am_e))))
                            )
                            return f_hat_kummer(Am_e, dA_e), Am_e, Cm_e, W0x, dA_e

                        _, Am_0, Cm_0, W0x_0, dA0_e = _eval_eta(0.0, n_kummer=54)
                        Am_f, Cm_f, W0x_f = Am_0, Cm_0, W0x_0
                        if min_half_product_err(Am_f) >= 1e-12:
                            s_min_cs = max(float(math.sin(float(th_cs[-1]))), 1e-16)
                            eta_max = min(math.pi, 1.5e-12 / s_min_cs)
                            for rad in (min(1e-5, eta_max), min(1e-3, eta_max), 0.1 * eta_max, eta_max):
                                flo_e, _, _, _, _ = _eval_eta(-rad, Am_0, dA0_e, n_kummer=54)
                                fhi_e, _, _, _, _ = _eval_eta(+rad, Am_0, dA0_e, n_kummer=54)
                                if (flo_e <= 0.0 <= fhi_e) or (fhi_e <= 0.0 <= flo_e):
                                    le, he = -rad, +rad
                                    for e_step in range(50):
                                        me = 0.5 * (le + he)
                                        fme, Am_f, Cm_f, W0x_f, _ = _eval_eta(
                                            me, Am_0, dA0_e, n_kummer=54
                                        )
                                        if abs(fme) < 1e-15:
                                            break
                                        if (flo_e <= 0.0 <= fme) or (flo_e >= 0.0 >= fme):
                                            he = me
                                        else:
                                            le, flo_e = me, fme
                                    break
                        if min_half_product_err(Am_f) < 1e-11 and min_half_product_err(Cm_f) < 1e-11:
                            B1 = V0 @ np.diag(np.exp(-1.0j * th_cs)) @ W0x_f.conj().T
                            B2 = V0 @ np.diag(np.exp(+1.0j * th_cs)) @ W0x_f.conj().T
                            Ut_rec = 0.5 * np.block(
                                [[B1 + B2, (B1 - B2) @ Cm_f], [Am_f @ (B1 - B2), Am_f @ (B1 + B2) @ Cm_f]]
                            )
                            if np.linalg.norm(Ut_rec - Ut_m) < 4e-12:
                                return go_m, gi_m, Am_f, B1, B2, Cm_f
                    f_p, gi_p, A_p, dA_p = f_c, gi_c, A_c, dA_c

    raise RuntimeError("solve_two_sided_qz_lemma_e2 failed to converge!")


# ============================================================================
# 8. Recursive All-n Fixed-Skeleton Gate-List Assemblers (Lemma E3 Splicing)
# ============================================================================

def _compile_pured_recursive(U: np.ndarray, n: int) -> tuple:
    """Closed-form (0 optimization!) Pure Left-D synthesis on fixed skeleton c_n (2, 16, 84, 380, ...)."""
    if n == 2:
        return _compile_2q_pured(U)
    N = n - 1
    d = 1 << N
    g_in, dA_vec, A_bal, B1, B2, C_bal = one_sided_qz_factor(U, balance_left_pured=True)
    QC, dp_C, thC = order_balanced_eigenbasis(C_bal, N)
    QA, dp_A, thA = order_balanced_eigenbasis(A_bal, N)

    z1z2 = np.array([1.0 if (((y >> (N - 1)) & 1) ^ ((y >> (N - 2)) & 1)) == 0 else -1.0 for y in range(d)])

    d1, g_in_sub = _compile_pured_recursive(dp_C[:, None] * QC.conj().T, N)
    gates_in = shift_wires(g_in_sub, 1)
    gates_punc_R = emit_punctured_right_exec(N, thC, 0)

    M0 = QA.conj().T @ B1 @ (QC * d1[None, :])
    M1 = (z1z2[:, None] * QA.conj().T) @ B2 @ (QC * (z1z2 * d1)[None, :])

    evB, QB = unitary_schur_eig(M1 @ M0.conj().T)
    thB = np.angle(evB).astype(np.float64)
    dp_B = np.exp(0.5j * thB)

    d2, g_midR_sub = _compile_pured_recursive(QB.conj().T @ M0, N)
    gates_midR = shift_wires(g_midR_sub, 1)
    gates_mid_ucrz = emit_full_ucrz_exec(N, thB, 0)

    d3, g_midL_sub = _compile_pured_recursive(QB * (dp_B * d2)[None, :], N)
    gates_midL = shift_wires(g_midL_sub, 1)
    gates_punc_L = emit_punctured_left_exec(N, thA, 0)

    d4, g_out_sub = _compile_pured_recursive(QA * (dp_A * d3)[None, :], N)
    gates_out = shift_wires(g_out_sub, 1)

    delta_total = np.concatenate([d4, np.conj(dA_vec) * d4])
    gates = (
        [("U1", 0, g_in.conj().T)]
        + gates_in
        + gates_punc_R
        + [("U1", 0, H2.copy())]
        + gates_midR
        + gates_mid_ucrz
        + gates_midL
        + [("U1", 0, H2.copy())]
        + gates_punc_L
        + gates_out
    )
    return delta_total, gates


def _compile_exact_2sided_recursive(U: np.ndarray, n: int) -> list:
    """Strict Exact synthesis on fixed skeleton kappa_n = c_n + 1 (3, 17, 85, 381, ...)."""
    if n == 2:
        return _compile_2q_exact(U)
    N = n - 1
    d = 1 << N
    g_out, g_in, A_bal, B1, B2, C_bal = solve_two_sided_qz_lemma_e2(U)
    QC, dp_C, thC = order_balanced_eigenbasis(C_bal, N)
    QA, dp_A, thA = order_balanced_eigenbasis(A_bal, N)

    z1z2 = np.array([1.0 if (((y >> (N - 1)) & 1) ^ ((y >> (N - 2)) & 1)) == 0 else -1.0 for y in range(d)])

    d1, g_in_sub = _compile_pured_recursive(dp_C[:, None] * QC.conj().T, N)
    gates_in = shift_wires(g_in_sub, 1)
    gates_punc_R = emit_punctured_right_exec(N, thC, 0)

    M0 = QA.conj().T @ B1 @ (QC * d1[None, :])
    M1 = (z1z2[:, None] * QA.conj().T) @ B2 @ (QC * (z1z2 * d1)[None, :])

    evB, QB = unitary_schur_eig(M1 @ M0.conj().T)
    thB = np.angle(evB).astype(np.float64)
    dp_B = np.exp(0.5j * thB)

    d2, g_midR_sub = _compile_pured_recursive(QB.conj().T @ M0, N)
    gates_midR = shift_wires(g_midR_sub, 1)
    gates_mid_ucrz = emit_full_ucrz_exec(N, thB, 0)

    d3, g_midL_sub = _compile_pured_recursive(QB * (dp_B * d2)[None, :], N)
    gates_midL = shift_wires(g_midL_sub, 1)
    gates_punc_L = emit_punctured_left_exec(N, thA, 0)

    g_out_sub = _compile_exact_2sided_recursive(QA * (dp_A * d3)[None, :], N)
    gates_out = shift_wires(g_out_sub, 1)

    return (
        [("U1", 0, g_in.conj().T)]
        + gates_in
        + gates_punc_R
        + [("U1", 0, H2.copy())]
        + gates_midR
        + gates_mid_ucrz
        + gates_midL
        + [("U1", 0, H2.copy())]
        + gates_punc_L
        + gates_out
        + [("U1", 0, g_out.conj().T)]
    )


def _compile_exact_1sided(
    U: np.ndarray,
    n: int,
    all_levels_1sided: bool = False,
    zopt_base_n3: bool = False,
) -> list:
    """
    1-Sided QZ Strict Exact synthesis:
      - `all_levels_1sided=False, zopt_base_n3=False`: Top-level 1-sided closed-form QZ + (n-1)-qubit Exact_2sided
        giving c_n + 2 = 18 (n=3), 86 (n=4), 382 (n=5).
      - `all_levels_1sided=True, zopt_base_n3=False` : All-level 1-sided closed-form QZ (0 optimization at any level!)
        giving c_n + n - 1 = 18 (n=3), 87 (n=4), 384 (n=5).
      - `zopt_base_n3=True`                          : All-level 1-sided closed-form QZ terminating at n=3 in
        the zero-optimization 17-CNOT `Gr48_9 + Mux_Exact_8` compiler (0 optimization at any level!)
        giving c_n + n - 2 = 17 (n=3), 86 (n=4), 383 (n=5).
    """
    if n == 2:
        return _compile_2q_exact(U)
    if zopt_base_n3 and n == 3:
        return _compile_u8_exact_17_zopt(U)
    N = n - 1
    d = 1 << N
    g_in, _, A_raw, B1, B2, C_bal = one_sided_qz_factor(U, balance_left_pured=False)
    QC, dp_C, thC = order_balanced_eigenbasis(C_bal, N)
    evA, QA = unitary_schur_eig(A_raw)
    thA = np.angle(evA).astype(np.float64)
    dp_A = np.exp(0.5j * thA)

    z1 = np.array([1.0 if ((y >> (N - 1)) & 1) == 0 else -1.0 for y in range(d)])
    z1z2 = np.array([1.0 if (((y >> (N - 1)) & 1) ^ ((y >> (N - 2)) & 1)) == 0 else -1.0 for y in range(d)])

    d1, g_in_sub = _compile_pured_recursive(dp_C[:, None] * QC.conj().T, N)
    gates_in = shift_wires(g_in_sub, 1)
    gates_punc_R = emit_punctured_right_exec(N, thC, 0)

    # Left R_L emits single CNOT_{1->0} -> I_d (+) Z_1; right E_R emits CNOT_{1->0} CNOT_{2->0} -> I_d (+) Z_{12}.
    M0 = QA.conj().T @ B1 @ (QC * d1[None, :])
    M1 = (z1[:, None] * QA.conj().T) @ B2 @ (QC * (z1z2 * d1)[None, :])

    evB, QB = unitary_schur_eig(M1 @ M0.conj().T)
    thB = np.angle(evB).astype(np.float64)
    dp_B = np.exp(0.5j * thB)

    d2, g_midR_sub = _compile_pured_recursive(QB.conj().T @ M0, N)
    gates_midR = shift_wires(g_midR_sub, 1)
    gates_mid_ucrz = emit_full_ucrz_exec(N, thB, 0)

    d3, g_midL_sub = _compile_pured_recursive(QB * (dp_B * d2)[None, :], N)
    gates_midL = shift_wires(g_midL_sub, 1)
    gates_open_L = emit_standard_open_left_exec(N, thA, 0)

    U_out = QA * (dp_A * d3)[None, :]
    if zopt_base_n3:
        g_out_sub = _compile_exact_1sided(U_out, N, all_levels_1sided=True, zopt_base_n3=True)
    elif all_levels_1sided or N == 2:
        g_out_sub = _compile_exact_1sided(U_out, N, all_levels_1sided=True, zopt_base_n3=False)
    else:
        g_out_sub = _compile_exact_2sided_recursive(U_out, N)
    gates_out = shift_wires(g_out_sub, 1)

    return (
        [("U1", 0, g_in.conj().T)]
        + gates_in
        + gates_punc_R
        + [("U1", 0, H2.copy())]
        + gates_midR
        + gates_mid_ucrz
        + gates_midL
        + [("U1", 0, H2.copy())]
        + gates_open_L
        + gates_out
    )


def _compile_gr48_9(U: np.ndarray) -> tuple:
    """
    Closed-form 9-CNOT synthesis into Gr(4,8) = (U(4)(+)U(4)) \\ U(8):
    U == (L_0 (+) L_1) @ C_9 for L_0, L_1 in U(4).
    """
    assert U.shape == (8, 8)
    g_in, _, _, B1, B2, C_bal = one_sided_qz_factor(U, balance_left_pured=False)
    QC, dp_C, thC = order_balanced_eigenbasis(C_bal, 2)
    z1z2 = np.array([1.0, -1.0, -1.0, 1.0])

    d1, g_in_sub = _compile_pured_recursive(dp_C[:, None] * QC.conj().T, 2)
    gates_in = shift_wires(g_in_sub, 1)  # 2 CNOTs
    gates_punc_R = emit_punctured_right_exec(2, thC, 0)  # 2 CNOTs

    M0 = B1 @ (QC * d1[None, :])
    M1 = B2 @ (QC * (z1z2 * d1)[None, :])

    evE, VE = unitary_schur_eig(M1 @ M0.conj().T)
    thE = np.angle(evE).astype(np.float64)

    _, g_midR_sub = _compile_pured_recursive(VE.conj().T @ M0, 2)
    gates_midR = shift_wires(g_midR_sub, 1)  # 2 CNOTs
    # d2 commutes left across diagonal ((D'_E)^H (+) D'_E) and (H_0 x I_4) into U(4)(+)U(4).
    gates_open_mid = emit_standard_open_right_exec(2, thE, 0)  # 3 CNOTs (left CNOT_{1->0} -> I_4 (+) Z_1)

    gates = (
        [("U1", 0, g_in.conj().T)]
        + gates_in
        + gates_punc_R
        + [("U1", 0, H2.copy())]
        + gates_midR
        + gates_open_mid
        + [("U1", 0, H2.copy())]
    )
    return gates, np.ones(8, dtype=complex)


# ============================================================================
# 9. Theorem VI(a): Halmos Closed-6-Cycle 82/83-CNOT Generalized Multiplexors
# ============================================================================

def _halmos_pair_closed_6cycle(M_B: np.ndarray) -> tuple:
    """
    Theorem VI(a): Pair the 8 eigenvalues of M_B = -R_1 R_2 (product of two (4,4)-signature
    reflections, det(R_1 R_2) = +1) into 4 unit-product pairs across ALL 5 degenerate (+1, -1)
    strata {(8,0), (6,2), (4,4), (2,6), (0,8)}, placing them onto Q_3 so c_{010} = c_{101} = 0!
    """
    evB, VB = unitary_schur_eig(M_B)
    angs = np.angle(evB)
    best_cost = 1e300
    best_perm = None
    rem_all = list(range(1, 8))
    for j1 in rem_all:
        s_a1 = angs[0] + angs[j1]
        rem6 = [x for x in rem_all if x != j1]
        for ia in range(6):
            for ib in range(ia + 1, 6):
                i2, j2 = rem6[ia], rem6[ib]
                e1 = float(np.mod(s_a1 - (angs[i2] + angs[j2]) + math.pi, 2.0 * math.pi) - math.pi)
                if e1 * e1 >= best_cost:
                    continue
                rem4 = [x for x in rem6 if x != i2 and x != j2]
                for b1, b2 in (
                    ((rem4[0], rem4[1]), (rem4[2], rem4[3])),
                    ((rem4[0], rem4[2]), (rem4[1], rem4[3])),
                    ((rem4[0], rem4[3]), (rem4[1], rem4[2])),
                ):
                    e2 = float(np.mod((angs[b1[0]] + angs[b1[1]]) - (angs[b2[0]] + angs[b2[1]]) + math.pi, 2.0 * math.pi) - math.pi)
                    c = e1 * e1 + e2 * e2
                    if c < best_cost:
                        best_cost = c
                        perm = [0] * 8
                        perm[0], perm[5] = 0, j1
                        perm[3], perm[6] = i2, j2
                        perm[1], perm[4] = b1[0], b1[1]
                        perm[2], perm[7] = b2[0], b2[1]
                        best_perm = perm
    assert math.sqrt(best_cost) < 1e-10, f"Halmos 6-cycle pairing failed: err={math.sqrt(best_cost):.3e}"
    QB = VB[:, best_perm]
    lam_ord = evB[best_perm]
    thB = np.angle(lam_ord).astype(np.float64)
    k1 = int(round(((thB[0] + thB[5]) - (thB[3] + thB[6])) / (2.0 * math.pi)))
    thB[0] -= 2.0 * math.pi * k1
    k2 = int(round(((thB[1] + thB[4]) - (thB[2] + thB[7])) / (2.0 * math.pi)))
    thB[1] -= 2.0 * math.pi * k2
    dp_B = np.exp(0.5j * thB)
    return QB, dp_B, thB


def _compile_genmux_82_83(U: np.ndarray, exact_mode: bool) -> tuple:
    """
    Theorem VI(a): Closed-form 82-CNOT Pure-D (`exact_mode=False`) and 83-CNOT Strict Exact
    (`exact_mode=True`) synthesis of 4-qubit generalized multiplexors across all 5 Halmos strata!
    """
    assert U.shape == (16, 16)
    d = 8
    z1z2 = np.array([1.0 if (((y >> 2) & 1) ^ ((y >> 1) & 1)) == 0 else -1.0 for y in range(8)])

    if not exact_mode:
        # Pure-D: 1-sided input wire-0 gate g_in suffices for block-diagonal, hollow, diagonal, and u_0 x W_8!
        g_in = find_1sided_qz_gate(U[:8, :8], U[:8, 8:])
        Ut = U @ np.kron(g_in, np.eye(8))
        if np.linalg.norm(Ut[:8, :8]) > 1e-10:
            # Try g_in = -i Y_0 (turns M_0 (+) M_1 into [[0, -M_0], [M_1, 0]])
            g_in = np.array([[0.0, -1.0], [1.0, 0.0]], dtype=complex)
            Ut = U @ np.kron(g_in, np.eye(8))
        assert np.linalg.norm(Ut[:8, :8]) < 1e-10, "GenMux_PureD_82 requires 1-sided wire-0 generalized multiplexor!"
        g_out = I2.copy()
    else:
        t1 = _detect_corank_d_wire0_gates(U)
        assert t1 is not None, "GenMux_Exact_83 requires wire-0 generalized multiplexor (corank-8)!"
        g_out, g_in, Ut = t1

    U01, U10 = Ut[:8, 8:], Ut[8:, :8]
    # Orthogonal-Walsh split of Theorem VI(a):
    evW, QW = unitary_schur_eig(U10 @ U01.conj().T)
    omega = np.angle(evW).astype(np.float64)
    y2_zero = [y for y in range(8) if ((y >> 1) & 1) == 0]
    y2_one = [y for y in range(8) if ((y >> 1) & 1) == 1]
    s2 = 0.125 * float(np.sum(omega[y2_zero]) - np.sum(omega[y2_one]))

    thA = np.empty(8, dtype=np.float64)
    gam_orig = np.empty(8, dtype=np.float64)
    for y in range(8):
        if ((y >> 1) & 1) == 0:
            thA[y] = omega[y] - s2
            gam_orig[y] = +s2
        else:
            thA[y] = omega[y] + s2
            gam_orig[y] = -s2

    pi_23 = [0, 2, 1, 3, 4, 6, 5, 7]
    QA = QW
    dp_A = np.exp(0.5j * thA)
    QC = (U01.conj().T @ QW)[:, pi_23]
    thC = -gam_orig[pi_23]
    dp_C = np.exp(0.5j * thC)
    C_bal = (QC * np.exp(1.0j * thC)[None, :]) @ QC.conj().T
    B1 = U01 @ C_bal.conj().T
    B2 = -B1

    d1, g_in_sub = _compile_pured_recursive(dp_C[:, None] * QC.conj().T, 3)
    gates_in = shift_wires(g_in_sub, 1)  # 16 CNOTs
    gates_punc_R = emit_punctured_right_exec(3, thC, 0)  # 6 CNOTs

    M0 = QA.conj().T @ B1 @ (QC * d1[None, :])
    M1 = (z1z2[:, None] * QA.conj().T) @ B2 @ (QC * (z1z2 * d1)[None, :])

    # M1 @ M0^H == -Z_{12} (M0 Z_{12} M0^H) == -R_1 R_2!
    QB, dp_B, thB = _halmos_pair_closed_6cycle(M1 @ M0.conj().T)

    d2, g_midR_sub = _compile_pured_recursive(QB.conj().T @ M0, 3)
    gates_midR = shift_wires(g_midR_sub, 1)  # 16 CNOTs
    gates_mid_6cyc = emit_closed_6cycle_exec(thB, 0)  # 6 CNOTs

    d3, g_midL_sub = _compile_pured_recursive(QB * (dp_B * d2)[None, :], 3)
    gates_midL = shift_wires(g_midL_sub, 1)  # 16 CNOTs
    gates_punc_L = emit_punctured_left_exec(3, thA, 0)  # 6 CNOTs

    U_out = QA * (dp_A * d3)[None, :]
    if not exact_mode:
        d4, g_out_sub = _compile_pured_recursive(U_out, 3)
        gates_out = shift_wires(g_out_sub, 1)  # 16 CNOTs -> total 82!
        delta_total = np.concatenate([d4, d4])
        gates = (
            [("U1", 0, g_in.conj().T)]
            + gates_in
            + gates_punc_R
            + [("U1", 0, H2.copy())]
            + gates_midR
            + gates_mid_6cyc
            + gates_midL
            + [("U1", 0, H2.copy())]
            + gates_punc_L
            + gates_out
        )
        return gates, delta_total

    g_out_sub = _compile_u8_exact_17_zopt(U_out)
    gates_out = shift_wires(g_out_sub, 1)  # 17 CNOTs (0-opt) -> total 83!
    gates = (
        [("U1", 0, g_in.conj().T)]
        + gates_in
        + gates_punc_R
        + [("U1", 0, H2.copy())]
        + gates_midR
        + gates_mid_6cyc
        + gates_midL
        + [("U1", 0, H2.copy())]
        + gates_punc_L
        + gates_out
        + [("U1", 0, g_out.conj().T)]
    )
    return gates, np.ones(16, dtype=complex)


# ============================================================================
# 9B. Zero-Optimization 7-Pure-D & 8-Exact U(4)(+)U(4)
#     and 17-CNOT Zero-Optimization Strict Exact U(8) Compilers
# ============================================================================

_CNOT12_4 = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex)
_Z1I2_4 = np.kron(Z2, I2)
_J4_HODGE = np.diag([1.0, 1.0, -1.0, -1.0])


def _sim_3q_exec(gates: list) -> np.ndarray:
    """Internal 3-qubit execution-order simulator used only to factor L_0 (+) L_1 = U @ C_9^H."""
    C = np.eye(8, dtype=complex)
    for kind, a, b in gates:
        if kind == "U1":
            C = np.einsum("ab,ibjk->iajk", b, C.reshape(1 << a, 2, 1 << (2 - a), 8)).reshape(8, 8)
        else:
            idx = np.where((np.arange(8) >> (2 - a)) & 1, np.arange(8) ^ (1 << (2 - b)), np.arange(8))
            C = C[idx, :]
    return C


def _su4_normalize_unit(U: np.ndarray) -> tuple:
    detU = np.linalg.det(U)
    phi = float(np.angle(detU)) / 4.0
    phase = np.exp(1.0j * phi)
    for k in range(4):
        cand = np.exp(1.0j * (phi + 0.5 * k * math.pi))
        if abs(np.linalg.det(U / cand) - 1.0) < 1e-12:
            phase = cand
            break
    W = U / phase
    dp = np.exp(0.25j * float(np.angle(np.linalg.det(W))))
    return phase * dp, W / dp


def _compile_mux_pured_7(U: np.ndarray) -> tuple:
    """
    Closed-form 7-CNOT Pure Left-D compiler for ANY L_0 (+) L_1 in U(4)(+)U(4)
    on fixed skeleton ((1,2),(1,2),(0,2),(1,2),(0,2),(1,2),(1,2)) (0 optimization!).
    """
    assert U.shape == (8, 8)
    off_nrm = float(np.hypot(np.linalg.norm(U[:4, 4:]), np.linalg.norm(U[4:, :4])))
    assert off_nrm < 1e-10, f"Mux_PureD_7 requires U in U(4)(+)U(4); off-block norm = {off_nrm:.3e}"
    L0, L1 = U[:4, :4], U[4:, 4:]
    U_rel = L1 @ L0.conj().T
    eta_star = solve_kummer_monodromy_col0(U_rel, n_iter=60)
    dA = np.array([np.exp(1.0j * eta_star), 1.0, 1.0, 1.0], dtype=complex)
    M_bal = dA[:, None] * U_rel

    ev, Q_raw = unitary_schur_eig(M_bal)
    I_idx, Ic_idx, _ = _get_comb_tables(4)
    diffs = np.abs(np.prod(ev[I_idx], axis=1) - np.prod(ev[Ic_idx], axis=1))
    best_r = int(np.argmin(diffs))
    assert float(diffs[best_r]) < 1e-11, f"Kummer balance failed: {diffs[best_r]}"
    perm = [int(I_idx[best_r][0]), int(I_idx[best_r][1]), int(Ic_idx[best_r][0]), int(Ic_idx[best_r][1])]
    QB = Q_raw[:, perm]
    lam = ev[perm]
    th = np.angle(lam).astype(np.float64)
    K_int = int(round(float((th[0] + th[1]) - (th[2] + th[3])) / (2.0 * math.pi)))
    th[0] -= 2.0 * math.pi * K_int
    dp_B = np.exp(0.5j * th)

    c00 = -0.125 * float(th[0] + th[1] + th[2] + th[3])
    c01 = -0.125 * float(th[0] - th[1] + th[2] - th[3])
    c11 = -0.125 * float(th[0] - th[1] - th[2] + th[3])

    dR, gR_2q = _compile_2q_pured(QB.conj().T @ L0)
    WL = (QB * (dp_B * dR)[None, :]) @ _CNOT12_4
    dL, gL_2q = _compile_2q_pured(WL)

    gates = (
        shift_wires(gR_2q, 1)
        + [
            ("U1", 0, rz_2x2(-2.0 * c00)),
            ("CNOT", 0, 2),
            ("U1", 2, rz_2x2(-2.0 * c01)),
            ("CNOT", 1, 2),
            ("U1", 2, rz_2x2(-2.0 * c11)),
            ("CNOT", 0, 2),
        ]
        + shift_wires(gL_2q, 1)
    )
    delta_8 = np.concatenate([dL, np.conj(dA) * dL])
    return gates, delta_8


def _compile_2q_in_C2_exact_threshold_free(V: np.ndarray) -> list:
    """Exact 2-CNOT compiler on fixed skeleton ((0,1),(0,1)) for ANY V in C_2 subset U(4)."""
    phase, (L0, L1), (cx, cy, cz), (R0, R1) = _kak_su4(V)
    s_abs = [abs(math.sin(2.0 * cx)), abs(math.sin(2.0 * cy)), abs(math.sin(2.0 * cz))]
    idx = int(np.argmin(s_abs))
    assert s_abs[idx] < 1e-9, f"Matrix not in C_2: min |sin(2c)| = {s_abs[idx]:.3e}"
    if idx == 0:
        L0, L1 = L0 @ S2.conj().T, L1 @ S2.conj().T
        R0, R1 = S2 @ R0, S2 @ R1
        cx, cy = cy, cx
    elif idx == 2:
        K = rx_2x2(0.5 * math.pi)
        L0, L1 = L0 @ K.conj().T, L1 @ K.conj().T
        R0, R1 = K @ R0, K @ R1
        cy, cz = cz, cy

    ky = int(round(2.0 * cy / math.pi))
    if ky % 2 != 0:
        s_sign = 1.0 if (ky % 4 == 1) else -1.0
        L0 = L0 @ (1.0j * s_sign * Y2)
        L1 = L1 @ Y2
    elif (ky // 2) % 2 != 0:
        phase = -phase

    return [
        ("U1", 0, R0),
        ("U1", 1, R1),
        ("CNOT", 0, 1),
        ("U1", 0, rx_2x2(-2.0 * cx)),
        ("U1", 1, rz_2x2(-2.0 * cz)),
        ("CNOT", 0, 1),
        ("U1", 0, phase * L0),
        ("U1", 1, L1),
    ]


def _eigphases_su4_exact_53bit(X: np.ndarray) -> tuple:
    """
    Threshold-free 7-angle Pigeonhole Hermitian pencil eigenphase extraction on SU(4):
    Since C = (X+X^H)/2 and S = (X-X^H)/(2i) commute and C(4,2) = 6 < 7, at least one angle
    alpha_m = m*pi/7 separates every distinct pair (theta_j, theta_k) in cos(Theta - alpha_m I_4)
    by >= 2*sin(pi/14)*|sin((theta_j - theta_k)/2)| with ZERO clustering thresholds and uniform O(eps_mach) residual!
    """
    C = 0.5 * (X + X.conj().T)
    S = -0.5j * (X - X.conj().T)
    Q, ck_best, sk_best, best_res = None, None, None, 1e300
    for m_ang in range(7):
        ang = m_ang * math.pi / 7.0
        _, Qc = eigh(math.cos(ang) * C + math.sin(ang) * S)
        ck = np.real(np.diag(Qc.conj().T @ C @ Qc))
        sk = np.real(np.diag(Qc.conj().T @ S @ Qc))
        nrm = np.hypot(ck, sk)
        evc = (ck + 1.0j * sk) / np.where(nrm > 0.0, nrm, 1.0)
        res = float(np.linalg.norm(X @ Qc - Qc * evc[None, :]))
        if res < best_res:
            best_res, Q, ck_best, sk_best = res, Qc, ck, sk
            if best_res < 1e-15:
                break
    th = np.array([math.atan2(s, c) for c, s in zip(ck_best, sk_best)], dtype=np.float64)
    ord_idx = np.argsort(th)
    th = th[ord_idx]
    Q = Q[:, ord_idx]
    k_int = int(round(float(np.sum(th)) / (2.0 * math.pi)))
    while k_int > 0:
        th = np.concatenate([[th[3] - 2.0 * math.pi], th[:3]])
        Q = Q[:, [3, 0, 1, 2]]
        k_int -= 1
    while k_int < 0:
        th = np.concatenate([th[1:], [th[0] + 2.0 * math.pi]])
        Q = Q[:, [1, 2, 3, 0]]
        k_int += 1
    th -= float(np.mean(th))
    return th, Q


def _patched_solve_p2_hodge(Z_eig: np.ndarray) -> np.ndarray:
    """Threshold-free Two-Ellipse Reflection solver across all ranks r in {0,1,2,3}."""
    ws = []
    for (i, j) in [(0, 1), (2, 3)]:
        P = np.outer(Z_eig[:, i], Z_eig[:, j].conj())
        Tk = P[:2, :2] + P[2:, 2:]
        ws.append(np.array([np.trace(Tk @ P2) for P2 in (X2, Y2, Z2)], dtype=complex))
    M1 = np.column_stack([ws[0].real, ws[0].imag])
    M2 = np.column_stack([ws[1].real, ws[1].imag])
    M = np.hstack([M1, M2])
    cands = []
    _, _, vh_m1 = svd(M1, full_matrices=True)
    _, _, vh_m2 = svd(M2, full_matrices=True)
    cands.append((vh_m1[-1, :], vh_m2[-1, :]))

    _, _, vh = svd(M, full_matrices=True)
    v0 = vh[3, :]
    J00 = float(v0 @ _J4_HODGE @ v0)
    if abs(J00) < 1e-15:
        n3_1, n3_2 = float(np.linalg.norm(v0[:2])), float(np.linalg.norm(v0[2:]))
        if n3_1 > 1e-14 and n3_2 > 1e-14:
            cands.append((v0[:2] / n3_1, v0[2:] / n3_2))
    for k_idx in (2, 1, 0):
        v1 = vh[k_idx, :]
        J01 = float(v0 @ _J4_HODGE @ v1)
        J11 = float(v1 @ _J4_HODGE @ v1)
        disc = J01 * J01 - J00 * J11
        if disc >= 0.0:
            sq = math.sqrt(disc)
            denom = J01 + (sq if J01 >= 0.0 else -sq)
            if abs(denom) > 1e-15:
                tau = -J00 / denom
                ck = (v0 + tau * v1) / math.hypot(1.0, tau)
                nk1, nk2 = float(np.linalg.norm(ck[:2])), float(np.linalg.norm(ck[2:]))
                if nk1 > 1e-14 and nk2 > 1e-14:
                    cands.append((ck[:2] / nk1, ck[2:] / nk2))
    for k_start in (2, 1):
        Nk = vh[k_start:, :].T
        Gr = 0.5 * (Nk.T @ _J4_HODGE @ Nk + (Nk.T @ _J4_HODGE @ Nk).T)
        evals, Qk = eigh(Gr)
        lmin, lmax = float(evals[0]), float(evals[-1])
        if lmin <= 1e-13 and lmax >= -1e-13:
            if lmax - lmin < 1e-14:
                ck = Nk @ Qk[:, 0]
            else:
                l0c, l1c = min(0.0, lmin), max(0.0, lmax)
                a0 = math.sqrt(l1c / (l1c - l0c))
                a1 = math.sqrt(-l0c / (l1c - l0c))
                ck = Nk @ (a0 * Qk[:, 0] + a1 * Qk[:, -1])
            nk1, nk2 = float(np.linalg.norm(ck[:2])), float(np.linalg.norm(ck[2:]))
            if nk1 > 1e-14 and nk2 > 1e-14:
                cands.append((ck[:2] / nk1, ck[2:] / nk2))

    best_u1, best_u2 = min(cands, key=lambda pair: float(np.linalg.norm(M1 @ pair[0] + M2 @ pair[1])))
    e_mb1 = complex(float(best_u1[0]), -float(best_u1[1]))
    e_mb2 = complex(float(best_u2[0]), -float(best_u2[1]))
    M_blk = np.array(
        [[0.0, e_mb1, 0.0, 0.0], [np.conj(e_mb1), 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, e_mb2], [0.0, 0.0, np.conj(e_mb2), 0.0]],
        dtype=complex,
    )
    P2 = Z_eig @ M_blk @ Z_eig.conj().T
    assert float(np.linalg.norm(P2[:2, :2] + P2[2:, 2:])) < 1e-12
    return P2


def _reconstruct_1cnot_reflection_threshold_free(P: np.ndarray) -> tuple:
    A = 0.5 * (P[:2, :2] + P[:2, :2].conj().T)
    B = P[:2, 2:]
    BR = 0.5 * (B + B.conj().T)
    BI = -0.5j * (B - B.conj().T)
    weights = [
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
        (0.5773502691896258, 0.5773502691896258, 0.5773502691896258),
        (0.5345224838248488, -0.2672612419124244, 0.8017837257372732),
    ]
    best_off = 1e9
    U2 = I2.copy()
    for wa, wr, wi in weights:
        _, Q_cand = eigh(wa * A + wr * BR + wi * BI)
        Ad_c = Q_cand.conj().T @ A @ Q_cand
        Bd_c = Q_cand.conj().T @ B @ Q_cand
        off = abs(Ad_c[0, 1]) + abs(Ad_c[1, 0]) + abs(Bd_c[0, 1]) + abs(Bd_c[1, 0])
        if off < best_off:
            best_off = float(off)
            U2 = Q_cand
            if best_off < 1e-14:
                break
    U2 = U2 / np.sqrt(np.linalg.det(U2) + 0.0j)
    Ad = U2.conj().T @ A @ U2
    Bd = U2.conj().T @ B @ U2
    v0 = np.array([float(np.real(Bd[0, 0])), -float(np.imag(Bd[0, 0])), float(np.real(Ad[0, 0]))])
    v1 = np.array([float(np.real(Bd[1, 1])), -float(np.imag(Bd[1, 1])), float(np.real(Ad[1, 1]))])
    v0 /= float(np.linalg.norm(v0))
    v1 /= float(np.linalg.norm(v1))

    sp, sm = v0 + v1, v0 - v1
    np_v = float(np.linalg.norm(sp))
    nm_v = float(np.linalg.norm(sm))
    alpha = math.atan2(0.5 * nm_v, 0.5 * np_v)
    if np_v >= nm_v:
        e1 = sp / np_v
        f_cand = sm - float(np.dot(sm, e1)) * e1
        if float(np.linalg.norm(f_cand)) > 1e-12:
            f1 = f_cand / float(np.linalg.norm(f_cand))
        else:
            tmp = np.zeros(3)
            tmp[int(np.argmin(np.abs(e1)))] = 1.0
            f1 = np.cross(e1, tmp)
            f1 /= float(np.linalg.norm(f1))
    else:
        f1 = sm / nm_v
        e_cand = sp - float(np.dot(sp, f1)) * f1
        if float(np.linalg.norm(e_cand)) > 1e-12:
            e1 = e_cand / float(np.linalg.norm(e_cand))
        else:
            tmp = np.zeros(3)
            tmp[int(np.argmin(np.abs(f1)))] = 1.0
            e1 = np.cross(tmp, f1)
            e1 /= float(np.linalg.norm(e1))
    g1 = np.cross(e1, f1)

    T_op = (
        np.kron(I2, I2)
        + np.kron(f1[0] * X2 + f1[1] * Y2 + f1[2] * Z2, X2.T)
        + np.kron(g1[0] * X2 + g1[1] * Y2 + g1[2] * Z2, Y2.T)
        + np.kron(e1[0] * X2 + e1[1] * Y2 + e1[2] * Z2, Z2.T)
    )
    _, evecs = eigh(T_op)
    U1 = evecs[:, -1].reshape(2, 2) * math.sqrt(2.0)
    U1 = U1 / np.sqrt(np.linalg.det(U1) + 0.0j)
    return U1, U2, alpha


def _compile_mux_u4_plus_u4_exact_8_blocks(M0: np.ndarray, M1: np.ndarray) -> list:
    """
    Closed-form 8-CNOT Strict Exact compiler for ANY M0 (+) M1 in U(4)(+)U(4)
    on fixed skeleton ((0,1),(1,2),(0,1),(1,2),(1,2),(0,1),(1,2),(1,2)) (0 optimization).
    """
    U_rel = M0.conj().T @ M1
    ph_rel, W = _su4_normalize_unit(U_rel)

    v_im = np.array([[float(np.imag(np.trace(0.5 * (W - W.conj().T) @ np.kron(P, I2)))) for P in (X2, Y2, Z2)]])
    _, _, vh1 = svd(v_im, full_matrices=True)
    e_ker1, e_ker2 = vh1[1, :], vh1[2, :]
    v_re = np.array([float(np.real(np.trace(W @ np.kron(P, I2)))) for P in (X2, Y2, Z2)])
    psi_tr0 = math.atan2(-float(np.dot(v_re, e_ker1)), float(np.dot(v_re, e_ker2)))
    n0 = math.cos(psi_tr0) * e_ker1 + math.sin(psi_tr0) * e_ker2

    def eval_nv(nv):
        _, Qn = eigh(nv[0] * X2 + nv[1] * Y2 + nv[2] * Z2)
        uL = np.column_stack([Qn[:, 1], Qn[:, 0]]).conj().T
        uL /= np.sqrt(np.linalg.det(uL) + 0.0j)
        L0_l = np.kron(uL, I2)
        P1_l = L0_l.conj().T @ _Z1I2_4 @ L0_l
        X_l = W @ P1_l
        th, Q = _eigphases_su4_exact_53bit(X_l)
        pairings = [((0, 3), (1, 2)), ((0, 1), (2, 3)), ((0, 2), (1, 3))]
        be, bp = 1e9, [0, 3, 1, 2]
        for (a, b), (c, d) in pairings:
            ea = 2.0 * abs(math.sin(0.5 * (th[a] + th[b])))
            eb = 2.0 * abs(math.sin(0.5 * (th[c] + th[d])))
            if ea + eb < be:
                be, bp = ea + eb, [a, b, c, d]
        return float(th[0] + th[3]), be, uL, L0_l, P1_l, X_l, Q[:, bp]

    best = eval_nv(n0)
    for e_perp in (vh1[0, :], np.cross(n0, vh1[0, :])):
        if best[1] < 1e-15:
            break
        grid = np.linspace(-0.5 * math.pi, 0.5 * math.pi, 17)
        gvals = [eval_nv(math.cos(float(g)) * n0 + math.sin(float(g)) * e_perp) for g in grid]
        for gv in gvals:
            if gv[1] < best[1]:
                best = gv
        for idx in range(16):
            if (gvals[idx][0] <= 0.0 <= gvals[idx + 1][0]) or (gvals[idx + 1][0] <= 0.0 <= gvals[idx][0]):
                if abs(gvals[idx][0] - gvals[idx + 1][0]) < 1.5:
                    lo, hi, glo = float(grid[idx]), float(grid[idx + 1]), gvals[idx][0]
                    for _ in range(56):
                        if best[1] < 1e-15:
                            break
                        mid = 0.5 * (lo + hi)
                        pm = eval_nv(math.cos(mid) * n0 + math.sin(mid) * e_perp)
                        if pm[1] < best[1]:
                            best = pm
                        if pm[0] == 0.0:
                            break
                        if (glo < 0.0 and pm[0] > 0.0) or (glo > 0.0 and pm[0] < 0.0):
                            hi = mid
                        else:
                            lo, glo = mid, pm[0]
                    break
    pair_err, u_L0, L0, _, X_mat, Z_eig = best[1], best[2], best[3], best[4], best[5], best[6]
    assert pair_err < 1e-13, f"Self-conjugate SU(4) pairing failed: {pair_err:.3e}"

    D_q0 = np.array([[1.0, 0.0], [0.0, ph_rel]], dtype=complex)
    P2 = _patched_solve_p2_hodge(Z_eig)
    Q3 = X_mat @ P2
    U1_1c, U2_1c, alpha_1c = _reconstruct_1cnot_reflection_threshold_free(P2)
    V1_hat = np.kron(U1_1c, U2_1c) @ np.diag([1.0, 1.0, 1.0, -1.0]).astype(complex) @ np.kron(ry_2x2(alpha_1c), I2)
    V1_tilde = L0 @ V1_hat
    Q_inv = V1_hat.conj().T @ Q3 @ V1_hat
    Q_inv = 0.5 * (Q_inv + Q_inv.conj().T)
    _, V_eq = eigh(Q_inv)
    U_Q = V_eq[:, [2, 3, 0, 1]].conj().T
    d_wq, _ = _compile_2q_pured(U_Q)
    W2 = np.diag(np.conj(d_wq)) @ U_Q
    W3 = M0 @ L0.conj().T @ V1_tilde @ W2.conj().T

    _, W2s = _su4_normalize_unit(W2)
    _, W3s = _su4_normalize_unit(W3)

    def kak_g_val(M_su4):
        _, _, (cx, cy, cz), _ = _kak_su4(M_su4)
        return 4.0 * math.sin(2.0 * cx) * math.sin(2.0 * cy) * math.sin(2.0 * cz)

    basis_u0 = [I2, 1.0j * X2, 1.0j * Y2, 1.0j * Z2]
    v2 = np.array([kak_g_val(np.block([[I2, np.zeros((2, 2))], [np.zeros((2, 2)), u]]) @ W2s) for u in basis_u0])
    v3 = np.array([kak_g_val(W3s @ np.block([[I2, np.zeros((2, 2))], [np.zeros((2, 2)), u.conj().T]])) for u in basis_u0])
    n2v, n3v = float(np.linalg.norm(v2)), float(np.linalg.norm(v3))
    r2 = v2 / (n2v if n2v > 0.0 else 1.0)
    r3 = v3 / (n3v if n3v > 0.0 else 1.0)
    _, _, vh_q = svd(np.vstack([r2, r3]), full_matrices=True)
    B2q = vh_q[2:, :].T

    def eval_q_both(qv):
        u0q = qv[0] * I2 + 1.0j * (qv[1] * X2 + qv[2] * Y2 + qv[3] * Z2)
        Sc = np.block([[I2, np.zeros((2, 2))], [np.zeros((2, 2)), u0q]])
        _, _, c2t, _ = _kak_su4(Sc @ W2s)
        _, _, c3t, _ = _kak_su4(W3s @ Sc.conj().T)
        s2a = [math.sin(2.0 * c) for c in c2t]
        s3a = [math.sin(2.0 * c) for c in c3t]
        e2 = min(abs(x) for x in s2a)
        e3 = min(abs(x) for x in s3a)
        return max(e2, e3), e2, e3, s2a[0] * s2a[1] * s2a[2], s3a[0] * s3a[1] * s3a[2]

    best_q = B2q[:, 0]
    best_ne = eval_q_both(best_q)[0]
    for k_a in range(14):
        ang = 2.0 * math.pi * k_a / 14.0
        qc = math.cos(ang) * B2q[:, 0] + math.sin(ang) * B2q[:, 1]
        ec = eval_q_both(qc)[0]
        if ec < best_ne:
            best_ne, best_q = ec, qc

    for which in (2, 3):
        if best_ne <= 1e-14:
            break
        _, e2_cur, e3_cur, _, _ = eval_q_both(best_q)
        if (which == 2 and e2_cur <= 1e-13) or (which == 3 and e3_cur <= 1e-13):
            continue
        r_keep = r3 if which == 2 else r2
        r_fix = r2 if which == 2 else r3
        _, _, vhk = svd(r_keep[None, :], full_matrices=True)
        B3 = vhk[1:, :].T
        y0 = B3.T @ best_q
        ny0 = float(np.linalg.norm(y0))
        y0 = (y0 / ny0) if ny0 > 1e-12 else np.array([1.0, 0.0, 0.0])
        rf_in = B3.T @ r_fix
        rf_perp = rf_in - float(np.dot(rf_in, y0)) * y0
        nrf = float(np.linalg.norm(rf_perp))
        if nrf > 1e-15:
            e_grad = rf_perp / nrf
        else:
            _, _, vhy = svd(y0[None, :], full_matrices=True)
            e_grad = vhy[1, :]
        g_idx = 3 if which == 2 else 4
        for rad in (1e-11, 1e-8, 1e-5, 1e-2, 0.5 * math.pi):
            ql = B3 @ (math.cos(-rad) * y0 + math.sin(-rad) * e_grad)
            qh = B3 @ (math.cos(+rad) * y0 + math.sin(+rad) * e_grad)
            pl_t = eval_q_both(ql)
            ph_t = eval_q_both(qh)
            if pl_t[0] < best_ne:
                best_ne, best_q = pl_t[0], ql
            if ph_t[0] < best_ne:
                best_ne, best_q = ph_t[0], qh
            gl, gh = pl_t[g_idx], ph_t[g_idx]
            if (gl <= 0.0 <= gh) or (gh <= 0.0 <= gl):
                lo, hi, glo = -rad, +rad, gl
                for _ in range(56):
                    if best_ne < 1e-15:
                        break
                    mid = 0.5 * (lo + hi)
                    qm = B3 @ (math.cos(mid) * y0 + math.sin(mid) * e_grad)
                    pm_t = eval_q_both(qm)
                    if pm_t[0] < best_ne:
                        best_ne, best_q = pm_t[0], qm
                    gm = pm_t[g_idx]
                    if gm == 0.0:
                        break
                    if (glo < 0.0 < gm) or (gm < 0.0 < glo):
                        hi = mid
                    else:
                        lo, glo = mid, gm
                break

    qv = best_q
    u0 = qv[0] * I2 + 1.0j * (qv[1] * X2 + qv[2] * Y2 + qv[3] * Z2)
    S_ctrl = np.block([[I2, np.zeros((2, 2))], [np.zeros((2, 2)), u0]])
    g_V2 = shift_wires(_compile_2q_in_C2_exact_threshold_free(S_ctrl @ W2), 1)
    g_V3 = shift_wires(_compile_2q_in_C2_exact_threshold_free(W3 @ S_ctrl.conj().T), 1)
    return [
        ("U1", 1, H2 @ u_L0),
        ("CNOT", 0, 1),
        ("U1", 1, U1_1c.conj().T @ u_L0.conj().T @ H2),
        ("U1", 2, H2 @ U2_1c.conj().T),
        ("CNOT", 1, 2),
        ("U1", 1, H2 @ ry_2x2(-alpha_1c)),
        ("U1", 2, H2.copy()),
        ("CNOT", 0, 1),
        ("U1", 1, H2.copy()),
        *g_V2,
        ("U1", 1, H2.copy()),
        ("CNOT", 0, 1),
        ("U1", 1, H2.copy()),
        *g_V3,
        ("U1", 0, D_q0),
    ]


def _compile_mux_exact_8(U: np.ndarray) -> tuple:
    assert U.shape == (8, 8)
    off_nrm = float(np.hypot(np.linalg.norm(U[:4, 4:]), np.linalg.norm(U[4:, :4])))
    assert off_nrm < 1e-10, f"Mux_Exact_8 requires U in U(4)(+)U(4); off-block norm = {off_nrm:.3e}"
    gates_8 = _compile_mux_u4_plus_u4_exact_8_blocks(U[:4, :4], U[4:, 4:])
    return gates_8, np.ones(8, dtype=complex)


def _compile_u8_exact_17_zopt(U: np.ndarray) -> list:
    """
    Zero-optimization 17-CNOT Strict Exact compiler for ANY U in U(8) (`9` Gr(4,8) + `8` Mux_Exact_8)!
    """
    gates_9, _ = _compile_gr48_9(U)
    C9 = _sim_3q_exec(gates_9)
    L_blk = U @ C9.conj().T
    off_nrm = float(np.hypot(np.linalg.norm(L_blk[:4, 4:]), np.linalg.norm(L_blk[4:, :4])))
    assert off_nrm < 1e-11, f"Gr48_9 right-coset block residual too large: {off_nrm:.3e}"
    gates_8 = _compile_mux_u4_plus_u4_exact_8_blocks(L_blk[:4, :4], L_blk[4:, 4:])
    return gates_9 + gates_8


# ============================================================================
# 10. Unified Public Entry Point
# ============================================================================

def compile_fixed_skeleton(U: np.ndarray, n: int, mode: str) -> tuple:
    """
    Compile target unitary `U` in U(2^n) onto the declared immutable CNOT skeleton
    `DECLARED_SKELETON[(n, mode)]`.

    Returns:
      `(gates, delta_vec)` where:
        - `gates` is an execution-order list of `("U1", q, U2)` and `("CNOT", ctrl, targ)`
        - `delta_vec` has length `2^n` (`np.ones(2^n)` in Exact / SO8 / Gr48 modes; unit-modulus
          diagonal phases in Pure-Left-D modes satisfying `U = diag(delta_vec) @ C`).
    """
    key = (n, mode)
    if key not in DECLARED_SKELETON:
        raise ValueError(f"Unsupported (n, mode) = {key}. Available: {sorted(DECLARED_SKELETON.keys())}")
    U = np.asarray(U)
    dim = 1 << n
    assert U.shape == (dim, dim), f"Expected {(dim, dim)}, got {U.shape}"

    if key == (3, "SO8_real_13"):
        return _compile_so8_real_13(U)

    U_c = U.astype(complex)
    assert np.linalg.norm(U_c.conj().T @ U_c - np.eye(dim)) < 1e-10, "Input U is not unitary!"

    if key == (3, "Mux_PureD_7"):
        return _compile_mux_pured_7(U_c)
    if key == (3, "Mux_Exact_8"):
        return _compile_mux_exact_8(U_c)
    if key == (3, "Gr48_9"):
        return _compile_gr48_9(U_c)
    if mode in ("PureD_16", "PureD_84", "PureD_380"):
        delta_vec, gates = _compile_pured_recursive(U_c, n)
        return gates, delta_vec
    if mode in ("Exact_17_zopt", "Exact_86_zopt", "Exact_383_zopt"):
        gates = _compile_exact_1sided(U_c, n, all_levels_1sided=True, zopt_base_n3=True)
        return gates, np.ones(dim, dtype=complex)
    if mode in ("Exact_17_2sided", "Exact_85_2sided", "Exact_381"):
        gates = _compile_exact_2sided_recursive(U_c, n)
        return gates, np.ones(dim, dtype=complex)
    if mode in ("Exact_18_1sided", "Exact_86_1sided", "Exact_382_1sided"):
        gates = _compile_exact_1sided(U_c, n, all_levels_1sided=False, zopt_base_n3=False)
        return gates, np.ones(dim, dtype=complex)
    if mode in ("Exact_87_all1sided", "Exact_384_all1sided"):
        gates = _compile_exact_1sided(U_c, n, all_levels_1sided=True, zopt_base_n3=False)
        return gates, np.ones(dim, dtype=complex)
    if key == (4, "GenMux_PureD_82"):
        return _compile_genmux_82_83(U_c, exact_mode=False)
    if key == (4, "GenMux_Exact_83"):
        return _compile_genmux_82_83(U_c, exact_mode=True)

    raise ValueError(f"Unhandled mode {key}")
