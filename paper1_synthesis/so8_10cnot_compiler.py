#!/usr/bin/env python3
"""
Exact 10-CNOT fixed-layout compiler for SO(8) using SU(2) single-qubit gates.

Implements Theorem 2 of Paper I ("Thirteen CNOTs for every real three-qubit
gate, and exact unitary synthesis with (5/12) 4^n CNOTs"). Every V in SO(8)
is compiled strictly exactly in closed form on the single fixed layout

    S_10 = ((1,2), (0,1), (0,1), (0,2), (0,2), (0,1), (0,2), (0,1), (0,1), (1,2))

in circuit execution order (gates[0] acts first on |psi>). The construction
combines Pawlowski's Spin(8) triality Cartan decomposition with the fact that
every symplectic factor S in Sp_Paw(2) has real Tr(gamma(S)) and therefore
compiles exactly in 2 CNOTs rather than 4.
"""

import numpy as np
from scipy.linalg import cossin, expm, svd

DECLARED_SKELETON_SO8_10 = (
    (1, 2), (0, 1), (0, 1), (0, 2), (0, 2),
    (0, 1), (0, 2), (0, 1), (0, 1), (1, 2),
)

_I2 = np.eye(2, dtype=complex)
_X = np.array([[0, 1], [1, 0]], dtype=complex)
_Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
_Z = np.array([[1, 0], [0, -1]], dtype=complex)
_PAULI = {"I": _I2, "X": _X, "Y": _Y, "Z": _Z}

# Magic-basis change of coordinates for the two-qubit KAK decomposition.
_M_MAGIC = (1.0 / np.sqrt(2.0)) * np.array([
    [1, 0, 0, 1j],
    [0, 1j, 1, 0],
    [0, 1j, -1, 0],
    [1, 0, 0, -1j],
], dtype=complex)

# One-CNOT magic-basis gate sending SO(4) onto SU(2) x SU(2) (Pawlowski 2025).
_Q_PAW = 0.5 * np.array([
    [1, 1, 1j, 1j],
    [1, -1, 1j, -1j],
    [-1, 1, 1j, -1j],
    [1, 1, -1j, -1j],
], dtype=complex)

# Signed Pauli table defining the Spin(8) triality Lie-algebra automorphism.
_TRIALITY_TABLE = [
    ["+IIY"],
    ["+YXZ", "-YXX"],
    ["+XYX", "+XYZ", "-ZZY"],
    ["-IYZ", "+IYX", "+YZI", "-XIY"],
    ["-ZYX", "-ZYZ", "-XZY", "-YII", "-ZIY"],
    ["-YZZ", "+YZX", "-IYI", "+ZXY", "-YXI", "+XXY"],
    ["-YIX", "-YIZ", "+IXY", "+ZYI", "-YYY", "+XYI", "-IZY"],
]


def _rx(t):
    return np.cos(t / 2.0) * _I2 - 1j * np.sin(t / 2.0) * _X


def _ry(t):
    return np.cos(t / 2.0) * _I2 - 1j * np.sin(t / 2.0) * _Y


def _rz(t):
    return np.cos(t / 2.0) * _I2 - 1j * np.sin(t / 2.0) * _Z


def _kron3(a, b, c):
    return np.kron(np.kron(a, b), c)


def _cnot_2q(ctrl, targ):
    mat = np.zeros((4, 4), dtype=complex)
    for x in range(4):
        bc = (x >> (1 - ctrl)) & 1
        y = x ^ (1 << (1 - targ)) if bc else x
        mat[y, x] = 1.0
    return mat


def eval_circuit(n_qubits, gates):
    """Independently multiply a gate list ('U1', w, U2) / ('CNOT', c, t) in execution order."""
    dim = 1 << n_qubits
    u_tot = np.eye(dim, dtype=complex)
    for g in gates:
        if g[0] == "U1":
            _, wire, u2 = g
            ops = [u2 if q == wire else _I2 for q in range(n_qubits)]
            op = ops[0]
            for nxt in ops[1:]:
                op = np.kron(op, nxt)
            u_tot = op @ u_tot
        elif g[0] == "CNOT":
            _, ctrl, targ = g
            op = np.zeros((dim, dim), dtype=complex)
            for x in range(dim):
                bc = (x >> (n_qubits - 1 - ctrl)) & 1
                y = x ^ (1 << (n_qubits - 1 - targ)) if bc else x
                op[y, x] = 1.0
            u_tot = op @ u_tot
        else:
            raise ValueError(f"Unknown gate kind: {g[0]}")
    return u_tot


def _build_triality_maps():
    f_basis, w_basis = [], []
    for r_idx, row in enumerate(_TRIALITY_TABLE):
        j = r_idx + 2
        for c_idx, token in enumerate(row):
            i = c_idx + 1
            sgn = 1.0 if token[0] == "+" else -1.0
            p = token[1:]
            w_mat = (1j * _kron3(_PAULI[p[0]], _PAULI[p[1]], _PAULI[p[2]])).real
            fji = np.zeros((8, 8))
            fji[j - 1, i - 1] = 1.0
            fji[i - 1, j - 1] = -1.0
            w_basis.append(w_mat)
            f_basis.append(sgn * 2.0 * fji)

    def tau(x_mat):
        out = np.zeros((8, 8))
        for w_mat, f2 in zip(w_basis, f_basis):
            out += (-np.trace(w_mat @ x_mat) / 8.0) * f2
        return out

    def tau_inv(y_mat):
        out = np.zeros((8, 8))
        for w_mat, f2 in zip(w_basis, f_basis):
            out += (-np.trace(f2 @ y_mat) / 8.0) * w_mat
        return out

    return tau, tau_inv


_TAU, _TAU_INV = _build_triality_maps()


def _apply_triality(v_so8, inverse=False):
    """Apply the PSO(8) triality automorphism via a Givens factorization."""
    m_cur = v_so8.copy()
    factors = []
    for col in range(7):
        for row in range(7, col, -1):
            a, b = m_cur[row - 1, col], m_cur[row, col]
            if abs(b) < 1e-15:
                continue
            theta = np.arctan2(b, a)
            giv = np.eye(8)
            c, s = np.cos(theta), np.sin(theta)
            giv[row - 1, row - 1] = c
            giv[row - 1, row] = s
            giv[row, row - 1] = -s
            giv[row, row] = c
            m_cur = giv @ m_cur
            factors.append((row + 1, row, theta))
    neg_idx = [i for i in range(8) if m_cur[i, i] < 0]
    for k in range(0, len(neg_idx), 2):
        factors.append((neg_idx[k + 1] + 1, neg_idx[k] + 1, np.pi))

    fn = _TAU_INV if inverse else _TAU
    out = np.eye(8)
    for j, i, th in factors:
        fji = np.zeros((8, 8))
        fji[j - 1, i - 1] = 1.0
        fji[i - 1, j - 1] = -1.0
        out = out @ expm(th * fn(fji))
    return out


def _simultaneous_real_sym_diag(r_re, r_im):
    """
    Simultaneously orthogonally diagonalize commuting 4x4 real symmetric matrices
    r_re, r_im (real and imaginary parts of M_sym = U_m^T U_m).
    Trying several non-commensurate projection angles avoids accidental eigenvalue
    collisions in a single linear combination.
    """
    m_sym = r_re + 1j * r_im
    off_err = np.inf
    for ang in (0.62831853, 1.11111111, 0.27182818, 2.09439510, 0.50505050):
        _, orth = np.linalg.eigh(np.cos(ang) * r_re + np.sin(ang) * r_im)
        d_mat = orth.T @ m_sym @ orth
        off_err = np.linalg.norm(d_mat - np.diag(np.diag(d_mat)), ord="fro")
        if off_err < 1e-12:
            if np.linalg.det(orth) < 0:
                orth[:, 0] *= -1.0
            return orth
    raise RuntimeError(f"Simultaneous orthogonal diagonalization failed (off_err={off_err:.2e})")


def _compile_kak_2cnot(u4, w0, w1):
    """
    Exact 2-CNOT gate compiler for any u4 in SU(4) with real Tr(gamma(u4))
    (in particular every element of Sp_Paw(2)).
    """
    u_m = _M_MAGIC.conj().T @ u4 @ _M_MAGIC
    m_sym = u_m.T @ u_m
    r_re = 0.5 * (m_sym.real + m_sym.real.T)
    r_im = 0.5 * (m_sym.imag + m_sym.imag.T)
    o2 = _simultaneous_real_sym_diag(r_re, r_im)

    d2 = np.diag(o2.T @ m_sym @ o2)
    d2 = d2 / np.abs(d2)
    d_diag = np.exp(0.5j * np.angle(d2))

    # Resolve the 16 sign choices for the square roots of d2 so O1 lies in SO(4).
    o1 = None
    for mask in range(16):
        s_vec = np.array([-1.0 if (mask >> b) & 1 else 1.0 for b in range(4)])
        d_try = d_diag * s_vec
        o1_try = u_m @ o2 @ np.diag(d_try.conj())
        if np.linalg.norm(o1_try.imag) < 1e-10 and abs(np.linalg.det(o1_try.real) - 1.0) < 1e-10:
            d_diag = d_try
            u_o, _, vh_o = svd(o1_try.real)
            o1 = u_o @ vh_o
            if np.linalg.det(o1) < 0:
                o1[:, 0] *= -1.0
            break
    if o1 is None:
        raise RuntimeError("Could not align left SO(4) factor in 2-CNOT KAK decomposition")

    def _factor_tensor_u2(mat4):
        resh = mat4.reshape(2, 2, 2, 2).transpose(0, 2, 1, 3).reshape(4, 4)
        u_s, s_v, vh_s = svd(resh)
        if s_v[1] > 1e-11:
            raise RuntimeError(f"Expected product gate, got second singular value {s_v[1]:.2e}")
        a = u_s[:, 0].reshape(2, 2) * np.sqrt(s_v[0])
        b = vh_s[0, :].reshape(2, 2) * np.sqrt(s_v[0])
        ua, _, vha = svd(a)
        a = ua @ vha
        ub, _, vhb = svd(b)
        b = ub @ vhb
        ov = np.trace(np.kron(a, b).conj().T @ mat4) / 4.0
        return (ov / abs(ov)) * a, b

    a1, b1 = _factor_tensor_u2(_M_MAGIC @ o1 @ _M_MAGIC.conj().T)
    a2, b2 = _factor_tensor_u2(_M_MAGIC @ o2.T @ _M_MAGIC.conj().T)

    xx, yy, zz = np.kron(_X, _X), np.kron(_Y, _Y), np.kron(_Z, _Z)
    k_ent = _M_MAGIC @ np.diag(d_diag) @ _M_MAGIC.conj().T
    log_k = _M_MAGIC @ np.diag(1j * np.angle(d_diag)) @ _M_MAGIC.conj().T
    x_c = (-1j * np.trace(xx @ log_k) / 4.0).real
    y_c = (-1j * np.trace(yy @ log_k) / 4.0).real
    z_c = (-1j * np.trace(zz @ log_k) / 4.0).real
    k_rec = expm(1j * (x_c * xx + y_c * yy + z_c * zz))
    g_ph = np.trace(k_rec.conj().T @ k_ent) / 4.0
    g_ph /= abs(g_ph)

    # Identify the vanishing Weyl coordinate (modulo pi/2) guaranteed by Im Tr(gamma) = 0.
    coords = (x_c, y_c, z_c)
    best_axis = None
    for ax_idx in range(3):
        for k_shift in (-2, -1, 0, 1, 2):
            if abs(coords[ax_idx] - k_shift * (np.pi / 2.0)) < 1e-8:
                best_axis = (ax_idx, k_shift)
                break
        if best_axis is not None:
            break
    if best_axis is None:
        raise RuntimeError(f"No vanishing KAK coordinate found: {coords}")

    ax_idx, k_shift = best_axis
    if ax_idx == 1:
        w_loc, a_val, c_val, p_1q = _I2, x_c, z_c, _Y
    elif ax_idx == 2:
        w_loc, a_val, c_val, p_1q = _rx(np.pi / 2.0), x_c, y_c, _Z
    else:
        w_loc, a_val, c_val, p_1q = _rz(np.pi / 2.0), y_c, z_c, _X

    ks = k_shift % 4
    if ks == 0:
        sh0, sh1 = _I2, _I2
    elif ks == 1:
        sh0, sh1 = 1j * p_1q, p_1q
    elif ks == 2:
        sh0, sh1 = -_I2, _I2
    else:
        sh0, sh1 = -1j * p_1q, p_1q

    l_left_0 = g_ph * (a1 @ sh0 @ w_loc.conj().T)
    l_left_1 = b1 @ sh1 @ w_loc.conj().T
    l_mid_0 = _rx(-2.0 * a_val)
    l_mid_1 = _rz(-2.0 * c_val)
    l_right_0 = w_loc @ a2
    l_right_1 = w_loc @ b2

    return [
        ("U1", w0, l_right_0), ("U1", w1, l_right_1),
        ("CNOT", w0, w1),
        ("U1", w0, l_mid_0), ("U1", w1, l_mid_1),
        ("CNOT", w0, w1),
        ("U1", w0, l_left_0), ("U1", w1, l_left_1),
    ]


def _csd_3_5_canonical(m8):
    """
    Canonical (3, 5) cosine-sine decomposition on SO(8) / (SO(3) x SO(5)).
    Uses -I_8 = (-I_3) (+) (-I_5) whenever det(U2) < 0 or det(V2) < 0 so that
    the unit entries B[3,3] = B[4,4] = +1 are preserved across all strata.
    """
    u_cs, cs_m, vh_cs = cossin(m8, p=3, q=3, separate=False)
    u1, u2 = u_cs[:3, :3].copy(), u_cs[3:, 3:].copy()
    v1, v2 = vh_cs[:3, :3].copy(), vh_cs[3:, 3:].copy()
    b_mat = cs_m.copy()

    if np.linalg.det(u2) < 0:
        u1 *= -1.0
        u2 *= -1.0
    if np.linalg.det(v2) < 0:
        v1 *= -1.0
        v2 *= -1.0

    if np.linalg.det(u1) < 0:
        u1[:, 2] *= -1.0
        v1[2, :] *= -1.0
        b_mat[2, :] *= -1.0
        b_mat[:, 2] *= -1.0
        d5 = np.diag([-1.0, 1.0, 1.0, 1.0, -1.0])
        d8 = np.block([[np.eye(3), np.zeros((3, 5))], [np.zeros((5, 3)), d5]])
        u2 = u2 @ d5
        v2 = d5 @ v2
        b_mat = d8 @ b_mat @ d8

    l_blk = np.block([[u1, np.zeros((3, 5))], [np.zeros((5, 3)), u2]])
    r_blk = np.block([[v1, np.zeros((3, 5))], [np.zeros((5, 3)), v2]])
    return l_blk, b_mat, r_blk


def compile_so8_10cnot(v_so8):
    """
    Compile any V in SO(8) into an exact elementary gate list on the fixed
    10-CNOT skeleton DECLARED_SKELETON_SO8_10 (in execution order).
    """
    m_mag = np.kron(_I2, _Q_PAW)
    p_perm = np.eye(8)[[0, 1, 4, 2, 3, 5, 7, 6], :]

    tv = _apply_triality(v_so8, inverse=False)
    tv_p = p_perm @ tv @ p_perm.T
    lv, bv, rv = _csd_3_5_canonical(tv_p)

    c0, c1, c2 = bv[0, 0], bv[1, 1], bv[2, 2]
    s0, s1, s2 = bv[5, 0], bv[6, 1], bv[7, 2]
    a1 = np.arctan2(s0, -c0)
    a2 = np.arctan2(s1, +c1)
    a3 = np.arctan2(s2, -c2)

    # Central 4-CNOT Cartan torus gate T(a1, a2, a3) (Pawlowski 2025, Lemma 5.3).
    gates_ua = [
        ("CNOT", 0, 2),
        ("U1", 0, _rx(np.pi / 2.0)), ("U1", 2, _rz(a1)),
        ("CNOT", 0, 2),
        ("U1", 0, _ry(np.pi / 2.0)), ("U1", 1, _rx(np.pi / 2.0)), ("U1", 2, _rx(np.pi / 2.0)),
        ("CNOT", 0, 1),
        ("U1", 0, _rx(a2)), ("U1", 2, _ry(a3)),
        ("CNOT", 0, 2),
    ]
    u_a_mat = eval_circuit(3, gates_ua)
    a_real = (m_mag.conj().T @ u_a_mat @ m_mag).real
    ta_p = p_perm @ _apply_triality(a_real, inverse=False) @ p_perm.T
    la, ba, ra = _csd_3_5_canonical(ta_p)
    if np.linalg.norm(bv - ba) > 1e-11:
        raise RuntimeError(f"Cartan CSD mismatch: {np.linalg.norm(bv - ba):.2e}")

    kl = _apply_triality(p_perm.T @ (lv @ la.T) @ p_perm, inverse=True)
    kr = _apply_triality(p_perm.T @ (ra.T @ rv) @ p_perm, inverse=True)
    prod_real = kl @ a_real @ kr
    sgn_v = 1.0 if np.linalg.norm(prod_real - v_so8) < np.linalg.norm(prod_real + v_so8) else -1.0

    def _factor_sp2_su2(k_so8):
        w8 = m_mag @ k_so8 @ m_mag.conj().T
        resh = w8.reshape(4, 2, 4, 2).transpose(0, 2, 1, 3).reshape(16, 4)
        u_s, s_v, vh_s = svd(resh)
        if s_v[1] > 1e-11:
            raise RuntimeError(f"Expected Sp_Paw(2) x SU(2) factor, s[1]={s_v[1]:.2e}")
        s4 = u_s[:, 0].reshape(4, 4) * np.sqrt(s_v[0])
        u2 = vh_s[0, :].reshape(2, 2) * np.sqrt(s_v[0])
        us4, _, vhs4 = svd(s4)
        s4 = us4 @ vhs4
        uu2, _, vhu2 = svd(u2)
        u2 = uu2 @ vhu2
        ov = np.trace(np.kron(s4, u2).conj().T @ w8) / 8.0
        s4 = (ov / abs(ov)) * s4
        ph = np.sqrt(np.linalg.det(u2))
        u2 = u2 / ph
        s4 = s4 * ph
        omega2 = np.kron(_I2, np.array([[0, 1], [-1, 0]], dtype=complex))
        if np.linalg.norm(s4.T @ omega2 @ s4 + omega2) < 1e-8:
            s4 = s4 * 1j
            u2 = u2 * (-1j)
        return s4, u2

    s1_mat, u1_mat = _factor_sp2_su2(kl)
    s2_mat, u2_mat = _factor_sp2_su2(kr)
    if sgn_v < 0:
        u1_mat = -u1_mat

    gates_s1 = _compile_kak_2cnot(s1_mat, 0, 1) + [("U1", 2, u1_mat)]
    gates_s2 = _compile_kak_2cnot(s2_mat, 0, 1) + [("U1", 2, u2_mat)]

    # Exact 1-CNOT decomposition of Q_PAW on wires (1, 2).
    l_in_1, l_in_2 = _rx(np.pi / 2.0), _rz(-np.pi / 2.0)
    r_in_1, r_in_2 = _rx(-np.pi), _rz(-np.pi / 2.0) @ _rx(np.pi / 2.0)
    if np.linalg.norm(np.kron(r_in_1, r_in_2) @ _cnot_2q(0, 1) @ np.kron(l_in_1, l_in_2) - _Q_PAW) > 1e-12:
        r_in_2 = _rx(np.pi / 2.0) @ _rz(-np.pi / 2.0)

    gates_m = [
        ("U1", 1, l_in_1), ("U1", 2, l_in_2),
        ("CNOT", 1, 2),
        ("U1", 1, r_in_1), ("U1", 2, r_in_2),
    ]
    gates_m_dag = [
        ("U1", 1, r_in_1.conj().T), ("U1", 2, r_in_2.conj().T),
        ("CNOT", 1, 2),
        ("U1", 1, l_in_1.conj().T), ("U1", 2, l_in_2.conj().T),
    ]

    return gates_m + gates_s2 + gates_ua + gates_s1 + gates_m_dag


if __name__ == "__main__":
    rng = np.random.default_rng(2026)
    max_err = 0.0
    for _ in range(50):
        g_mat = rng.standard_normal((8, 8))
        q_mat, r_mat = np.linalg.qr(g_mat)
        q_mat = q_mat * np.sign(np.diag(r_mat))
        if np.linalg.det(q_mat) < 0:
            q_mat[:, 0] *= -1.0
        gates = compile_so8_10cnot(q_mat)
        skel = tuple((c, t) for k, c, t in gates if k == "CNOT")
        assert skel == DECLARED_SKELETON_SO8_10
        err = np.linalg.norm(eval_circuit(3, gates) - q_mat)
        max_err = max(max_err, err)
    print(f"[PASS] 50/50 Haar SO(8) targets compiled on fixed 10-CNOT skeleton; max ||C - V||_F = {max_err:.3e}")
