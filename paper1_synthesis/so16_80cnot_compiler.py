#!/usr/bin/env python3
"""
Exact 80-CNOT (up to diagonal) / 81-CNOT (exact) real SO(16) synthesis (Paper I, Theorem 7).

Implements and tests the block-level factorization:
  every U in SO(16) factors as
     U = (I (x) X4) G_A^rev (H(x)I) (I (x) X3) G_B (I (x) X2) (H(x)I) G_C (I (x) X1)
  with X1..X4 in U(8) (three-qubit blocks on wires 1,2,3) and
     G_A^rev : 4 CNOTs  (open walk 000-001-011-111-101, residual absorbed),
     G_B     : 8 CNOTs  (closed Gray cycle on Q_3),
     G_C     : 4 CNOTs  (open walk, residual absorbed),
  i.e. 16 wire-0 CNOTs, hence 4*16+16 = 80 CNOTs Pure Left-D and
  3*16+17+16 = 81 CNOTs strict exact (three-qubit blocks using the 16/17-CNOT three-qubit compilers in compilers.py).

The key facts tested:
  (1) real CSD  ->  A = i V1 E V0^T and C = -i W0 E W1^T with one chamber sign
      E chosen so that det(V1 E V0^T) = +1; then det(W0 E W1^T) = det U = +1;
  (2) spectra of A and C are (-1)-palindromic (4 pairs with product -1);
  (3) with pairs placed on {y, y xor 001}, the Walsh coefficients
      alpha_100 = alpha_010 = alpha_110 = 0 (exactly, up to rounding);
  (4) the explicit 4-CNOT walk times its parity residual equals D'^dag (+) D';
  (5) the whole block-level product reproduces U to machine precision.
We also run adversarial targets (degenerate CS strata, permutations,
Hadamard transforms, det = -1) to look for a counterexample.
"""
import os
import sys
import numpy as np
import scipy.linalg as sla

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from compilers import compile_fixed_skeleton, shift_wires

rng = np.random.default_rng(20261211)
I2 = np.eye(2)
H1 = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
X1 = np.array([[0, 1], [1, 0]])
Z1 = np.diag([1.0, -1.0])

def parity(s, y):
    return bin(s & y).count("1") & 1

def Zs8(s):
    """Z^s on wires 1,2,3 (8x8 diagonal); s, y as 3-bit ints y = 4 y1 + 2 y2 + y3."""
    return np.diag([(-1.0) ** parity(s, y) for y in range(8)])

def cnot_j0(j):
    """CNOT control wire j in {1,2,3}, target wire 0 (16x16). Index = 8 b0 + y."""
    bit = {1: 4, 2: 2, 3: 1}[j]
    P = np.zeros((16, 16))
    for b0 in range(2):
        for y in range(8):
            b0n = b0 ^ (1 if (y & bit) else 0)
            P[8 * b0n + y, 8 * b0 + y] = 1.0
    return P

def rz0(alpha):
    """exp(-i alpha Z_0) (x) I_8."""
    return np.kron(np.diag([np.exp(-1j * alpha), np.exp(1j * alpha)]), np.eye(8))

HH = np.kron(H1, np.eye(8))

def walk_circuit(vertices, alpha):
    """G = R'_L T_L ... T_1 R'_0 for the walk p_0=0,...,p_L (list of 3-bit ints).
    Returns (G, P_L, number_of_CNOTs). Identity checked: P_L G = exp(-i sum a_p Z0 Z^p)."""
    G = rz0(alpha[vertices[0]])
    ncx = 0
    for k in range(1, len(vertices)):
        diff = vertices[k] ^ vertices[k - 1]
        assert diff in (1, 2, 4), "walk must flip exactly one bit"
        j = {4: 1, 2: 2, 1: 3}[diff]
        G = cnot_j0(j) @ G
        ncx += 1
        if k < len(vertices) - 1 or vertices[k] != vertices[0]:
            G = rz0(alpha[vertices[k]]) @ G
    PL = np.eye(16)
    p = vertices[-1]
    for j, bit in ((1, 4), (2, 2), (3, 1)):
        if p & bit:
            PL = cnot_j0(j) @ PL
    return G, PL, ncx

def walsh(theta):
    return np.array([sum(((-1) ** parity(s, y)) * theta[y] for y in range(8)) / 16.0
                     for s in range(8)])

def palindromic_eig_real(O, sign):
    """O real orthogonal, det +1. Returns (Q, lam) with M := sign*1j*O = Q diag(lam) Q^H,
    eigen-pairs placed at positions (2k, 2k+1) with lam_{2k} lam_{2k+1} = -1."""
    T, P = sla.schur(O, output="real")
    n = O.shape[0]
    cols, vals = [], []
    ones, mones = [], []
    k = 0
    while k < n:
        if k + 1 < n and abs(T[k + 1, k]) > 1e-12:
            blk = T[k:k + 2, k:k + 2]
            w, v = np.linalg.eig(blk)
            i0 = 0 if w[0].imag >= 0 else 1
            q = P[:, k:k + 2] @ v[:, i0]
            q = q / np.linalg.norm(q)
            mu = w[i0]
            cols += [q, q.conj()]
            vals += [mu, np.conj(mu)]
            k += 2
        else:
            (ones if T[k, k] > 0 else mones).append(P[:, k].astype(complex))
            k += 1
    assert len(ones) % 2 == 0 and len(mones) % 2 == 0, "odd +-1 multiplicity"
    for lst, mu in ((ones, 1.0 + 0j), (mones, -1.0 + 0j)):
        for a in range(0, len(lst), 2):
            cols += [lst[a], lst[a + 1]]
            vals += [mu, mu]
    Q = np.array(cols).T
    lam = sign * 1j * np.array(vals)
    return Q, lam

def side_factor(M_unit, O_real, sign):
    """Factor I (+) M with M = sign*1j*O_real. Returns dict with Q, D', theta, alpha."""
    Q, lam = palindromic_eig_real(O_real, sign)
    th = np.angle(lam)
    for k in range(4):              # exact real lift: theta_{2k+1} = pi - theta_{2k}
        th[2 * k + 1] = np.pi - th[2 * k]
    Dp = np.diag(np.exp(1j * th / 2))
    rec = np.linalg.norm(Q @ Dp @ Dp @ Q.conj().T - M_unit)
    pair_res = max(abs(lam[2 * k] * lam[2 * k + 1] + 1) for k in range(4))
    return dict(Q=Q, Dp=Dp, theta=th, alpha=walsh(th), rec=rec, pair=pair_res)

WALK_A = [0b000, 0b001, 0b011, 0b111, 0b101]           # 4 CNOTs, ends at 101
CYCLE_B = [0b000, 0b001, 0b011, 0b010, 0b110, 0b111, 0b101, 0b100, 0b000]  # 8 CNOTs

def diag_from_theta(th):
    return np.diag(np.concatenate([np.exp(-1j * th / 2), np.exp(1j * th / 2)]))

def check_target(U, label, verbose=False):
    out = {}
    (u1, u2), theta, (v1h, v2h) = sla.cossin(U, p=8, q=8, separate=True)
    for M in (u1, u2, v1h, v2h):
        assert np.max(np.abs(np.imag(M))) < 1e-12 if np.iscomplexobj(M) else True
    V0, V1, W0, W1 = u1.real, u2.real, v1h.T.real, v2h.T.real
    e = np.ones(8)
    e[0] = np.sign(np.linalg.det(V0) * np.linalg.det(V1))
    E = np.diag(e)
    A = 1j * V1 @ E @ V0.T
    C = -1j * W0 @ E @ W1.T
    B1 = V0 @ np.diag(np.exp(-1j * e * theta)) @ W0.T
    B2 = V0 @ np.diag(np.exp(+1j * e * theta)) @ W0.T
    I8 = np.eye(8)
    Z8 = np.zeros((8, 8))
    blk = lambda P, Q: np.block([[P, Z8], [Z8, Q]])
    zxz = blk(I8, A) @ HH @ blk(B1, B2) @ HH @ blk(I8, C)
    out["zxz"] = np.linalg.norm(zxz - U)
    OA, OC = V1 @ E @ V0.T, W0 @ E @ W1.T
    out["detOA"], out["detOC"] = np.linalg.det(OA), np.linalg.det(OC)
    if out["detOA"] < 0 or out["detOC"] < 0:
        out["status"] = "det(-1) obstruction (expected only if det U = -1)"
        return out
    fa = side_factor(A, OA, +1)
    fc = side_factor(C, OC, -1)
    out["pairA"], out["pairC"] = fa["pair"], fc["pair"]
    out["recA"], out["recC"] = fa["rec"], fc["rec"]
    van = [0b100, 0b010, 0b110]
    out["alpha_van"] = max(max(abs(fa["alpha"][s]) for s in van),
                           max(abs(fc["alpha"][s]) for s in van))
    # walks
    GA, PA, nA = walk_circuit(WALK_A, fa["alpha"])
    GC, PC, nC = walk_circuit(WALK_A, fc["alpha"])
    DA, DC = diag_from_theta(fa["theta"]), diag_from_theta(fc["theta"])
    out["walkA"] = np.linalg.norm(PA @ GA - DA)
    out["walkC"] = np.linalg.norm(PC @ GC - DC)
    GA_rev = GA.T                     # all factors are symmetric -> transpose = reversed word
    out["walkA_rev"] = np.linalg.norm(GA_rev @ PA - DA)
    # residual parities
    pA = WALK_A[-1]
    QA, QC = fa["Q"], fc["Q"]
    M0 = QA.conj().T @ B1 @ QC
    M1 = Zs8(pA) @ QA.conj().T @ B2 @ QC @ Zs8(pA)
    MB = M1 @ M0.conj().T
    TB, QB = sla.schur(MB, output="complex")
    lamB = np.diag(TB)
    thB = np.angle(lamB)
    DBp = np.diag(np.exp(1j * thB / 2))
    GB, PB, nB = walk_circuit(CYCLE_B, walsh(thB))
    out["walkB"] = np.linalg.norm(PB @ GB - diag_from_theta(thB))
    assert np.allclose(PB, np.eye(16))
    X4 = QA @ fa["Dp"]
    X3 = QB @ DBp
    X2 = QB.conj().T @ M0
    X1 = fc["Dp"] @ QC.conj().T
    k2 = lambda X: np.kron(I2, X)
    full = k2(X4) @ GA_rev @ HH @ k2(X3) @ GB @ k2(X2) @ HH @ GC @ k2(X1)
    out["full"] = np.linalg.norm(full - U)
    out["ncnot_wire0"] = nA + nB + nC
    out["status"] = "ok"
    return out

def walk_gates(vertices, alpha):
    """Execution-order 4-qubit gate list for walk_circuit(vertices, alpha)."""
    def rz2(t):
        return np.array([[np.exp(-0.5j * t), 0.0], [0.0, np.exp(0.5j * t)]], dtype=complex)

    gates = [("U1", 0, rz2(2.0 * alpha[vertices[0]]))]
    for k in range(1, len(vertices)):
        diff = vertices[k] ^ vertices[k - 1]
        j = {4: 1, 2: 2, 1: 3}[diff]
        gates.append(("CNOT", j, 0))
        if k < len(vertices) - 1 or vertices[k] != vertices[0]:
            gates.append(("U1", 0, rz2(2.0 * alpha[vertices[k]])))
    return gates


def compile_so16_80_81(U, exact=False):
    """Compile any U in SO(16) into a literal 4-qubit gate list using compilers.py:
      - exact=False: 80 CNOTs up to a left diagonal (returns (gates, delta_vec))
      - exact=True : 81 CNOTs exact (returns (gates, np.ones(16)))
    """
    (u1, u2), theta, (v1h, v2h) = sla.cossin(U, p=8, q=8, separate=True)
    V0, V1, W0, W1 = u1.real, u2.real, v1h.T.real, v2h.T.real
    e = np.ones(8)
    e[0] = np.sign(np.linalg.det(V0) * np.linalg.det(V1))
    E = np.diag(e)
    OA, OC = V1 @ E @ V0.T, W0 @ E @ W1.T
    if np.linalg.det(OA) < 0 or np.linalg.det(OC) < 0:
        raise ValueError("det(U) = -1 obstruction; apply diag(-1, 1, ..., 1) first for Pure-D.")
    A = 1j * OA
    C = -1j * OC
    B1 = V0 @ np.diag(np.exp(-1j * e * theta)) @ W0.T
    B2 = V0 @ np.diag(np.exp(+1j * e * theta)) @ W0.T

    fa = side_factor(A, OA, +1)
    fc = side_factor(C, OC, -1)
    pA = WALK_A[-1]
    QA, QC = fa["Q"], fc["Q"]
    M0 = QA.conj().T @ B1 @ QC
    M1 = Zs8(pA) @ QA.conj().T @ B2 @ QC @ Zs8(pA)
    TB, QB = sla.schur(M1 @ M0.conj().T, output="complex")
    thB = np.angle(np.diag(TB))
    DBp = np.diag(np.exp(1j * thB / 2))

    X1 = fc["Dp"] @ QC.conj().T
    X2 = QB.conj().T @ M0
    X3 = QB @ DBp
    X4 = QA @ fa["Dp"]

    # Compile 3-qubit blocks with compilers.py, sliding each Pure-D diagonal left past wire-0 gadgets
    g1, d1 = compile_fixed_skeleton(X1, 3, "PureD_16")
    g2, d2 = compile_fixed_skeleton(X2 * d1[None, :], 3, "PureD_16")
    g3, d3 = compile_fixed_skeleton(X3 * d2[None, :], 3, "PureD_16")
    if exact:
        g4, d4 = compile_fixed_skeleton(X4 * d3[None, :], 3, "Exact_17_zopt")
        delta = np.ones(16, dtype=complex)
    else:
        g4, d4 = compile_fixed_skeleton(X4 * d3[None, :], 3, "PureD_16")
        delta = np.concatenate([d4, d4])

    gc_gates = walk_gates(WALK_A, fc["alpha"])
    gb_gates = walk_gates(CYCLE_B, walsh(thB))
    ga_rev_gates = list(reversed(walk_gates(WALK_A, fa["alpha"])))
    H_gate = [("U1", 0, H1.astype(complex))]

    gates = (
        shift_wires(g1, 1)
        + gc_gates
        + H_gate
        + shift_wires(g2, 1)
        + gb_gates
        + shift_wires(g3, 1)
        + H_gate
        + ga_rev_gates
        + shift_wires(g4, 1)
    )
    return gates, delta


def eval_4q_gates(gates):
    """Independent gate-by-gate 4-qubit matrix simulator (MSB = wire 0)."""
    U = np.eye(16, dtype=complex)
    cnots = []
    for g in gates:
        if g[0] == "U1":
            _, q, M2 = g
            ops = [M2 if i == q else I2 for i in range(4)]
            M = np.kron(np.kron(ops[0], ops[1]), np.kron(ops[2], ops[3]))
            U = M @ U
        elif g[0] == "CNOT":
            _, c, t = g
            P = np.zeros((16, 16), dtype=complex)
            for x in range(16):
                y = x ^ (1 << (3 - t)) if ((x >> (3 - c)) & 1) else x
                P[y, x] = 1.0
            U = P @ U
            cnots.append((c, t))
        else:
            raise ValueError(g)
    return U, tuple(cnots)


def haar_O(n):
    Q, R = np.linalg.qr(rng.standard_normal((n, n)))
    return Q * np.sign(np.diag(R))

def haar_SO(n):
    Q = haar_O(n)
    if np.linalg.det(Q) < 0:
        Q[:, 0] *= -1
    return Q

def summarize(name, res):
    ok = [r for r in res if r["status"] == "ok"]
    keys = ["zxz", "pairA", "pairC", "recA", "recC", "alpha_van", "walkA", "walkA_rev",
            "walkC", "walkB", "full"]
    line = f"{name:38s} n={len(res):4d} ok={len(ok):4d}"
    if ok:
        line += " max: " + " ".join(f"{k}={max(r[k] for r in ok):.1e}" for k in keys)
        line += f"  wire0-CNOTs={set(r['ncnot_wire0'] for r in ok)}"
    bad = [r for r in res if r["status"] != "ok"]
    if bad:
        line += f"  NOT-OK={len(bad)} ({bad[0]['status']})"
    print(line, flush=True)

if __name__ == "__main__":
    print("== Problem 3: real-target theorem check (SO(16) -> 80 Pure-D / 81 exact) ==")
    # 1. Haar-random SO(16)
    summarize("Haar SO(16)", [check_target(haar_SO(16), "haar") for _ in range(1000)])
    # 2. adversarial / degenerate strata
    tests = []
    tests.append(("identity", np.eye(16)))
    Hn = H1
    for _ in range(3):
        Hn = np.kron(Hn, H1)
    tests.append(("H^{x4} (det=+1?)", Hn))
    tests.append(("block-diag (Theta=0)", sla.block_diag(haar_SO(8), haar_SO(8))))
    tests.append(("anti-block (Theta=pi/2)", np.block([[np.zeros((8, 8)), -haar_SO(8)], [haar_SO(8), np.zeros((8, 8))]])))
    tests.append(("R(pi/5) (x) O8 (Theta repeated)", np.kron(np.array([[np.cos(.6), -np.sin(.6)], [np.sin(.6), np.cos(.6)]]), haar_SO(8))))
    for t in range(20):
        P = np.eye(16)[rng.permutation(16)]
        if np.linalg.det(P) < 0:
            P[:, 0] *= -1
        tests.append((f"signed permutation #{t}", P))
    # partially degenerate: mix two blocks with a few CS angles exactly 0 / pi/2
    for t in range(20):
        th = rng.uniform(0, np.pi / 2, 8)
        th[:3] = 0.0
        th[3:5] = np.pi / 2
        cs = np.block([[np.diag(np.cos(th)), -np.diag(np.sin(th))], [np.diag(np.sin(th)), np.diag(np.cos(th))]])
        U = sla.block_diag(haar_SO(8), haar_O(8)) @ cs @ sla.block_diag(haar_O(8), haar_SO(8))
        if np.linalg.det(U) < 0:
            U[:, 0] *= -1
        tests.append((f"mixed CS strata #{t}", U))
    for name, U in tests:
        dU = np.linalg.det(U)
        if dU < 0:
            U = U.copy(); U[:, 0] *= -1
        summarize(name, [check_target(U, name)])
    # 3. det = -1 targets: strict-exact construction must hit the det obstruction,
    #    Pure-D repairs it with a left diagonal diag(-1,1,...,1).
    neg = []
    for _ in range(200):
        U = haar_O(16)
        if np.linalg.det(U) > 0:
            U[0, :] *= -1
        neg.append(check_target(U, "detneg"))
    print("det=-1 targets, exact construction: obstruction hit in",
          sum(r["status"] != "ok" for r in neg), "of", len(neg))
    fixed = []
    for _ in range(200):
        U = haar_O(16)
        if np.linalg.det(U) > 0:
            U[0, :] *= -1
        Dfix = np.eye(16); Dfix[0, 0] = -1
        fixed.append(check_target(Dfix @ U, "detneg-fixed"))
    summarize("det=-1, after left diag(-1,1..1)", fixed)
    # 4. Literal gate-level 80-CNOT Pure-D and 81-CNOT Exact compilation via compilers.py
    skels80, skels81 = set(), set()
    err80, err81 = 0.0, 0.0
    gate_targets = [np.eye(16), Hn] + [haar_SO(16) for _ in range(10)]
    for U in gate_targets:
        g80, d80 = compile_so16_80_81(U, exact=False)
        C80, sk80 = eval_4q_gates(g80)
        skels80.add(sk80)
        err80 = max(err80, np.linalg.norm(d80[:, None] * C80 - U, ord="fro"))
        g81, d81 = compile_so16_80_81(U, exact=True)
        C81, sk81 = eval_4q_gates(g81)
        skels81.add(sk81)
        err81 = max(err81, np.linalg.norm(C81 - U, ord="fro"))
    assert len(skels80) == 1 and len(next(iter(skels80))) == 80 and err80 < 1e-11
    assert len(skels81) == 1 and len(next(iter(skels81))) == 81 and err81 < 1e-11
    print(f"Gate-level 80-CNOT Pure-D ({len(gate_targets)} targets): 1 fixed skeleton, 80 CNOTs, max err = {err80:.2e}")
    print(f"Gate-level 81-CNOT Exact  ({len(gate_targets)} targets): 1 fixed skeleton, 81 CNOTs, max err = {err81:.2e}")
