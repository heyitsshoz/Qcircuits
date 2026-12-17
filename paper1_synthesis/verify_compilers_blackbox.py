#!/usr/bin/env python3
"""
verify_compilers_blackbox.py -- independent gate-by-gate check of the fixed-skeleton compilers in Paper I.

Imports the fixed-skeleton compilers from compilers.py in this directory.
(read-only; imported with bytecode writing disabled, so nothing is written next to it).  This script does NOT use the
module's own checkers.  For every target it
  1. calls compile_fixed_skeleton(U, n, mode) and receives an execution-order gate list and a diagonal;
  2. rebuilds the circuit with its own simulator (wire 0 = most significant bit; a second convention is tried and the
     better one reported, and the convention must be the same for every target of a mode);
  3. checks: CNOT sequence == declared skeleton (same for every target: a FIXED skeleton), CNOT count, unitarity
     error || diag(delta) C - U ||_F, and for the real SO(8) mode: every gate real, number of non-trivial
     single-qubit gates, and Delta = I.
Targets: Haar-random, and adversarial ones (permutations, Toffoli/Fredkin, diagonal, Clifford-like, near-identity,
degenerate spectra, real orthogonal).
numpy + scipy only.
"""
import os, sys, time
sys.dont_write_bytecode = True
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compilers as BB      # noqa: E402

def haar_u(d, rng):
    Z = (rng.standard_normal((d, d)) + 1j * rng.standard_normal((d, d))) / np.sqrt(2)
    Q, R = np.linalg.qr(Z); return Q * (np.diag(R) / np.abs(np.diag(R)))
def haar_so(d, rng):
    Q, R = np.linalg.qr(rng.standard_normal((d, d))); Q = Q * np.sign(np.diag(R))
    if np.linalg.det(Q) < 0: Q[:, 0] *= -1
    return Q
def perm_matrix(p):
    d = len(p); P = np.zeros((d, d)); P[list(p), range(d)] = 1; return P

def op_on(n, q, g, msb=True):
    w = q if msb else n - 1 - q
    return np.kron(np.kron(np.eye(2 ** w), g), np.eye(2 ** (n - 1 - w)))
def cnot(n, c, t, msb=True):
    d = 2 ** n; M = np.zeros((d, d))
    for y in range(d):
        bc = (y >> (n - 1 - c)) & 1 if msb else (y >> c) & 1
        z = y ^ ((1 << (n - 1 - t)) if msb else (1 << t)) if bc else y
        M[z, y] = 1
    return M
def rebuild(gates, n, msb):
    C = np.eye(2 ** n, dtype=complex); cn = []
    for g in gates:
        if g[0] == "CNOT": C = cnot(n, g[1], g[2], msb) @ C; cn.append((g[1], g[2]))
        elif g[0] == "U1": C = op_on(n, g[1], np.asarray(g[2]), msb) @ C
        else: raise ValueError(g[0])
    return C, cn

def targets(n, mode, rng, k):
    d = 2 ** n; out = []
    if mode == "SO8_real_13":
        out += [("Haar SO(8)", haar_so(8, rng)) for _ in range(k)]
        for _ in range(6):
            p = rng.permutation(8); P = perm_matrix(p)
            if np.linalg.det(P) < 0: P[:, 0] *= -1
            out.append(("signed permutation", P))
        out.append(("identity", np.eye(8)))
        H = np.array([[1, 1], [1, -1]]) / np.sqrt(2); HHH = np.kron(np.kron(H, H), H)
        if np.linalg.det(HHH) < 0: HHH[:, 0] *= -1
        out.append(("H x H x H (sign-fixed)", HHH))
        tof = perm_matrix([0, 1, 2, 3, 4, 5, 7, 6]); tof[:, 6] *= -1; out.append(("Toffoli (sign-fixed)", tof))
        for eps in (1e-3, 1e-7):
            A = rng.standard_normal((8, 8)); A = (A - A.T) * eps
            from scipy.linalg import expm
            out.append((f"near identity {eps:g}", expm(A)))
        return out
    out += [("Haar U(%d)" % d, haar_u(d, rng)) for _ in range(k)]
    for _ in range(3): out.append(("permutation", perm_matrix(rng.permutation(d)).astype(complex)))
    out.append(("identity", np.eye(d, dtype=complex)))
    out.append(("random diagonal", np.diag(np.exp(2j * np.pi * rng.random(d)))))
    if n == 3:
        out.append(("Toffoli", perm_matrix([0, 1, 2, 3, 4, 5, 7, 6]).astype(complex)))
        out.append(("Fredkin", perm_matrix([0, 1, 2, 3, 4, 6, 5, 7]).astype(complex)))
    F = np.exp(2j * np.pi * np.outer(np.arange(d), np.arange(d)) / d) / np.sqrt(d); out.append(("QFT", F))
    out.append(("Haar O(%d)" % d, haar_so(d, rng).astype(complex)))
    V = haar_u(d, rng); w = np.exp(1j * np.array([0.3] * (d // 2) + [1.1] * (d // 2)))
    out.append(("degenerate spectrum", V @ np.diag(w) @ V.conj().T))
    from scipy.linalg import expm
    A = rng.standard_normal((d, d)) + 1j * rng.standard_normal((d, d)); A = (A - A.conj().T) * 1e-6
    out.append(("near identity 1e-6", expm(A)))
    return out

MODES = [(3, "SO8_real_13", 40), (3, "PureD_16", 40), (3, "Exact_17_zopt", 40), (3, "Exact_17_2sided", 40),
         (3, "Gr48_9", 0), (3, "Mux_PureD_7", 0), (3, "Mux_Exact_8", 0),
         (4, "PureD_84", 12), (4, "Exact_85_2sided", 12), (4, "GenMux_PureD_82", 0), (5, "PureD_380", 3)]

if __name__ == "__main__":
    rng = np.random.default_rng(20261214)
    for n, mode, k in MODES:
        if k == 0: continue
        t0 = time.time(); skel = tuple(tuple(c) for c in BB.DECLARED_SKELETON[(n, mode)])
        worst, fails, skel_ok, conv, nonreal, ry_max, n_t = 0.0, [], True, set(), 0, 0, 0
        for name, U in targets(n, mode, rng, k):
            n_t += 1
            try:
                gates, delta = BB.compile_fixed_skeleton(U, n, mode)
            except Exception as e:
                fails.append((name, f"exception {type(e).__name__}: {str(e)[:60]}")); continue
            errs = {}
            for msb in (True, False):
                C, cn = rebuild(gates, n, msb)
                errs[msb] = (np.linalg.norm(np.diag(np.asarray(delta)) @ C - U), cn)
            msb = min(errs, key=lambda m: errs[m][0]); err, cn = errs[msb]; conv.add(msb)
            if tuple(cn) != skel: skel_ok = False
            worst = max(worst, err)
            if err > 1e-8: fails.append((name, f"error {err:.2e}"))
            if mode == "SO8_real_13":
                u1 = [g for g in gates if g[0] == "U1"]
                nonreal += sum(1 for g in u1 if np.max(np.abs(np.imag(np.asarray(g[2])))) > 1e-12)
                ry_max = max(ry_max, sum(1 for g in u1 if np.max(np.abs(np.asarray(g[2]) - np.eye(2))) > 1e-12))
                if np.max(np.abs(np.asarray(delta) - 1)) > 1e-12: fails.append((name, "Delta != I"))
        extra = f"; complex gates {nonreal}; max non-trivial gates per circuit {ry_max}" if mode == "SO8_real_13" else ""
        print(f"n={n} {mode:18s}: {n_t} targets, CNOTs {len(skel)}, same declared skeleton every time: {skel_ok}, "
              f"wire convention(s) used {sorted('MSB' if c else 'LSB' for c in conv)}, worst error {worst:.1e}, failures {len(fails)}"
              f"{extra}  ({time.time() - t0:.0f}s)", flush=True)
        for f in fails[:6]: print("      ", f)
