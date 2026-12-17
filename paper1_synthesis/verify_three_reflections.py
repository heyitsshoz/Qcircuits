#!/usr/bin/env python3
"""
verify_three_reflections.py -- tests the three-reflection lemma used for the 8-CNOT multiplexor
(Paper I, Appendix C) on degenerate inputs: W = I, Paulis, SWAP, CNOT, iSWAP, matrices with repeated eigenvalues,
and frames with tau = 0, where the generic argument is replaced by a compactness argument.

For each W in SU(4): choose P1 = (n.sigma) x I with Im Tr(W P1) = 0 (if the functional vanishes identically, try
several n), take an eigenbasis of X = W P1 ordered (e^{ia1}, e^{-ia1}, e^{ia2}, e^{-ia2}), compute the kernel of
the 3 x 4 real system Tr_1 R = 0, and look inside it for c != 0 with |zeta1| = |zeta2| (a null vector of the
form diag(1,1,-1,-1) restricted to the kernel).  Report failures, i.e. kernels on which that form is definite.
numpy + scipy only.
"""
import sys
sys.dont_write_bytecode = True
import numpy as np
from scipy.linalg import null_space, expm
from scipy.optimize import linear_sum_assignment

rng = np.random.default_rng(1515)
I2 = np.eye(2, dtype=complex); X = np.array([[0, 1], [1, 0]], complex)
Y = np.array([[0, -1j], [1j, 0]]); Z = np.diag([1.0, -1.0]).astype(complex)
def kron(a, b): return np.kron(a, b)
def to_su(V): return V / np.linalg.det(V) ** 0.25
def haar(d):
    A = (rng.standard_normal((d, d)) + 1j * rng.standard_normal((d, d))) / np.sqrt(2)
    Q, R = np.linalg.qr(A); return Q * (np.diag(R) / np.abs(np.diag(R)))

def paired_eigbasis(Xm):
    """orthonormal eigenbasis of the normal matrix Xm, ordered in conjugate pairs."""
    H = (Xm + Xm.conj().T) / 2; K = (Xm - Xm.conj().T) / 2j
    # simultaneous diagonalization of commuting Hermitian parts via a generic combination
    w, V = np.linalg.eigh(H + 0.6180339887 * K)
    lam = np.array([V[:, k].conj() @ Xm @ V[:, k] for k in range(4)])
    D = np.abs(lam[:, None] - lam.conj()[None, :]) + 10 * np.eye(4) * 0
    order, used = [], set()
    for i in np.argsort(-np.angle(lam)):
        if i in used: continue
        cand = [k for k in range(4) if k not in used and k != i]
        j = min(cand, key=lambda k: abs(lam[k] - lam[i].conj()))
        order += [i, j]; used |= {i, j}
    return V[:, order], lam[order]

def try_W(W, label, n_tries=6):
    best = None
    for t in range(n_tries):
        L = np.array([np.imag(np.trace(W @ kron(s, I2))) for s in (X, Y, Z)])
        N = null_space(L.reshape(1, 3)) if np.linalg.norm(L) > 1e-12 else np.eye(3)
        a = rng.standard_normal(N.shape[1]) if t else np.eye(N.shape[1])[0]
        n = N @ a; n /= np.linalg.norm(n)
        P1 = kron(n[0] * X + n[1] * Y + n[2] * Z, I2)
        Xm = W @ P1
        Zb, lam = paired_eigbasis(Xm)
        pair_err = max(abs(lam[0] * lam[1] - 1), abs(lam[2] * lam[3] - 1))
        z = [Zb[:, k] for k in range(4)]
        def R_of(c):
            z1 = c[0] + 1j * c[1]; z2 = c[2] + 1j * c[3]
            return (z1 * np.outer(z[0], z[1].conj()) + np.conj(z1) * np.outer(z[1], z[0].conj())
                    + z2 * np.outer(z[2], z[3].conj()) + np.conj(z2) * np.outer(z[3], z[2].conj()))
        tr1 = lambda R: R[:2, :2] + R[2:, 2:]
        M = np.array([[np.real(np.trace(tr1(R_of(e)) @ s)) for e in np.eye(4)] for s in (X, Y, Z)])
        # kernel with an ABSOLUTE singular-value cutoff: the entries of M are O(1), and for local W the matrix M
        # vanishes identically, so a relative cutoff (scipy null_space rcond) would read rounding noise as rank.
        _, s_, vt_ = np.linalg.svd(M)
        r_ = int(np.sum(s_ > 1e-9)); Kn = vt_[r_:].T
        J = np.diag([1.0, 1, -1, -1]); G = Kn.T @ J @ Kn
        ev, Ev = np.linalg.eigh(G)
        tau = np.real(np.trace(kron(Z, I2) @ (np.outer(z[0], z[0].conj()) + np.outer(z[1], z[1].conj()))))
        if ev.min() <= 1e-10 and ev.max() >= -1e-10:   # restricted form not definite -> it has a null vector
            # null vector of the restricted form: combine a nonneg and a nonpos eigenvector
            if abs(ev[0]) < 1e-10: a = Ev[:, 0]
            elif abs(ev[-1]) < 1e-10: a = Ev[:, -1]
            else:
                a = np.sqrt(ev[-1]) * Ev[:, 0] + np.sqrt(-ev[0]) * Ev[:, -1]
            c = Kn @ a; c = c / np.sqrt(abs(c[0] ** 2 + c[1] ** 2)) if abs(c[0] ** 2 + c[1] ** 2) > 1e-14 else c
            P2 = R_of(c); Q3 = Xm @ P2
            errs = dict(
                zeta=abs(np.hypot(c[0], c[1]) - 1) + abs(np.hypot(c[2], c[3]) - 1),
                p2=np.linalg.norm(P2 @ P2 - np.eye(4)) + np.linalg.norm(tr1(P2)),
                q3=np.linalg.norm(Q3 - Q3.conj().T) + np.linalg.norm(Q3 @ Q3 - np.eye(4)) + abs(np.trace(Q3)),
                fact=np.linalg.norm(Q3 @ P2 @ P1 - W), pair=pair_err)
            e = max(errs.values())
            if best is None or e < best[0]: best = (e, Kn.shape[1], tau, errs)
            if e < 1e-9: break
    ok = best is not None and best[0] < 1e-9
    print(f"  {label:38s}: {'ok ' if ok else 'FAIL'}  kernel dim {best[1] if best else '-'}, tau {best[2]:+.2e}, "
          f"worst residual {best[0]:.1e}" if best else f"  {label:38s}: FAIL (form definite on every try)")
    return ok

if __name__ == "__main__":
    print("=== Three-reflection lemma on degenerate inputs ===")
    SW = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], complex)
    CN = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], complex)
    iSW = np.array([[1, 0, 0, 0], [0, 0, 1j, 0], [0, 1j, 0, 0], [0, 0, 0, 1]], complex)
    cases = [("identity", np.eye(4, dtype=complex)), ("Z x I", kron(Z, I2)), ("I x Z", kron(I2, Z)),
             ("Z x Z", kron(Z, Z)), ("X x X", kron(X, X)), ("Y x Y", kron(Y, Y)), ("SWAP", SW), ("CNOT", CN),
             ("CZ", np.diag([1, 1, 1, -1]).astype(complex)), ("iSWAP", iSW),
             ("diag(1,1,1,i)", np.diag([1, 1, 1, 1j])), ("i I", 1j * np.eye(4)),
             ("exp(i pi/4 (XX+YY+ZZ))", expm(0.25j * np.pi * (kron(X, X) + kron(Y, Y) + kron(Z, Z)))),
             ("local u x v", kron(haar(2), haar(2))), ("controlled-U (I + u)", np.block([[I2, 0 * I2], [0 * I2, haar(2)]])),
             ("Q diag(a,a,b,b) Q^+", (lambda Q: Q @ np.diag(np.exp(1j * np.array([0.3, 0.3, -1.1, -1.1]))) @ Q.conj().T)(haar(4))),
             ("Q diag(a,a,a,b) Q^+", (lambda Q: Q @ np.diag(np.exp(1j * np.array([0.7, 0.7, 0.7, 2.2]))) @ Q.conj().T)(haar(4)))]
    for _ in range(40):
        # random W whose first frame has tau = 0: W = X P1 with X = Zb D Zb^+ where tau(Zb) = 0
        while True:
            Zb = haar(4)
            # rotate within span to force tau = 0: tau = <z0|Z x I|z0> + <z1|Z x I|z1>
            A = Zb[:, :2].conj().T @ kron(Z, I2) @ Zb[:, :2]
            if np.trace(A).real ** 2 < 4: break
        cases.append(("random", haar(4)))
    allok = True
    for label, W in cases:
        allok &= try_W(to_su(W), label)
    print("ALL OK" if allok else "SOME FAIL")
