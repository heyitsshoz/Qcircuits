#!/usr/bin/env python3
"""
verify_so8_ring_structure.py -- checks the structural facts used in the proof that WKK's Table-III SO(8)
brick wall misses V* by >= 1/(4 sqrt 5) (Paper II, Theorem 3 and Appendix A).
  (a) the 29 conjugated generators of CZ01 * F_brick29 are +P_{u,v} on edges of the closed 8-cycle C8;
  (b) phi o Ad_V o phi^-1 = Ad_U for V = CZ01 F(theta) and U = the 14-layer Givens network (random theta);
  (c) CZ01 V* = prod_{r=0..5} exp(-pi/4 P_{r,r+1});
  (d) the 11-layer Bloch-Laurent core N(z) has Laurent degree <= 1 and the claimed column light-cone supports,
      and ||D_1||_F = ||D_-1||_F;
  (e) the vector-picture distance min_eta ||U(theta) - eta U*||_F >= 1/(2 sqrt 10) on random and optimised theta.
numpy + scipy only.
"""
import numpy as np
from scipy.linalg import expm
from scipy.optimize import least_squares
rng = np.random.default_rng(3)
I2 = np.eye(2); X = np.array([[0, 1], [1, 0.]]); Z = np.diag([1, -1.]); Yt = np.array([[0, -1], [1, 0.]])
def k3(a, b, c): return np.kron(np.kron(a, b), c)
E = {1: k3(Yt, I2, I2), 2: -k3(X, Yt, I2), 3: k3(X, X, Yt), 4: -k3(X, Z, Yt), 5: k3(Z, I2, Yt), 6: -k3(Z, Yt, X), 7: k3(Z, Yt, Z)}
P = {}
for a in range(1, 8): P[(0, a)] = E[a]
for u in range(1, 8):
    for v in range(u + 1, 8): P[(u, v)] = E[u] @ E[v]
ok_cliff = all(np.allclose(E[a] @ E[b] + E[b] @ E[a], -2 * (a == b) * np.eye(8)) for a in E for b in E)
def L(u, v): M = np.zeros((8, 8)); M[v, u] = 1; M[u, v] = -1; return M
def ip(A, B): return 0.5 * np.trace(A.T @ B)
keys = sorted(P)
B = np.array([(P[k] / 2).ravel() for k in keys])       # orthonormal basis of so(8)_Pauli (rows)
ok_on = np.allclose(B @ B.T, np.eye(28) * 2) or np.allclose(np.array([[ip(P[a] / 2, P[b] / 2) for b in keys] for a in keys]), np.eye(28))
# brackets
def coords(A): return np.array([ip(P[k] / 2, A) for k in keys])
ok_br = True
for a in keys:
    for b in keys:
        lhs = coords((P[a] / 2) @ (P[b] / 2) - (P[b] / 2) @ (P[a] / 2))
        La, Lb = L(*a), L(*b); C = La @ Lb - Lb @ La
        rhs = np.array([ip(L(*k), C) for k in keys])
        ok_br &= np.allclose(lhs, rhs)
print("Clifford relations:", ok_cliff, " orthonormal:", ok_on, " phi is a Lie isomorphism (all 784 brackets):", ok_br, flush=True)

def cz(a, b):
    v = np.ones(8)
    for y in range(8):
        if (y >> (2 - a)) & 1 and (y >> (2 - b)) & 1: v[y] = -1
    return np.diag(v)
CZ01, CZ12 = cz(0, 1), cz(1, 2)
def Yq(q): return k3(*[Yt if w == q else I2 for w in range(3)])
BRICK = [(0, 1), (1, 2)] * 6 + [(0, 1)]
# slots: k=0,1,2 initial on wires 0,1,2; slot 2m+1 on a_m, 2m+2 on b_m after CZ_m
slots = [(0, 0), (1, 0), (2, 0)] + [(w, m) for m, (a, b) in enumerate(BRICK, start=1) for w in (a, b)]
gens, edges = [], []
for k, (q, m) in enumerate(slots):
    # CZ01 F = CZ01 * [CZ_13 ... CZ_{m+1}] * R(slot) * ...: generator conjugated by the CZs to its LEFT incl. extra CZ01
    W = CZ01.copy()
    for mm in range(13, m, -1): W = W @ (CZ01 if BRICK[mm - 1] == (0, 1) else CZ12)
    G = W @ Yq(q) @ W.T
    hit = [kk for kk in keys if np.allclose(G, P[kk])]
    hitm = [kk for kk in keys if np.allclose(G, -P[kk])]
    edges.append(hit[0] if hit else ("-",) + hitm[0]); gens.append(G)
c8 = {(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7), (0, 7)}
print("(a) conjugated generators:", edges, flush=True)
print("    all +P on C8 edges:", all(isinstance(e[0], int) and e in c8 for e in edges), flush=True)

def ry(t): c, s = np.cos(t / 2), np.sin(t / 2); return np.array([[c, -s], [s, c]])
def op(q, g): return k3(*[g if w == q else I2 for w in range(3)])
def brick29(th):
    M = k3(ry(th[0]), ry(th[1]), ry(th[2]))
    for m, (a, b) in enumerate(BRICK, start=1):
        M = (CZ01 if (a, b) == (0, 1) else CZ12) @ M
        M = op(a, ry(th[2 * m + 1])) @ M; M = op(b, ry(th[2 * m + 2])) @ M
    return M
def Gv(u, v, t):
    M = np.eye(8); c, s_ = np.cos(t), np.sin(t)
    M[u, u] = c; M[v, v] = c; M[v, u] = s_; M[u, v] = -s_
    return M      # = expm(t L(u,v)); checked below
def Uvec(th):
    M = np.eye(8)
    for k, e in enumerate(edges): M = Gv(*e, th[k]) @ M
    return M
def Ad_basis(M, basis):   # matrix of X -> M X M^T in an orthonormal basis (list of matrices, inner product ip)
    return np.array([[ip(bi, M @ bj @ M.T) for bj in basis] for bi in basis])
PB = [P[k] / 2 for k in keys]; LB = [L(*k) for k in keys]
th = rng.uniform(0, 4 * np.pi, 29)
V1 = CZ01 @ brick29(th); U1 = Uvec(th)
prodexp = np.eye(8)
for k, G in enumerate(gens): prodexp = expm(th[k] / 2 * G) @ prodexp
print("(a') CZ01*F(theta) == prod exp(theta_k/2 Ptilde_k):", np.allclose(V1, prodexp), flush=True)
print("(b) phi Ad_V phi^-1 == Ad_U :", np.allclose(Ad_basis(V1, PB), Ad_basis(U1, LB)), flush=True)
VSTAR = 0.5 * np.array([
    [-1, 1, 0, 0, 1, 1, 0, 0], [0, 0, -1, 1, 0, 0, -1, -1], [-1, -1, 0, 0, -1, 1, 0, 0], [0, 0, 1, 1, 0, 0, -1, 1],
    [0, 0, -1, 1, 0, 0, 1, 1], [1, -1, 0, 0, 1, 1, 0, 0], [0, 0, -1, -1, 0, 0, -1, 1], [-1, -1, 0, 0, 1, -1, 0, 0]])
V2 = np.eye(8)
for r in range(6): V2 = V2 @ expm(-np.pi / 4 * P[(r, r + 1)])
print("(c) CZ01 V* == prod_{r=0..5} exp(-pi/4 P_{r,r+1}):", np.allclose(CZ01 @ VSTAR, V2), flush=True)
Ustar = np.eye(8)
for r in range(6): Ustar = Ustar @ Gv(r, r + 1, -np.pi / 2)
print("    Ad match for V2 <-> U*:", np.allclose(Ad_basis(V2, PB), Ad_basis(Ustar, LB)), flush=True)

# (d) Laurent core: layers 1..11 = slots 3..24 (two gates per layer, CZ_m with m=1..11); wrap edge (0,7) twisted
def Nz(th, z):
    M = np.eye(8, dtype=complex)
    for k in range(3, 25):
        e = edges[k]; g = Gv(*e, th[k]).astype(complex)
        if e == (0, 7):
            g[0, 7] *= z; g[7, 0] /= z
        M = g @ M
    return M
cones = {0: (-4, 6), 1: (-3, 9), 2: (-3, 9), 3: (-1, 9), 4: (0, 11), 5: (0, 11), 6: (2, 11), 7: (4, 14)}
okdeg, okcone, okbal = True, True, True
for trial in range(50):
    th = rng.uniform(0, 4 * np.pi, 29); Mz = 8
    S = np.array([Nz(th, np.exp(2j * np.pi * j / Mz)) for j in range(Mz)])
    C = np.fft.fft(S, axis=0) / Mz   # C[q mod Mz] = coefficient of z^{+q}  (fixed: earlier version had the sign swapped)
    D = {q: C[q % Mz] for q in range(-3, 4)}
    okdeg &= all(np.max(np.abs(D[q])) < 1e-12 for q in (-3, -2, 2, 3))
    for c, (lo, hi) in cones.items():
        for q in (-1, 0, 1):
            for r in range(8):
                site = 8 * q + r
                if not (lo <= site <= hi) and abs(D[q][r, c]) > 1e-12: okcone = False
    okbal &= abs(np.linalg.norm(D[1]) - np.linalg.norm(D[-1])) < 1e-10
    okreal = all(np.max(np.abs(D[q].imag)) < 1e-12 for q in (-1, 0, 1))
print("(d) Laurent degree <= 1:", okdeg, " light-cone supports as claimed:", okcone, " ||D1|| = ||D-1||:", okbal, " real coeffs:", okreal, flush=True)

# (e) vector distance
def dvec(th): return min(np.linalg.norm(Uvec(th) - s * Ustar) for s in (1, -1))
bnd = 1 / (2 * np.sqrt(10))
print("    Gv == expm(t L):", np.allclose(Gv(2, 5, 0.7), expm(0.7 * L(2, 5))), flush=True)
rnd = min(dvec(rng.uniform(0, 4 * np.pi, 29)) for _ in range(2000))
best = np.inf
for s in range(40):
    for sg in (1, -1):
        r = least_squares(lambda x: (Uvec(x) - sg * Ustar).ravel(), rng.uniform(0, 4 * np.pi, 29), xtol=1e-13, ftol=1e-13, max_nfev=1500)
        best = min(best, np.linalg.norm(Uvec(r.x) - sg * Ustar))
print(f"(e) bound 1/(2 sqrt 10) = {bnd:.6f}; min over 2000 random theta = {rnd:.4f}; min over 80 optimised starts = {best:.6f}", flush=True)
print(f"    implied Pauli-side gap >= {bnd / np.sqrt(2):.6f}", flush=True)
