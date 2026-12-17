#!/usr/bin/env python3
"""
verify_folds_num.py -- numerical checks of Whitney folds on WKK Table-I circuits (Paper II, Sec. VI)
and (K,K) / linear-chain rank laws (Paper I, Props. 3-4).

Part A (Paper II, Sec. VI): the WKK Table-I brick walls for SU(8) (14 CZ, 63 rotations)
and SU(16) (61 CZ, 255 rotations, both trailing-R_Z conventions) have corank-1 critical points of Whitney-fold type,
so dim F(Crit) = d - 1.  We (i) check generic full rank, (ii) check that column `dep` depends on theta_piv as a first
harmonic and all other columns do not, (iii) solve for the corank-1 pivot angle in closed form, (iv) evaluate the
fold coefficient Q = <Lambda, sum_{b<a} v_b v_a [Y_a, Y_b]> (normalised by |v|^2 |Lambda|), and cross-check it with a
finite-difference derivative of det J along v.  For SU(8) we also test whether the fold is an interior caustic:
are both sides F(theta*) exp(+-eps Lambda) reached from random starts?
Part B (Paper I, Props. 3-4): Jacobian-rank checks of the (K,K) double-coset and linear-chain laws:
(a) 111 + C8 + 111 has rank <= 59; (b) 14-CZ skeletons starting with 111 have rank <= 62; (c) linear chains with
B <= 6 blocks have rank <= 59 (m = 14, SU(8)) and <= 55 (m = 13, modulo left diagonals), while B = 7 can reach full rank.
Skeleton letters (execution order): 0={0,1}, 1={1,2}, 2={0,2}.  numpy + scipy only.
"""
import sys, time, itertools
sys.dont_write_bytecode = True
import numpy as np
from scipy.optimize import least_squares
from multiprocessing import Pool

X = np.array([[0, 1], [1, 0]], complex); Y = np.array([[0, -1j], [1j, 0]]); Zm = np.diag([1.0, -1.0]).astype(complex)
I2 = np.eye(2, dtype=complex); GEN = {"Y": Y, "Z": Zm}

class Brick:
    """Generic CZ circuit in time order. gates: list of ('cz',a,b) or ('rot',axis,wire). Parameters in list order."""
    def __init__(s, n, gates):
        s.n, s.N, s.gates = n, 2 ** n, gates
        s.npar = sum(1 for g in gates if g[0] == "rot")
        s.diag_cache = {}
    def czd(s, a, b):
        key = (a, b)
        if key not in s.diag_cache:
            d = np.ones(s.N)
            for y in range(s.N):
                if (y >> (s.n - 1 - a)) & 1 and (y >> (s.n - 1 - b)) & 1: d[y] = -1
            s.diag_cache[key] = d
        return s.diag_cache[key]
    def op(s, w, g):
        return np.kron(np.kron(np.eye(2 ** w), g), np.eye(2 ** (s.n - 1 - w)))
    def left_columns(s, th):
        """Return F and the left-trivialised columns Y_a = F^{-1} dF/dtheta_a (anti-Hermitian)."""
        U = np.eye(s.N, dtype=complex); Ys, j = [], 0
        for g in s.gates:
            if g[0] == "cz": U = s.czd(g[1], g[2])[:, None] * U
            else:
                P = GEN[g[1]]; t = th[j]; j += 1
                U = s.op(g[2], np.cos(t / 2) * I2 - 1j * np.sin(t / 2) * P) @ U
                Om = s.op(g[2], -0.5j * P)
                Ys.append(U.conj().T @ Om @ U)         # U_{<=a}^dag Omega_a U_{<=a}
        return U, Ys

def su_basis_coords(N):
    """Orthonormal coordinates of su(N) w.r.t. <A,B> = Re Tr(A^dag B): returns function A -> R^{N^2-1}."""
    def coords(A):
        out = []
        d = np.imag(np.diag(A))
        # traceless diagonal part in an orthonormal basis (generalised Gell-Mann, normalised)
        for k in range(1, N):
            v = np.zeros(N); v[:k] = 1; v[k] = -k; v /= np.sqrt(k * (k + 1))
            out.append(d @ v)
        iu = np.triu_indices(N, 1)
        out.extend(np.sqrt(2) * A[iu].real); out.extend(np.sqrt(2) * A[iu].imag)
        return np.array(out)
    return coords

def jac(circ, th, coords):
    F, Ys = circ.left_columns(th)
    return F, Ys, np.array([coords(Yk) for Yk in Ys]).T

def fold_test(name, circ, piv, dep, rng, coords, n_fd=1):
    d = circ.npar; th = rng.uniform(0, 2 * np.pi, d)
    F, Ys, J = jac(circ, th, coords)
    s = np.linalg.svd(J, compute_uv=False)
    print(f"  [{name}] d = {d}: generic rank {int(np.sum(s > 1e-10 * s[0]))}/{d} (sigma_min/sigma_max = {s[-1] / s[0]:.2e})", flush=True)
    # first-harmonic dependence on theta_piv
    vals = []
    for t in (0.0, np.pi / 2, 1.234):
        th2 = th.copy(); th2[piv] = t; vals.append(jac(circ, th2, coords)[2])
    other = max(np.abs(vals[0][:, k] - vals[1][:, k]).max() for k in range(d) if k != dep)
    Acol, Bcol = vals[0][:, dep], vals[1][:, dep]
    harm = np.abs(vals[2][:, dep] - (Acol * np.cos(1.234) + Bcol * np.sin(1.234))).max()
    # closed-form pivot: left null vector of J without column dep
    Jm = np.delete(vals[0], dep, axis=1)
    Uu, ss, Vh = np.linalg.svd(Jm); lam = Uu[:, -1]
    Ap, Bp = lam @ Acol, lam @ Bcol
    tstar = np.arctan2(Ap, -Bp)
    th_s = th.copy(); th_s[piv] = tstar
    F, Ys, J = jac(circ, th_s, coords)
    Uj, sj, Vjh = np.linalg.svd(J)
    v = Vjh[-1]; c = Uj[:, -1]
    # Lambda = sum c_r B_r: since coords are orthonormal, <Lambda, X> = c . coords(X)
    S = np.zeros_like(Ys[0]); acc = np.zeros_like(Ys[0])
    for a in range(d):
        S += v[a] * (Ys[a] @ acc - acc @ Ys[a]); acc += v[a] * Ys[a]
    Q = c @ coords(S)
    # finite-difference cross-check: d/dt det J(th* + t v) vs kappa * Q with kappa = det(Uj) det(Vj) prod sigma_{<d}
    kappa = np.linalg.det(Uj).real * np.linalg.det(Vjh.T).real * np.prod(sj[:-1])
    h = 1e-6
    dets = [np.linalg.det(jac(circ, th_s + t * v, coords)[2]) for t in (-h, h)]
    ddet = (dets[1] - dets[0]) / (2 * h)
    print(f"  [{name}] only column {dep} depends on theta_{piv}: other columns change by {other:.1e}; first-harmonic "
          f"residual {harm:.1e}; (A', B') = ({Ap:.4f}, {Bp:.4f})", flush=True)
    print(f"  [{name}] at theta_{piv}* = {tstar:.6f}: sigma_min/sigma_max = {sj[-1] / sj[0]:.1e}, next = {sj[-2] / sj[0]:.2e} "
          f"(corank 1); fold coefficient |Q|/|v|^2 = {abs(Q):.4e}; d det/dt along v: finite difference {ddet:.6e} vs "
          f"kappa*Q {kappa * Q:.6e} (rel. diff {abs(ddet - kappa * Q) / abs(kappa * Q):.1e})", flush=True)
    return th_s, F, c, v, Q

def build_su8_tabI():
    g = []
    for q in range(3): g += [("rot", "Z", q), ("rot", "Y", q), ("rot", "Z", q)]
    pairs = [(0, 1), (1, 2)] * 7
    for m, (a, b) in enumerate(pairs):
        g.append(("cz", a, b))
        if m < 13: g += [("rot", "Y", a), ("rot", "Z", a), ("rot", "Y", b), ("rot", "Z", b)]
        else: g += [("rot", "Y", 1), ("rot", "Y", 2)]
    return Brick(3, g)

def build_su16_tabI(variant):
    g = []
    for q in range(4): g += [("rot", "Z", q), ("rot", "Y", q), ("rot", "Z", q)]
    pairs = [(0, 1), (2, 3), (1, 2)] * 20 + [(0, 1)]
    for k, (a, b) in enumerate(pairs):
        g.append(("cz", a, b))
        if k < 60: g += [("rot", "Y", a), ("rot", "Z", a), ("rot", "Y", b), ("rot", "Z", b)]
        elif variant == 0: g += [("rot", "Y", 0), ("rot", "Y", 1), ("rot", "Z", 1)]
        else: g += [("rot", "Y", 0), ("rot", "Z", 0), ("rot", "Y", 1)]
    return Brick(4, g)

def solve_target(circ, V, seed, coords, starts=12, cap=1500):
    rng = np.random.default_rng(seed); best = np.inf
    def res(th):
        F, _ = circ.left_columns(th); D = F - V; return np.concatenate([D.real.ravel(), D.imag.ravel()])
    def jacf(th):
        F, Ys = circ.left_columns(th)
        cols = [F @ Yk for Yk in Ys]
        return np.array([np.concatenate([C.real.ravel(), C.imag.ravel()]) for C in cols]).T
    for _ in range(starts):
        r = least_squares(res, rng.uniform(0, 2 * np.pi, circ.npar), jac=jacf, method="lm", xtol=1e-15, ftol=1e-15,
                          gtol=1e-15, max_nfev=cap)
        best = min(best, np.linalg.norm(r.fun))
        if best < 1e-10: break
    return best

# ------------------------------------------------------------------------------------------------- Part B
PAIRS3 = {"0": (0, 1), "1": (1, 2), "2": (0, 2)}
def canonical_circuit(word):
    g = []
    for q in range(3): g += [("rot", "Z", q), ("rot", "Y", q), ("rot", "Z", q)]
    for ch in word:
        a, b = PAIRS3[ch]; g += [("cz", a, b), ("rot", "Y", a), ("rot", "Z", a), ("rot", "Y", b), ("rot", "Z", b)]
    return Brick(3, g)
COORDS8 = su_basis_coords(8)
def rank_of(word, seed, pure_d=False, reps=2):
    circ = canonical_circuit(word); rng = np.random.default_rng(seed); best = 0
    Dg = np.array([COORDS8(1j * np.diag(np.eye(8)[k] - np.eye(8)[7])) for k in range(7)]).T   # traceless diagonals
    for _ in range(reps):
        F, Ys = circ.left_columns(rng.uniform(0, 2 * np.pi, circ.npar))
        # right-trivialise so that left diagonals act as constant directions: dF F^{-1} = F Y F^{-1}
        J = np.array([COORDS8(F @ Yk @ F.conj().T) for Yk in Ys]).T
        if pure_d:
            s = np.linalg.svd(np.hstack([J, Dg]), compute_uv=False); r = int(np.sum(s > 1e-9 * s[0])) - 7
        else:
            s = np.linalg.svd(J, compute_uv=False); r = int(np.sum(s > 1e-9 * s[0]))
        best = max(best, r)
    return word, best
def runs(word): return 1 + sum(1 for i in range(1, len(word)) if word[i] != word[i - 1])

if __name__ == "__main__":
    t0 = time.time(); rng = np.random.default_rng(1214)
    print("=== Whitney folds on Table-I SU(8)/SU(16), and (K,K)/linear-chain rank laws ===", flush=True)
    print("Part A: fold points", flush=True)
    c8 = build_su8_tabI(); co8 = su_basis_coords(8)
    th_s, F_s, c, v, Q = fold_test("SU(8) Table I, piv 60 -> dep 61", c8, 60, 61, rng, co8)
    # interior caustic test: both sides of the fold reached?
    from scipy.linalg import expm
    Lam = np.zeros((8, 8), complex)
    # rebuild Lambda from coordinates c: invert coords on the orthonormal basis
    basis = []
    for k in range(1, 8):
        v_ = np.zeros(8); v_[:k] = 1; v_[k] = -k; v_ /= np.sqrt(k * (k + 1)); basis.append(1j * np.diag(v_))
    iu = np.triu_indices(8, 1)
    for i, j in zip(*iu):
        E = np.zeros((8, 8), complex); E[i, j] = 1 / np.sqrt(2); E[j, i] = -1 / np.sqrt(2); basis.append(E)
    for i, j in zip(*iu):
        E = np.zeros((8, 8), complex); E[i, j] = 1j / np.sqrt(2); E[j, i] = 1j / np.sqrt(2); basis.append(E)
    Bm = np.array([co8(Bk) for Bk in basis]); ok_basis = np.allclose(Bm, np.eye(63))
    Lam = sum(ck * Bk for ck, Bk in zip(c, basis))
    for eps in (1e-3, -1e-3):
        Vt = F_s @ expm(eps * Lam)
        with Pool(6) as pool:
            ds = pool.starmap(solve_target, [(c8, Vt, 50 + k, None, 4, 1500) for k in range(6)])
        print(f"  [SU(8)] target F(theta*) exp({eps:+.0e} Lambda): best distance over 24 random starts {min(ds):.1e}  "
              f"(basis check {ok_basis})", flush=True)
    co16 = su_basis_coords(16)
    for var, piv, dep in ((0, 241, 252), (1, 249, 254)):
        t1 = time.time()
        fold_test(f"SU(16) Table I variant [{var}], piv {piv} -> dep {dep}", build_su16_tabI(var), piv, dep, rng, co16)
        print(f"      ({time.time() - t1:.0f}s)", flush=True)
    print("Part B: (K,K) double-coset and linear-chain rank laws (max Jacobian rank over random points)", flush=True)
    words_a = ["111" + "".join(rng.choice(list("012"), 8)) + "111" for _ in range(60)]
    words_b = ["111" + "".join(rng.choice(list("012"), 11)) for _ in range(150)] + \
              ["".join(rng.choice(list("012"), 11)) + "111" for _ in range(150)]
    chains14 = [w for w in ("".join(p) for p in itertools.product("01", repeat=14)) if runs(w) <= 6]
    chains13 = [w for w in ("".join(p) for p in itertools.product("01", repeat=13)) if runs(w) <= 6]
    b7_14 = [w for w in ("".join(p) for p in itertools.product("01", repeat=14)) if runs(w) == 7]
    b7_13 = [w for w in ("".join(p) for p in itertools.product("01", repeat=13)) if runs(w) == 7]
    with Pool(12) as pool:
        ra = pool.starmap(rank_of, [(w, k) for k, w in enumerate(words_a)])
        rb = pool.starmap(rank_of, [(w, k) for k, w in enumerate(words_b)])
        rc14 = pool.starmap(rank_of, [(w, k) for k, w in enumerate(chains14)])
        rc13 = pool.starmap(rank_of, [(w, k, True) for k, w in enumerate(chains13)])
        r7_14 = pool.starmap(rank_of, [(w, k) for k, w in enumerate(b7_14[:300])])
        r7_13 = pool.starmap(rank_of, [(w, k, True) for k, w in enumerate(b7_13[:300])])
    print(f"  (a) 111 + C8 + 111, {len(ra)} random cores: max rank {max(r for _, r in ra)} (claim <= 59 < 63)", flush=True)
    print(f"  (b) 14-CZ starting or ending with 111, {len(rb)} random: max rank {max(r for _, r in rb)} (claim <= 62)", flush=True)
    print(f"  (c) linear chains m=14 with B<=6: {len(chains14)} skeletons (claim 4760), max rank {max(r for _, r in rc14)} "
          f"(claim <= 59); B=7 (first 300 of {len(b7_14)}): max rank {max(r for _, r in r7_14)}, "
          f"number at 63: {sum(1 for _, r in r7_14 if r == 63)}", flush=True)
    print(f"      linear chains m=13 with B<=6: {len(chains13)} skeletons (claim 3172), max Pure-D rank "
          f"{max(r for _, r in rc13)} (claim <= 55 < 56); B=7 (first 300 of {len(b7_13)}): max Pure-D rank "
          f"{max(r for _, r in r7_13)}", flush=True)
    print(f"done ({time.time() - t0:.0f}s)")
