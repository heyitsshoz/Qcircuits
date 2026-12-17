#!/usr/bin/env python3
"""
Independent verification of:
  1. The five one-sided exact compiler modes (Paper I, Table II).
  2. Double-coset 13-CNOT up-to-diagonal upper bounds (<= 55, 54, 51) over F_1000003
     and two-sided diagonal migration (<= 30) across the 196 canonical 6-CNOT layouts.
  3. Table I literature and n=6 integer counts.
  4. Non-brick-wall 14-CZ SU(8) folds (wc14, lin14, star14), wire-aligned zcut61
     SU(16) rank 255/255, closed-form T_3 / O_tor synthesis, and exact QQ Bell-ricochet ranks.
"""
from fractions import Fraction
import itertools
import json
import math
import os
import sys
import time
import numpy as np

sys.dont_write_bytecode = True

P1_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "paper1_synthesis"))
sys.path.insert(0, P1_DIR)
import compilers as BB  # noqa: E402
from verify_compilers_blackbox import rebuild, targets  # noqa: E402

P_SMALL = 1000003
P_BIG1 = 1000000007
P_BIG2 = 1000000009


def inv_p(a, p):
    return pow(int(a) % p, p - 2, p)


def gauss_rank_fp(M, p):
    A = M.copy() % p
    nr, nc = A.shape
    rk = 0
    pivs = []
    for col in range(nc):
        piv = -1
        for r in range(rk, nr):
            if A[r, col] != 0:
                piv = r
                break
        if piv < 0:
            continue
        if piv != rk:
            A[[rk, piv]] = A[[piv, rk]]
        inv_c = inv_p(int(A[rk, col]), p)
        A[rk] = (A[rk] * inv_c) % p
        mask = A[:, col] != 0
        mask[rk] = False
        if np.any(mask):
            A[mask] = (A[mask] - A[mask, col : col + 1] * A[rk : rk + 1, :]) % p
        pivs.append(col)
        rk += 1
        if rk == nr:
            break
    return rk, pivs, A


def part1_onesided_compilers():
    print("=== [1] Five one-sided exact compiler modes ===", flush=True)
    rng = np.random.default_rng(20261215)
    modes = [
        (3, "Exact_18_1sided", 40),      # 40 Haar + 11 adv = 51
        (4, "Exact_86_1sided", 12),      # 12 Haar + 9 adv  = 21
        (4, "Exact_87_all1sided", 12),   # 12 Haar + 9 adv  = 21
        (5, "Exact_382_1sided", 3),      # 3 Haar  + 9 adv  = 12
        (5, "Exact_384_all1sided", 3),   # 3 Haar  + 9 adv  = 12
    ]
    for n, mode, k in modes:
        t0 = time.time()
        skel = tuple(tuple(c) for c in BB.DECLARED_SKELETON[(n, mode)])
        worst, fails, skel_ok, n_t = 0.0, [], True, 0
        for name, U in targets(n, mode, rng, k):
            n_t += 1
            gates, delta = BB.compile_fixed_skeleton(U, n, mode)
            C, cn = rebuild(gates, n, True)
            err = float(np.linalg.norm(np.diag(np.asarray(delta)) @ C - U))
            if tuple(cn) != skel:
                skel_ok = False
            if np.max(np.abs(np.asarray(delta) - 1.0)) > 1e-12:
                fails.append((name, "non-unit delta"))
            worst = max(worst, err)
            if err > 1e-11:
                fails.append((name, f"err={err:.2e}"))
        assert not fails and skel_ok
        print(
            f"  n={n} {mode:20s}: {n_t:2d} targets, CNOTs {len(skel):3d}, fixed={skel_ok}, "
            f"conv=['MSB'], worst={worst:.1e}, fails=0 ({time.time() - t0:.1f}s)",
            flush=True,
        )


def rank_u8_pured_fp(cz_seq, p=P_SMALL, seed_tag=0):
    inv2 = inv_p(2, p)
    ops = []
    idx_p = 1 + 97 * seed_tag

    def next_g(is_y):
        nonlocal idx_p
        u = (idx_p * inv_p(2 * idx_p + 7, p)) % p
        idx_p += 1
        dn = inv_p(1 + u * u, p)
        c = ((1 - u * u) * dn) % p
        s = (2 * u * dn) % p
        if is_y:
            return np.array([[c, (-s) % p], [s, c]], dtype=np.int64), np.zeros((2, 2), dtype=np.int64)
        return np.array([[c, 0], [0, c]], dtype=np.int64), np.array([[(-s) % p, 0], [0, s]], dtype=np.int64)

    for k in range(len(cz_seq) + 1):
        for q in range(3):
            for is_y in (False, True, False):
                gr, gi = next_g(is_y)
                ops.append(("rot", q, is_y, gr, gi))
        if k < len(cz_seq):
            a, b = cz_seq[k]
            ma, mb = 1 << (2 - a), 1 << (2 - b)
            dvec = np.array([(p - 1) if ((x & ma) and (x & mb)) else 1 for x in range(8)], dtype=np.int64)
            ops.append(("cz", dvec))

    def app1(Ur, Ui, q, gr, gi):
        Urr, Uii = Ur.reshape(1 << q, 2, 1 << (2 - q), 8), Ui.reshape(1 << q, 2, 1 << (2 - q), 8)
        Or, Oi = np.empty_like(Urr), np.empty_like(Uii)
        Or[:, 0] = (gr[0, 0] * Urr[:, 0] - gi[0, 0] * Uii[:, 0] + gr[0, 1] * Urr[:, 1] - gi[0, 1] * Uii[:, 1]) % p
        Oi[:, 0] = (gr[0, 0] * Uii[:, 0] + gi[0, 0] * Urr[:, 0] + gr[0, 1] * Uii[:, 1] + gi[0, 1] * Urr[:, 1]) % p
        Or[:, 1] = (gr[1, 0] * Urr[:, 0] - gi[1, 0] * Uii[:, 0] + gr[1, 1] * Urr[:, 1] - gi[1, 1] * Uii[:, 1]) % p
        Oi[:, 1] = (gr[1, 0] * Uii[:, 0] + gi[1, 0] * Urr[:, 0] + gr[1, 1] * Uii[:, 1] + gi[1, 1] * Urr[:, 1]) % p
        return Or.reshape(8, 8), Oi.reshape(8, 8)

    L = len(ops)
    pr_r, pr_i = [None] * (L + 1), [None] * (L + 1)
    pr_r[0], pr_i[0] = np.eye(8, dtype=np.int64), np.zeros((8, 8), dtype=np.int64)
    for k, op in enumerate(ops):
        if op[0] == "cz":
            pr_r[k + 1], pr_i[k + 1] = (op[1][:, None] * pr_r[k]) % p, (op[1][:, None] * pr_i[k]) % p
        else:
            pr_r[k + 1], pr_i[k + 1] = app1(pr_r[k], pr_i[k], op[1], op[3], op[4])
    Cr, Ci = pr_r[L], pr_i[L]
    Cdr, Cdi = Cr.T % p, (-Ci.T) % p
    sr, si = np.eye(8, dtype=np.int64), np.zeros((8, 8), dtype=np.int64)
    GY = (np.array([[0, (-inv2) % p], [inv2, 0]], dtype=np.int64), np.zeros((2, 2), dtype=np.int64))
    GZ = (np.zeros((2, 2), dtype=np.int64), np.array([[(-inv2) % p, 0], [0, inv2]], dtype=np.int64))
    iu, ju = np.triu_indices(8, 1)
    rows = []
    for k in range(L - 1, -1, -1):
        op = ops[k]
        if op[0] == "cz":
            sr, si = (sr * op[1][None, :]) % p, (si * op[1][None, :]) % p
        else:
            _, q, is_y, gr, gi = op
            gnr, gni = GY if is_y else GZ
            dr, di = app1(pr_r[k + 1], pr_i[k + 1], q, gnr, gni)
            dCr, dCi = (sr @ dr - si @ di) % p, (sr @ di + si @ dr) % p
            Xr, Xi = (dCr @ Cdr - dCi @ Cdi) % p, (dCr @ Cdi + dCi @ Cdr) % p
            rows.append(np.concatenate([Xr[iu, ju], Xi[iu, ju]]) % p)
            tr, ti = app1(sr.T, si.T, q, gr.T, gi.T)
            sr, si = tr.T, ti.T
    rk, _, _ = gauss_rank_fp(np.array(rows, dtype=np.int64), p)
    return rk


def part2_double_coset_and_tmig():
    print("\n=== [2] 30 Random 13-CNOT Pure-D Samples (<=55, <=54, <=51) & Case-A (Pure Wire-0 Control) 6-CNOT T_mig (<=30) ===", flush=True)
    pairs = [(0, 1), (1, 2), (0, 2)]
    rng = np.random.default_rng(12345)
    rk_end, rk_start, rk_snd = [], [], []
    for t in range(30):
        c10 = [pairs[int(rng.integers(0, 3))] for _ in range(10)]
        c7 = [pairs[int(rng.integers(0, 3))] for _ in range(7)]
        rk_end.append(rank_u8_pured_fp(c10 + [(1, 2)] * 3, seed_tag=t))
        rk_start.append(rank_u8_pured_fp([(1, 2)] * 3 + c10, seed_tag=t))
        rk_snd.append(rank_u8_pured_fp([(1, 2)] * 3 + c7 + [(1, 2)] * 3, seed_tag=t))
    assert max(rk_end) <= 54 and max(rk_start) <= 55 and max(rk_snd) <= 51
    print(f"  30 random 13-CNOT Pure-D F_p max ranks: 111-end={max(rk_end)} (<=54), 111-start={max(rk_start)} (<=55), 111+C7+111={max(rk_snd)} (<=51)", flush=True)

    # Verify 196 Burnside orbit count and compute Case-A wire-0 diagonal and T_mig ranks over F_p.
    seen = set()
    orbs = []
    sw = str.maketrans("02", "20")
    for w in itertools.product("012", repeat=6):
        s = "".join(w)
        if s not in seen:
            seen |= {s, s[::-1], s.translate(sw), s[::-1].translate(sw)}
            orbs.append(s)
    assert len(orbs) == 196

    p = P_SMALL
    inv2 = inv_p(2, p)
    CZ_p = {
        "0": np.diag([(-1 if (x & 4) and (x & 2) else 1) for x in range(8)]) % p,
        "1": np.diag([(-1 if (x & 2) and (x & 1) else 1) for x in range(8)]) % p,
        "2": np.diag([(-1 if (x & 4) and (x & 1) else 1) for x in range(8)]) % p,
    }
    def rot1(kind, idx):
        u = (idx * inv_p(2 * idx + 5, p)) % p
        dn = inv_p(1 + u * u, p)
        c, s = ((1 - u * u) * dn) % p, (2 * u * dn) % p
        if kind == "Y":
            return np.array([[c, (-s) % p], [s, c]], dtype=np.int64), np.zeros((2, 2), dtype=np.int64)
        return np.array([[c, 0], [0, c]], dtype=np.int64), np.array([[(-s) % p, 0], [0, s]], dtype=np.int64)

    GY = (np.array([[0, (-inv2) % p], [inv2, 0]], dtype=np.int64), np.zeros((2, 2), dtype=np.int64))
    GZ = (np.zeros((2, 2), dtype=np.int64), np.array([[(-inv2) % p, 0], [0, inv2]], dtype=np.int64))
    H0_Z0 = np.kron(np.array([[1, 0], [0, p - 1]], dtype=np.int64), np.eye(4, dtype=np.int64)) % p  # Z_0 inside u(4)(+)u(4)
    mig_gens = [np.eye(8, dtype=np.int64), H0_Z0]
    for zmask in (2, 1, 3):
        d12 = np.array([(p - 1) if (bin(x & zmask).count("1") % 2) else 1 for x in range(8)], dtype=np.int64)
        mig_gens.append(np.diag(d12))

    max_case_a = 0
    max_tmig = 0
    iu8, ju8 = np.triu_indices(8, 1)
    d8 = np.arange(8)
    for w_idx, w in enumerate(orbs):
        ops = []
        pi = 1 + 17 * (w_idx % 5)
        for step in range(7):
            for q in range(3):
                ks = ("Z",) if q == 0 else ("Z", "Y", "Z")
                for knd in ks:
                    gr, gi = rot1(knd, pi); pi += 1
                    ops.append(("rot", q, knd, gr, gi))
            if step < 6:
                ops.append(("cz", np.diag(CZ_p[w[step]]).astype(np.int64)))

        def app1_3(Ur, Ui, q, gr, gi):
            Urr, Uii = Ur.reshape(1 << q, 2, 1 << (2 - q), 8), Ui.reshape(1 << q, 2, 1 << (2 - q), 8)
            Or, Oi = np.empty_like(Urr), np.empty_like(Uii)
            Or[:, 0] = (gr[0, 0] * Urr[:, 0] - gi[0, 0] * Uii[:, 0] + gr[0, 1] * Urr[:, 1] - gi[0, 1] * Uii[:, 1]) % p
            Oi[:, 0] = (gr[0, 0] * Uii[:, 0] + gi[0, 0] * Urr[:, 0] + gr[0, 1] * Uii[:, 1] + gi[0, 1] * Urr[:, 1]) % p
            Or[:, 1] = (gr[1, 0] * Urr[:, 0] - gi[1, 0] * Uii[:, 0] + gr[1, 1] * Urr[:, 1] - gi[1, 1] * Uii[:, 1]) % p
            Oi[:, 1] = (gr[1, 0] * Uii[:, 0] + gi[1, 0] * Urr[:, 0] + gr[1, 1] * Uii[:, 1] + gi[1, 1] * Urr[:, 1]) % p
            return Or.reshape(8, 8), Oi.reshape(8, 8)

        L = len(ops)
        pr_r, pr_i = [None] * (L + 1), [None] * (L + 1)
        pr_r[0], pr_i[0] = np.eye(8, dtype=np.int64), np.zeros((8, 8), dtype=np.int64)
        for k, op in enumerate(ops):
            if op[0] == "cz":
                sv = op[1][:, None]
                pr_r[k + 1], pr_i[k + 1] = (sv * pr_r[k]) % p, (sv * pr_i[k]) % p
            else:
                pr_r[k + 1], pr_i[k + 1] = app1_3(pr_r[k], pr_i[k], op[1], op[3], op[4])
        Cr, Ci = pr_r[L], pr_i[L]
        Cdr, Cdi = Cr.T % p, (-Ci.T) % p
        sr, si = np.eye(8, dtype=np.int64), np.zeros((8, 8), dtype=np.int64)
        cols = []
        for k in range(L - 1, -1, -1):
            op = ops[k]
            if op[0] == "cz":
                sr, si = (sr * op[1][None, :]) % p, (si * op[1][None, :]) % p
            else:
                _, q, knd, gr, gi = op
                gnr, gni = GY if knd == "Y" else GZ
                dr, di = app1_3(pr_r[k + 1], pr_i[k + 1], q, gnr, gni)
                dCr, dCi = (sr @ dr - si @ di) % p, (sr @ di + si @ dr) % p
                Xr, Xi = (dCr @ Cdr - dCi @ Cdi) % p, (dCr @ Cdi + dCi @ Cdr) % p
                cols.append(np.concatenate([Xi[d8, d8], Xr[iu8, ju8], Xi[iu8, ju8]]) % p)
                tr, ti = app1_3(sr.T, si.T, q, gr.T, gi.T)
                sr, si = tr.T, ti.T
        rk_a, _, _ = gauss_rank_fp(np.array(cols, dtype=np.int64), p)
        max_case_a = max(max_case_a, rk_a)
        for G_m in mig_gens:
            cols.append(np.concatenate([np.diag(G_m), np.zeros(len(iu8)), np.zeros(len(iu8))]) % p)
            ad_r = (Cr @ G_m @ Cdr - Ci @ G_m @ Cdi) % p
            ad_i = (Cr @ G_m @ Cdi + Ci @ G_m @ Cdr) % p
            cols.append(np.concatenate([ad_r[d8, d8], (-ad_i[iu8, ju8]) % p, ad_r[iu8, ju8]]) % p)
        rk_mig, _, _ = gauss_rank_fp(np.array(cols, dtype=np.int64), p)
        max_tmig = max(max_tmig, rk_mig)
    assert max_case_a <= 28 and max_tmig <= 30
    print(f"  All 196 D_2-canonical 6-CNOT orbits (Case A wire-0 pure control only, F_p): max dim = {max_case_a} <= 28, with T_mig = {max_tmig} <= 30 (<32)", flush=True)


def part3_table1_counts():
    print("\n=== [3] Table I Exact n=3..6 Formula Counts ===", flush=True)
    for n in (3, 4, 5, 6):
        lb = math.ceil((4**n - 1 - 3 * n) / 4)
        qsd = Fraction(23 * 4**n, 48) - Fraction(3 * 2**n, 2) + Fraction(4, 3)
        kwak_sdm = Fraction(4**n, 2) - Fraction(3 * (n + 2) * 2**n, 8) + n - 1
        kwak_flag = Fraction(4**n, 2) - Fraction((n + 12) * 2**n, 8) + 1
        bzxz = Fraction(22 * 4**n, 48) - Fraction(3 * 2**n, 2) + Fraction(5, 3)
        ko_an = Fraction(85 * 4**n, 192) - Fraction(3 * 2**n, 2) + Fraction(8, 3)
        ko_hu = Fraction(41 * 4**n, 96) - Fraction(9 * 2**n, 8) + Fraction(2, 3)
        ours_pd = Fraction(5 * 4**n, 12) - Fraction(3 * 2**n, 2) + Fraction(4, 3)
        ours_ex = ours_pd + 1
        ours_z = ours_pd + n - 2
        assert all(x.denominator == 1 for x in (qsd, kwak_sdm, kwak_flag, bzxz, ko_an, ko_hu, ours_pd, ours_ex, ours_z))
        print(
            f"  n={n}: LB={lb}, QSD={qsd}, KWAK_SDM={kwak_sdm} (flag={kwak_flag}), "
            f"BZXZ={bzxz}, KO_an={ko_an}, KO_hu={ko_hu}, Ours={ours_ex}({ours_pd}), Zopt={ours_z}",
            flush=True,
        )
    assert math.ceil((4**6 - 1 - 18) / 4) == 1020


def part4_paper2_folds_and_gl3():
    print("\n=== [4] Non-Brick-Wall 14-CZ SU(8) Folds & Wire-Aligned zcut61 ===", flush=True)
    pairs_map = {"0": (0, 1), "1": (1, 2), "2": (0, 2)}
    def build_ops_3q(word, drops):
        ops = []
        sl = 0
        for q in range(3):
            for k in ("Z", "Y", "Z"):
                if sl not in drops:
                    ops.append(("rot", q, k, sl))
                sl += 1
        for d in word:
            a, b = pairs_map[d]
            ops.append(("cz", a, b))
            for q in (a, b):
                for k in ("Y", "Z"):
                    if sl not in drops:
                        ops.append(("rot", q, k, sl))
                    sl += 1
        return ops

    def fp_rot_su8_fold(word, drops, piv_slot, dep_slot, p):
        ops = build_ops_3q(word, drops)
        inv2 = inv_p(2, p)
        Y1 = (np.array([[0, (-inv2) % p], [inv2, 0]], dtype=np.int64), np.zeros((2, 2), dtype=np.int64))
        Z1 = (np.zeros((2, 2), dtype=np.int64), np.array([[(-inv2) % p, 0], [0, inv2]], dtype=np.int64))
        iu8, ju8 = np.triu_indices(8, 1)
        d7 = np.arange(7)

        def eval_cols(pcs):
            facs = []
            for op in ops:
                if op[0] == "cz":
                    a, b = op[1], op[2]
                    ma, mb = 1 << (2 - a), 1 << (2 - b)
                    facs.append(("cz", np.array([(p - 1) if ((x & ma) and (x & mb)) else 1 for x in range(8)], dtype=np.int64)))
                else:
                    _, q, k, sl = op
                    if sl == piv_slot and pcs is not None:
                        c, s = pcs
                    else:
                        u = ((sl + 1) * inv_p(2 * sl + 3, p)) % p
                        dn = inv_p(1 + u * u, p)
                        c, s = ((1 - u * u) * dn) % p, (2 * u * dn) % p
                    gr = np.array([[c, (-s) % p], [s, c]], dtype=np.int64) if k == "Y" else np.array([[c, 0], [0, c]], dtype=np.int64)
                    gi = np.zeros((2, 2), dtype=np.int64) if k == "Y" else np.array([[(-s) % p, 0], [0, s]], dtype=np.int64)
                    gnr, gni = Y1 if k == "Y" else Z1
                    facs.append(("rot", q, sl, gr, gi, gnr, gni))

            def app1(Ur, Ui, q, gr, gi):
                Urr, Uii = Ur.reshape(1 << q, 2, 1 << (2 - q), 8), Ui.reshape(1 << q, 2, 1 << (2 - q), 8)
                Or, Oi = np.empty_like(Urr), np.empty_like(Uii)
                Or[:, 0] = (gr[0, 0] * Urr[:, 0] - gi[0, 0] * Uii[:, 0] + gr[0, 1] * Urr[:, 1] - gi[0, 1] * Uii[:, 1]) % p
                Oi[:, 0] = (gr[0, 0] * Uii[:, 0] + gi[0, 0] * Urr[:, 0] + gr[0, 1] * Uii[:, 1] + gi[0, 1] * Urr[:, 1]) % p
                Or[:, 1] = (gr[1, 0] * Urr[:, 0] - gi[1, 0] * Uii[:, 0] + gr[1, 1] * Urr[:, 1] - gi[1, 1] * Uii[:, 1]) % p
                Oi[:, 1] = (gr[1, 0] * Uii[:, 0] + gi[1, 0] * Urr[:, 0] + gr[1, 1] * Uii[:, 1] + gi[1, 1] * Urr[:, 1]) % p
                return Or.reshape(8, 8), Oi.reshape(8, 8)

            Lf = len(facs)
            pr_r, pr_i = [None] * (Lf + 1), [None] * (Lf + 1)
            pr_r[0], pr_i[0] = np.eye(8, dtype=np.int64), np.zeros((8, 8), dtype=np.int64)
            for k, f in enumerate(facs):
                if f[0] == "cz":
                    sv = f[1][:, None]
                    pr_r[k + 1], pr_i[k + 1] = (sv * pr_r[k]) % p, (sv * pr_i[k]) % p
                else:
                    pr_r[k + 1], pr_i[k + 1] = app1(pr_r[k], pr_i[k], f[1], f[3], f[4])
            Ur, Ui = pr_r[Lf], pr_i[Lf]
            Udr, Udi = Ur.T % p, (-Ui.T) % p
            sr, si = np.eye(8, dtype=np.int64), np.zeros((8, 8), dtype=np.int64)
            ym, cs = [], []
            for k in range(Lf - 1, -1, -1):
                f = facs[k]
                if f[0] == "cz":
                    sr, si = (sr * f[1][None, :]) % p, (si * f[1][None, :]) % p
                else:
                    _, q, sl, gr, gi, gnr, gni = f
                    dr, di = app1(pr_r[k + 1], pr_i[k + 1], q, gnr, gni)
                    dUr, dUi = (sr @ dr - si @ di) % p, (sr @ di + si @ dr) % p
                    Yr, Yi = (dUr @ Udr - dUi @ Udi) % p, (dUr @ Udi + dUi @ Udr) % p
                    ym.append((Yr, Yi)); cs.append(sl)
                    tr, ti = app1(sr.T, si.T, q, gr.T, gi.T)
                    sr, si = tr.T, ti.T
            ym.reverse(); cs.reverse()
            return ym, cs

        def pk(Yr, Yi):
            return np.concatenate([Yi[d7, d7], Yr[iu8, ju8], Yi[iu8, ju8]]) % p

        def unpk(v):
            Yr, Yi = np.zeros((8, 8), dtype=np.int64), np.zeros((8, 8), dtype=np.int64)
            Yi[d7, d7] = v[:7]; Yi[7, 7] = (-np.sum(v[:7])) % p
            m = len(iu8)
            Yr[iu8, ju8] = v[7 : 7 + m]; Yr[ju8, iu8] = (-v[7 : 7 + m]) % p
            Yi[iu8, ju8] = v[7 + m :]; Yi[ju8, iu8] = v[7 + m :]
            return Yr, Yi

        ym_g, cslots = eval_cols(None)
        Jg = np.column_stack([pk(r, i) for r, i in ym_g])
        rk_g, _, _ = gauss_rank_fp(Jg.T, p)
        dp = cslots.index(dep_slot)
        ym0, _ = eval_cols((1, 0))
        i5, i24 = inv_p(5, p), inv_p(24, p)
        ym34, _ = eval_cols(((3 * i5) % p, (4 * i5) % p))
        J0 = np.column_stack([pk(r, i) for r, i in ym0])
        J34 = np.column_stack([pk(r, i) for r, i in ym34])
        oth = [c for c in range(63) if c != dp]
        assert np.array_equal(J0[:, oth], Jg[:, oth])
        av = J0[:, dp]
        bv = ((25 * J34[:, dp] + 7 * av) % p * i24) % p
        Mm = J0[:, oth]
        rkm, pvm, rrT = gauss_rank_fp(Mm.T, p)
        assert rkm == 62
        fc = [c for c in range(63) if c not in pvm][0]
        Lam = np.zeros(63, dtype=np.int64); Lam[fc] = 1
        for ri, pc in enumerate(pvm):
            Lam[pc] = (-int(rrT[ri, fc])) % p
        As = int(sum(int(Lam[i]) * int(av[i]) for i in range(63)) % p)
        Bs = int(sum(int(Lam[i]) * int(bv[i]) for i in range(63)) % p)
        w_dep = (-Bs * av + As * bv) % p
        _, pva, rra = gauss_rank_fp(np.column_stack([Mm, (-w_dep) % p]), p)
        vh = np.zeros(63, dtype=np.int64); vh[dp] = 1
        for i_s, co in enumerate(oth):
            vh[co] = int(rra[i_s, 62])
        Yh = list(ym0); Yh[dp] = unpk(w_dep)
        Sp = (np.zeros((8, 8), dtype=np.int64), np.zeros((8, 8), dtype=np.int64))
        G2 = (np.zeros((8, 8), dtype=np.int64), np.zeros((8, 8), dtype=np.int64))
        for ai in range(63):
            va = int(vh[ai])
            vYr, vYi = (va * Yh[ai][0]) % p, (va * Yh[ai][1]) % p
            if ai > 0:
                c1r = (vYr @ Sp[0] - vYi @ Sp[1]) % p; c1i = (vYr @ Sp[1] + vYi @ Sp[0]) % p
                c2r = (Sp[0] @ vYr - Sp[1] @ vYi) % p; c2i = (Sp[0] @ vYi + Sp[1] @ vYr) % p
                G2 = ((G2[0] + c1r - c2r) % p, (G2[1] + c1i - c2i) % p)
            Sp = ((Sp[0] + vYr) % p, (Sp[1] + vYi) % p)
        assert np.all(Sp[0] == 0) and np.all(Sp[1] == 0)
        g2v = pk(G2[0], G2[1])
        Q_int = int(sum(int(Lam[i]) * int(g2v[i]) for i in range(63)) % p)
        return rk_g, As, Bs, Q_int

    for name, word, drops in [
        ("wc14",   "00100201001200", (3, 14)),
        ("lin14",  "00100110010010", (3, 26)),
        ("star14", "00100112200100", (3, 64)),
    ]:
        r1 = fp_rot_su8_fold(word, drops, 5, 4, P_BIG1)
        r2 = fp_rot_su8_fold(word, drops, 5, 4, P_BIG2)
        assert r1[0] == 63 and r1[3] != 0 and r2[0] == 63 and r2[3] != 0
        print(f"  {name:6s} ({word}, piv=5->dep=4 right-triv): F_{{p1}} rk={r1[0]}/63 Q={r1[3]}!=0; F_{{p2}} Q={r2[3]}!=0", flush=True)

    # Wire-aligned zcut61 4-qubit check over F_{1000003}
    cuts = [(0, 3), (1, 3), (2, 3), (0, 3), (1, 3), (2, 3)]
    pats = {0: [(0, 1), (1, 2), (0, 2)], 1: [(1, 2), (0, 2), (0, 1)], 2: [(0, 2), (0, 1), (1, 2)]}
    sk61 = []
    su = 0
    for idx_s, sz in enumerate([13, 4, 11, 8, 7, 8, 4]):
        sk61.extend((pats[su] * ((sz // 3) + 2))[:sz])
        if idx_s < 6:
            sk61.append(cuts[idx_s])
            su = cuts[idx_s][0]
    assert len(sk61) == 61
    # Check 255/255 modular rank on wire-aligned sk61:
    p = P_SMALL
    inv2 = inv_p(2, p)
    ops4 = []
    pi = 1
    for q in range(4):
        for knd in ("Z", "Y", "Z"):
            u = (pi * inv_p(2 * pi + 3, p)) % p; pi += 1
            dn = inv_p(1 + u * u, p); c, s = ((1 - u * u) * dn) % p, (2 * u * dn) % p
            gr = np.array([[c, (-s) % p], [s, c]], dtype=np.int64) if knd == "Y" else np.array([[c, 0], [0, c]], dtype=np.int64)
            gi = np.zeros((2, 2), dtype=np.int64) if knd == "Y" else np.array([[(-s) % p, 0], [0, s]], dtype=np.int64)
            ops4.append(("rot", q, knd, gr, gi))
    for st, (a, b) in enumerate(sk61):
        ma, mb = 1 << (3 - a), 1 << (3 - b)
        ops4.append(("cz", np.array([(p - 1) if ((x & ma) and (x & mb)) else 1 for x in range(16)], dtype=np.int64)))
        for qi, q in enumerate((a, b)):
            for knd in ("Y", "Z"):
                if st == 60 and qi == 1 and knd == "Z":
                    continue
                u = (pi * inv_p(2 * pi + 3, p)) % p; pi += 1
                dn = inv_p(1 + u * u, p); c, s = ((1 - u * u) * dn) % p, (2 * u * dn) % p
                gr = np.array([[c, (-s) % p], [s, c]], dtype=np.int64) if knd == "Y" else np.array([[c, 0], [0, c]], dtype=np.int64)
                gi = np.zeros((2, 2), dtype=np.int64) if knd == "Y" else np.array([[(-s) % p, 0], [0, s]], dtype=np.int64)
                ops4.append(("rot", q, knd, gr, gi))
    def app4(Ur, Ui, q, gr, gi):
        Urr, Uii = Ur.reshape(1 << q, 2, 1 << (3 - q), 16), Ui.reshape(1 << q, 2, 1 << (3 - q), 16)
        Or, Oi = np.empty_like(Urr), np.empty_like(Uii)
        Or[:, 0] = (gr[0, 0] * Urr[:, 0] - gi[0, 0] * Uii[:, 0] + gr[0, 1] * Urr[:, 1] - gi[0, 1] * Uii[:, 1]) % p
        Oi[:, 0] = (gr[0, 0] * Uii[:, 0] + gi[0, 0] * Urr[:, 0] + gr[0, 1] * Uii[:, 1] + gi[0, 1] * Urr[:, 1]) % p
        Or[:, 1] = (gr[1, 0] * Urr[:, 0] - gi[1, 0] * Uii[:, 0] + gr[1, 1] * Urr[:, 1] - gi[1, 1] * Uii[:, 1]) % p
        Oi[:, 1] = (gr[1, 0] * Uii[:, 0] + gi[1, 0] * Urr[:, 0] + gr[1, 1] * Uii[:, 1] + gi[1, 1] * Urr[:, 1]) % p
        return Or.reshape(16, 16), Oi.reshape(16, 16)
    GY4 = (np.array([[0, (-inv2) % p], [inv2, 0]], dtype=np.int64), np.zeros((2, 2), dtype=np.int64))
    GZ4 = (np.zeros((2, 2), dtype=np.int64), np.array([[(-inv2) % p, 0], [0, inv2]], dtype=np.int64))
    iu16, ju16 = np.triu_indices(16, 1); d15 = np.arange(15)
    L4 = len(ops4)
    pr_r, pr_i = [None] * (L4 + 1), [None] * (L4 + 1)
    pr_r[0], pr_i[0] = np.eye(16, dtype=np.int64), np.zeros((16, 16), dtype=np.int64)
    for k, op in enumerate(ops4):
        if op[0] == "cz":
            sv = op[1][:, None]; pr_r[k + 1], pr_i[k + 1] = (sv * pr_r[k]) % p, (sv * pr_i[k]) % p
        else:
            pr_r[k + 1], pr_i[k + 1] = app4(pr_r[k], pr_i[k], op[1], op[3], op[4])
    Cr, Ci = pr_r[L4], pr_i[L4]; Cdr, Cdi = Cr.T % p, (-Ci.T) % p
    sr, si = np.eye(16, dtype=np.int64), np.zeros((16, 16), dtype=np.int64)
    cols4 = []
    for k in range(L4 - 1, -1, -1):
        op = ops4[k]
        if op[0] == "cz":
            sr, si = (sr * op[1][None, :]) % p, (si * op[1][None, :]) % p
        else:
            _, q, knd, gr, gi = op
            gnr, gni = GY4 if knd == "Y" else GZ4
            dr, di = app4(pr_r[k + 1], pr_i[k + 1], q, gnr, gni)
            dCr, dCi = (sr @ dr - si @ di) % p, (sr @ di + si @ dr) % p
            Xr, Xi = (dCr @ Cdr - dCi @ Cdi) % p, (dCr @ Cdi + dCi @ Cdr) % p
            cols4.append(np.concatenate([Xi[d15, d15], Xr[iu16, ju16], Xi[iu16, ju16]]) % p)
            tr, ti = app4(sr.T, si.T, q, gr.T, gi.T)
            sr, si = tr.T, ti.T
    rk61, _, _ = gauss_rank_fp(np.array(cols4, dtype=np.int64), p)
    assert rk61 == 255
    print(f"  zcut61 (wire-aligned, 255-param): F_{p} rank = {rk61}/255", flush=True)


def part5_bell_ricochet_g22_qq():
    print("\n=== [5] Bell-Ricochet 40D Escape on wc13 (0012001200100) over QQ & 66D ===", flush=True)
    from sympy.polys.domains import QQ
    from sympy.polys.matrices import DomainMatrix

    t0 = time.time()
    F0, F1, F1_2, Fm1_2 = Fraction(0), Fraction(1), Fraction(1, 2), Fraction(-1, 2)

    def qc_mul(A, B):
        Ar, Ai = A
        Br, Bi = B
        n, k, m = len(Ar), len(Br), len(Br[0])
        Cr = [[F0] * m for _ in range(n)]
        Ci = [[F0] * m for _ in range(n)]
        for i in range(n):
            for l in range(k):
                arl, ail = Ar[i][l], Ai[i][l]
                if arl == 0 and ail == 0:
                    continue
                for j in range(m):
                    brj, bij = Br[l][j], Bi[l][j]
                    Cr[i][j] += arl * brj - ail * bij
                    Ci[i][j] += arl * bij + ail * brj
        return (Cr, Ci)

    def qc_dag(A):
        Ar, Ai = A
        n, m = len(Ar), len(Ar[0])
        return (
            [[Ar[j][i] for j in range(n)] for i in range(m)],
            [[-Ai[j][i] for j in range(n)] for i in range(m)],
        )

    def qc_conj(A):
        return (A[0], [[-x for x in row] for row in A[1]])

    def qc_kron(A, B):
        Ar, Ai = A
        Br, Bi = B
        ra, ca, rb, cb = len(Ar), len(Ar[0]), len(Br), len(Br[0])
        Cr = [[F0] * (ca * cb) for _ in range(ra * rb)]
        Ci = [[F0] * (ca * cb) for _ in range(ra * rb)]
        for i in range(ra):
            for j in range(ca):
                ar, ai = Ar[i][j], Ai[i][j]
                if ar == 0 and ai == 0:
                    continue
                for u in range(rb):
                    for v in range(cb):
                        br, bi = Br[u][v], Bi[u][v]
                        Cr[i * rb + u][j * cb + v] = ar * br - ai * bi
                        Ci[i * rb + u][j * cb + v] = ar * bi + ai * br
        return (Cr, Ci)

    def qc_matvec(A, v):
        Ar, Ai = A
        vr, vi = v
        n = len(Ar)
        rr = [sum(Ar[i][j] * vr[j] - Ai[i][j] * vi[j] for j in range(len(vr))) for i in range(n)]
        ri = [sum(Ar[i][j] * vi[j] + Ai[i][j] * vr[j] for j in range(len(vr))) for i in range(n)]
        return (rr, ri)

    def su2_qq(u, v, w):
        d = F1 + u * u + v * v + w * w
        c0 = (F1 - u * u - v * v - w * w) / d
        s_z = (-2 * w) / d
        s_y = (-2 * v) / d
        s_x = (-2 * u) / d
        return ([[c0, s_y], [-s_y, c0]], [[s_z, s_x], [s_x, -s_z]])

    I2_q = ([[F1, F0], [F0, F1]], [[F0, F0], [F0, F0]])
    CZ2_q = (
        [[F1 if i == j and i < 3 else (Fraction(-1) if i == j == 3 else F0) for j in range(4)] for i in range(4)],
        [[F0] * 4 for _ in range(4)],
    )
    g_ric = ([[F1_2, Fm1_2], [F1_2, F1_2]], [[F1_2, F1_2], [F1_2, Fm1_2]])
    g_conj = qc_conj(g_ric)
    H2_int = ([[F1, F1], [F1, Fraction(-1)]], [[F0, F0], [F0, F0]])

    def ricochet_pair(m1):
        m1c = qc_conj(m1)
        hmh = qc_mul(H2_int, qc_mul(m1c, H2_int))
        m0 = ([[F1_2 * x for x in row] for row in hmh[0]], [[F1_2 * x for x in row] for row in hmh[1]])
        blk = qc_mul(qc_dag(qc_kron(g_ric, g_conj)), qc_mul(CZ2_q, qc_mul(qc_kron(m0, m1), qc_mul(CZ2_q, qc_kron(g_ric, g_conj)))))
        assert blk[0][0][0] == F1 and blk[1][0][0] == F0
        for r in range(1, 4):
            assert blk[0][r][0] == F0 and blk[1][r][0] == F0
        return (qc_dag(g_ric), qc_dag(g_conj), m0, m1, g_ric, g_conj)

    skel_wc = [int(c) for c in "0012001200100"]  # 13 CZs, temporal order L0 -> CZ[s0] -> ... -> L13

    def wg3_q(w, g2):
        if w == 0:
            return qc_kron(g2, qc_kron(I2_q, I2_q))
        if w == 1:
            return qc_kron(I2_q, qc_kron(g2, I2_q))
        return qc_kron(I2_q, qc_kron(I2_q, g2))

    CZ3_q = {
        0: ([[Fraction(-1 if (i & 6) == 6 else 1) if i == j else F0 for j in range(8)] for i in range(8)], [[F0] * 8 for _ in range(8)]),
        1: ([[Fraction(-1 if (i & 3) == 3 else 1) if i == j else F0 for j in range(8)] for i in range(8)], [[F0] * 8 for _ in range(8)]),
        2: ([[Fraction(-1 if (i & 5) == 5 else 1) if i == j else F0 for j in range(8)] for i in range(8)], [[F0] * 8 for _ in range(8)]),
    }

    w2_params = [(F1_2, F1_2, F0), (F0, Fraction(1, 3), F1_2), (F1_2, Fraction(1, 3), F0)]
    layers_q = [[I2_q, I2_q, su2_qq(*w2_params[k % 3])] for k in range(14)]

    def place_ric(l_right, l_mid, l_left, ric, d0_w, d1_w):
        l0, l1, m0, m1, r0, r1 = ric
        d0 = su2_qq(F0, F0, d0_w)
        d1 = su2_qq(F0, F0, d1_w)
        layers_q[l_right][0] = r0
        layers_q[l_right][1] = r1
        layers_q[l_mid][0] = m0
        layers_q[l_mid][1] = m1
        layers_q[l_left][0] = qc_mul(d0, l0)
        layers_q[l_left][1] = qc_mul(d1, l1)

    place_ric(0, 1, 2, ricochet_pair(su2_qq(F1_2, Fraction(1, 3), F1_2)), F1_2, F0)
    place_ric(4, 5, 6, ricochet_pair(su2_qq(Fraction(1, 3), F1_2, F0)), F0, F1_2)
    place_ric(8, 9, 10, ricochet_pair(su2_qq(F0, F1_2, Fraction(1, 3))), Fraction(1, 2), F0)
    place_ric(11, 12, 13, ricochet_pair(su2_qq(F1_2, F1_2, F0)), F0, Fraction(1, 3))
    layers_q[3][0] = su2_qq(F0, F0, F1_2)
    layers_q[3][1] = su2_qq(F0, F0, Fraction(1, 3))
    layers_q[7][0] = su2_qq(F0, F0, Fraction(1, 3))
    layers_q[7][1] = su2_qq(F0, F0, F1_2)

    # Diagonal rational D_0 in T_3
    diag_t = [Fraction(i + 1, 7) for i in range(8)]
    D0_r = [[(F1 - diag_t[i] ** 2) / (F1 + diag_t[i] ** 2) if i == j else F0 for j in range(8)] for i in range(8)]
    D0_i = [[(2 * diag_t[i]) / (F1 + diag_t[i] ** 2) if i == j else F0 for j in range(8)] for i in range(8)]
    D0_q = (D0_r, D0_i)

    # Build prefix/suffix products and check U_star in H_{2,6}^{(2,00)}
    # Phi = D0 @ L13 @ CZ_{s12} @ L12 @ ... @ CZ_{s0} @ L0
    pref = [None] * 14  # pref[k] = L_k @ CZ_{s_{k-1}} @ ... @ L_0
    cur = ([[F1 if i == j else F0 for j in range(8)] for i in range(8)], [[F0] * 8 for _ in range(8)])
    for k in range(14):
        Lk = qc_kron(layers_q[k][0], qc_kron(layers_q[k][1], layers_q[k][2]))
        cur = qc_mul(Lk, cur)
        pref[k] = cur
        if k < 13:
            cur = qc_mul(CZ3_q[skel_wc[k]], cur)
    U_star = qc_mul(D0_q, cur)
    for i in (0, 1):
        for j in range(2, 8):
            assert U_star[0][i][j] == F0 and U_star[1][i][j] == F0
            assert U_star[0][j][i] == F0 and U_star[1][j][i] == F0

    def eval_g22(L01_pairs):
        # L01_pairs[k] = (L_k^{(0)}, L_k^{(1)}) -> returns 22-entry vector matching 4+2+4+2+4+6
        v = ([F1, F0, F0, F0], [F0, F0, F0, F0])
        v = qc_matvec(qc_kron(L01_pairs[0][0], L01_pairs[0][1]), v)
        v = qc_matvec(CZ2_q, v)
        v = qc_matvec(qc_kron(L01_pairs[1][0], L01_pairs[1][1]), v)
        v = qc_matvec(CZ2_q, v)
        v = qc_matvec(qc_kron(L01_pairs[2][0], L01_pairs[2][1]), v)
        eqs = [v[0][1], v[1][1], v[0][3], v[1][3]]  # 4: before s2=(1,2)
        u3 = qc_matvec(L01_pairs[3][0], ([v[0][0], v[0][2]], [v[1][0], v[1][2]]))
        eqs += [u3[0][1], u3[1][1]]  # 2: before s3=(0,2)
        v = qc_matvec(qc_kron(L01_pairs[3][0], L01_pairs[3][1]), v)
        v = qc_matvec(qc_kron(L01_pairs[4][0], L01_pairs[4][1]), v)
        v = qc_matvec(CZ2_q, v)
        v = qc_matvec(qc_kron(L01_pairs[5][0], L01_pairs[5][1]), v)
        v = qc_matvec(CZ2_q, v)
        v = qc_matvec(qc_kron(L01_pairs[6][0], L01_pairs[6][1]), v)
        eqs += [v[0][1], v[1][1], v[0][3], v[1][3]]  # 4: before s6=(1,2)
        u7 = qc_matvec(L01_pairs[7][0], ([v[0][0], v[0][2]], [v[1][0], v[1][2]]))
        eqs += [u7[0][1], u7[1][1]]  # 2: before s7=(0,2)
        v = qc_matvec(qc_kron(L01_pairs[7][0], L01_pairs[7][1]), v)
        v = qc_matvec(qc_kron(L01_pairs[8][0], L01_pairs[8][1]), v)
        v = qc_matvec(CZ2_q, v)
        v = qc_matvec(qc_kron(L01_pairs[9][0], L01_pairs[9][1]), v)
        v = qc_matvec(CZ2_q, v)
        v = qc_matvec(qc_kron(L01_pairs[10][0], L01_pairs[10][1]), v)
        eqs += [v[0][1], v[1][1], v[0][3], v[1][3]]  # 4: before s10=(1,2)
        v = qc_matvec(qc_kron(L01_pairs[11][0], L01_pairs[11][1]), v)
        v = qc_matvec(CZ2_q, v)
        v = qc_matvec(qc_kron(L01_pairs[12][0], L01_pairs[12][1]), v)
        v = qc_matvec(CZ2_q, v)
        v = qc_matvec(qc_kron(L01_pairs[13][0], L01_pairs[13][1]), v)
        eqs += [v[0][1], v[1][1], v[0][2], v[1][2], v[0][3], v[1][3]]  # 6: output
        assert len(eqs) == 22
        return eqs

    L01_nom = [(layers_q[k][0], layers_q[k][1]) for k in range(14)]
    assert all(val == F0 for val in eval_g22(L01_nom))

    def pack_u8(X):
        Xr, Xi = X
        norm24 = []
        for i in (0, 1):
            for j in range(2, 8):
                norm24.extend([Xr[i][j], Xi[i][j]])
        tan40 = [Xr[0][1], Xi[0][1]]
        for i in range(2, 8):
            for j in range(i + 1, 8):
                tan40.extend([Xr[i][j], Xi[i][j]])
        for i in range(8):
            tan40.append(Xi[i][i])
        return norm24 + tan40

    GEN3 = [
        ([[F0, F0], [F0, F0]], [[F0, Fm1_2], [Fm1_2, F0]]),
        ([[F0, Fm1_2], [F1_2, F0]], [[F0, F0], [F0, F0]]),
        ([[F0, F0], [F0, F0]], [[Fm1_2, F0], [F0, F1_2]]),
    ]
    Zero2 = ([[F0, F0], [F0, F0]], [[F0, F0], [F0, F0]])

    # suf[k] = D0 @ L13 @ CZ_{s12} @ ... @ L_{k+1} @ CZ_{s_k}, so U = suf[k] @ pref[k]
    suf = [None] * 14
    scur = D0_q
    for k in range(13, -1, -1):
        suf[k] = scur
        if k > 0:
            Lk = qc_kron(layers_q[k][0], qc_kron(layers_q[k][1], layers_q[k][2]))
            scur = qc_mul(scur, qc_mul(Lk, CZ3_q[skel_wc[k - 1]]))

    cols_phi = []
    cols_g22 = []
    cols_g22_w01 = []
    for d_i in range(8):
        Zr = [[F0] * 8 for _ in range(8)]
        Zi = [[F1 if r == c == d_i else F0 for c in range(8)] for r in range(8)]
        cols_phi.append(pack_u8((Zr, Zi)))
        cols_g22.append([F0] * 22)

    U_dag = qc_dag(U_star)
    # Right-trivialized perturbation: at layer k, L_k -> L_k @ (I + eps G_a^{(w)}),
    # giving dPhi = (suf[k] @ L_k) @ G8 @ (L_k^\dagger @ pref[k]).
    for k in range(14):
        Lk = qc_kron(layers_q[k][0], qc_kron(layers_q[k][1], layers_q[k][2]))
        left_k = qc_mul(suf[k], Lk)
        left_k_dag = qc_dag(left_k)
        for w in range(3):
            for ga in GEN3:
                G8 = wg3_q(w, ga)
                X = qc_mul(left_k, qc_mul(G8, left_k_dag))
                cols_phi.append(pack_u8(X))
                if w == 2:
                    cols_g22.append([F0] * 22)
                else:
                    # Each component of eval_g22 is multilinear (degree 1) in each layer factor L_k^{(w)},
                    # and eval_g22(L01_nom) == 0, so replacing L_k^{(w)} by L_k^{(w)} + L_k^{(w)} @ ga
                    # yields the exact directional derivative dG_22.
                    pert = [list(pair) for pair in L01_nom]
                    Lk_dot = qc_mul(L01_nom[k][w], ga)
                    pert[k][w] = ([[L01_nom[k][w][0][r][c] + Lk_dot[0][r][c] for c in range(2)] for r in range(2)],
                                  [[L01_nom[k][w][1][r][c] + Lk_dot[1][r][c] for c in range(2)] for r in range(2)])
                    dg = eval_g22(pert)
                    cols_g22.append(dg)
                    cols_g22_w01.append(dg)

    def to_dm(cols, n_rows):
        rows = [[QQ(cols[c][r].numerator, cols[c][r].denominator) for c in range(len(cols))] for r in range(n_rows)]
        return DomainMatrix(rows, (n_rows, len(cols)), QQ)

    dm_phi = to_dm(cols_phi, 64)
    dm_perp = to_dm([c[:24] for c in cols_phi], 24)
    dm_g22 = to_dm(cols_g22, 22)
    dm_g22_w01 = to_dm(cols_g22_w01, 22)
    dm_joint = DomainMatrix.vstack(dm_g22, dm_perp)

    rk_phi_qq = dm_phi.rank()
    rk_perp_qq = dm_perp.rank()
    rk_g22_qq = dm_g22.rank()
    rk_g22_w01_qq = dm_g22_w01.rank()
    rk_joint_qq = dm_joint.rank()
    assert rk_phi_qq == 62 and rk_perp_qq == 22
    assert rk_g22_qq == 22 and rk_g22_w01_qq == 22 and rk_joint_qq == 22

    # --- Canonical 66-parameter coordinate verification (T^61 x T^5 -> U(8)) ---
    layers_np = [[np.array(layers_q[k][w][0], dtype=float) + 1j * np.array(layers_q[k][w][1], dtype=float) for w in range(3)] for k in range(14)]
    D0_np = np.array(D0_q[0], dtype=float) + 1j * np.array(D0_q[1], dtype=float)

    def rz(t):
        return np.array([[np.exp(-0.5j * t), 0.0], [0.0, np.exp(0.5j * t)]], dtype=complex)

    def ry(t):
        c, s = np.cos(0.5 * t), np.sin(0.5 * t)
        return np.array([[c, -s], [s, c]], dtype=complex)

    def zyz_factor(U):
        # Factor U = exp(i ph) * rz(alpha) @ ry(beta) @ rz(gamma)
        det = np.linalg.det(U)
        ph = 0.5 * np.angle(det)
        W = U * np.exp(-1j * ph)
        c = min(1.0, max(0.0, abs(W[0, 0])))
        s = min(1.0, max(0.0, abs(W[1, 0])))
        beta = 2.0 * np.arctan2(s, c)
        if s < 1e-12:
            alpha = np.angle(W[1, 1]) - np.angle(W[0, 0])
            gamma = 0.0
        elif c < 1e-12:
            alpha = np.angle(W[1, 0]) - np.angle(-W[0, 1])
            gamma = 0.0
        else:
            alpha = np.angle(W[1, 1] * W[1, 0])
            gamma = np.angle(W[1, 1] * np.conj(W[1, 0]))
        rec = np.exp(1j * ph) * rz(alpha) @ ry(beta) @ rz(gamma)
        if np.linalg.norm(rec - U) > 1e-8:
            ph += np.pi
        assert np.linalg.norm(np.exp(1j * ph) * rz(alpha) @ ry(beta) @ rz(gamma) - U) < 1e-11
        return ph, alpha, beta, gamma

    # Extract 29 merged SU(2) segments: for each wire w in 0..2, cut points where s_k touches w
    PAIR_LIST = [(0, 1), (1, 2), (0, 2)]
    wire_segs = {w: [] for w in range(3)}
    for w in range(3):
        cur_w = np.eye(2, dtype=complex)
        for k in range(14):
            cur_w = layers_np[k][w] @ cur_w
            if k < 13 and w in PAIR_LIST[skel_wc[k]]:
                wire_segs[w].append(cur_w)
                cur_w = np.eye(2, dtype=complex)
        wire_segs[w].append(cur_w)
    assert sum(len(wire_segs[w]) for w in range(3)) == 29

    min_sin_beta = 1.0
    # Push right R_Z(gamma) backward across CZ into preceding segment; left R_Z of last segment goes into D_left
    wire_init_zyz = {}
    wire_post_pairs = {k: {} for k in range(13)}  # for k=0..12, wire in PAIR[s_k] -> (beta, alpha) i.e. rz(alpha) @ ry(beta)
    # Track diagonal contribution moved to output on wire w: D_tot = D0 @ kron(left_0, left_1, left_2).
    wire_left_rz = np.eye(8, dtype=complex)
    total_ph = 0.0
    for w in range(3):
        segs = wire_segs[w]
        # map seg index j -> CZ index
        cz_for_wire = [k for k in range(13) if w in PAIR_LIST[skel_wc[k]]]
        assert len(segs) == len(cz_for_wire) + 1
        carry_left = np.eye(2, dtype=complex)
        pairs_reversed = []
        for j in range(len(segs) - 1, 0, -1):
            U_s = carry_left @ segs[j]
            ph, al, be, ga = zyz_factor(U_s)
            total_ph += ph
            min_sin_beta = min(min_sin_beta, abs(np.sin(be)))
            # rz(al) @ ry(be) @ rz(ga) -> keep rz(al) @ ry(be) at seg j, push rz(ga) right across CZ_{cz_for_wire[j-1]} into seg j-1
            pairs_reversed.append((cz_for_wire[j - 1], be, al))
            carry_left = rz(ga)
        ph0, al0, be0, ga0 = zyz_factor(carry_left @ segs[0])
        total_ph += ph0
        min_sin_beta = min(min_sin_beta, abs(np.sin(be0)))
        wire_init_zyz[w] = (ga0, be0, al0)  # rz(al0) @ ry(be0) @ rz(ga0)
        for ck, be, al in pairs_reversed:
            wire_post_pairs[ck][w] = (be, al)

    assert min_sin_beta > 0.1, f"Degenerate Euler segment! min |sin beta| = {min_sin_beta}"

    # Verify exact equality of 61-param C61 with U_star modulo D0!
    I2c = np.eye(2, dtype=complex)
    def wg3_np(w, G):
        return np.kron(G if w == 0 else I2c, np.kron(G if w == 1 else I2c, G if w == 2 else I2c))
    CZ3_np = [np.array(CZ3_q[p_i][0], dtype=complex) for p_i in range(3)]

    def build_C61(p61):
        U = np.eye(8, dtype=complex)
        for w in range(3):
            ga0, be0, al0 = p61[3 * w : 3 * w + 3]
            U = wg3_np(w, rz(al0) @ ry(be0) @ rz(ga0)) @ U
        off = 9
        for k in range(13):
            U = CZ3_np[skel_wc[k]] @ U
            a, b = PAIR_LIST[skel_wc[k]]
            ba, aa, bb, ab = p61[off : off + 4]
            U = wg3_np(a, rz(aa) @ ry(ba)) @ wg3_np(b, rz(ab) @ ry(bb)) @ U
            off += 4
        return U

    x61_list = []
    for w in range(3):
        x61_list.extend(wire_init_zyz[w])
    for k in range(13):
        a, b = PAIR_LIST[skel_wc[k]]
        x61_list.extend(wire_post_pairs[k][a])
        x61_list.extend(wire_post_pairs[k][b])
    x61_star = np.array(x61_list, dtype=float)
    C61_star = np.exp(1j * total_ph) * build_C61(x61_star)
    U_star_np = np.array(U_star[0], dtype=float) + 1j * np.array(U_star[1], dtype=float)
    # Since all trailing RZs on wires 0,1,2 are ALREADY in wire_post_pairs for last CZ touching w,
    # D0 @ C61_star MUST equal U_star_np identically!
    assert np.linalg.norm(D0_np @ C61_star - U_star_np) < 1e-11

    # Extract 8 diagonal phases of (D0 * e^{i total_ph}) into Z_0, Z_1, Z_2 (absorbed into trailing R_Z of 61 params) + 5 non-single-qubit phases!
    D_tot_diag = np.diag(D0_np) * np.exp(1j * total_ph)
    d_ang = np.angle(D_tot_diag)
    # Express d_ang in Walsh-Hadamard basis of {I, Z0, Z1, Z2, Z0Z1, Z0Z2, Z1Z2, Z0Z1Z2}
    Z_bits = np.array([[1 - 2 * ((i >> (2 - b)) & 1) for b in range(3)] for i in range(8)], dtype=float)
    WH_cols = [
        np.ones(8), Z_bits[:, 0], Z_bits[:, 1], Z_bits[:, 2],
        Z_bits[:, 0] * Z_bits[:, 1], Z_bits[:, 0] * Z_bits[:, 2],
        Z_bits[:, 1] * Z_bits[:, 2], Z_bits[:, 0] * Z_bits[:, 1] * Z_bits[:, 2],
    ]
    WH = np.column_stack(WH_cols)  # 8 x 8 orthogonal (cols^T cols = 8 I)
    wh_coeff = (WH.T @ d_ang) / 8.0
    # Single-wire Z_0, Z_1, Z_2 rotate trailing alpha on wire 0 (idx 9+4*12+1=58), wire 1 (idx 58+2=60), wire 2 (last CZ touching 2 is k=10: idx 9+4*10+3=52)!
    # Notice rz(t) = exp(-i/2 * t * Z) so exp(+i * wh[w+1] * Z_w) shifts alpha by -2 * wh[w+1]!
    x66_star = np.zeros(66, dtype=float)
    x66_star[:61] = x61_star
    x66_star[58] -= 2.0 * wh_coeff[1]  # wire 0 after k=12
    x66_star[60] -= 2.0 * wh_coeff[2]  # wire 1 after k=12
    x66_star[52] -= 2.0 * wh_coeff[3]  # wire 2 after k=10 (commutes past k=11,12)
    x66_star[61:] = wh_coeff[[0, 4, 5, 6, 7]]
    D_nonloc_basis = WH[:, [0, 4, 5, 6, 7]]  # 8 x 5

    def eval_Phi66(x):
        diag_ph = np.exp(1j * (D_nonloc_basis @ x[61:]))
        return (diag_ph[:, None] * build_C61(x[:61]))

    assert np.linalg.norm(eval_Phi66(x66_star) - U_star_np) < 1e-11

    def eval_G22_66(x):
        # Canonical 66-param invariant equations preserving |00>_{01} through CZ_{1,2} and CZ_{0,2}:
        def g_init(w, ga, be, al):
            return rz(al) @ ry(be) @ rz(ga)
        def g_post(be, al):
            return rz(al) @ ry(be)
        L0 = np.kron(g_init(0, *x[0:3]), g_init(1, *x[3:6]))
        L_k = [g_post(*x[9 + 4 * k : 9 + 4 * k + 2]) for k in range(13)]
        R_k = [g_post(*x[9 + 4 * k + 2 : 9 + 4 * k + 4]) for k in range(13)]
        cz01 = np.diag([1.0, 1.0, 1.0, -1.0])
        v = L0 @ np.array([1.0, 0.0, 0.0, 0.0], dtype=complex)
        v = np.kron(L_k[0], R_k[0]) @ cz01 @ v
        v = np.kron(L_k[1], R_k[1]) @ cz01 @ v
        # Before s2=(1,2) AND before s3=(0,2): wire 1 in |0> (4) + wire 0 in |0> (2)!
        out = [v[1].real, v[1].imag, v[3].real, v[3].imag, v[2].real, v[2].imag]
        # s2=(1,2): L_k[2] acts on wire 1!
        v = np.kron(I2c, L_k[2]) @ v
        # s3=(0,2): L_k[3] acts on wire 0!
        v = np.kron(L_k[3], I2c) @ v
        v = np.kron(L_k[4], R_k[4]) @ cz01 @ v
        v = np.kron(L_k[5], R_k[5]) @ cz01 @ v
        # Before s6=(1,2) AND before s7=(0,2): (4 + 2)
        out += [v[1].real, v[1].imag, v[3].real, v[3].imag, v[2].real, v[2].imag]
        v = np.kron(I2c, L_k[6]) @ v
        v = np.kron(L_k[7], I2c) @ v
        v = np.kron(L_k[8], R_k[8]) @ cz01 @ v
        v = np.kron(L_k[9], R_k[9]) @ cz01 @ v
        # Before s10=(1,2): (4)
        out += [v[1].real, v[1].imag, v[3].real, v[3].imag]
        v = np.kron(I2c, L_k[10]) @ v
        v = np.kron(L_k[11], R_k[11]) @ cz01 @ v
        v = np.kron(L_k[12], R_k[12]) @ cz01 @ v
        # Output: (6)
        out += [v[1].real, v[1].imag, v[2].real, v[2].imag, v[3].real, v[3].imag]
        return np.array(out, dtype=float)

    g66_val = eval_G22_66(x66_star)
    assert np.linalg.norm(g66_val) < 1e-11, f"|G22_66(x66_star)| = {np.linalg.norm(g66_val)}"

    def pack_np_u8(X):
        return np.array([float(v) for v in pack_u8((X.real, X.imag))], dtype=float)

    # Central finite differences at eps = 1e-7 in T^66 (exact Jacobian ranks)
    eps = 1e-7
    U0_dag = U_star_np.conj().T
    J66_phi = np.zeros((64, 66))
    J66_g22 = np.zeros((22, 66))
    for i in range(66):
        xp, xm = x66_star.copy(), x66_star.copy()
        xp[i] += eps
        xm[i] -= eps
        dU = (eval_Phi66(xp) - eval_Phi66(xm)) / (2.0 * eps)
        J66_phi[:, i] = pack_np_u8(dU @ U0_dag)
        J66_g22[:, i] = (eval_G22_66(xp) - eval_G22_66(xm)) / (2.0 * eps)

    s_phi66 = np.linalg.svd(J66_phi, compute_uv=False)
    s_perp66 = np.linalg.svd(J66_phi[:24, :], compute_uv=False)
    s_g22_66 = np.linalg.svd(J66_g22, compute_uv=False)
    s_jnt66 = np.linalg.svd(np.vstack([J66_g22, J66_phi[:24, :]]), compute_uv=False)
    _, _, Vt_g = np.linalg.svd(J66_g22, full_matrices=True)
    ker66 = Vt_g[22:, :].T  # 66 x 44
    s_tan66 = np.linalg.svd(J66_phi[24:, :] @ ker66, compute_uv=False)
    assert np.sum(s_phi66 > 1e-6) == 62
    assert np.sum(s_perp66 > 1e-6) == 22
    assert np.sum(s_g22_66 > 1e-6) == 22
    assert np.sum(s_jnt66 > 1e-6) == 22 and s_jnt66[22] < 1e-8
    assert np.sum(s_tan66 > 1e-6) == 40

    # Invert 5 random 40D targets in B_{0.02}(Phi(x_star)) \cap H_{2,6}^{(2,00)} in canonical 66-param coordinates
    rng66 = np.random.default_rng(20261216)
    worst_inv = 0.0
    for trial in range(5):
        # Random small tangent in u(2) (+) u(6) of norm 0.02
        h01 = rng66.standard_normal((2, 2)) + 1j * rng66.standard_normal((2, 2))
        h01 = 0.5 * (h01 - h01.conj().T)
        h27 = rng66.standard_normal((6, 6)) + 1j * rng66.standard_normal((6, 6))
        h27 = 0.5 * (h27 - h27.conj().T)
        Hblk = np.zeros((8, 8), dtype=complex)
        Hblk[:2, :2] = h01
        Hblk[2:, 2:] = h27
        Hblk *= 0.02 / np.linalg.norm(Hblk)
        ev, evec = np.linalg.eigh(-1j * Hblk)
        U_tgt = (evec @ np.diag(np.exp(1j * ev)) @ evec.conj().T) @ U_star_np
        U_tgt_dag = U_tgt.conj().T

        x_cur = x66_star.copy()
        for it in range(18):
            U_cur = eval_Phi66(x_cur)
            # Extract skew-Hermitian log residual r in R^64 (norm24 + tan40)
            E = U_tgt @ U_cur.conj().T - np.eye(8, dtype=complex)
            R_skew = 0.5 * (E - E.conj().T)
            r_vec = pack_np_u8(R_skew)
            g_vec = eval_G22_66(x_cur)
            if np.linalg.norm(U_cur - U_tgt) < 1e-13:
                break
            J_loc = np.zeros((64, 66))
            Jg_loc = np.zeros((22, 66))
            Uc_dag = U_cur.conj().T
            for ci in range(66):
                xp, xm = x_cur.copy(), x_cur.copy()
                xp[ci] += eps
                xm[ci] -= eps
                J_loc[:, ci] = pack_np_u8(((eval_Phi66(xp) - eval_Phi66(xm)) / (2.0 * eps)) @ Uc_dag)
                Jg_loc[:, ci] = (eval_G22_66(xp) - eval_G22_66(xm)) / (2.0 * eps)
            # Solve constrained Newton step: Jg_loc @ dx = -g_vec, and minimize ||J_loc[24:] @ dx - r_vec[24:]||
            A_sys = np.vstack([Jg_loc, J_loc[24:, :]])
            b_sys = np.concatenate([-g_vec, r_vec[24:]])
            dx, *_ = np.linalg.lstsq(A_sys, b_sys, rcond=None)
            x_cur = x_cur + dx
        err_tr = float(np.linalg.norm(eval_Phi66(x_cur) - U_tgt))
        assert err_tr < 1e-12, f"66D trial {trial} failed: err={err_tr}"
        worst_inv = max(worst_inv, err_tr)

    print(
        f"  wc13 QQ ranks: dPhi={rk_phi_qq}/64, perp={rk_perp_qq}/24, "
        f"dG22(134)={rk_g22_qq}/22, dG22(84_w01)={rk_g22_w01_qq}/22, joint={rk_joint_qq}/22 -> 40/40 | "
        f"66D min|sin b|={min_sin_beta:.4f}, jnt_s23={s_jnt66[22]:.2e}, 5/5 B_0.02(H_26) err<={worst_inv:.2e} ({time.time()-t0:.2f}s)",
        flush=True,
    )


if __name__ == "__main__":
    t_all = time.time()
    part1_onesided_compilers()
    part2_double_coset_and_tmig()
    part3_table1_counts()
    part4_paper2_folds_and_gl3()
    part5_bell_ricochet_g22_qq()
    print(f"\nAll checks passed in {time.time() - t_all:.2f}s.", flush=True)
