"""50-digit outward-rounded mpmath.iv and 2D Z-dyadic partition check for F_flag
(Paper II, Theorem 7(i)).

Steps:
1. Build V_{*,X} in U(4, Q(i)) (denominator 65) using Fraction arithmetic, check
   unitarity over Q(i), and convert to 50-digit mpmath.iv intervals.
2. Use the X-block phase symmetry to fix phi_1 = 0 without loss of generality.
3. Verify that part1_Vx_star_boxes.txt (928 boxes) partitions [0, 2*pi]^2 over Z
   with no gaps or overlaps.
4. Run a positive control on the reachable target V_{ctrl,X} (must remain unpruned).
5. Check all 928 boxes in 50-digit mpmath.iv for eps = 0.01.
"""
import os, sys, time
from fractions import Fraction
from multiprocessing import Pool
from mpmath import iv

iv.dps = 50
WORK = os.path.dirname(os.path.abspath(__file__))

def c_conj(a): return (a[0], -a[1])
ZERO = (Fraction(0), Fraction(0))
ONE  = (Fraction(1), Fraction(0))

def cmat_mul(A, B):
    return [[(sum(A[r][k][0]*B[k][c][0] - A[r][k][1]*B[k][c][1] for k in range(4)),
              sum(A[r][k][0]*B[k][c][1] + A[r][k][1]*B[k][c][0] for k in range(4)))
             for c in range(4)] for r in range(4)]

# Exact rational X-shaped target V_{*,X} = R_{3,4}^{(0,3)} (+)_X (R_{5,12} S)^{(1,2)}
VX_EXACT = [
    [(Fraction(3, 5), Fraction(0)),   ZERO,                            ZERO,                             (Fraction(-4, 5), Fraction(0))],
    [ZERO,                            (Fraction(5, 13), Fraction(0)),  (Fraction(0), Fraction(-12, 13)), ZERO],
    [ZERO,                            (Fraction(12, 13), Fraction(0)), (Fraction(0), Fraction(5, 13)),   ZERO],
    [(Fraction(4, 5), Fraction(0)),   ZERO,                            ZERO,                             (Fraction(3, 5), Fraction(0))],
]
VX_ADJ = [[c_conj(VX_EXACT[c][r]) for c in range(4)] for r in range(4)]
PROD_I = cmat_mul(VX_ADJ, VX_EXACT)
for r in range(4):
    for c in range(4):
        assert PROD_I[r][c] == (ONE if r == c else ZERO)

Z0_Q = [[(Fraction(1 if r < 2 else -1), Fraction(0)) if r == c else ZERO for c in range(4)] for r in range(4)]
HX_EXACT = cmat_mul(cmat_mul(VX_EXACT, Z0_Q), VX_ADJ)

# Also build reachable X-shaped positive control V_{ctrl,X} = (S R_{3,4})^{(0,3)} (+)_X R_{5,12}^{(1,2)}
VCTRL_EXACT = [
    [(Fraction(3, 5), Fraction(0)),   ZERO,                            ZERO,                             (Fraction(-4, 5), Fraction(0))],
    [ZERO,                            (Fraction(5, 13), Fraction(0)),  (Fraction(-12, 13), Fraction(0)), ZERO],
    [ZERO,                            (Fraction(12, 13), Fraction(0)), (Fraction(5, 13), Fraction(0)),   ZERO],
    [(Fraction(0), Fraction(4, 5)),   ZERO,                            ZERO,                             (Fraction(0), Fraction(3, 5))],
]
VCTRL_ADJ = [[c_conj(VCTRL_EXACT[c][r]) for c in range(4)] for r in range(4)]
HCTRL_EXACT = cmat_mul(cmat_mul(VCTRL_EXACT, Z0_Q), VCTRL_ADJ)

def frac_to_iv(f): return iv.mpf(f.numerator) / iv.mpf(f.denominator)
def cfrac_to_civ(cf): return (frac_to_iv(cf[0]), frac_to_iv(cf[1]))

V_IV_STAR  = [[cfrac_to_civ(VX_EXACT[r][c]) for c in range(4)] for r in range(4)]
H_IV_STAR  = [[cfrac_to_civ(HX_EXACT[r][c]) for c in range(4)] for r in range(4)]
V_IV_CTRL  = [[cfrac_to_civ(VCTRL_EXACT[r][c]) for c in range(4)] for r in range(4)]
H_IV_CTRL  = [[cfrac_to_civ(HCTRL_EXACT[r][c]) for c in range(4)] for r in range(4)]

TWO_PI_IV   = 2 * iv.pi
PI_IV       = iv.pi
HALF_IV     = iv.mpf('0.5')
ONE_IV      = iv.mpf('1')
ZERO_IV     = iv.mpf('0')
UNIT_IV     = iv.mpf(['-1', '1'])
POS_UNIT_IV = iv.mpf(['0', '1'])
SQRT2_IV    = iv.sqrt(iv.mpf('2'))

def civ_mul(a, b): return (a[0]*b[0] - a[1]*b[1], a[0]*b[1] + a[1]*b[0])
def civ_add(a, b): return (a[0]+b[0], a[1]+b[1])
def civ_sub(a, b): return (a[0]-b[0], a[1]-b[1])
def civ_conj(a): return (a[0], -a[1])
def civ_norm2(a): return a[0]**2 + a[1]**2

def iv_intersect(a, b):
    lo = a.a if a.a >= b.a else b.a
    hi = a.b if a.b <= b.b else b.b
    if lo > hi:
        return None
    return iv.mpf([lo, hi])

def iv_sqrt_nonneg(a):
    if a.b <= 0:
        return iv.mpf('0')
    lo = a.a if a.a >= 0 else ZERO_IV.a
    return iv.sqrt(iv.mpf([lo, a.b]))

def tighten_signed_iv(x, abs_bnd):
    if x.a >= 0:
        return iv_intersect(x, abs_bnd)
    if x.b <= 0:
        return iv_intersect(x, -abs_bnd)
    return iv_intersect(x, iv.mpf([-abs_bnd.b, abs_bnd.b]))

def compute_q_iv(H_mat, p1, p2, p3):
    d = [(ONE_IV, ZERO_IV), (iv.cos(p1), iv.sin(p1)), (iv.cos(p2), iv.sin(p2)), (iv.cos(p3), iv.sin(p3))]
    dc = [civ_conj(x) for x in d]
    Q = [[civ_mul(civ_mul(dc[r], H_mat[r][c]), d[c]) for c in range(4)] for r in range(4)]
    B = [[[None, None], [None, None]] for _ in range(4)]
    for r0 in range(2):
        for c0 in range(2):
            q00, q01, q10, q11 = Q[2*r0][2*c0], Q[2*r0][2*c0+1], Q[2*r0+1][2*c0], Q[2*r0+1][2*c0+1]
            B[0][r0][c0] = (HALF_IV*(q00[0]+q11[0]), HALF_IV*(q00[1]+q11[1]))
            B[1][r0][c0] = (HALF_IV*(q01[0]+q10[0]), HALF_IV*(q01[1]+q10[1]))
            B[2][r0][c0] = (HALF_IV*(q10[1]-q01[1]), HALF_IV*(q01[0]-q10[0]))
            B[3][r0][c0] = (HALF_IV*(q00[0]-q11[0]), HALF_IV*(q00[1]-q11[1]))
    q = [[ZERO_IV]*4 for _ in range(4)]
    for b in range(4):
        b00, b01, b10, b11 = B[b][0][0], B[b][0][1], B[b][1][0], B[b][1][1]
        q[0][b] = HALF_IV*(b00[0]+b11[0])
        q[1][b] = HALF_IV*(b01[0]+b10[0])
        q[2][b] = HALF_IV*(b10[1]-b01[1])
        q[3][b] = HALF_IV*(b00[0]-b11[0])
    return q

def compute_p_iv(q, t10, t11):
    c10, s10 = iv.cos(t10), iv.sin(t10)
    c11, s11 = iv.cos(t11), iv.sin(t11)
    q1 = [row[:] for row in q]
    for b in range(4):
        q1[1][b] = c10*q[1][b] - s10*q[3][b]
        q1[3][b] = s10*q[1][b] + c10*q[3][b]
    q2 = [row[:] for row in q1]
    for a in range(4):
        q2[a][1] = c11*q1[a][1] - s11*q1[a][3]
        q2[a][3] = s11*q1[a][1] + c11*q1[a][3]
    p = [row[:] for row in q2]
    p[0][1], p[3][1] = q2[3][1], q2[0][1]
    p[0][2], p[3][2] = q2[3][2], q2[0][2]
    p[1][0], p[1][3] = q2[1][3], q2[1][0]
    p[2][0], p[2][3] = q2[2][3], q2[2][0]
    p[1][1], p[2][2] = q2[2][2], q2[1][1]
    p[1][2], p[2][1] = -q2[2][1], -q2[1][2]
    return p

def filter_1d_iv(pred, target_w):
    cur = []
    step0 = TWO_PI_IV / 32
    for i in range(32):
        t = iv.mpf([(i * step0).a, ((i + 1) * step0).b])
        if pred(t):
            cur.append(t)
    if not cur:
        return []
    while float(cur[0].b - cur[0].a) > target_w and 2 * len(cur) < 1024:
        nxt = []
        for t in cur:
            mid = (t.a + t.b) / 2
            L = iv.mpf([t.a, mid])
            R = iv.mpf([mid, t.b])
            if pred(L): nxt.append(L)
            if pred(R): nxt.append(R)
        if not nxt:
            return []
        cur = nxt
    merge_w = max(2.0 * target_w, 6.2832 / 116.0)
    out = []
    i = 0
    while i < len(cur):
        lo, hi = cur[i].a, cur[i].b
        while i + 1 < len(cur) and cur[i+1].a <= hi and float(cur[i+1].b - lo) <= merge_w:
            i += 1
            hi = cur[i].b
        out.append(iv.mpf([lo, hi]))
        i += 1
    return out

def check_W_phi1_invariant_iv(T, c3h, s3h, A0, A1, eps2):
    """Uses phi_1-invariant checks: off2 > eps^2 and |det(W_{00}) + det(W_{11})|^2 > 4 eps^2."""
    A0d = [[civ_conj(A0[0][0]), civ_conj(A0[1][0])], [civ_conj(A0[0][1]), civ_conj(A0[1][1])]]
    A1d = [[civ_conj(A1[0][0]), civ_conj(A1[1][0])], [civ_conj(A1[0][1]), civ_conj(A1[1][1])]]
    M = [[(ZERO_IV, ZERO_IV)]*4 for _ in range(4)]
    for r0 in range(2):
        for r1 in range(2):
            r = 2*r0 + r1
            for c in range(4):
                acc = (ZERO_IV, ZERO_IV)
                for k0 in range(2):
                    for k1 in range(2):
                        acc = civ_add(acc, civ_mul(civ_mul(A0d[r0][k0], A1d[r1][k1]), T[2*k0+k1][c]))
                M[r][c] = acc
    for c in range(4):
        M[3][c] = (-M[3][c][0], -M[3][c][1])
    W = [[(ZERO_IV, ZERO_IV)]*4 for _ in range(4)]
    for r1 in range(2):
        for c in range(4):
            W[r1][c]   = (c3h*M[r1][c][0] + s3h*M[2+r1][c][0], c3h*M[r1][c][1] + s3h*M[2+r1][c][1])
            W[2+r1][c] = (-s3h*M[r1][c][0] + c3h*M[2+r1][c][0], -s3h*M[r1][c][1] + c3h*M[2+r1][c][1])
    off2 = (civ_norm2(W[0][2]) + civ_norm2(W[0][3]) + civ_norm2(W[1][2]) + civ_norm2(W[1][3]) +
            civ_norm2(W[2][0]) + civ_norm2(W[2][1]) + civ_norm2(W[3][0]) + civ_norm2(W[3][1]))
    if off2.a > eps2.b:
        return True
    det00 = civ_sub(civ_mul(W[0][0], W[1][1]), civ_mul(W[0][1], W[1][0]))
    det11 = civ_sub(civ_mul(W[2][2], W[3][3]), civ_mul(W[2][3], W[3][2]))
    if civ_norm2(civ_add(det00, det11)).a > (4 * eps2).b:
        return True
    return False

def precompute_T_iv(V_mat, p1, p2, p3, t10, t11):
    c10, s10 = iv.cos(HALF_IV*t10), iv.sin(HALF_IV*t10)
    c11, s11 = iv.cos(HALF_IV*t11), iv.sin(HALF_IV*t11)
    dc = [(ONE_IV, ZERO_IV), (iv.cos(p1), -iv.sin(p1)), (iv.cos(p2), -iv.sin(p2)), (iv.cos(p3), -iv.sin(p3))]
    M0 = [[civ_mul(dc[r], V_mat[r][c]) for c in range(4)] for r in range(4)]
    R10T = [[c10, s10], [-s10, c10]]
    R11T = [[c11, s11], [-s11, c11]]
    T = [[(ZERO_IV, ZERO_IV)]*4 for _ in range(4)]
    for r0 in range(2):
        for r1 in range(2):
            r = 2*r0 + r1
            for c in range(4):
                re, im = ZERO_IV, ZERO_IV
                for k0 in range(2):
                    for k1 in range(2):
                        cf = R10T[r0][k0] * R11T[r1][k1]
                        k = 2*k0 + k1
                        re += cf * M0[k][c][0]
                        im += cf * M0[k][c][1]
                T[r][c] = (re, im)
    for c in range(4):
        T[3][c] = (-T[3][c][0], -T[3][c][1])
    return T

def check_all_A1_iv(T, c3h, s3h, A0, w1, w2, w3, eps2):
    if w3.b >= 0:
        w3p = iv.mpf([w3.a if w3.a > 0 else ZERO_IV.a, w3.b])
        c8h = iv_sqrt_nonneg(HALF_IV * (ONE_IV + w3p))
        den = 2 * c8h
        qr, qi = w1 / den, w2 / den
        A1 = [[(c8h, ZERO_IV), (-qr, qi)], [(qr, qi), (c8h, ZERO_IV)]]
        if not check_W_phi1_invariant_iv(T, c3h, s3h, A0, A1, eps2):
            return False
    if w3.a <= 0:
        w3m = iv.mpf([w3.a, w3.b if w3.b < 0 else ZERO_IV.b])
        s8h = iv_sqrt_nonneg(HALF_IV * (ONE_IV - w3m))
        den = 2 * s8h
        qr, qi = w1 / den, w2 / den
        A1 = [[(qr, -qi), (-s8h, ZERO_IV)], [(s8h, ZERO_IV), (qr, qi)]]
        if not check_W_phi1_invariant_iv(T, c3h, s3h, A0, A1, eps2):
            return False
    return True

def test_c7_s7_A1_iv(T, p, s3, abs_s3, c3h, s3h, c6, s6, c6h, s6h, c7, s7, eps_iv, eps2):
    c7 = tighten_signed_iv(c7, iv_sqrt_nonneg(ONE_IV - s7**2))
    if c7 is None: return True
    s7 = tighten_signed_iv(s7, iv_sqrt_nonneg(ONE_IV - c7**2))
    if s7 is None: return True
    s7h = iv_sqrt_nonneg(HALF_IV * (ONE_IV - c7))
    c7h_abs = iv_sqrt_nonneg(HALF_IV * (ONE_IV + c7))
    for sg7 in (-1, 1):
        if sg7 == 1 and s7.b < 0: continue
        if sg7 == -1 and s7.a > 0: continue
        c7h = c7h_abs if sg7 == 1 else -c7h_abs
        A0 = [[(c7h*c6h, -s7h*c6h), (-c7h*s6h, s7h*s6h)],
              [(c7h*s6h, s7h*s6h),  (c7h*c6h, s7h*c6h)]]
        if float(abs_s3.a) >= 0.12:
            v1, v2, v3 = c6*c7, c6*s7, -s6
            ws = [None]*4
            bad = False
            for b in (1, 2, 3):
                wb = iv_intersect((v1*p[1][b] + v2*p[2][b] + v3*p[3][b] + eps_iv) / s3, UNIT_IV)
                if wb is None:
                    bad = True; break
                ws[b] = wb
            if bad: continue
            ws[1] = tighten_signed_iv(ws[1], iv_sqrt_nonneg(ONE_IV - ws[2]**2 - ws[3]**2))
            if ws[1] is None: continue
            ws[2] = tighten_signed_iv(ws[2], iv_sqrt_nonneg(ONE_IV - ws[1]**2 - ws[3]**2))
            if ws[2] is None: continue
            ws[3] = tighten_signed_iv(ws[3], iv_sqrt_nonneg(ONE_IV - ws[1]**2 - ws[2]**2))
            if ws[3] is None: continue
            wn2 = ws[1]**2 + ws[2]**2 + ws[3]**2
            if wn2.b < 1 or wn2.a > 1: continue
            if not check_all_A1_iv(T, c3h, s3h, A0, ws[1], ws[2], ws[3], eps2):
                return False
        else:
            for k8 in range(16):
                t8 = iv.mpf([(k8 * PI_IV / 16).a, ((k8 + 1) * PI_IV / 16).b])
                w3, st8 = iv.cos(t8), iv.sin(t8)
                if k8 in (0, 15):
                    if not check_all_A1_iv(T, c3h, s3h, A0, st8*UNIT_IV, st8*UNIT_IV, w3, eps2):
                        return False
                else:
                    for k9 in range(16):
                        t9 = iv.mpf([(k9 * TWO_PI_IV / 16).a, ((k9 + 1) * TWO_PI_IV / 16).b])
                        if not check_all_A1_iv(T, c3h, s3h, A0, st8*iv.cos(t9), st8*iv.sin(t9), w3, eps2):
                            return False
    return True

def prune_algebraic_iv(V_mat, p1, p2, p3, t10, t11, p, eps_val, eps_iv, eps2):
    norm_p0 = iv_sqrt_nonneg(p[1][0]**2 + p[2][0]**2 + p[3][0]**2)
    norm_cp = iv_sqrt_nonneg(sum(p[a][b]**2 for a in (1,2,3) for b in (1,2,3)))
    abs_c3 = iv_intersect(norm_p0 + eps_iv, POS_UNIT_IV)
    abs_s3 = iv_intersect(norm_cp + eps_iv, POS_UNIT_IV)
    if abs_c3 is None or abs_s3 is None: return True
    abs_c3 = iv_intersect(abs_c3, iv_sqrt_nonneg(ONE_IV - abs_s3**2))
    if abs_c3 is None: return True
    abs_s3 = iv_intersect(abs_s3, iv_sqrt_nonneg(ONE_IV - abs_c3**2))
    if abs_s3 is None: return True

    r1_n = iv_sqrt_nonneg(p[1][1]**2 + p[1][2]**2 + p[1][3]**2)
    r2_n = iv_sqrt_nonneg(p[2][1]**2 + p[2][2]**2 + p[2][3]**2)
    r3_n = iv_sqrt_nonneg(p[3][1]**2 + p[3][2]**2 + p[3][3]**2)
    T = precompute_T_iv(V_mat, p1, p2, p3, t10, t11)

    for sgc3 in (-1, 1):
        if sgc3 == -1 and abs_c3.b == 0: continue
        c3 = abs_c3 if sgc3 == 1 else -abs_c3
        s3h = iv_sqrt_nonneg(HALF_IV * (ONE_IV - c3))
        c3h_abs = iv_sqrt_nonneg(HALF_IV * (ONE_IV + c3))
        for sgs3 in (-1, 1):
            if sgs3 == -1 and abs_s3.b == 0: continue
            s3 = abs_s3 if sgs3 == 1 else -abs_s3
            c3h = c3h_abs if sgs3 == 1 else -c3h_abs
            if float(abs_c3.a) >= 0.25:
                c6 = iv_intersect((p[3][0] + eps_iv) / c3, UNIT_IV)
                if c6 is None: continue
                abs_s6 = iv_intersect(iv_sqrt_nonneg(ONE_IV - c6**2), POS_UNIT_IV)
                if abs_s6 is None: continue
                if abs_s3.a > 0:
                    abs_s6 = iv_intersect(abs_s6, (r3_n + eps_iv) / abs_s3)
                    if abs_s6 is None: continue
                    c6 = tighten_signed_iv(c6, iv_sqrt_nonneg(ONE_IV - abs_s6**2))
                    if c6 is None: continue
                s6h = iv_sqrt_nonneg(HALF_IV * (ONE_IV - c6))
                c6h_abs = iv_sqrt_nonneg(HALF_IV * (ONE_IV + c6))
                for sg6 in (-1, 1):
                    s6 = abs_s6 if sg6 == 1 else -abs_s6
                    c6h = c6h_abs if sg6 == 1 else -c6h_abs
                    c3s6 = c3 * s6
                    abs_s3c6 = abs_s3 * abs(c6)
                    if float(abs(c3s6).a) >= 0.10:
                        c7 = iv_intersect((p[1][0] + eps_iv) / c3s6, UNIT_IV)
                        s7 = iv_intersect((p[2][0] + eps_iv) / c3s6, UNIT_IV)
                        if c7 is None or s7 is None: continue
                        n7 = c7**2 + s7**2
                        if n7.b < 1 or n7.a > 1: continue
                        if not test_c7_s7_A1_iv(T, p, s3, abs_s3, c3h, s3h, c6, s6, c6h, s6h, c7, s7, eps_iv, eps2):
                            return False
                    elif float(abs_s3c6.a) >= 0.10:
                        ac7 = iv_intersect((r1_n + eps_iv) / abs_s3c6, POS_UNIT_IV)
                        as7 = iv_intersect((r2_n + eps_iv) / abs_s3c6, POS_UNIT_IV)
                        if ac7 is None or as7 is None: continue
                        n7 = ac7**2 + as7**2
                        if n7.b < 1 or n7.a > 1: continue
                        for sc7 in (-1, 1):
                            for ss7 in (-1, 1):
                                c7 = ac7 if sc7 == 1 else -ac7
                                s7 = as7 if ss7 == 1 else -as7
                                if abs(p[1][0] - c3s6*c7).a > eps_val.b or abs(p[2][0] - c3s6*s7).a > eps_val.b:
                                    continue
                                if not test_c7_s7_A1_iv(T, p, s3, abs_s3, c3h, s3h, c6, s6, c6h, s6h, c7, s7, eps_iv, eps2):
                                    return False
                    else:
                        for k7 in range(16):
                            t7 = iv.mpf([(k7 * TWO_PI_IV / 16).a, ((k7 + 1) * TWO_PI_IV / 16).b])
                            c7, s7 = iv.cos(t7), iv.sin(t7)
                            if abs(p[1][0] - c3s6*c7).a > eps_val.b or abs(p[2][0] - c3s6*s7).a > eps_val.b:
                                continue
                            if not test_c7_s7_A1_iv(T, p, s3, abs_s3, c3h, s3h, c6, s6, c6h, s6h, c7, s7, eps_iv, eps2):
                                return False
            elif float(abs_s3.a) >= 0.25:
                abs_s6 = iv_intersect((r3_n + eps_iv) / abs_s3, POS_UNIT_IV)
                if abs_s6 is None: continue
                abs_c6 = iv_sqrt_nonneg(ONE_IV - abs_s6**2)
                for tc6 in (-1, 1):
                    c6 = abs_c6 if tc6 == 1 else -abs_c6
                    if abs(p[3][0] - c3*c6).a > eps_val.b: continue
                    s6h = iv_sqrt_nonneg(HALF_IV * (ONE_IV - c6))
                    c6h_abs = iv_sqrt_nonneg(HALF_IV * (ONE_IV + c6))
                    for sg6 in (-1, 1):
                        s6 = abs_s6 if sg6 == 1 else -abs_s6
                        c6h = c6h_abs if sg6 == 1 else -c6h_abs
                        c3s6 = c3 * s6
                        abs_s3c6 = abs_s3 * abs_c6
                        if float(abs_s3c6.a) >= 0.10:
                            ac7 = iv_intersect((r1_n + eps_iv) / abs_s3c6, POS_UNIT_IV)
                            as7 = iv_intersect((r2_n + eps_iv) / abs_s3c6, POS_UNIT_IV)
                            if ac7 is None or as7 is None: continue
                            n7 = ac7**2 + as7**2
                            if n7.b < 1 or n7.a > 1: continue
                            for sc7 in (-1, 1):
                                for ss7 in (-1, 1):
                                    c7 = ac7 if sc7 == 1 else -ac7
                                    s7 = as7 if ss7 == 1 else -as7
                                    if abs(p[1][0] - c3s6*c7).a > eps_val.b or abs(p[2][0] - c3s6*s7).a > eps_val.b:
                                        continue
                                    if not test_c7_s7_A1_iv(T, p, s3, abs_s3, c3h, s3h, c6, s6, c6h, s6h, c7, s7, eps_iv, eps2):
                                        return False
                        else:
                            for k7 in range(16):
                                t7 = iv.mpf([(k7 * TWO_PI_IV / 16).a, ((k7 + 1) * TWO_PI_IV / 16).b])
                                c7, s7 = iv.cos(t7), iv.sin(t7)
                                if abs(p[1][0] - c3s6*c7).a > eps_val.b or abs(p[2][0] - c3s6*s7).a > eps_val.b:
                                    continue
                                if not test_c7_s7_A1_iv(T, p, s3, abs_s3, c3h, s3h, c6, s6, c6h, s6h, c7, s7, eps_iv, eps2):
                                    return False
            else:
                return False
    return True

def prune_t10_t11_rec_iv(V_mat, p1, p2, p3, q, t10, t11, min_tw, eps_val, eps_iv, eps2, m_bnd):
    p = compute_p_iv(q, t10, t11)
    if (p[0][1]**2 + p[0][2]**2 + p[0][3]**2).a > eps2.b:
        return True
    for b in (1, 2, 3):
        if abs(p[1][0]*p[2][b] - p[2][0]*p[1][b]).a > m_bnd.b:
            return True
        if abs(p[1][0]*p[1][b] + p[2][0]*p[2][b] + p[3][0]*p[3][b]).a > m_bnd.b:
            return True
    if prune_algebraic_iv(V_mat, p1, p2, p3, t10, t11, p, eps_val, eps_iv, eps2):
        return True
    w10, w11 = float(t10.b - t10.a), float(t11.b - t11.a)
    if w10 <= min_tw and w11 <= min_tw:
        return False
    if w10 >= w11:
        m10 = (t10.a + t10.b) / 2
        return (prune_t10_t11_rec_iv(V_mat, p1, p2, p3, q, iv.mpf([t10.a, m10]), t11, min_tw, eps_val, eps_iv, eps2, m_bnd) and
                prune_t10_t11_rec_iv(V_mat, p1, p2, p3, q, iv.mpf([m10, t10.b]), t11, min_tw, eps_val, eps_iv, eps2, m_bnd))
    else:
        m11 = (t11.a + t11.b) / 2
        return (prune_t10_t11_rec_iv(V_mat, p1, p2, p3, q, t10, iv.mpf([t11.a, m11]), min_tw, eps_val, eps_iv, eps2, m_bnd) and
                prune_t10_t11_rec_iv(V_mat, p1, p2, p3, q, t10, iv.mpf([m11, t11.b]), min_tw, eps_val, eps_iv, eps2, m_bnd))

def collect_grassmann_iv(q, t10, t11, target_tw, out_list, max_g, eps2, m_bnd):
    p = compute_p_iv(q, t10, t11)
    if (p[0][1]**2 + p[0][2]**2 + p[0][3]**2).a > eps2.b:
        return True
    for b in (1, 2, 3):
        if abs(p[1][0]*p[2][b] - p[2][0]*p[1][b]).a > m_bnd.b:
            return True
        if abs(p[1][0]*p[1][b] + p[2][0]*p[2][b] + p[3][0]*p[3][b]).a > m_bnd.b:
            return True
    w10, w11 = float(t10.b - t10.a), float(t11.b - t11.a)
    if w10 <= target_tw and w11 <= target_tw:
        if len(out_list) >= max_g:
            return False
        out_list.append((t10, t11))
        return True
    if w10 >= w11:
        m10 = (t10.a + t10.b) / 2
        if not collect_grassmann_iv(q, iv.mpf([t10.a, m10]), t11, target_tw, out_list, max_g, eps2, m_bnd):
            return False
        return collect_grassmann_iv(q, iv.mpf([m10, t10.b]), t11, target_tw, out_list, max_g, eps2, m_bnd)
    else:
        m11 = (t11.a + t11.b) / 2
        if not collect_grassmann_iv(q, t10, iv.mpf([t11.a, m11]), target_tw, out_list, max_g, eps2, m_bnd):
            return False
        return collect_grassmann_iv(q, t10, iv.mpf([m11, t11.b]), target_tw, out_list, max_g, eps2, m_bnd)

def eval_box_2d(ly, lz, iy, iz, eps_str, use_ctrl=False):
    V_mat = V_IV_CTRL if use_ctrl else V_IV_STAR
    H_mat = H_IV_CTRL if use_ctrl else H_IV_STAR
    eps_val = iv.mpf(eps_str)
    eps_iv  = iv.mpf(['-' + eps_str, eps_str])
    eps2    = eps_val * eps_val
    m_bnd   = SQRT2_IV * eps_val

    p1 = ZERO_IV  # phi_1 = 0 gauge reduction
    p2 = iv.mpf([(iy * TWO_PI_IV / (1 << ly)).a, ((iy + 1) * TWO_PI_IV / (1 << ly)).b])
    p3 = iv.mpf([(iz * TWO_PI_IV / (1 << lz)).a, ((iz + 1) * TWO_PI_IV / (1 << lz)).b])

    q = compute_q_iv(H_mat, p1, p2, p3)
    w_phi = max(float(p2.b - p2.a), float(p3.b - p3.a))
    tw_init = 0.20
    tw_grass = max(0.06, 0.85 * w_phi)

    ivs11 = filter_1d_iv(lambda t: abs(iv.sin(t)*q[0][1] + iv.cos(t)*q[0][3]).a <= eps_val.b, tw_init)
    if not ivs11:
        return True
    ivs10 = filter_1d_iv(lambda t: abs(iv.sin(t)*q[1][2] + iv.cos(t)*q[3][2]).a <= eps_val.b, tw_init)
    if not ivs10:
        return True

    grass = []
    for t10 in ivs10:
        for t11 in ivs11:
            if not collect_grassmann_iv(q, t10, t11, tw_grass, grass, 2048, eps2, m_bnd):
                return False
    if not grass:
        return True

    min_tw = max(0.0008, 0.45 * w_phi)
    for t10, t11 in grass:
        if not prune_t10_t11_rec_iv(V_mat, p1, p2, p3, q, t10, t11, min_tw, eps_val, eps_iv, eps2, m_bnd):
            return False
    return True

def worker_star(args):
    ly, lz, iy, iz, eps_str = args
    return eval_box_2d(ly, lz, iy, iz, eps_str, use_ctrl=False)

def verify_exact_2d_dyadic_partition(boxes):
    """Exact recursive 2D quadtree/kd-tree partition verifier over Z on [0, 2^L)^2."""
    if not boxes:
        return False, "Empty box list"
    max_l = max(max(b[1], b[2]) for b in boxes)
    tot_units = 0
    full_units = 1 << (2 * max_l)
    rects = []
    for lx, ly, lz, ix, iy, iz, _ in boxes:
        if lx != 0 or ix != 0:
            return False, f"Expected lx=0, ix=0 for 2D gauge-reduced box, got lx={lx}, ix={ix}"
        if not (0 <= iy < (1 << ly) and 0 <= iz < (1 << lz)):
            return False, f"Out-of-range 2D box {(ly,lz,iy,iz)}"
        sy, sz = max_l - ly, max_l - lz
        tot_units += 1 << (sy + sz)
        rects.append((iy << sy, (iy + 1) << sy, iz << sz, (iz + 1) << sz))
    if tot_units != full_units:
        return False, f"2D Area mismatch: {tot_units} != {full_units}"

    def check_rect(Y0, Y1, Z0, Z1, subset):
        if len(subset) == 1:
            return subset[0] == (Y0, Y1, Z0, Z1)
        if not subset:
            return False
        if Y1 - Y0 >= Z1 - Z0 and Y1 - Y0 > 1:
            mid = (Y0 + Y1) >> 1
            ls, rs = [], []
            for y0, y1, z0, z1 in subset:
                if y1 <= mid: ls.append((y0, y1, z0, z1))
                elif y0 >= mid: rs.append((y0, y1, z0, z1))
                else:
                    ls.append((y0, mid, z0, z1))
                    rs.append((mid, y1, z0, z1))
            return check_rect(Y0, mid, Z0, Z1, ls) and check_rect(mid, Y1, Z0, Z1, rs)
        else:
            mid = (Z0 + Z1) >> 1
            ls, rs = [], []
            for y0, y1, z0, z1 in subset:
                if z1 <= mid: ls.append((y0, y1, z0, z1))
                elif z0 >= mid: rs.append((y0, y1, z0, z1))
                else:
                    ls.append((y0, y1, z0, mid))
                    rs.append((y0, y1, mid, z1))
            return check_rect(Y0, Y1, Z0, mid, ls) and check_rect(Y0, Y1, mid, Z1, rs)

    M = 1 << max_l
    ok = check_rect(0, M, 0, M, rects)
    return ok, f"Exact Z-dyadic 2D partition of [0, 2*pi]^2 verified at resolution 2^{max_l} x 2^{max_l} = {M}x{M} ({len(boxes)} leaf boxes)"

if __name__ == "__main__":
    boxes_file = sys.argv[1] if len(sys.argv) > 1 else os.path.join(WORK, "part1_Vx_star_boxes.txt")
    eps_str = sys.argv[2] if len(sys.argv) > 2 else "0.01"

    print(f"=== 50-digit mpmath.iv check for F_flag (eps = {eps_str}) ===")
    print("[1/4] Q(i) unitarity V_{*,X}^dag V_{*,X} == I_4 (denom 65) checked in Fraction")

    # Positive control on a reachable X-shaped target: must remain unpruned.
    ctrl_pruned = eval_box_2d(9, 8, 3, 191, eps_str, use_ctrl=True)
    assert not ctrl_pruned, "Control failure: pruned a reachable target box"
    print("[2/4] positive control on reachable V_{ctrl,X} box: unpruned (ok)")

    boxes = []
    with open(boxes_file) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) == 7:
                boxes.append(tuple(int(x) for x in parts))
    ok_part, msg_part = verify_exact_2d_dyadic_partition(boxes)
    assert ok_part, f"Partition check failed: {msg_part}"
    n_g = sum(1 for b in boxes if b[6] == 1)
    n_w = sum(1 for b in boxes if b[6] == 2)
    print(f"[3/4] {msg_part} (Grassmannian: {n_g}, phi_1-invariant W: {n_w})")

    print(f"[4/4] Checking all {len(boxes)} boxes in 50-digit mpmath.iv...")
    t0 = time.time()
    tasks = [(b[1], b[2], b[4], b[5], eps_str) for b in boxes]
    with Pool(processes=min(12, os.cpu_count() or 2)) as pool:
        results = pool.map(worker_star, tasks, chunksize=16)
    n_ok = sum(1 for r in results if r)
    assert n_ok == len(boxes), f"Failed on {len(boxes) - n_ok} / {len(boxes)} boxes"
    print(f"      Done in {time.time()-t0:.2f}s: {n_ok}/{len(boxes)} boxes pruned (eps = {eps_str}).")
