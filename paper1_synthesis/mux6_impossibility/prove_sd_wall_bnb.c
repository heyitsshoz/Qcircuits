/*
 * Interval branch-and-bound check for the 6-CNOT multiplexor layout S_D
 * (Paper I, Theorem 5; Paper II, Theorem 7(ii)).
 * Target: V_* = SWAP_{12} (+) M_{1,*}^{(D)} (equivalently M_0 = I_4, M_1 = M_{1,*}^{(C)}).
 *
 * Method:
 *   1. Lazy evaluation of K: checks g0 = |K00|^2 - |K22|^2 and g1 = |K11|^2 - |K33|^2
 *      before evaluating the remaining entries of K.
 *   2. Preconditioned Hansen-Sengupta contractor on the 6 quadratic modulus equations
 *      g0..g5 (analytic interval Jacobian is linear in K).
 *   3. Division-free Hermiticity/4-cycle pruning and trig-free Makhlin R(V_1^{(C)}) check.
 *   4. IEEE-754 directed rounding (FE_UPWARD with volatile guards and nextafter),
 *      checked on startup.
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <fenv.h>
#include <omp.h>

#pragma STDC FENV_ACCESS ON

typedef struct { double lo, hi; } iv_t;
typedef struct { iv_t r, i; } civ_t;

static inline double up_add(double a, double b) { volatile double va = a, vb = b; return va + vb; }
static inline double dn_add(double a, double b) { volatile double va = -a, vb = -b; return -(va + vb); }
static inline double up_sub(double a, double b) { volatile double va = a, vb = b; return va - vb; }
static inline double dn_sub(double a, double b) { volatile double va = b, vb = a; return -(va - vb); }
static inline double up_mul(double a, double b) { volatile double va = a, vb = b; return va * vb; }
static inline double dn_mul(double a, double b) { volatile double va = -a, vb = b; return -(va * vb); }
static inline double up_div(double a, double b) { volatile double va = a, vb = b; return va / vb; }
static inline double dn_div(double a, double b) { volatile double va = -a, vb = b; return -(va / vb); }

static inline iv_t iv_pt(double x) { return (iv_t){x, x}; }
static inline iv_t iv_rat(int64_t num, int64_t den) {
    return (iv_t){ dn_div((double)num, (double)den), up_div((double)num, (double)den) };
}
static inline double iv_mid(iv_t a) { return 0.5 * (a.lo + a.hi); }
static inline double iv_wid(iv_t a) { return a.hi - a.lo; }
static inline int iv_has_zero(iv_t a) { return (a.lo <= 0.0) && (a.hi >= 0.0); }

static inline iv_t iv_neg(iv_t a) { return (iv_t){-a.hi, -a.lo}; }
static inline iv_t iv_add(iv_t a, iv_t b) { return (iv_t){ dn_add(a.lo, b.lo), up_add(a.hi, b.hi) }; }
static inline iv_t iv_sub(iv_t a, iv_t b) { return (iv_t){ dn_sub(a.lo, b.hi), up_sub(a.hi, b.lo) }; }

static inline iv_t iv_mul(iv_t a, iv_t b) {
    double p1 = dn_mul(a.lo, b.lo), p2 = dn_mul(a.lo, b.hi), p3 = dn_mul(a.hi, b.lo), p4 = dn_mul(a.hi, b.hi);
    double lo = p1; if (p2 < lo) lo = p2; if (p3 < lo) lo = p3; if (p4 < lo) lo = p4;
    double q1 = up_mul(a.lo, b.lo), q2 = up_mul(a.lo, b.hi), q3 = up_mul(a.hi, b.lo), q4 = up_mul(a.hi, b.hi);
    double hi = q1; if (q2 > hi) hi = q2; if (q3 > hi) hi = q3; if (q4 > hi) hi = q4;
    return (iv_t){lo, hi};
}
static inline iv_t iv_scale(double c, iv_t a) {
    if (c >= 0.0) return (iv_t){ dn_mul(c, a.lo), up_mul(c, a.hi) };
    return (iv_t){ dn_mul(c, a.hi), up_mul(c, a.lo) };
}

static inline iv_t iv_sqr(iv_t a) {
    if (a.lo >= 0.0) return (iv_t){ dn_mul(a.lo, a.lo), up_mul(a.hi, a.hi) };
    if (a.hi <= 0.0) return (iv_t){ dn_mul(a.hi, a.hi), up_mul(a.lo, a.lo) };
    double m = (-a.lo > a.hi) ? (-a.lo) : a.hi;
    return (iv_t){ 0.0, up_mul(m, m) };
}

static inline iv_t iv_sqrt(iv_t a) {
    double lo = 0.0;
    if (a.lo > 0.0) {
        lo = nextafter(sqrt(a.lo), -INFINITY);
        if (lo < 0.0) lo = 0.0;
    }
    double hi = (a.hi > 0.0) ? nextafter(sqrt(a.hi), INFINITY) : 0.0;
    return (iv_t){lo, hi};
}

static inline iv_t iv_div_pos(iv_t a, iv_t b) {
    double lo = (a.lo >= 0.0) ? dn_div(a.lo, b.hi) : dn_div(a.lo, b.lo);
    double hi = (a.hi >= 0.0) ? up_div(a.hi, b.lo) : up_div(a.hi, b.hi);
    return (iv_t){lo, hi};
}

static inline iv_t iv_div_nz(iv_t a, iv_t b) {
    if (b.lo > 0.0) return iv_div_pos(a, b);
    return iv_div_pos(iv_neg(a), iv_neg(b));
}

static inline civ_t civ_add(civ_t a, civ_t b) { return (civ_t){ iv_add(a.r, b.r), iv_add(a.i, b.i) }; }
static inline civ_t civ_sub(civ_t a, civ_t b) { return (civ_t){ iv_sub(a.r, b.r), iv_sub(a.i, b.i) }; }
static inline civ_t civ_conj(civ_t a) { return (civ_t){ a.r, iv_neg(a.i) }; }
static inline civ_t civ_neg(civ_t a) { return (civ_t){ iv_neg(a.r), iv_neg(a.i) }; }
static inline civ_t civ_mul(civ_t a, civ_t b) {
    return (civ_t){
        iv_sub(iv_mul(a.r, b.r), iv_mul(a.i, b.i)),
        iv_add(iv_mul(a.r, b.i), iv_mul(a.i, b.r))
    };
}
static inline civ_t civ_rmul(iv_t s, civ_t z) {
    return (civ_t){ iv_mul(s, z.r), iv_mul(s, z.i) };
}
static inline iv_t civ_abs2(civ_t a) { return iv_add(iv_sqr(a.r), iv_sqr(a.i)); }

/* Rational stereographic hemisphere projection (no square roots) and partial derivatives:
 *   hemi = +1 (North, z >= 0 on u^2+v^2 <= 1) or -1 (South, z <= 0 on u^2+v^2 <= 1):
 *   d = 1 + u^2 + v^2 >= 1,  N = hemi * (2u, 2v, 1 - u^2 - v^2),  s = N / d.
 *   By the quotient rule, ds/du = (dN/du - 2*u*s) / d and ds/dv = (dN/dv - 2*v*s) / d.
 *   For u in [-1, 1] and c = v^2 >= 0, f(u, c) = 2u / (1 + c + u^2) has
 *   df/du = 2(1 + c - u^2) / (1 + c + u^2)^2 >= 0, so f is monotone in u and c,
 *   and s_z = h * (2 / (1 + r^2) - 1) uses r^2 = u^2 + v^2 once.
 */
static inline iv_t exact_stereo_coord(iv_t u, iv_t v2) {
    /* Exact image of 2*u / (1 + u^2 + v^2) over u in [u.lo, u.hi] subseteq [-1, 1] and v^2 in [v2.lo, v2.hi] >= 0 */
    double lo_c = (u.lo >= 0.0) ? v2.hi : v2.lo;
    double hi_c = (u.hi <= 0.0) ? v2.hi : v2.lo;
    double d_lo = dn_add(1.0, dn_add(dn_mul(u.lo, u.lo), lo_c));
    double d_hi = up_add(1.0, up_add(up_mul(u.lo, u.lo), lo_c));
    double lo = (u.lo >= 0.0) ? dn_div(dn_mul(2.0, u.lo), d_hi) : dn_div(dn_mul(2.0, u.lo), d_lo);

    double e_lo = dn_add(1.0, dn_add(dn_mul(u.hi, u.hi), hi_c));
    double e_hi = up_add(1.0, up_add(up_mul(u.hi, u.hi), hi_c));
    double hi = (u.hi >= 0.0) ? up_div(up_mul(2.0, u.hi), e_lo) : up_div(up_mul(2.0, u.hi), e_hi);
    if (lo < -1.0) lo = -1.0;
    if (hi >  1.0) hi =  1.0;
    return (iv_t){lo, hi};
}

static void stereo_s2_deriv(int hemi, iv_t u, iv_t v, iv_t out[3], iv_t du[3], iv_t dv[3], int need_d) {
    iv_t u2 = iv_sqr(u), v2 = iv_sqr(v);
    iv_t r2 = iv_add(u2, v2);
    iv_t d  = iv_add(iv_pt(1.0), r2);
    iv_t sx = exact_stereo_coord(u, v2);
    iv_t sy = exact_stereo_coord(v, u2);
    iv_t sz = iv_sub(iv_div_pos(iv_pt(2.0), d), iv_pt(1.0));
    if (hemi < 0) { sx = iv_neg(sx); sy = iv_neg(sy); sz = iv_neg(sz); }
    out[0] = sx; out[1] = sy; out[2] = sz;
    if (!need_d) return;
    double h = (hemi >= 0) ? 1.0 : -1.0;
    iv_t d2 = iv_sqr(d);
    iv_t num_xu = iv_scale(2.0 * h, iv_sub(iv_add(iv_pt(1.0), v2), u2));
    iv_t num_yv = iv_scale(2.0 * h, iv_sub(iv_add(iv_pt(1.0), u2), v2));
    iv_t num_uv = iv_scale(-4.0 * h, iv_mul(u, v));
    iv_t num_zu = iv_scale(-4.0 * h, u);
    iv_t num_zv = iv_scale(-4.0 * h, v);
    du[0] = iv_div_pos(num_xu, d2);
    du[1] = iv_div_pos(num_uv, d2);
    du[2] = iv_div_pos(num_zu, d2);
    dv[0] = du[1];
    dv[1] = iv_div_pos(num_yv, d2);
    dv[2] = iv_div_pos(num_zv, d2);
}

static void kron2_iv(const civ_t A[4], const civ_t B[4], civ_t out[16]) {
    for (int i=0; i<2; i++) for (int j=0; j<2; j++)
        for (int k=0; k<2; k++) for (int l=0; l<2; l++)
            out[(2*i+k)*4 + (2*j+l)] = civ_mul(A[i*2+j], B[k*2+l]);
}
static void mat4_mul_iv(const civ_t A[16], const civ_t B[16], civ_t C[16]) {
    for (int i=0; i<4; i++) for (int j=0; j<4; j++) {
        civ_t s = { iv_pt(0.0), iv_pt(0.0) };
        for (int k=0; k<4; k++) s = civ_add(s, civ_mul(A[i*4+k], B[k*4+j]));
        C[i*4+j] = s;
    }
}
static void mat4_dag_iv(const civ_t A[16], civ_t Ad[16]) {
    for (int i=0; i<4; i++) for (int j=0; j<4; j++) Ad[j*4+i] = civ_conj(A[i*4+j]);
}

static civ_t M1_DAG[16];
static civ_t T0_BASIS[3][16];
static civ_t TW_BASIS[3][3][16];

static void precompute_T_basis(void) {
    civ_t z={iv_pt(0),iv_pt(0)}, h={iv_pt(0.5),iv_pt(0)}, mh={iv_pt(-0.5),iv_pt(0)};
    civ_t hi={iv_pt(0),iv_pt(0.5)}, mhi={iv_pt(0),iv_pt(-0.5)};
    civ_t o={iv_pt(1),iv_pt(0)}, mo={iv_pt(-1),iv_pt(0)}, ii={iv_pt(0),iv_pt(1)}, mii={iv_pt(0),iv_pt(-1)};
    civ_t HSIG[3][4] = {{z, h, h, z}, {z, mhi, hi, z}, {h, z, z, mh}};
    civ_t SIG[4][4] = {{o, z, z, o}, {z, o, o, z}, {z, mii, ii, z}, {o, z, z, mo}};
    civ_t op[16];
    for (int a=0; a<3; a++) {
        kron2_iv(HSIG[a], SIG[0], op);
        mat4_mul_iv(op, M1_DAG, T0_BASIS[a]);
        for (int b=0; b<3; b++) {
            kron2_iv(HSIG[a], SIG[b+1], op);
            mat4_mul_iv(op, M1_DAG, TW_BASIS[a][b]);
        }
    }
}

static inline civ_t eval_K_entry(int idx, const iv_t w[3], const iv_t v0[3], const iv_t v1[3], civ_t Bp_col[3], civ_t Bm_col[3]) {
    civ_t s = {iv_pt(0.0), iv_pt(0.0)};
    for (int a=0; a<3; a++) {
        civ_t sw = civ_add(civ_rmul(w[0], TW_BASIS[a][0][idx]),
                   civ_add(civ_rmul(w[1], TW_BASIS[a][1][idx]),
                           civ_rmul(w[2], TW_BASIS[a][2][idx])));
        civ_t bp = civ_add(T0_BASIS[a][idx], sw);
        civ_t bm = civ_sub(T0_BASIS[a][idx], sw);
        if (Bp_col) { Bp_col[a] = bp; Bm_col[a] = bm; }
        s = civ_add(s, civ_add(civ_rmul(v0[a], bp), civ_rmul(v1[a], bm)));
    }
    return s;
}

/* Staged fast evaluation + pruning of ALL modulus & division-free phase equations on a box!
 * Returns 1 if box is pruned (contains no solution), 0 if feasible (populates K_out, A2_out, eps_ok, etc.).
 */
static uint64_t stat_visited = 0, stat_pruned_disk = 0, stat_pruned_naive = 0, stat_pruned_hs = 0, stat_pruned_phase = 0, stat_pruned_makhlin = 0;
static int stat_max_depth = 0;
#pragma omp threadprivate(stat_visited, stat_pruned_disk, stat_pruned_naive, stat_pruned_hs, stat_pruned_phase, stat_pruned_makhlin, stat_max_depth)

static int fast_prune_or_eval(
    int hw, int h0, int h1, const iv_t box[6],
    civ_t K[16], iv_t A2[16], civ_t Bp[16][3], civ_t Bm[16][3],
    iv_t w[3], iv_t v0[3], iv_t v1[3],
    iv_t dw0[3], iv_t dw1[3], iv_t dv00[3], iv_t dv01[3], iv_t dv10[3], iv_t dv11[3],
    int need_deriv, int eps_ok[2]
) {
    /* Exact hemisphere unit-disk check: every hemisphere point satisfies u^2 + v^2 <= 1! */
    if (iv_add(iv_sqr(box[0]), iv_sqr(box[1])).lo > 1.0 ||
        iv_add(iv_sqr(box[2]), iv_sqr(box[3])).lo > 1.0 ||
        iv_add(iv_sqr(box[4]), iv_sqr(box[5])).lo > 1.0) {
        stat_pruned_disk++;
        return 1;
    }
    stereo_s2_deriv(hw, box[0], box[1], w,  dw0,  dw1,  need_deriv);
    stereo_s2_deriv(h0, box[2], box[3], v0, dv00, dv01, need_deriv);
    stereo_s2_deriv(h1, box[4], box[5], v1, dv10, dv11, need_deriv);

    /* Stage 1: ONLY entries 0 (0,0) and 10 (2,2) -> g0 = |K00|^2 - |K22|^2! */
    K[0]  = eval_K_entry(0,  w, v0, v1, Bp ? Bp[0]  : NULL, Bm ? Bm[0]  : NULL);
    K[10] = eval_K_entry(10, w, v0, v1, Bp ? Bp[10] : NULL, Bm ? Bm[10] : NULL);
    A2[0] = civ_abs2(K[0]); A2[10] = civ_abs2(K[10]);
    if (!iv_has_zero(iv_sub(A2[0], A2[10]))) { stat_pruned_naive++; return 1; }

    /* Stage 2: ONLY entries 5 (1,1) and 15 (3,3) -> g1 = |K11|^2 - |K33|^2! */
    K[5]  = eval_K_entry(5,  w, v0, v1, Bp ? Bp[5]  : NULL, Bm ? Bm[5]  : NULL);
    K[15] = eval_K_entry(15, w, v0, v1, Bp ? Bp[15] : NULL, Bm ? Bm[15] : NULL);
    A2[5] = civ_abs2(K[5]); A2[15] = civ_abs2(K[15]);
    if (!iv_has_zero(iv_sub(A2[5], A2[15]))) { stat_pruned_naive++; return 1; }

    /* Stage 3: entries 1 (0,1) and 4 (1,0) -> g2 = |K01|^2 - |K10|^2! */
    K[1] = eval_K_entry(1, w, v0, v1, Bp ? Bp[1] : NULL, Bm ? Bm[1] : NULL);
    K[4] = eval_K_entry(4, w, v0, v1, Bp ? Bp[4] : NULL, Bm ? Bm[4] : NULL);
    A2[1] = civ_abs2(K[1]); A2[4] = civ_abs2(K[4]);
    if (!iv_has_zero(iv_sub(A2[1], A2[4]))) { stat_pruned_naive++; return 1; }

    /* Stage 4: entries 2 (0,2) and 8 (2,0) -> g3 = |K02|^2 - |K20|^2 + p02 diagonal-coupled! */
    K[2] = eval_K_entry(2, w, v0, v1, Bp ? Bp[2] : NULL, Bm ? Bm[2] : NULL);
    K[8] = eval_K_entry(8, w, v0, v1, Bp ? Bp[8] : NULL, Bm ? Bm[8] : NULL);
    A2[2] = civ_abs2(K[2]); A2[8] = civ_abs2(K[8]);
    if (!iv_has_zero(iv_sub(A2[2], A2[8]))) { stat_pruned_naive++; return 1; }

    civ_t p02 = civ_mul(civ_mul(K[2], K[8]), civ_conj(civ_mul(K[0], K[10])));
    if (!iv_has_zero(iv_add(p02.r, iv_mul(A2[2], A2[0]))) || !iv_has_zero(p02.i)) { stat_pruned_phase++; return 1; }

    /* Stage 5: entries 6 (1,2) and 9 (2,1) -> g4 = |K12|^2 - |K21|^2! */
    K[6] = eval_K_entry(6, w, v0, v1, Bp ? Bp[6] : NULL, Bm ? Bm[6] : NULL);
    K[9] = eval_K_entry(9, w, v0, v1, Bp ? Bp[9] : NULL, Bm ? Bm[9] : NULL);
    A2[6] = civ_abs2(K[6]); A2[9] = civ_abs2(K[9]);
    if (!iv_has_zero(iv_sub(A2[6], A2[9]))) { stat_pruned_naive++; return 1; }

    /* Stage 6: remaining 6 entries 3(0,3), 12(3,0), 7(1,3), 13(3,1), 11(2,3), 14(3,2)! */
    static const int REM[6] = {3, 12, 7, 13, 11, 14};
    for (int q=0; q<6; q++) {
        int idx = REM[q];
        K[idx] = eval_K_entry(idx, w, v0, v1, Bp ? Bp[idx] : NULL, Bm ? Bm[idx] : NULL);
        A2[idx] = civ_abs2(K[idx]);
    }
    if (!iv_has_zero(iv_sub(A2[3], A2[12])) ||
        !iv_has_zero(iv_sub(A2[7], A2[13])) ||
        !iv_has_zero(iv_sub(A2[11], A2[14]))) { stat_pruned_naive++; return 1; }

    civ_t p13 = civ_mul(civ_mul(K[7], K[13]), civ_conj(civ_mul(K[5], K[15])));
    if (!iv_has_zero(iv_add(p13.r, iv_mul(A2[7], A2[5]))) || !iv_has_zero(p13.i)) { stat_pruned_phase++; return 1; }

    civ_t p01 = civ_mul(civ_mul(K[1], K[4]),  civ_conj(civ_mul(K[0], K[5])));
    civ_t p03 = civ_mul(civ_mul(K[3], K[12]), civ_conj(civ_mul(K[0], K[15])));
    civ_t p12 = civ_mul(civ_mul(K[6], K[9]),  civ_conj(civ_mul(K[5], K[10])));
    civ_t p23 = civ_mul(civ_mul(K[11], K[14]),civ_conj(civ_mul(K[10], K[15])));
    if (!iv_has_zero(p01.i) || !iv_has_zero(p03.i) || !iv_has_zero(p12.i) || !iv_has_zero(p23.i)) { stat_pruned_phase++; return 1; }

    civ_t e01 = civ_mul(K[1], K[4]), e12 = civ_mul(K[6], K[9]);
    civ_t e23 = civ_mul(K[11], K[14]), e30 = civ_mul(K[12], K[3]);
    civ_t cyc1 = civ_mul(civ_mul(e01, civ_conj(e12)), civ_mul(e23, civ_conj(e30)));
    iv_t cyc1_rhs = iv_mul(iv_mul(A2[1], A2[6]), iv_mul(A2[11], A2[12]));
    if (!iv_has_zero(iv_sub(cyc1.r, cyc1_rhs)) || !iv_has_zero(cyc1.i)) { stat_pruned_phase++; return 1; }

    iv_t k00 = iv_sqrt(A2[0]), k11 = iv_sqrt(A2[5]), k22 = iv_sqrt(A2[10]), k33 = iv_sqrt(A2[15]);
    iv_t m01 = iv_mul(A2[1], iv_mul(k00, k11));
    iv_t m03 = iv_mul(A2[3], iv_mul(k00, k33));
    iv_t m12 = iv_mul(A2[6], iv_mul(k11, k22));
    iv_t m23 = iv_mul(A2[11], iv_mul(k22, k33));

    eps_ok[0] = 1; eps_ok[1] = 1;
    if (!iv_has_zero(iv_sub(p01.r, m01)) || !iv_has_zero(iv_add(p03.r, m03)) ||
        !iv_has_zero(iv_add(p12.r, m12)) || !iv_has_zero(iv_sub(p23.r, m23))) eps_ok[0] = 0;
    if (!iv_has_zero(iv_add(p01.r, m01)) || !iv_has_zero(iv_sub(p03.r, m03)) ||
        !iv_has_zero(iv_sub(p12.r, m12)) || !iv_has_zero(iv_add(p23.r, m23))) eps_ok[1] = 0;
    if (!eps_ok[0] && !eps_ok[1]) { stat_pruned_phase++; return 1; }

    /* Full 6-pair off-diagonal Hermiticity check H_{ab} == conj(H_{ba}) (eliminates false 3-cycle sign branches at any depth!) */
    if (k00.lo > 1e-8 && k11.lo > 1e-8 && k22.lo > 1e-8 && k33.lo > 1e-8) {
        iv_t k_diag[4] = {k00, k11, k22, k33};
        static const int UI[6] = {0,0,0,1,1,2}, UJ[6] = {1,2,3,2,3,3};
        for (int bi=0; bi<2; bi++) {
            if (!eps_ok[bi]) continue;
            int eps = (bi == 0) ? 1 : -1;
            double sgn[4] = {1.0, (double)eps, -1.0, (double)(-eps)};
            civ_t ed[4];
            for (int a=0; a<4; a++) {
                civ_t ck = civ_conj(K[a*4+a]);
                if (sgn[a] < 0) ck = civ_neg(ck);
                ed[a] = (civ_t){ iv_div_pos(ck.r, k_diag[a]), iv_div_pos(ck.i, k_diag[a]) };
            }
            for (int q=0; q<6; q++) {
                int a = UI[q], b = UJ[q];
                civ_t hab = civ_mul(K[a*4+b], ed[b]);
                civ_t hba = civ_mul(K[b*4+a], ed[a]);
                if (!iv_has_zero(iv_sub(hab.r, hba.r)) || !iv_has_zero(iv_add(hab.i, hba.i))) {
                    eps_ok[bi] = 0;
                    break;
                }
            }
        }
        if (!eps_ok[0] && !eps_ok[1]) { stat_pruned_phase++; return 1; }
    }

    return 0;
}

/* Exact single-occurrence unit normalization u_i / ||u|| when 0 not in u_i:
 *   u_i / sqrt(u_i^2 + S_other) = sgn(u_i) / sqrt(1 + S_other / u_i^2)
 * Eliminates numerator/denominator dependency overestimation across ALL 2D/3D/4D normalizations!
 */
static inline iv_t iv_unit_comp(iv_t ui, iv_t sum_other_sq, iv_t fallback_norm) {
    iv_t ui2 = iv_sqr(ui);
    if (ui2.lo > 1e-18) {
        iv_t denom = iv_sqrt(iv_add(iv_pt(1.0), iv_div_pos(sum_other_sq, ui2)));
        iv_t mag = iv_div_pos(iv_pt(1.0), denom);
        if (mag.hi > 1.0) mag.hi = 1.0;
        return (ui.lo > 0.0) ? mag : iv_neg(mag);
    }
    iv_t res = iv_div_pos(ui, fallback_norm);
    if (res.lo < -1.0) res.lo = -1.0;
    if (res.hi >  1.0) res.hi =  1.0;
    return res;
}
static inline void vec2_normalize_iv(iv_t r, iv_t im, iv_t n, iv_t *or_out, iv_t *oi_out) {
    *or_out = iv_unit_comp(r,  iv_sqr(im), n);
    *oi_out = iv_unit_comp(im, iv_sqr(r),  n);
}
static inline void vec3_normalize_iv(const iv_t v[3], iv_t n, iv_t out[3]) {
    iv_t s0 = iv_sqr(v[0]), s1 = iv_sqr(v[1]), s2 = iv_sqr(v[2]);
    out[0] = iv_unit_comp(v[0], iv_add(s1, s2), n);
    out[1] = iv_unit_comp(v[1], iv_add(s0, s2), n);
    out[2] = iv_unit_comp(v[2], iv_add(s0, s1), n);
}

/* 6 quadratic modulus equations g0..g5 + 5 phase equations g6..g10 (p02, p13, Im p01; used when max_w <= 0.22)
 * Used by the preconditioned Hansen-Sengupta contractor to tighten boxes near C(I_4, M_1).
 */
#define N_MOD 11
static const int MOD_A[6] = {0,  5, 1, 2, 6,  3};
static const int MOD_B[6] = {10, 15, 4, 8, 9, 12};
static const int ACTIVE_IDX[14] = {0, 10, 5, 15, 1, 4, 2, 8, 6, 9, 3, 12, 7, 13};

static inline iv_t d_abs2(civ_t z, civ_t dz) {
    return iv_scale(2.0, iv_add(iv_mul(z.r, dz.r), iv_mul(z.i, dz.i)));
}

static void eval_mod_jac(
    const civ_t K[16], const iv_t A2[16], const civ_t Bp[16][3], const civ_t Bm[16][3],
    const iv_t v0[3], const iv_t v1[3],
    const iv_t dw0[3], const iv_t dw1[3],
    const iv_t dv00[3], const iv_t dv01[3],
    const iv_t dv10[3], const iv_t dv11[3],
    int n_eq, iv_t Jg[N_MOD][6]
) {
    int n_act = (n_eq > 6) ? 14 : 12;
    iv_t dv01_diff[3] = { iv_sub(v0[0], v1[0]), iv_sub(v0[1], v1[1]), iv_sub(v0[2], v1[2]) };
    civ_t Bw[16][3];
    for (int q=0; q<n_act; q++) {
        int idx = ACTIVE_IDX[q];
        for (int b=0; b<3; b++) {
            Bw[idx][b] = civ_add(civ_rmul(dv01_diff[0], TW_BASIS[0][b][idx]),
                         civ_add(civ_rmul(dv01_diff[1], TW_BASIS[1][b][idx]),
                                 civ_rmul(dv01_diff[2], TW_BASIS[2][b][idx])));
        }
    }
    civ_t u02 = {iv_pt(0),iv_pt(0)}, d02 = {iv_pt(0),iv_pt(0)};
    civ_t u13 = {iv_pt(0),iv_pt(0)}, d13 = {iv_pt(0),iv_pt(0)};
    civ_t u01 = {iv_pt(0),iv_pt(0)}, d01 = {iv_pt(0),iv_pt(0)};
    if (n_eq > 6) {
        u02 = civ_mul(K[2], K[8]);   d02 = civ_conj(civ_mul(K[0], K[10]));
        u13 = civ_mul(K[7], K[13]);  d13 = civ_conj(civ_mul(K[5], K[15]));
        u01 = civ_mul(K[1], K[4]);   d01 = civ_conj(civ_mul(K[0], K[5]));
    }
    const iv_t *dvecs[6] = { dw0, dw1, dv00, dv01, dv10, dv11 };
    for (int k=0; k<6; k++) {
        const iv_t *dv = dvecs[k];
        const civ_t (*B_use)[3] = (k < 2) ? (const civ_t (*)[3])Bw : ((k < 4) ? Bp : Bm);
        civ_t dK[16];
        iv_t dA[16];
        for (int q=0; q<n_act; q++) {
            int idx = ACTIVE_IDX[q];
            dK[idx] = civ_add(civ_rmul(dv[0], B_use[idx][0]),
                      civ_add(civ_rmul(dv[1], B_use[idx][1]),
                              civ_rmul(dv[2], B_use[idx][2])));
            dA[idx] = d_abs2(K[idx], dK[idx]);
        }
        for (int r=0; r<6; r++) {
            Jg[r][k] = iv_sub(dA[MOD_A[r]], dA[MOD_B[r]]);
        }
        if (n_eq > 6) {
            civ_t du02 = civ_add(civ_mul(dK[2], K[8]), civ_mul(K[2], dK[8]));
            civ_t dd02 = civ_conj(civ_add(civ_mul(dK[0], K[10]), civ_mul(K[0], dK[10])));
            civ_t dp02 = civ_add(civ_mul(du02, d02), civ_mul(u02, dd02));
            Jg[6][k] = iv_add(dp02.r, iv_add(iv_mul(dA[2], A2[0]), iv_mul(A2[2], dA[0])));
            Jg[7][k] = dp02.i;

            civ_t du13 = civ_add(civ_mul(dK[7], K[13]), civ_mul(K[7], dK[13]));
            civ_t dd13 = civ_conj(civ_add(civ_mul(dK[5], K[15]), civ_mul(K[5], dK[15])));
            civ_t dp13 = civ_add(civ_mul(du13, d13), civ_mul(u13, dd13));
            Jg[8][k] = iv_add(dp13.r, iv_add(iv_mul(dA[7], A2[5]), iv_mul(A2[7], dA[5])));
            Jg[9][k] = dp13.i;

            civ_t du01 = civ_add(civ_mul(dK[1], K[4]), civ_mul(K[1], dK[4]));
            civ_t dd01 = civ_conj(civ_add(civ_mul(dK[0], K[5]), civ_mul(K[0], dK[5])));
            civ_t dp01 = civ_add(civ_mul(du01, d01), civ_mul(u01, dd01));
            Jg[10][k] = dp01.i;
        }
    }
}

static void eval_mod_midpoint(int hw, int h0, int h1, const iv_t pt_box[6], int n_eq, iv_t g_mid[N_MOD]) {
    int n_act = (n_eq > 6) ? 14 : 12;
    iv_t w[3], v0[3], v1[3], d0[3], d1[3];
    stereo_s2_deriv(hw, pt_box[0], pt_box[1], w,  d0, d1, 0);
    stereo_s2_deriv(h0, pt_box[2], pt_box[3], v0, d0, d1, 0);
    stereo_s2_deriv(h1, pt_box[4], pt_box[5], v1, d0, d1, 0);
    civ_t Km[16];
    iv_t A2[16];
    for (int q=0; q<n_act; q++) {
        int idx = ACTIVE_IDX[q];
        Km[idx] = eval_K_entry(idx, w, v0, v1, NULL, NULL);
        A2[idx] = civ_abs2(Km[idx]);
    }
    for (int r=0; r<6; r++) g_mid[r] = iv_sub(A2[MOD_A[r]], A2[MOD_B[r]]);
    if (n_eq > 6) {
        civ_t p02 = civ_mul(civ_mul(Km[2], Km[8]), civ_conj(civ_mul(Km[0], Km[10])));
        g_mid[6] = iv_add(p02.r, iv_mul(A2[2], A2[0]));
        g_mid[7] = p02.i;
        civ_t p13 = civ_mul(civ_mul(Km[7], Km[13]), civ_conj(civ_mul(Km[5], Km[15])));
        g_mid[8] = iv_add(p13.r, iv_mul(A2[7], A2[5]));
        g_mid[9] = p13.i;
        civ_t p01 = civ_mul(civ_mul(Km[1], Km[4]), civ_conj(civ_mul(Km[0], Km[5])));
        g_mid[10] = p01.i;
    }
}

static int build_preconditioner(const iv_t Jg[N_MOD][6], int n_eq, double C[5][N_MOD], int piv_col[5]) {
    double M[N_MOD][6 + N_MOD];
    for (int r=0; r<n_eq; r++) {
        double rn2 = 0.0;
        for (int c=0; c<6; c++) { M[r][c] = iv_mid(Jg[r][c]); rn2 += M[r][c] * M[r][c]; }
        double scale = (rn2 > 1e-20) ? (1.0 / sqrt(rn2)) : 0.0;
        for (int c=0; c<6; c++) M[r][c] *= scale;
        for (int c=0; c<n_eq; c++) M[r][6+c] = (r == c) ? scale : 0.0;
    }
    int rk = 0;
    int used_col[6] = {0,0,0,0,0,0};
    for (int step=0; step<5 && rk<n_eq; step++) {
        int br = -1, bc = -1; double best = 0.03;
        for (int r=rk; r<n_eq; r++) {
            for (int c=0; c<6; c++) {
                if (used_col[c]) continue;
                if (fabs(M[r][c]) > best) { best = fabs(M[r][c]); br = r; bc = c; }
            }
        }
        if (br < 0) break;
        if (br != rk) {
            for (int j=0; j<6+n_eq; j++) { double t = M[rk][j]; M[rk][j] = M[br][j]; M[br][j] = t; }
        }
        used_col[bc] = 1;
        piv_col[rk] = bc;
        double inv = 1.0 / M[rk][bc];
        for (int j=0; j<6+n_eq; j++) M[rk][j] *= inv;
        for (int r=0; r<n_eq; r++) {
            if (r != rk && fabs(M[r][bc]) > 0.0) {
                double f = M[r][bc];
                for (int j=0; j<6+n_eq; j++) M[r][j] -= f * M[rk][j];
            }
        }
        rk++;
    }
    for (int i=0; i<rk; i++) {
        for (int l=0; l<n_eq; l++) C[i][l] = M[i][6+l];
        for (int l=n_eq; l<N_MOD; l++) C[i][l] = 0.0;
    }
    return rk;
}

static void vec3_cross_iv(const iv_t a[3], const iv_t b[3], iv_t c[3]) {
    c[0] = iv_sub(iv_mul(a[1], b[2]), iv_mul(a[2], b[1]));
    c[1] = iv_sub(iv_mul(a[2], b[0]), iv_mul(a[0], b[2]));
    c[2] = iv_sub(iv_mul(a[0], b[1]), iv_mul(a[1], b[0]));
}
static iv_t vec3_dot_iv(const iv_t a[3], const iv_t b[3]) {
    return iv_add(iv_mul(a[0], b[0]), iv_add(iv_mul(a[1], b[1]), iv_mul(a[2], b[2])));
}
static int s2_frame_iv(const iv_t u[3], iv_t e1[3], iv_t e2[3]) {
    int idx = 0;
    if (fabs(iv_mid(u[1])) < fabs(iv_mid(u[idx]))) idx = 1;
    if (fabs(iv_mid(u[2])) < fabs(iv_mid(u[idx]))) idx = 2;
    iv_t tmp[3] = { iv_pt(0), iv_pt(0), iv_pt(0) }; tmp[idx] = iv_pt(1.0);
    iv_t cr[3]; vec3_cross_iv(u, tmp, cr);
    iv_t n2 = vec3_dot_iv(cr, cr);
    if (n2.lo <= 1e-18) return 0;
    iv_t n = iv_sqrt(n2); if (n.lo <= 0.0) return 0;
    vec3_normalize_iv(cr, n, e1);
    vec3_cross_iv(u, e1, e2);
    return 1;
}
static int su2_from_frame_iv(const iv_t e1[3], const iv_t e2[3], const iv_t e3[3], civ_t U[4]) {
    iv_t R00=e1[0], R01=e2[0], R02=e3[0], R10=e1[1], R11=e2[1], R12=e3[1], R20=e1[2], R21=e2[2], R22=e3[2];
    iv_t one = iv_pt(1.0), two = iv_pt(2.0), qtr = iv_pt(0.25);
    iv_t a0 = iv_add(one, iv_add(R00, iv_add(R11, R22)));
    iv_t a1 = iv_sub(iv_add(one, R00), iv_add(R11, R22));
    iv_t a2 = iv_sub(iv_add(one, R11), iv_add(R00, R22));
    iv_t a3 = iv_sub(iv_add(one, R22), iv_add(R00, R11));
    int br = 0; double best = iv_mid(a0);
    if (iv_mid(a1) > best) { best = iv_mid(a1); br = 1; }
    if (iv_mid(a2) > best) { best = iv_mid(a2); br = 2; }
    if (iv_mid(a3) > best) { best = iv_mid(a3); br = 3; }
    iv_t qw, qx, qy, qz;
    if (br == 0) {
        if (a0.lo <= 1e-16) return 0;
        iv_t S = iv_mul(two, iv_sqrt(a0)); if (S.lo <= 0.0) return 0;
        qw = iv_mul(qtr, S); qx = iv_div_pos(iv_sub(R21, R12), S); qy = iv_div_pos(iv_sub(R02, R20), S); qz = iv_div_pos(iv_sub(R10, R01), S);
    } else if (br == 1) {
        if (a1.lo <= 1e-16) return 0;
        iv_t S = iv_mul(two, iv_sqrt(a1)); if (S.lo <= 0.0) return 0;
        qw = iv_div_pos(iv_sub(R21, R12), S); qx = iv_mul(qtr, S); qy = iv_div_pos(iv_add(R01, R10), S); qz = iv_div_pos(iv_add(R02, R20), S);
    } else if (br == 2) {
        if (a2.lo <= 1e-16) return 0;
        iv_t S = iv_mul(two, iv_sqrt(a2)); if (S.lo <= 0.0) return 0;
        qw = iv_div_pos(iv_sub(R02, R20), S); qx = iv_div_pos(iv_add(R01, R10), S); qy = iv_mul(qtr, S); qz = iv_div_pos(iv_add(R12, R21), S);
    } else {
        if (a3.lo <= 1e-16) return 0;
        iv_t S = iv_mul(two, iv_sqrt(a3)); if (S.lo <= 0.0) return 0;
        qw = iv_div_pos(iv_sub(R10, R01), S); qx = iv_div_pos(iv_add(R02, R20), S); qy = iv_div_pos(iv_add(R12, R21), S); qz = iv_mul(qtr, S);
    }
    iv_t n2 = iv_add(iv_add(iv_sqr(qw), iv_sqr(qx)), iv_add(iv_sqr(qy), iv_sqr(qz)));
    if (n2.lo <= 1e-16) return 0;
    iv_t n = iv_sqrt(n2); if (n.lo <= 0.0) return 0;
    qw = iv_div_pos(qw, n); qx = iv_div_pos(qx, n); qy = iv_div_pos(qy, n); qz = iv_div_pos(qz, n);
    U[0] = (civ_t){ qw, iv_neg(qz) }; U[1] = (civ_t){ iv_neg(qy), iv_neg(qx) };
    U[2] = (civ_t){ qy, iv_neg(qx) }; U[3] = (civ_t){ qw, qz };
    return 1;
}
static int reconstruct_V_s2s_iv(const iv_t w[3], const iv_t sp[3], const iv_t sm[3], civ_t V[16]) {
    iv_t ca2 = vec3_dot_iv(sp, sp), sa2 = vec3_dot_iv(sm, sm);
    if (ca2.lo <= 1e-16 || sa2.lo <= 1e-16) return 0;
    iv_t ca = iv_sqrt(ca2), sa = iv_sqrt(sa2);
    if (ca.lo <= 0.0 || sa.lo <= 0.0) return 0;
    iv_t r2 = iv_add(ca2, sa2); if (r2.lo <= 0.1) return 0;
    iv_t r_n = iv_sqrt(r2), ca_n = iv_div_pos(ca, r_n), sa_n = iv_div_pos(sa, r_n);
    iv_t e1[3], f1_raw[3], f1[3], g1[3];
    vec3_normalize_iv(sp, ca, e1);
    vec3_normalize_iv(sm, sa, f1_raw);
    iv_t d = vec3_dot_iv(f1_raw, e1);
    for (int i=0; i<3; i++) f1_raw[i] = iv_sub(f1_raw[i], iv_mul(d, e1[i]));
    iv_t fn2 = vec3_dot_iv(f1_raw, f1_raw); if (fn2.lo <= 1e-12) return 0;
    iv_t fn = iv_sqrt(fn2);
    vec3_normalize_iv(f1_raw, fn, f1);
    vec3_cross_iv(e1, f1, g1);
    civ_t U1[4], U2[4];
    if (!su2_from_frame_iv(f1, g1, e1, U1)) return 0;
    iv_t w1[3], w2[3];
    if (!s2_frame_iv(w, w1, w2)) return 0;
    if (!su2_from_frame_iv(w1, w2, w, U2)) return 0;
    civ_t U12[16]; kron2_iv(U1, U2, U12);
    iv_t half_1pca = iv_mul(iv_pt(0.5), iv_add(iv_pt(1.0), ca_n));
    if (half_1pca.lo <= 0.1) return 0;
    iv_t c = iv_sqrt(half_1pca), two_c = iv_mul(iv_pt(2.0), c);
    if (two_c.lo <= 0.0) return 0;
    iv_t s = iv_div_pos(sa_n, two_c);
    civ_t z = {iv_pt(0),iv_pt(0)}, R[16];
    for (int i=0; i<16; i++) R[i] = z;
    R[0*4+0].r = c; R[0*4+2].r = iv_neg(s); R[1*4+1].r = c; R[1*4+3].r = iv_neg(s);
    R[2*4+0].r = s; R[2*4+2].r = c; R[3*4+1].r = iv_neg(s); R[3*4+3].r = iv_neg(c);
    mat4_mul_iv(U12, R, V);
    return 1;
}
static int reconstruct_V_PL_iv(const civ_t P[16], civ_t V[16]) {
    /* Pauli projections sp[a] = 0.25 * Re tr(P * (sigma_a x I)) and
     * C[a][b] = 0.25 * Re tr(P * (sigma_a x sigma_b)) for Hermitian 4x4 P (P_{ji} = conj(P_{ij})).
     */
    iv_t sp[3], C[3][3], qtr = iv_pt(0.25), half = iv_pt(0.5);
    /* a=0 (X_1), a=1 (Y_1), a=2 (Z_1) */
    sp[0] = iv_mul(half, iv_add(P[0*4+2].r, P[1*4+3].r));
    sp[1] = iv_neg(iv_mul(half, iv_add(P[0*4+2].i, P[1*4+3].i)));
    sp[2] = iv_mul(qtr, iv_sub(iv_add(P[0*4+0].r, P[1*4+1].r), iv_add(P[2*4+2].r, P[3*4+3].r)));

    /* C[a][b] = 0.25 * Re tr(P * (sigma_{a+1} x sigma_{b+1})) using P_{ji} = conj(P_{ij}). */
    /* Row 0 (X_1): X_1 x X_2, X_1 x Y_2, X_1 x Z_2 */
    C[0][0] = iv_mul(half, iv_add(P[0*4+3].r, P[1*4+2].r));
    C[0][1] = iv_mul(half, iv_sub(P[1*4+2].i, P[0*4+3].i));
    C[0][2] = iv_mul(half, iv_sub(P[0*4+2].r, P[1*4+3].r));
    /* Row 1 (Y_1): Y_1 x X_2, Y_1 x Y_2, Y_1 x Z_2 */
    C[1][0] = iv_neg(iv_mul(half, iv_add(P[0*4+3].i, P[1*4+2].i)));
    C[1][1] = iv_mul(half, iv_sub(P[1*4+2].r, P[0*4+3].r));
    C[1][2] = iv_mul(half, iv_sub(P[1*4+3].i, P[0*4+2].i));
    /* Row 2 (Z_1): Z_1 x X_2, Z_1 x Y_2, Z_1 x Z_2 */
    C[2][0] = iv_mul(half, iv_sub(P[0*4+1].r, P[2*4+3].r));
    C[2][1] = iv_mul(half, iv_sub(P[2*4+3].i, P[0*4+1].i));
    C[2][2] = iv_mul(qtr, iv_sub(iv_add(P[0*4+0].r, P[3*4+3].r), iv_add(P[1*4+1].r, P[2*4+2].r)));
    int best_r = 0; double best_m = -1.0;
    for (int a=0; a<3; a++) {
        double m = iv_mid(C[a][0])*iv_mid(C[a][0]) + iv_mid(C[a][1])*iv_mid(C[a][1]) + iv_mid(C[a][2])*iv_mid(C[a][2]);
        if (m > best_m) { best_m = m; best_r = a; }
    }
    iv_t n2 = iv_add(iv_sqr(C[best_r][0]), iv_add(iv_sqr(C[best_r][1]), iv_sqr(C[best_r][2])));
    if (n2.lo <= 1e-16) return 0;
    iv_t n = iv_sqrt(n2); if (n.lo <= 0.0) return 0;
    iv_t w[3], sm[3];
    vec3_normalize_iv(C[best_r], n, w);
    for (int a=0; a<3; a++) sm[a] = iv_add(iv_mul(C[a][0], w[0]), iv_add(iv_mul(C[a][1], w[1]), iv_mul(C[a][2], w[2])));
    return reconstruct_V_s2s_iv(w, sp, sm, V);
}

static int certify_box(int fw, int f0, int f1, iv_t box_in[6], int depth) {
    stat_visited++;
    if (depth > stat_max_depth) stat_max_depth = depth;

    iv_t box[6];
    memcpy(box, box_in, sizeof(box));

    double init_max_w = 0.0;
    for (int k=0; k<6; k++) if (iv_wid(box[k]) > init_max_w) init_max_w = iv_wid(box[k]);

    civ_t K[16], Bp[16][3], Bm[16][3];
    iv_t A2[16], w[3], v0[3], v1[3], dw0[3], dw1[3], dv00[3], dv01[3], dv10[3], dv11[3];
    int eps_ok[2];

    /* FIRST: Fast staged lazy pruning BEFORE computing any Jacobian! */
    int use_hs = (init_max_w <= 1.05);
    if (fast_prune_or_eval(fw, f0, f1, box, K, A2, use_hs ? Bp : NULL, use_hs ? Bm : NULL,
                           w, v0, v1, dw0, dw1, dv00, dv01, dv10, dv11, use_hs, eps_ok)) {
        return 1;
    }

    /* SECOND: If box survived naive + phase checks and width <= 1.05, run 2 passes of
     * Quadratic-Modulus Preconditioned Hansen-Sengupta Contractor.
     */
    if (use_hs) {
        for (int pass=0; pass<2; pass++) {
            double cur_mw = 0.0;
            for (int k=0; k<6; k++) if (iv_wid(box[k]) > cur_mw) cur_mw = iv_wid(box[k]);
            int n_eq = (cur_mw <= 0.22) ? 11 : 6;
            iv_t Jg[N_MOD][6], pt_box[6], g_mid[N_MOD], dx_box[6];
            eval_mod_jac(K, A2, Bp, Bm, v0, v1, dw0, dw1, dv00, dv01, dv10, dv11, n_eq, Jg);
            for (int k=0; k<6; k++) {
                pt_box[k] = iv_pt(iv_mid(box[k]));
                dx_box[k] = iv_sub(box[k], pt_box[k]);
            }
            eval_mod_midpoint(fw, f0, f1, pt_box, n_eq, g_mid);

            /* Centered Mean-Value test on g0..g_{n_eq-1} */
            for (int r=0; r<n_eq; r++) {
                iv_t mv = g_mid[r];
                for (int k=0; k<6; k++) mv = iv_add(mv, iv_mul(Jg[r][k], dx_box[k]));
                if (!iv_has_zero(mv)) { stat_pruned_hs++; return 1; }
            }

            double C[5][N_MOD]; int piv_col[5];
            int rk = build_preconditioner(Jg, n_eq, C, piv_col);
            double old_vol = 1.0;
            for (int k=0; k<6; k++) old_vol *= (iv_wid(box[k]) + 1e-15);

            for (int i=0; i<rk; i++) {
                int p = piv_col[i];
                iv_t y_mid = iv_pt(0.0);
                iv_t A_row[6];
                for (int k=0; k<6; k++) A_row[k] = iv_pt(0.0);
                for (int l=0; l<n_eq; l++) {
                    double cil = C[i][l];
                    if (cil == 0.0) continue;
                    y_mid = iv_add(y_mid, iv_scale(cil, g_mid[l]));
                    for (int k=0; k<6; k++) A_row[k] = iv_add(A_row[k], iv_scale(cil, Jg[l][k]));
                }
                if (iv_has_zero(A_row[p])) continue;
                iv_t num = y_mid;
                for (int k=0; k<6; k++) {
                    if (k == p) continue;
                    num = iv_add(num, iv_mul(A_row[k], iv_sub(box[k], pt_box[k])));
                }
                iv_t cand_p = iv_add(pt_box[p], iv_neg(iv_div_nz(num, A_row[p])));
                double n_lo = (cand_p.lo > box[p].lo) ? cand_p.lo : box[p].lo;
                double n_hi = (cand_p.hi < box[p].hi) ? cand_p.hi : box[p].hi;
                if (n_lo > n_hi) {
                    stat_pruned_hs++;
                    return 1;
                }
                box[p].lo = n_lo;
                box[p].hi = n_hi;
            }
            double new_vol = 1.0;
            for (int k=0; k<6; k++) new_vol *= (iv_wid(box[k]) + 1e-15);

            /* Re-evaluate staged pruning on contracted box! */
            int next_hs = (pass == 0 && new_vol <= 0.55 * old_vol);
            if (fast_prune_or_eval(fw, f0, f1, box, K, A2, next_hs ? Bp : NULL, next_hs ? Bm : NULL,
                                   w, v0, v1, dw0, dw1, dv00, dv01, dv10, dv11, next_hs, eps_ok)) {
                return 1;
            }
            if (!next_hs) break;
        }
    }

    double max_w = 0.0;
    int split_k = 0;
    for (int k=0; k<6; k++) {
        double wk = iv_wid(box[k]);
        if (wk > max_w) { max_w = wk; split_k = k; }
    }

    iv_t k00 = iv_sqrt(A2[0]), k11 = iv_sqrt(A2[5]), k22 = iv_sqrt(A2[10]), k33 = iv_sqrt(A2[15]);
    if (max_w <= 0.12 && k00.lo > 1e-8 && k11.lo > 1e-8 && k22.lo > 1e-8 && k33.lo > 1e-8) {
        iv_t sp[3], sm[3], half = iv_pt(0.5);
        for (int i=0; i<3; i++) {
            sp[i] = iv_mul(half, iv_add(v0[i], v1[i]));
            sm[i] = iv_mul(half, iv_sub(v0[i], v1[i]));
        }
        civ_t V0_adj[16];
        if (reconstruct_V_s2s_iv(w, sp, sm, V0_adj)) {
            int all_excl = 1;
            iv_t k_diag[4] = {k00, k11, k22, k33};
            static const int UI[6] = {0,0,0,1,1,2}, UJ[6] = {1,2,3,2,3,3};
            for (int bi=0; bi<2; bi++) {
                if (!eps_ok[bi]) continue;
                int eps = (bi == 0) ? 1 : -1;
                double sgn[4] = {1.0, (double)eps, -1.0, (double)(-eps)};
                civ_t ed[4];
                for (int a=0; a<4; a++) {
                    civ_t ck = civ_conj(K[a*4+a]);
                    if (sgn[a] < 0) ck = civ_neg(ck);
                    vec2_normalize_iv(ck.r, ck.i, k_diag[a], &ed[a].r, &ed[a].i);
                }
                civ_t H[16], Hs[16];
                for (int r=0; r<4; r++) for (int b=0; b<4; b++) H[r*4+b] = civ_mul(K[r*4+b], ed[b]);
                int h_ok = 1;
                for (int q=0; q<6; q++) {
                    int a = UI[q], b = UJ[q];
                    civ_t df = civ_sub(H[a*4+b], civ_conj(H[b*4+a]));
                    if (!iv_has_zero(df.r) || !iv_has_zero(df.i)) { h_ok = 0; break; }
                }
                if (!h_ok) continue;
                for (int r=0; r<4; r++) for (int b=0; b<4; b++) {
                    civ_t hc = civ_conj(H[b*4+r]);
                    Hs[r*4+b] = (civ_t){ iv_mul(half, iv_add(H[r*4+b].r, hc.r)), iv_mul(half, iv_add(H[r*4+b].i, hc.i)) };
                }
                civ_t u_raw = civ_neg(civ_mul(Hs[0*4+1], civ_conj(Hs[2*4+3])));
                iv_t u_abs2 = civ_abs2(u_raw);
                if (u_abs2.lo <= 1e-16) { all_excl = 0; break; }
                iv_t u_abs = iv_sqrt(u_abs2);
                if (u_abs.lo <= 0.0) { all_excl = 0; break; }
                civ_t u_unit;
                vec2_normalize_iv(u_raw.r, u_raw.i, u_abs, &u_unit.r, &u_unit.i);
                civ_t w2;
                if (iv_mid(u_unit.r) >= 0.0) {
                    iv_t arg = iv_mul(half, iv_add(iv_pt(1.0), u_unit.r));
                    if (arg.lo <= 0.05) { all_excl = 0; break; }
                    iv_t re = iv_sqrt(arg), two_re = iv_mul(iv_pt(2.0), re);
                    w2 = (civ_t){ re, iv_div_pos(u_unit.i, two_re) };
                } else {
                    iv_t arg = iv_mul(half, iv_sub(iv_pt(1.0), u_unit.r));
                    if (arg.lo <= 0.05) { all_excl = 0; break; }
                    iv_t re = iv_sqrt(arg), two_re = iv_mul(iv_pt(2.0), re);
                    iv_t im = iv_div_pos(iv_neg(u_unit.i), two_re);
                    w2 = (civ_t){ iv_neg(im), re };
                }
                civ_t d_td[4] = {{iv_pt(1),iv_pt(0)}, w2, w2, {iv_pt(1),iv_pt(0)}};
                civ_t PL[16], V2[16], V2dag[16], t1[16], V1C[16];
                for (int r=0; r<4; r++) for (int b=0; b<4; b++)
                    PL[r*4+b] = civ_mul(d_td[r], civ_mul(Hs[r*4+b], civ_conj(d_td[b])));
                if (!reconstruct_V_PL_iv(PL, V2)) { all_excl = 0; break; }
                mat4_dag_iv(V2, V2dag);
                for (int r=0; r<4; r++) for (int b=0; b<4; b++)
                    t1[r*4+b] = (r == 1 || r == 2) ? civ_mul(w2, V0_adj[r*4+b]) : V0_adj[r*4+b];
                mat4_mul_iv(V2dag, t1, V1C);

                static const int sy[4] = {-1, 1, 1, -1};
                civ_t tr = {iv_pt(0), iv_pt(0)};
                for (int i=0; i<4; i++) for (int j=0; j<4; j++) {
                    civ_t prod = civ_mul(V1C[i*4+j], V1C[(3-i)*4+(3-j)]);
                    if (sy[j]*sy[3-i] < 0) prod = civ_neg(prod);
                    tr = civ_add(tr, prod);
                }
                /* Exact linear-in-trace SU(4) Makhlin exclusion identity:
                 * At every real point x in box cap C(I_4, M_1), det(V0_adj(x)) == -1, det(V2^dag(x)) == -1,
                 * and det(diag(1, w2, w2, 1)) == w2(x)^2 (|w2(x)| == 1), so det(V1C(x)) == +w2(x)^2 identically!
                 * Defining z(x) := conj(w2(x)) * tr(V1C(x)^T (Y x Y) V1C(x) (Y x Y)), we have
                 *   z(x)^2 == (tr_gamma)^2 / w2(x)^2 == R(V1C(x))!
                 * For any complex number z, z^2 in [-16, 0] <==> Re(z) == 0 (and |Im(z)| <= 4).
                 * Hence 0 not in Re(z_iv) shows R(V1C(x)) not in [-16, 0] on the box,
                 * avoiding squaring blowup (margin |Re(z)| >= 0.293 vs Re(z^2) >= 0.0858)!
                 */
                civ_t z_iv = civ_mul(tr, civ_conj(w2));
                if (iv_has_zero(z_iv.r)) {
                    all_excl = 0; break;
                }
            }
            if (all_excl) {
                stat_pruned_makhlin++;
                return 1;
            }
        }
    }

    if (depth >= 150) {
        fprintf(stderr, "ERROR: Reached depth %d on chart (%d,%d,%d) max_w=%.3e\n", depth, fw, f0, f1, max_w);
        return 0;
    }

    double mid = iv_mid(box[split_k]);
    iv_t left[6], right[6];
    memcpy(left, box, sizeof(left));
    memcpy(right, box, sizeof(right));
    left[split_k].hi = mid;
    right[split_k].lo = mid;
    if (!certify_box(fw, f0, f1, left, depth + 1)) return 0;
    if (!certify_box(fw, f0, f1, right, depth + 1)) return 0;
    return 1;
}

int main(void) {
    double t0 = omp_get_wtime();
    if (fesetround(FE_UPWARD) != 0) { fprintf(stderr, "FATAL: fesetround failed\n"); return 1; }
    if (!(up_add(1.0, 1e-300) > 1.0) || !(dn_sub(1.0, 1e-300) < 1.0)) {
        fprintf(stderr, "FATAL: Directed rounding self-test failed\n"); return 1;
    }
    printf("[self-test] hardware IEEE-754 directed rounding (FE_UPWARD) ok\n");

    const int64_t D = 666317427LL;
    const int64_t M1C_R[4][4] = {
        { 642178773LL,   13114640LL,  -96396580LL,  144989960LL },
        { 144095780LL,  -59090400LL,  543806173LL, -230834200LL },
        { -97290760LL,   72056000LL,  246157800LL,  552747973LL },
        {  10794160LL,  645172173LL,   60389600LL,  -47552000LL }
    };
    const int64_t M1C_I[4][4] = {
        {   4639520LL,      70400LL,   22433820LL,  -23961380LL },
        { -23966180LL,  -97487560LL,    6496000LL,  246157800LL },
        {  22429020LL,  -96783560LL,  230834200LL,    6544000LL },
        { -11864800LL,    2271040LL, -144537160LL,  -25889160LL }
    };
    for (int r=0; r<4; r++) for (int c=0; c<4; c++) {
        M1_DAG[r*4+c].r = iv_rat( M1C_R[c][r], D);
        M1_DAG[r*4+c].i = iv_rat(-M1C_I[c][r], D);
    }
    precompute_T_basis();

    /* Self-test interval Jacobian inclusion: g(x1) - g(x0) in Jg(box)*(x1 - x0). */
    {
        iv_t tb[6] = {{0.1,0.2},{-0.3,-0.2},{0.4,0.5},{-0.1,0.0},{0.2,0.3},{-0.5,-0.4}};
        iv_t x0[6], x1[6], g0[N_MOD], g1[N_MOD], Jt[N_MOD][6];
        civ_t Kt[16], Bpt[16][3], Bmt[16][3];
        iv_t A2t[16], wt[3], v0t[3], v1t[3], dw0[3], dw1[3], dv00[3], dv01[3], dv10[3], dv11[3];
        stereo_s2_deriv(1,  tb[0], tb[1], wt,  dw0,  dw1,  1);
        stereo_s2_deriv(1,  tb[2], tb[3], v0t, dv00, dv01, 1);
        stereo_s2_deriv(-1, tb[4], tb[5], v1t, dv10, dv11, 1);
        for (int q=0; q<14; q++) {
            int idx = ACTIVE_IDX[q];
            Kt[idx] = eval_K_entry(idx, wt, v0t, v1t, Bpt[idx], Bmt[idx]);
            A2t[idx] = civ_abs2(Kt[idx]);
        }
        eval_mod_jac(Kt, A2t, Bpt, Bmt, v0t, v1t, dw0, dw1, dv00, dv01, dv10, dv11, 11, Jt);
        for (int k=0; k<6; k++) { x0[k] = iv_pt(tb[k].lo); x1[k] = iv_pt(tb[k].hi); }
        eval_mod_midpoint(1, 1, -1, x0, 11, g0);
        eval_mod_midpoint(1, 1, -1, x1, 11, g1);
        for (int r=0; r<11; r++) {
            iv_t diff = iv_sub(g1[r], g0[r]);
            iv_t mvt  = iv_pt(0.0);
            for (int k=0; k<6; k++) mvt = iv_add(mvt, iv_mul(Jt[r][k], iv_sub(x1[k], x0[k])));
            if (diff.lo < mvt.lo || diff.hi > mvt.hi) {
                fprintf(stderr, "FATAL: Jacobian MVT inclusion self-test failed on row %d\n", r);
                return 1;
            }
        }
        printf("[self-test] interval Jacobian mean-value inclusion ok\n");
    }

    /* Self-test reconstruct_V_PL_iv: V_rec * (Z_1 x I_2) * V_rec^dag encloses P_test. */
    {
        iv_t wt[3], v0t[3], v1t[3], d0[3], d1[3], spt[3], smt[3];
        stereo_s2_deriv(1,  iv_pt(0.23), iv_pt(-0.41), wt,  d0, d1, 0);
        stereo_s2_deriv(1,  iv_pt(-0.37),iv_pt(0.19),  v0t, d0, d1, 0);
        stereo_s2_deriv(-1, iv_pt(0.51), iv_pt(-0.29), v1t, d0, d1, 0);
        for (int i=0; i<3; i++) {
            spt[i] = iv_scale(0.5, iv_add(v0t[i], v1t[i]));
            smt[i] = iv_scale(0.5, iv_sub(v0t[i], v1t[i]));
        }
        civ_t V0t[16], V0td[16], Z1t[16], tmp[16], Pt[16], Vrec[16], Vrecd[16], Prec[16];
        if (!reconstruct_V_s2s_iv(wt, spt, smt, V0t)) { fprintf(stderr, "FATAL: V0t self-test failed\n"); return 1; }
        for (int i=0; i<16; i++) Z1t[i] = (civ_t){iv_pt(0), iv_pt(0)};
        Z1t[0].r = iv_pt(1); Z1t[5].r = iv_pt(1); Z1t[10].r = iv_pt(-1); Z1t[15].r = iv_pt(-1);
        mat4_dag_iv(V0t, V0td);
        mat4_mul_iv(V0t, Z1t, tmp); mat4_mul_iv(tmp, V0td, Pt);
        if (!reconstruct_V_PL_iv(Pt, Vrec)) { fprintf(stderr, "FATAL: Vrec self-test failed\n"); return 1; }
        mat4_dag_iv(Vrec, Vrecd);
        mat4_mul_iv(Vrec, Z1t, tmp); mat4_mul_iv(tmp, Vrecd, Prec);
        for (int i=0; i<16; i++) {
            civ_t df = civ_sub(Prec[i], Pt[i]);
            if (!iv_has_zero(df.r) || !iv_has_zero(df.i) || iv_wid(df.r) > 1e-9 || iv_wid(df.i) > 1e-9) {
                fprintf(stderr, "FATAL: reconstruct_V_PL_iv self-test failed at entry %d\n", i);
                return 1;
            }
        }
        printf("[self-test] unit-quaternion C_1 reconstruction ok\n");
    }

    int failed = 0;
    uint64_t tot_vis = 0, tot_disk = 0, tot_naive = 0, tot_hs = 0, tot_ph = 0, tot_makh = 0;
    int glob_max_d = 0;
    int done_tasks = 0;

    /* Two stereographic hemisphere charts cover I_1 / {+-1}:
     *   Chart 0: hw = +1 (w_z >= 0), h0 = +1 (v_{0,z} >= 0), h1 = +1 (v_{1,z} >= 0)
     *   Chart 1: hw = +1 (w_z >= 0), h0 = +1 (v_{0,z} >= 0), h1 = -1 (v_{1,z} <= 0)
     * Each chart's [-1,1]^6 box is split into 2^6 = 64 orthants (128 tasks total).
     */
    #pragma omp parallel
    {
        if (fesetround(FE_UPWARD) != 0) {
            #pragma omp critical
            { fprintf(stderr, "FATAL: worker fesetround failed\n"); failed = 1; }
        }
        if (!(up_add(1.0, 1e-300) > 1.0) || !(dn_sub(1.0, 1e-300) < 1.0)) {
            #pragma omp critical
            { fprintf(stderr, "FATAL: worker rounding self-test failed\n"); failed = 1; }
        }
        stat_visited = stat_pruned_disk = stat_pruned_naive = stat_pruned_hs = stat_pruned_phase = stat_pruned_makhlin = 0;
        stat_max_depth = 0;

        #pragma omp for schedule(dynamic, 1)
        for (int t_id = 0; t_id < 128; t_id++) {
            int f_loc;
            #pragma omp atomic read
            f_loc = failed;
            if (f_loc) continue;
            int chart = t_id / 64;
            int orth  = t_id % 64;
            int hw = 1, h0 = 1, h1 = (chart == 0) ? 1 : -1;
            iv_t rbox[6];
            for (int k=0; k<6; k++) {
                rbox[k] = ((orth >> k) & 1) ? (iv_t){0.0, 1.0} : (iv_t){-1.0, 0.0};
            }
            if (!certify_box(hw, h0, h1, rbox, 6)) {
                #pragma omp critical
                { fprintf(stderr, "FAILED on task %d (chart %d, orth %d)\n", t_id, chart, orth); failed = 1; }
            }
            #pragma omp critical
            {
                done_tasks++;
                if (done_tasks == 1 || done_tasks % 16 == 0 || done_tasks == 128) {
                    printf("  [%.2fs] %3d / 128 orthants checked (thread %d: vis=%llu, disk=%llu, hs=%llu, makh=%llu, max_d=%d)\n",
                           omp_get_wtime() - t0, done_tasks, omp_get_thread_num(),
                           (unsigned long long)stat_visited, (unsigned long long)stat_pruned_disk,
                           (unsigned long long)stat_pruned_hs, (unsigned long long)stat_pruned_makhlin, stat_max_depth);
                    fflush(stdout);
                }
            }
        }

        #pragma omp critical
        {
            tot_vis += stat_visited;
            tot_disk += stat_pruned_disk;
            tot_naive += stat_pruned_naive;
            tot_hs += stat_pruned_hs;
            tot_ph += stat_pruned_phase;
            tot_makh += stat_pruned_makhlin;
            if (stat_max_depth > glob_max_d) glob_max_d = stat_max_depth;
        }
    }
    if (failed) return 1;
    printf("\nDone in %.2fs: 128/128 orthants (2 charts) pruned, 0 surviving boxes.\n", omp_get_wtime() - t0);
    printf("  Total boxes visited  : %llu\n", (unsigned long long)tot_vis);
    printf("  Pruned (unit disk)   : %llu\n", (unsigned long long)tot_disk);
    printf("  Pruned (modulus)     : %llu\n", (unsigned long long)tot_naive);
    printf("  Pruned (phase/cycle) : %llu\n", (unsigned long long)tot_ph);
    printf("  Pruned (Hansen-Seng) : %llu\n", (unsigned long long)tot_hs);
    printf("  Pruned (Makhlin R)   : %llu\n", (unsigned long long)tot_makh);
    printf("  Max bisection depth  : %d\n", glob_max_d);
    return 0;
}
