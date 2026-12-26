#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "PX_Typedef.h"
#include "PX_MemoryPool.h"
#include "PX_ANN.h"

#ifdef USE_RATTLE_FFI
#include "painterengine_rattle.h"
#endif

static uint64_t f2u(double d)
{
    uint64_t u;
    memcpy(&u, &d, sizeof(u));
    return u;
}

static uint64_t ulp_diff(double a, double b)
{
    if (isnan(a) && isnan(b)) return 0;
    if (isnan(a) || isnan(b)) return UINT64_MAX;
    if (a == 0.0 && b == 0.0) return 0;
    int64_t ia = (int64_t)f2u(a);
    int64_t ib = (int64_t)f2u(b);
    if (ia < 0) ia = (int64_t)(0x8000000000000000ULL - (uint64_t)ia);
    if (ib < 0) ib = (int64_t)(0x8000000000000000ULL - (uint64_t)ib);
    return (uint64_t)(ia > ib ? ia - ib : ib - ia);
}

static double libm_sigmoid(double x)
{
    if (isnan(x)) return x;
    if (x >= 0.0) return 1.0 / (1.0 + exp(-x));
    double e = exp(x);
    return e / (1.0 + e);
}

static size_t build_test_inputs(double **out_arr)
{
    static const double edges[] = {
        0.0, -0.0, 1e-320, -1e-320, 2.2250738585072014e-308, -2.2250738585072014e-308,
        1e-16, -1e-16, 1e-12, -1e-12, 1e-8, -1e-8, 1e-4, -1e-4,
        0.01, -0.01, 0.25, -0.25, 0.5624999999999999, 0.5625, 0.5625000000000001,
        -0.5624999999999999, -0.5625, -0.5625000000000001,
        1.0, -1.0, 2.5, -2.5, 5.0, -5.0, 10.0, -10.0,
        19.0, -19.0, 19.9999999, -19.9999999, 20.0, -20.0, 20.0000001, -20.0000001,
        50.0, -50.0, 100.0, -100.0, 700.0, -700.0, 700.0001, -700.0001,
        709.78271289338397, 709.78271289338409, -709.78271289338397,
        710.0, -710.0, -744.0, -745.0, -745.1332191019412, -746.0, -746.1,
        1000.0, -1000.0, 2000.0, -2000.0, 5000.0, -5000.0, 1e300, -1e300, INFINITY, -INFINITY, NAN
    };
    const size_t n_edges = sizeof(edges) / sizeof(edges[0]);
    const size_t n_dense_small = 20001; /* [-1, 1] */
    const size_t n_dense_med = 40001;   /* [-25, 25] */
    const size_t n_wide = 40001;        /* [-745, 709.78] */
    const size_t total = n_edges + n_dense_small + n_dense_med + n_wide;

    double *arr = (double *)malloc(total * sizeof(double));
    if (!arr) { fprintf(stderr, "OOM\n"); exit(2); }
    size_t k = 0;
    for (size_t i = 0; i < n_edges; i++) arr[k++] = edges[i];
    for (size_t i = 0; i < n_dense_small; i++) {
        volatile double frac = (double)i / (double)(n_dense_small - 1);
        volatile double scaled = 2.0 * frac;
        arr[k++] = -1.0 + scaled;
    }
    for (size_t i = 0; i < n_dense_med; i++) {
        volatile double frac = (double)i / (double)(n_dense_med - 1);
        volatile double scaled = 50.0 * frac;
        arr[k++] = -25.0 + scaled;
    }
    for (size_t i = 0; i < n_wide; i++) {
        volatile double frac = (double)i / (double)(n_wide - 1);
        volatile double scaled = 1454.78 * frac;
        arr[k++] = -745.0 + scaled;
    }
    *out_arr = arr;
    return total;
}

static int run_ann_test(int expect_extreme_finite)
{
    static px_byte pool_buf[256 * 1024];
    px_memorypool mp = MP_Create(pool_buf, sizeof(pool_buf));
    PX_ANN ann;
    if (!PX_ANNInitialize(&mp, &ann, 0.1, PX_ANN_REGULARZATION_NONE, 0.0)) {
        fprintf(stderr, "FAIL: PX_ANNInitialize\n");
        return 1;
    }
    /* Deterministic weights without calling upstream PX_srand (which has pre-existing signed overflow in MT19937) */
    if (!PX_ANNAddLayer(&ann, 4, 0.0, PX_ANN_ACTIVATION_FUNCTION_LINEAR, PX_ANN_LAYER_WEIGHT_INITMODE_CONST, 0.0)) return 1;
    if (!PX_ANNAddLayer(&ann, 16, 0.05, PX_ANN_ACTIVATION_FUNCTION_TANH, PX_ANN_LAYER_WEIGHT_INITMODE_CONST, 0.25)) return 1;
    if (!PX_ANNAddLayer(&ann, 8, -0.05, PX_ANN_ACTIVATION_FUNCTION_SIGMOID, PX_ANN_LAYER_WEIGHT_INITMODE_CONST, 0.15)) return 1;
    if (!PX_ANNAddLayer(&ann, 2, 0.0, PX_ANN_ACTIVATION_FUNCTION_SIGMOID, PX_ANN_LAYER_WEIGHT_INITMODE_CONST, 0.10)) return 1;
    {
        PX_ANN_Layer *pl = ann.Layer->pNext;
        uint32_t st = 12345u;
        while (pl) {
            for (px_int wi = 0; wi < pl->w_count; wi++) {
                st = st * 1664525u + 1013904223u;
                pl->w[wi] = ((double)(st >> 8) / (double)(1u << 24)) - 0.5;
            }
            pl = pl->pNext;
        }
    }

    px_double xs[4][4] = {
        {0.0, 0.0, 1.0, 0.5},
        {0.0, 1.0, 0.2, 0.8},
        {1.0, 0.0, 0.7, 0.1},
        {1.0, 1.0, 0.3, 0.9}
    };
    px_double ys[4][2] = {
        {0.1, 0.9},
        {0.9, 0.1},
        {0.8, 0.2},
        {0.2, 0.8}
    };

    double e_first = 0.0, e_last = 0.0;
    for (int epoch = 0; epoch < 200; epoch++) {
        double esum = 0.0;
        for (int s = 0; s < 4; s++) {
            double err = PX_ANNTrain(&ann, xs[s], ys[s]);
            if (isnan(err) || isinf(err)) {
                fprintf(stderr, "FAIL: PX_ANNTrain non-finite error at epoch %d\n", epoch);
                PX_ANNFree(&ann);
                return 1;
            }
            esum += err;
        }
        if (epoch == 0) e_first = esum;
        if (epoch == 199) e_last = esum;
    }

    px_double out[2] = {0.0, 0.0};
    PX_ANNForward(&ann, xs[0]);
    PX_ANNGetOutput(&ann, out);
    if (isnan(out[0]) || isnan(out[1]) || !(e_last < e_first)) {
        fprintf(stderr, "FAIL: PX_ANN training did not converge (first=%.6g last=%.6g out=%.6g,%.6g)\n",
                e_first, e_last, out[0], out[1]);
        PX_ANNFree(&ann);
        return 1;
    }

    /* Extreme input stress test (triggers PX_tanh(|x| > 709)) */
    px_double extreme[4] = {1000.0, -1000.0, 800.0, -800.0};
    PX_ANNForward(&ann, extreme);
    PX_ANNGetOutput(&ann, out);
    if (expect_extreme_finite && (isnan(out[0]) || isnan(out[1]))) {
        fprintf(stderr, "FAIL: PX_ANNForward produced NaN on extreme input (out=%.6g, %.6g)\n",
                out[0], out[1]);
        PX_ANNFree(&ann);
        return 1;
    }
    printf("PX_ANN test: e_first=%.6f -> e_last=%.6f, extreme_out=(%.6f, %.6f) [OK]\n",
           e_first, e_last, out[0], out[1]);
    PX_ANNFree(&ann);
    return 0;
}

int main(int argc, char **argv)
{
    int strict_native = 1;
    int musl_libm = 0;
    const char *dump_path = NULL;
    const char *cmp_path = NULL;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--allow-upstream-defects") == 0) strict_native = 0;
        else if (strcmp(argv[i], "--musl-libm") == 0) musl_libm = 1;
        else if (strcmp(argv[i], "--dump") == 0 && i + 1 < argc) dump_path = argv[++i];
        else if (strcmp(argv[i], "--compare") == 0 && i + 1 < argc) cmp_path = argv[++i];
    }

    double *inp = NULL;
    size_t n = build_test_inputs(&inp);
    double *pe_e = (double *)malloc(n * sizeof(double));
    double *pe_t = (double *)malloc(n * sizeof(double));
    double *pe_s = (double *)malloc(n * sizeof(double));
    if (!pe_e || !pe_t || !pe_s) { fprintf(stderr, "OOM\n"); return 2; }

    for (size_t i = 0; i < n; i++) {
        pe_e[i] = PX_exp(inp[i]);
        pe_t[i] = PX_tanh(inp[i]);
        pe_s[i] = PX_sigmoid(inp[i]);
    }

    if (dump_path) {
        FILE *fp = fopen(dump_path, "wb");
        if (!fp) { perror("fopen dump"); return 2; }
        fwrite(&n, sizeof(n), 1, fp);
        fwrite(pe_e, sizeof(double), n, fp);
        fwrite(pe_t, sizeof(double), n, fp);
        fwrite(pe_s, sizeof(double), n, fp);
        fclose(fp);
        printf("Dumped %zu*3 outputs to %s\n", n, dump_path);
    }

    if (cmp_path) {
        FILE *fp = fopen(cmp_path, "rb");
        if (!fp) { perror("fopen compare"); return 2; }
        size_t rn = 0;
        if (fread(&rn, sizeof(rn), 1, fp) != 1 || rn != n) {
            fprintf(stderr, "FAIL: reference length mismatch (%zu vs %zu)\n", rn, n);
            fclose(fp);
            return 1;
        }
        double *re = (double *)malloc(n * sizeof(double));
        double *rt = (double *)malloc(n * sizeof(double));
        double *rs = (double *)malloc(n * sizeof(double));
        if (fread(re, sizeof(double), n, fp) != n ||
            fread(rt, sizeof(double), n, fp) != n ||
            fread(rs, sizeof(double), n, fp) != n) {
            fprintf(stderr, "FAIL: short read\n");
            fclose(fp);
            return 1;
        }
        fclose(fp);
        uint64_t me = 0, mt = 0, ms = 0;
        size_t de = 0, dt = 0, ds = 0;
        for (size_t i = 0; i < n; i++) {
            uint64_t ue = ulp_diff(pe_e[i], re[i]);
            uint64_t ut = ulp_diff(pe_t[i], rt[i]);
            uint64_t us = ulp_diff(pe_s[i], rs[i]);
            if (ue) de++;
            if (ut) dt++;
            if (us) ds++;
            if (ue > me) me = ue;
            if (ut > mt) mt = ut;
            if (us > ms) ms = us;
        }
        printf("Compare vs %s (%zu pts): diff_cnt(e=%zu,t=%zu,s=%zu) max_ulp(e=%llu,t=%llu,s=%llu)\n",
               cmp_path, n, de, dt, ds,
               (unsigned long long)me, (unsigned long long)mt, (unsigned long long)ms);
        free(re); free(rt); free(rs);
        if (me > 1 || mt > 2 || ms > 2) {
            fprintf(stderr, "FAIL: cross-arch compare ULP exceeded bound\n");
            return 1;
        }
    }

    int failures = 0;

    /* Check against libm */
    uint64_t max_e = 0, max_t = 0, max_s = 0;
    double wx_e = 0, wx_t = 0, wx_s = 0;
    for (size_t i = 0; i < n; i++) {
        double x = inp[i];
        uint64_t ue = ulp_diff(pe_e[i], exp(x));
        uint64_t ut = ulp_diff(pe_t[i], tanh(x));
        uint64_t us = ulp_diff(pe_s[i], libm_sigmoid(x));
        if (ue > max_e) { max_e = ue; wx_e = x; }
        if (ut > max_t) { max_t = ut; wx_t = x; }
        if (us > max_s) { max_s = us; wx_s = x; }
    }
    printf("Native vs libm (%zu pts): max_ulp exp=%llu (at %.17g), tanh=%llu (at %.17g), sigmoid=%llu (at %.17g)\n",
           n, (unsigned long long)max_e, wx_e,
           (unsigned long long)max_t, wx_t,
           (unsigned long long)max_s, wx_s);

    if (strict_native) {
        uint64_t tanh_libm_lim = musl_libm ? 2 : 1;
        if (max_e > 1) { fprintf(stderr, "FAIL: PX_exp max_ulp=%llu > 1\n", (unsigned long long)max_e); failures++; }
        if (max_t > tanh_libm_lim) { fprintf(stderr, "FAIL: PX_tanh max_ulp=%llu > %llu\n", (unsigned long long)max_t, (unsigned long long)tanh_libm_lim); failures++; }
        if (max_s > 2) { fprintf(stderr, "FAIL: PX_sigmoid max_ulp=%llu > 2\n", (unsigned long long)max_s); failures++; }

        /* Exact special value checks */
        if (f2u(PX_exp(0.0)) != f2u(1.0)) { fprintf(stderr, "FAIL: PX_exp(0)\n"); failures++; }
        if (f2u(PX_exp(-0.0)) != f2u(1.0)) { fprintf(stderr, "FAIL: PX_exp(-0)\n"); failures++; }
        if (!isinf(PX_exp(710.0)) || PX_exp(710.0) < 0) { fprintf(stderr, "FAIL: PX_exp(710)\n"); failures++; }
        if (!isinf(PX_exp(INFINITY))) { fprintf(stderr, "FAIL: PX_exp(+Inf)\n"); failures++; }
        if (f2u(PX_exp(-746.0)) != f2u(0.0)) { fprintf(stderr, "FAIL: PX_exp(-746)\n"); failures++; }
        if (f2u(PX_exp(-INFINITY)) != f2u(0.0)) { fprintf(stderr, "FAIL: PX_exp(-Inf)\n"); failures++; }
        if (!isnan(PX_exp(NAN))) { fprintf(stderr, "FAIL: PX_exp(NaN)\n"); failures++; }

        if (f2u(PX_tanh(0.0)) != f2u(0.0)) { fprintf(stderr, "FAIL: PX_tanh(+0)\n"); failures++; }
        if (f2u(PX_tanh(-0.0)) != f2u(-0.0)) { fprintf(stderr, "FAIL: PX_tanh(-0)\n"); failures++; }
        if (f2u(PX_tanh(20.0)) != f2u(1.0)) { fprintf(stderr, "FAIL: PX_tanh(20)\n"); failures++; }
        if (f2u(PX_tanh(-20.0)) != f2u(-1.0)) { fprintf(stderr, "FAIL: PX_tanh(-20)\n"); failures++; }
        if (f2u(PX_tanh(710.0)) != f2u(1.0)) { fprintf(stderr, "FAIL: PX_tanh(710)\n"); failures++; }
        if (f2u(PX_tanh(-710.0)) != f2u(-1.0)) { fprintf(stderr, "FAIL: PX_tanh(-710)\n"); failures++; }
        if (f2u(PX_tanh(INFINITY)) != f2u(1.0)) { fprintf(stderr, "FAIL: PX_tanh(+Inf)\n"); failures++; }
        if (f2u(PX_tanh(-INFINITY)) != f2u(-1.0)) { fprintf(stderr, "FAIL: PX_tanh(-Inf)\n"); failures++; }
        if (!isnan(PX_tanh(NAN))) { fprintf(stderr, "FAIL: PX_tanh(NaN)\n"); failures++; }

        if (f2u(PX_sigmoid(0.0)) != f2u(0.5)) { fprintf(stderr, "FAIL: PX_sigmoid(0)\n"); failures++; }
        if (f2u(PX_sigmoid(-0.0)) != f2u(0.5)) { fprintf(stderr, "FAIL: PX_sigmoid(-0)\n"); failures++; }
        if (f2u(PX_sigmoid(1000.0)) != f2u(1.0)) { fprintf(stderr, "FAIL: PX_sigmoid(1000)\n"); failures++; }
        if (f2u(PX_sigmoid(-1000.0)) != f2u(0.0)) { fprintf(stderr, "FAIL: PX_sigmoid(-1000)\n"); failures++; }
        if (f2u(PX_sigmoid(INFINITY)) != f2u(1.0)) { fprintf(stderr, "FAIL: PX_sigmoid(+Inf)\n"); failures++; }
        if (f2u(PX_sigmoid(-INFINITY)) != f2u(0.0)) { fprintf(stderr, "FAIL: PX_sigmoid(-Inf)\n"); failures++; }
        if (!(PX_sigmoid(-710.0) > 0.0 && PX_sigmoid(-710.0) < 1e-308)) {
            fprintf(stderr, "FAIL: PX_sigmoid(-710) subnormal lost (got %.17g)\n", PX_sigmoid(-710.0));
            failures++;
        }
        if (!isnan(PX_sigmoid(NAN))) { fprintf(stderr, "FAIL: PX_sigmoid(NaN)\n"); failures++; }

        /* Monotonicity & odd-symmetry checks */
        double prev_e = 0.0, prev_t = -1.0, prev_s = 0.0;
        for (int i = 0; i <= 40000; i++) {
            double x = -25.0 + 50.0 * ((double)i / 40000.0);
            double ce = PX_exp(x), ct = PX_tanh(x), cs = PX_sigmoid(x);
            if (i > 0) {
                if (ce < prev_e) { fprintf(stderr, "FAIL: PX_exp non-monotonic at %.17g\n", x); failures++; break; }
                if (ct < prev_t) { fprintf(stderr, "FAIL: PX_tanh non-monotonic at %.17g\n", x); failures++; break; }
                if (cs < prev_s) { fprintf(stderr, "FAIL: PX_sigmoid non-monotonic at %.17g\n", x); failures++; break; }
            }
            if (ct < -1.0 || ct > 1.0) { fprintf(stderr, "FAIL: PX_tanh out of [-1,1]\n"); failures++; break; }
            if (cs < 0.0 || cs > 1.0) { fprintf(stderr, "FAIL: PX_sigmoid out of [0,1]\n"); failures++; break; }
            if (f2u(PX_tanh(-x)) != f2u(-ct)) {
                fprintf(stderr, "FAIL: PX_tanh odd-symmetry at %.17g\n", x);
                failures++;
                break;
            }
            prev_e = ce; prev_t = ct; prev_s = cs;
        }
    }

#ifdef USE_RATTLE_FFI
    double *rb_e = (double *)malloc(n * sizeof(double));
    double *ro_e = (double *)malloc(n * sizeof(double));
    double *rb_t = (double *)malloc(n * sizeof(double));
    double *ro_t = (double *)malloc(n * sizeof(double));
    double *rb_s = (double *)malloc(n * sizeof(double));
    double *ro_s = (double *)malloc(n * sizeof(double));

    painterengine_rattle_exp_batch_base(inp, n, rb_e, n);
    painterengine_rattle_exp_batch_opt(inp, n, ro_e, n);
    painterengine_rattle_tanh_batch_base(inp, n, rb_t, n);
    painterengine_rattle_tanh_batch_opt(inp, n, ro_t, n);
    painterengine_rattle_sigmoid_batch_base(inp, n, rb_s, n);
    painterengine_rattle_sigmoid_batch_opt(inp, n, ro_s, n);

    uint64_t bo_e = 0, bo_t = 0, bo_s = 0;
    uint64_t nr_e = 0, nr_t = 0, nr_s = 0;
    for (size_t i = 0; i < n; i++) {
        /* 0-ULP scalar == SIMD inside Rattle */
        uint64_t d_e = ulp_diff(rb_e[i], ro_e[i]);
        uint64_t d_t = ulp_diff(rb_t[i], ro_t[i]);
        uint64_t d_s = ulp_diff(rb_s[i], ro_s[i]);
        if (d_e > bo_e) bo_e = d_e;
        if (d_t > bo_t) bo_t = d_t;
        if (d_s > bo_s) bo_s = d_s;

        /* Scalar FFI vs Batch FFI must also be 0 ULP */
        if (ulp_diff(painterengine_rattle_exp_scalar_base(inp[i]), rb_e[i]) != 0) failures++;
        if (ulp_diff(painterengine_rattle_tanh_scalar_base(inp[i]), rb_t[i]) != 0) failures++;
        if (ulp_diff(painterengine_rattle_sigmoid_scalar_base(inp[i]), rb_s[i]) != 0) failures++;

        /* Native C vs Rattle FFI */
        uint64_t c_e = ulp_diff(pe_e[i], ro_e[i]);
        uint64_t c_t = ulp_diff(pe_t[i], ro_t[i]);
        uint64_t c_s = ulp_diff(pe_s[i], ro_s[i]);
        if (c_e > nr_e) nr_e = c_e;
        if (c_t > nr_t) nr_t = c_t;
        if (c_s > nr_s) nr_s = c_s;
    }

    /* Tail length check: n = 0, 1, 3, 7, 8, 9, 15, 16, 17, 24, 25 */
    const size_t tails[] = {0, 1, 3, 7, 8, 9, 15, 16, 17, 24, 25};
    for (size_t ti = 0; ti < sizeof(tails) / sizeof(tails[0]); ti++) {
        size_t tl = tails[ti];
        double b1[32], o1[32];
        painterengine_rattle_exp_batch_base(inp, tl, b1, tl);
        painterengine_rattle_exp_batch_opt(inp, tl, o1, tl);
        for (size_t j = 0; j < tl; j++) if (ulp_diff(b1[j], o1[j]) != 0) failures++;
        painterengine_rattle_tanh_batch_base(inp, tl, b1, tl);
        painterengine_rattle_tanh_batch_opt(inp, tl, o1, tl);
        for (size_t j = 0; j < tl; j++) if (ulp_diff(b1[j], o1[j]) != 0) failures++;
        painterengine_rattle_sigmoid_batch_base(inp, tl, b1, tl);
        painterengine_rattle_sigmoid_batch_opt(inp, tl, o1, tl);
        for (size_t j = 0; j < tl; j++) if (ulp_diff(b1[j], o1[j]) != 0) failures++;
    }

    printf("Rattle FFI base==opt (%zu pts + tails): max_ulp exp=%llu, tanh=%llu, sigmoid=%llu\n",
           n, (unsigned long long)bo_e, (unsigned long long)bo_t, (unsigned long long)bo_s);
    printf("Native C vs Rattle FFI (%zu pts): max_ulp exp=%llu, tanh=%llu, sigmoid=%llu\n",
           n, (unsigned long long)nr_e, (unsigned long long)nr_t, (unsigned long long)nr_s);
    if (bo_e != 0 || bo_t != 0 || bo_s != 0) {
        fprintf(stderr, "FAIL: Rattle base != opt\n");
        failures++;
    }
    if (strict_native && (nr_e > 1 || nr_t > 2 || nr_s > 2)) {
        fprintf(stderr, "FAIL: Native C vs Rattle FFI exceeded bound\n");
        failures++;
    }
    free(rb_e); free(ro_e); free(rb_t); free(ro_t); free(rb_s); free(ro_s);
#endif

    if (run_ann_test(strict_native) != 0) failures++;

    free(inp); free(pe_e); free(pe_t); free(pe_s);
    if (failures == 0) {
        printf("PASS: all parity, accuracy, edge-case, and PX_ANN checks passed\n");
        return 0;
    }
    fprintf(stderr, "FAIL: %d checks failed\n", failures);
    return 1;
}
