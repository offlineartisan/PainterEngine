#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "PX_Typedef.h"
#include "PX_MemoryPool.h"
#include "PX_ANN.h"

#ifdef USE_RATTLE_FFI
#include "painterengine_rattle.h"
#endif

static double now_ns(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e9 + (double)ts.tv_nsec;
}

static int cmp_double(const void *a, const void *b)
{
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da > db) - (da < db);
}

static double median(double *vals, int n)
{
    qsort(vals, (size_t)n, sizeof(double), cmp_double);
    if (n % 2 == 1) return vals[n / 2];
    return 0.5 * (vals[n / 2 - 1] + vals[n / 2]);
}

static volatile double g_sink = 0.0;

static void fill_inputs(double *arr, size_t n, int varied)
{
    if (!varied) {
        /* Small repeating set */
        static const double small[16] = {
            -4.5, -2.1, -1.0, -0.45, -0.12, -0.01, 0.0, 0.01,
            0.12, 0.45, 0.5625, 1.0, 2.1, 4.5, 8.0, 12.0
        };
        for (size_t i = 0; i < n; i++) arr[i] = small[i & 15];
    } else {
        /* Deterministic varied set across [-10, 10] */
        uint64_t s = 0x9e3779b97f4a7c15ULL;
        for (size_t i = 0; i < n; i++) {
            s ^= s >> 12;
            s ^= s << 25;
            s ^= s >> 27;
            uint64_t v = s * 0x2545f4914f6cdd1dULL;
            double u = (double)(v >> 11) * (1.0 / 9007199254740992.0);
            arr[i] = -10.0 + 20.0 * u;
        }
    }
}

typedef double (*scalar_fn)(double);
typedef void (*batch_fn)(const double *, size_t, double *, size_t);

static double bench_scalar(scalar_fn fn, const double *inp, double *out, size_t n, int rounds)
{
    double times[64];
    if (rounds > 64) rounds = 64;
    for (int w = 0; w < 5; w++) {
        for (size_t i = 0; i < n; i++) out[i] = fn(inp[i]);
        g_sink += out[w % n];
    }
    for (int r = 0; r < rounds; r++) {
        double t0 = now_ns();
        for (size_t i = 0; i < n; i++) out[i] = fn(inp[i]);
        double t1 = now_ns();
        times[r] = (t1 - t0) / (double)n;
        g_sink += out[r % n];
    }
    return median(times, rounds);
}

#ifdef USE_RATTLE_FFI
static double bench_batch(batch_fn fn, const double *inp, double *out, size_t n, int rounds)
{
    double times[64];
    if (rounds > 64) rounds = 64;
    for (int w = 0; w < 5; w++) {
        fn(inp, n, out, n);
        g_sink += out[w % n];
    }
    for (int r = 0; r < rounds; r++) {
        double t0 = now_ns();
        fn(inp, n, out, n);
        double t1 = now_ns();
        times[r] = (t1 - t0) / (double)n;
        g_sink += out[r % n];
    }
    return median(times, rounds);
}
#endif

static double bench_ann_train(int rounds)
{
    static px_byte pool_buf[1024 * 1024];
    px_memorypool mp = MP_Create(pool_buf, sizeof(pool_buf));
    PX_ANN ann;
    PX_ANNInitialize(&mp, &ann, 0.01, PX_ANN_REGULARZATION_NONE, 0.0);
    PX_srand(42);
    PX_ANNAddLayer(&ann, 16, 0.0, PX_ANN_ACTIVATION_FUNCTION_LINEAR, PX_ANN_LAYER_WEIGHT_INITMODE_CONST, 0.0);
    PX_ANNAddLayer(&ann, 64, 0.01, PX_ANN_ACTIVATION_FUNCTION_TANH, PX_ANN_LAYER_WEIGHT_INITMODE_RAND, 0.0);
    PX_ANNAddLayer(&ann, 32, 0.01, PX_ANN_ACTIVATION_FUNCTION_SIGMOID, PX_ANN_LAYER_WEIGHT_INITMODE_RAND, 0.0);
    PX_ANNAddLayer(&ann, 8, 0.0, PX_ANN_ACTIVATION_FUNCTION_SIGMOID, PX_ANN_LAYER_WEIGHT_INITMODE_RAND, 0.0);

    px_double inp[16], exp_out[8];
    for (int i = 0; i < 16; i++) inp[i] = -1.0 + 2.0 * ((double)i / 15.0);
    for (int i = 0; i < 8; i++) exp_out[i] = (i & 1) ? 0.8 : 0.2;

    const int steps = 200;
    double times[64];
    if (rounds > 64) rounds = 64;

    for (int w = 0; w < 3; w++) {
        double e = 0.0;
        for (int s = 0; s < steps; s++) e += PX_ANNTrain(&ann, inp, exp_out);
        g_sink += e;
    }
    for (int r = 0; r < rounds; r++) {
        double t0 = now_ns();
        double e = 0.0;
        for (int s = 0; s < steps; s++) e += PX_ANNTrain(&ann, inp, exp_out);
        double t1 = now_ns();
        times[r] = (t1 - t0) / 1000.0; /* us for 200 train steps */
        g_sink += e;
    }
    PX_ANNFree(&ann);
    return median(times, rounds);
}

int main(int argc, char **argv)
{
    const char *label = (argc > 1) ? argv[1] : "arm";
    const int rounds = 25;
    const size_t n = 16384;
    double *inp_var = (double *)malloc(n * sizeof(double));
    double *inp_rep = (double *)malloc(n * sizeof(double));
    double *out = (double *)malloc(n * sizeof(double));
    fill_inputs(inp_var, n, 1);
    fill_inputs(inp_rep, n, 0);

    double ns_exp_var = bench_scalar(PX_exp, inp_var, out, n, rounds);
    double ns_tanh_var = bench_scalar(PX_tanh, inp_var, out, n, rounds);
    double ns_sig_var = bench_scalar(PX_sigmoid, inp_var, out, n, rounds);

    double ns_exp_rep = bench_scalar(PX_exp, inp_rep, out, n, rounds);
    double ns_tanh_rep = bench_scalar(PX_tanh, inp_rep, out, n, rounds);
    double ns_sig_rep = bench_scalar(PX_sigmoid, inp_rep, out, n, rounds);

    double us_ann = bench_ann_train(rounds);

    printf("BENCH[%s] varied(ns/elem): exp=%.2f tanh=%.2f sigmoid=%.2f | repeated(ns/elem): exp=%.2f tanh=%.2f sigmoid=%.2f | ann_200steps(us)=%.2f\n",
           label, ns_exp_var, ns_tanh_var, ns_sig_var,
           ns_exp_rep, ns_tanh_rep, ns_sig_rep, us_ann);

#ifdef USE_RATTLE_FFI
    double rb_e = bench_batch(painterengine_rattle_exp_batch_base, inp_var, out, n, rounds);
    double ro_e = bench_batch(painterengine_rattle_exp_batch_opt, inp_var, out, n, rounds);
    double rb_t = bench_batch(painterengine_rattle_tanh_batch_base, inp_var, out, n, rounds);
    double ro_t = bench_batch(painterengine_rattle_tanh_batch_opt, inp_var, out, n, rounds);
    double rb_s = bench_batch(painterengine_rattle_sigmoid_batch_base, inp_var, out, n, rounds);
    double ro_s = bench_batch(painterengine_rattle_sigmoid_batch_opt, inp_var, out, n, rounds);
    printf("BENCH[rattle-base-ffi] varied(ns/elem): exp=%.2f tanh=%.2f sigmoid=%.2f\n", rb_e, rb_t, rb_s);
    printf("BENCH[rattle-opt-ffi]  varied(ns/elem): exp=%.2f tanh=%.2f sigmoid=%.2f\n", ro_e, ro_t, ro_s);
#endif

    free(inp_var);
    free(inp_rep);
    free(out);
    return 0;
}
