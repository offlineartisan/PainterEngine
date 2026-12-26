#ifndef PAINTERENGINE_RATTLE_H
#define PAINTERENGINE_RATTLE_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Scalar baseline binary64 kernels (`painterengine_base`, proved `#![total]`, 0 axioms).
 * Total over all IEEE-754 binary64 inputs including subnormals, +-0, +-Inf, and NaN.
 */
double painterengine_rattle_exp_scalar_base(double x);
double painterengine_rattle_tanh_scalar_base(double x);
double painterengine_rattle_sigmoid_scalar_base(double x);

/*
 * Batch scalar baseline kernels (`painterengine_base`).
 * Preconditions:
 *   - inp_ptr and out_ptr are non-NULL, non-aliasing arrays of at least len doubles.
 *   - inp_len == out_len.
 */
void painterengine_rattle_exp_batch_base(
    const double *inp_ptr, size_t inp_len,
    double *out_ptr, size_t out_len);

void painterengine_rattle_tanh_batch_base(
    const double *inp_ptr, size_t inp_len,
    double *out_ptr, size_t out_len);

void painterengine_rattle_sigmoid_batch_base(
    const double *inp_ptr, size_t inp_len,
    double *out_ptr, size_t out_len);

/*
 * Batch AVX2+FMA f64x4 kernels (`painterengine_opt`), proved 0-ULP scalar == SIMD.
 * Preconditions:
 *   - inp_ptr and out_ptr are non-NULL, non-aliasing arrays of at least len doubles.
 *   - inp_len == out_len.
 */
void painterengine_rattle_exp_batch_opt(
    const double *inp_ptr, size_t inp_len,
    double *out_ptr, size_t out_len);

void painterengine_rattle_tanh_batch_opt(
    const double *inp_ptr, size_t inp_len,
    double *out_ptr, size_t out_len);

void painterengine_rattle_sigmoid_batch_opt(
    const double *inp_ptr, size_t inp_len,
    double *out_ptr, size_t out_len);

#ifdef __cplusplus
}
#endif

#endif /* PAINTERENGINE_RATTLE_H */
