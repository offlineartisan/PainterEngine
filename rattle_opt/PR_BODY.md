> **AI disclosure:** AI agents wrote this patch, its tests and this description, working under my direction.

Callers of `PX_exp`, `PX_tanh`, and `PX_sigmoid` get 4.9x to 10.5x faster transcendental math and 2.3x to 2.7x faster `PX_ANNTrain`, while keeping `core/PX_Typedef.c` freestanding with zero `<math.h>` dependency. The new implementations also cut error to at most 1 ULP for `PX_exp` and `PX_tanh` (2 ULP for `PX_sigmoid`) and stop `PX_tanh` from returning `NaN` for `|x| > 709.78`.

## What users get

Benchmarks ran on Linux x86-64 (AMD Ryzen 9 7900X3D, pinned to CPU 0 via `taskset -c 0`, median of 25 rounds after warm-up). Each kernel ran on `N = 16,384` inputs in `[-10, 10]` (varied) and a 16-value cycle (repeated). `PX_ANNTrain` ran 200 training steps on a `16 -> 64 tanh -> 32 sigmoid -> 8 sigmoid` network:

| Build (default freestanding `core/PX_Typedef.c`) | Workload | Before | After | Speedup |
|---|---|---:|---:|---:|
| GCC 16.2.1 `-std=c11 -O2 -fno-fast-math` | `PX_exp` varied (ns/elem) | 35.88 | 4.01 | 8.95x |
| GCC 16.2.1 `-std=c11 -O2 -fno-fast-math` | `PX_tanh` varied (ns/elem) | 38.21 | 6.44 | 5.93x |
| GCC 16.2.1 `-std=c11 -O2 -fno-fast-math` | `PX_sigmoid` varied (ns/elem) | 38.20 | 6.01 | 6.36x |
| GCC 16.2.1 `-std=c11 -O2 -fno-fast-math` | `PX_exp` repeated (ns/elem) | 24.55 | 6.57 | 3.74x |
| GCC 16.2.1 `-std=c11 -O2 -fno-fast-math` | `PX_tanh` repeated (ns/elem) | 27.51 | 5.46 | 5.04x |
| GCC 16.2.1 `-std=c11 -O2 -fno-fast-math` | `PX_sigmoid` repeated (ns/elem) | 27.15 | 6.01 | 4.52x |
| GCC 16.2.1 `-std=c11 -O2 -fno-fast-math` | `PX_ANNTrain` 200 steps (us) | 3046.21 | 1314.78 | 2.32x |
| GCC 16.2.1 `-std=c11 -O3 -fno-fast-math` | `PX_exp` varied (ns/elem) | 42.43 | 4.06 | 10.45x |
| GCC 16.2.1 `-std=c11 -O3 -fno-fast-math` | `PX_tanh` varied (ns/elem) | 39.31 | 6.40 | 6.14x |
| GCC 16.2.1 `-std=c11 -O3 -fno-fast-math` | `PX_sigmoid` varied (ns/elem) | 37.50 | 5.87 | 6.39x |
| GCC 16.2.1 `-std=c11 -O3 -fno-fast-math` | `PX_ANNTrain` 200 steps (us) | 2760.41 | 1041.36 | 2.65x |
| Clang 23.1.5 `-std=c11 -O2 -fno-fast-math` | `PX_exp` varied (ns/elem) | 28.88 | 5.88 | 4.91x |
| Clang 23.1.5 `-std=c11 -O2 -fno-fast-math` | `PX_tanh` varied (ns/elem) | 37.72 | 7.70 | 4.90x |
| Clang 23.1.5 `-std=c11 -O2 -fno-fast-math` | `PX_sigmoid` varied (ns/elem) | 38.56 | 7.66 | 5.03x |
| Clang 23.1.5 `-std=c11 -O2 -fno-fast-math` | `PX_ANNTrain` 200 steps (us) | 4219.81 | 1828.35 | 2.31x |
| Clang 23.1.5 `-std=c11 -O3 -fno-fast-math` | `PX_exp` varied (ns/elem) | 37.96 | 6.71 | 5.66x |
| Clang 23.1.5 `-std=c11 -O3 -fno-fast-math` | `PX_tanh` varied (ns/elem) | 40.75 | 7.82 | 5.21x |
| Clang 23.1.5 `-std=c11 -O3 -fno-fast-math` | `PX_sigmoid` varied (ns/elem) | 39.19 | 7.78 | 5.04x |
| Clang 23.1.5 `-std=c11 -O3 -fno-fast-math` | `PX_ANNTrain` 200 steps (us) | 3899.44 | 1524.61 | 2.56x |

Code that does not call `PX_exp`, `PX_tanh`, or `PX_sigmoid` sees no change.

Complete cost (`gcc -std=c11 -O3 -ffunction-sections -fdata-sections -Wl,--gc-sections -fno-math-errno` on a minimal program calling `PX_exp`, `PX_tanh`, and `PX_sigmoid`):
- Linked `.text`: 6,556 bytes before -> 5,127 bytes after (-1,429 bytes, -21.8%).
- Runtime helpers (`nm`): drops `__px_pow_dd`, `PX_scalbn`, and `PX_sqrtd` from this call graph. Adds zero `<math.h>` or libc helpers.
- Stack usage (`gcc -O3 -fstack-usage`): 8 bytes static for `PX_exp`, `PX_tanh`, and `PX_sigmoid` (unchanged from 8 bytes before).
- Code delta: +150 / -8 lines in `core/PX_Typedef.c`, with zero new headers or build options.

## What changed

- `core/PX_Typedef.c`:
  - Added strict-aliasing-safe bit-cast helpers (`__px_double_to_bits`, `__px_bits_to_double`). They use `memcpy` when `PX_HAS_LIBC` is defined and a C11 `union` in freestanding builds.
  - Added `__px_expm1_estrin12` for `exp(r) - 1` on `|r| <= ln(2)/2` (degree-13 Taylor Estrin polynomial, remainder `< 3.9e-18`).
  - Replaced `PX_exp`'s call to `__px_pow_dd(PX_e, x)` with Cody-Waite range reduction, `__px_expm1_estrin12`, and single/split power-of-2 scaling. `neg_ln2_hi` keeps 36 significant bits so `qf * neg_ln2_hi` is exact for `|qf| <= 1076` without FMA. `__px_pow_dd` stays untouched for `PX_pow`.
  - Replaced `PX_tanh`'s `(ex - 1/ex) / (ex + 1/ex)` with a sign-symmetric path. It saturates to `+-1.0` for `|x| >= 20`, uses a degree-25 odd Remez Estrin polynomial for `|x| < 0.5625`, and evaluates `1 - 2 / (expm1(r) * 2^q + 2^q + 1)` on `[0.5625, 20)`.
  - Updated `PX_sigmoid` to call `PX_exp(-|x|)` (`1 / (1 + e)` for `x >= 0`, `e / (1 + e)` for `x < 0`). This prevents overflow in `PX_exp` and preserves subnormal outputs on `[-745, -709.78]`.
- Reached by: `core/PX_ANN.c` (`PX_ANNForward`, `PX_ANNBackward`, `PX_ANNTrain`), `core/PX_BaseGeo.c` (Gaussian brush falloff), `core/PX_Piano.c` (piano synthesis), and `core/PX_Typedef.c` (`PX_complexSin`, `__px_pow_f`, `PX_Bessel`).

## Testing

> **Parity scope:** "bit-exact", "0 ULP", "0 LSB" and similar wording here means our tests found no differences on Linux x86-64 and QEMU AArch64, with the compilers and flags we used. We have not tested other architectures.

- **x86-64 Linux (run):**
  - Compiled all 66/66 `core/*.c` files with GCC 16.2.1 and Clang 23.1.5 at `-std=c11 -O2` and `-O3 -fno-math-errno -Wall -Wextra` (zero warnings in new code). Compiled `core/PX_Typedef.c` with `-ffreestanding -U__linux__` and linked a standalone caller without `-lm`.
  - Ran a 100,072-point sweep across `[-1, 1]`, `[-25, 25]`, `[-745, 709.78]`, and special values (`+-0`, subnormals, thresholds, `+-709.78`, `+-710`, `+-746`, `+-1000`, `+-5000`, `+-1e300`, `+-Inf`, `NaN`) plus a `PX_ANN` training/inference check. GCC and Clang passed under `-O3 -ffp-contract=off`, `-O3 -mfma`, and `-O2 -fsanitize=address,undefined -fno-sanitize-recover=all` with zero monotonicity, range, odd-symmetry, or sanitizer errors.
  - Compared against unmodified upstream and a 60-digit Python `decimal.Decimal` reference over 5,040 points:
    - `PX_exp`: max error dropped from 340 ULP in the normal range (`1e300` instead of `inf` at `x = 1e300`) to 1 ULP (worst: `x = 1`, upstream `2.7182818284590451`, new `2.7182818284590455`, exact `2.7182818284590451`). Of 4,040 differing outputs, 3,960 moved closer to exact, 63 farther (by at most 1 ULP), and 17 tied.
    - `PX_tanh`: max error dropped from 3,690+ ULP near zero (`-nan` for `|x| > 709.78` and `+-Inf`) to 1 ULP (worst: `x = 0.5625`, upstream `0.50982997373525651`, new `0.50982997373525651`, exact `0.50982997373525663`). Of 1,734 differing outputs, 1,651 moved closer to exact, 60 farther (by at most 1 ULP), and 23 tied. Behavior change: `PX_tanh` now returns `+-1.0` instead of `NaN` for `|x| > 709.78` and `+-Inf`, and preserves `-0.0`.
    - `PX_sigmoid`: max error dropped from 182 ULP at `-700` (`1e-300` at `-1e300`) to 2 ULP (worst: `x = -24.525`, upstream `2.2332010908249061e-11` [9 ULP], new `2.2332010908249039e-11` [2 ULP], exact `2.2332010908249032e-11`). Of 2,215 differing outputs, 2,049 moved closer to exact, 119 farther (by at most 2 ULP), and 47 tied.
  - Planted-bug check: 13 targeted mutations across every guard, range threshold, Cody-Waite term, scaling split, polynomial coefficient, and sign restoration all failed the test harness.
- **AArch64 Linux (`aarch64-linux-musl`, run under `qemu-aarch64-static`):**
  - Built with `zig cc -target aarch64-linux-musl -O3 -std=c11 -fno-fast-math` under both default FP contraction and `-ffp-contract=off`. With `-ffp-contract=off`, all 100,072 outputs matched x86-64 with 0 ULP difference. With default contraction, errors stayed within 1 ULP for `PX_exp`, 1 ULP vs exact (2 ULP vs musl `tanh`) for `PX_tanh`, and 2 ULP for `PX_sigmoid`. No ARM speed claims are made from emulation.
- **WebAssembly (`wasm32-wasi`, compiled only):** `zig cc -target wasm32-wasi -O3 -std=c11 -fno-fast-math -Icore -c core/PX_Typedef.c` passed.
- **ARM Cortex-M0 (`thumb-freestanding-eabi`, compiled only):** `zig cc -target thumb-freestanding-eabi -mcpu=cortex_m0 -Os -std=c11 -ffreestanding -Icore -c core/PX_Typedef.c` passed with only standard soft-FP `__aeabi_*` helpers and zero `<math.h>` symbols.
- **macOS, Windows, UEFI, FPGA-GPU:** not tested on host hardware.

## Proof

> **Proof scope:** the proofs cover our separate Rattle kernels, not this patch.

Our separate x86-64 Linux Rattle crates (`painterengine_base` and `painterengine_opt`, reusing `@rattle_dsp_proofs//math_f64`) prove totality (`#![total]`, 0 axioms) and exact 0-ULP scalar-vs-AVX2+FMA `f64x4` equivalence for `exp`, `tanh`, and `sigmoid`. The Rattle proofs live on our local `rattle-opt` branch (not yet published to a remote). They check cleanly with `bazel test @rattle_dsp_proofs//dsp_core:dsp_core_test @rattle_dsp_proofs//math_f64:math_f64_test //base/... //opt/...`.
