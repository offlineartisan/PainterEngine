# Flow Ledger: `matrixcascade/PainterEngine` (`PX_exp` / `PX_tanh` / `PX_sigmoid`)

## 0. Upstream Rules & Metadata (`rattlecage-pr` §1)

- **Repository:** `matrixcascade/PainterEngine` (base branch `master`, audited commit `6428218`)
- **Topic Branch:** `perf/px-exp-tanh-sigmoid` (`527f34b`, clean native C only, zero `rattle_opt/` leakage)
- **Effective License:** MIT (`LICENSE` at repo root; no conflicting headers in `core/PX_Typedef.c`, `core/PX_Typedef.h`, `core/PX_ANN.c`, `core/PX_BaseGeo.c`, `core/PX_Piano.c`). `rattle-opt` has no copyleft restriction.
- **AI Policy:** None stated in `README.md` or `README(ENGLISH).md`.
- **Issue-First Rule:** None stated.
- **Base Branch & PR Template:** `master`; no PR template present.
- **Required Tests / Changelog / Hardware:** No upstream test suite or changelog requirement (`ENABLE_TESTING` unused; `depend/freeglut` submodule uninitialized). Standalone C verification suite built and run.
- **Open / Recent PRs on Target Files:** None on `core/PX_Typedef.c` (open PRs #133 `kernel/PX_Lexer.c`, #125 `kernel/PX_Object_Firework.c` & `runtime/PainterEngine_Application.c`; merged #143 touched `core/PX_Typedef.h` color macros only).

## 1. Step 1 — Baseline Oracle, Independent Reference & Build Verification

- **Host:** Linux `7.3.6-11-omarchy` x86-64, AMD Ryzen 9 7900X3D 12-Core Processor (AVX2, FMA, AVX-512)
- **Compilers / Tools:** GCC `16.2.1 20260810`, Clang `23.1.5`, Zig `0.17.1`, QEMU `qemu-aarch64 11.1.3`, Bazel `8.4.2` (pinned via `.bazelversion`)
- **Baseline 66/66 `core/*.c` Compile:** GCC `-std=c11 -O2` (66/66 PASS), Clang `-std=c11 -O2` (66/66 PASS)
- **Baseline Stack Usage (`gcc -O3 -std=c11 -Icore -fstack-usage -c core/PX_Typedef.c`):**
  - `PX_exp`: 8 B static | `PX_tanh`: 8 B static | `PX_sigmoid`: 8 B static | `__px_pow_dd`: 8 B static | `PX_scalbn`: 8 B static
- **Baseline Accuracy Defects Observed vs `libm` and 60-digit `Decimal` (`6428218`):**
  - `PX_exp(x)` delegated to `__px_pow_dd(PX_e, x)`:
    - Linear ULP drift from rounded `PX_e`: up to **5 ULP** on `[-10, 10]`, **310 ULP** at `700.0`, **340 ULP** at `709.7827`, and returns `1e300` instead of `+Inf` at `1e300` (1.24e17 ULP).
    - Strict-aliasing UB via `*(1 + (px_int32*)&x)`.
  - `PX_tanh(x)` evaluated `(ex - 1/ex) / (ex + 1/ex)`:
    - Catastrophic cancellation near 0: **3,690 ULP** on `[-10, 10]`, **70,290,490 ULP** at `1e-8`, returns `0.0` at `1e-16`.
    - Overflows to **`-NaN`** for `|x| > 709.7827` and `±Inf` (causing `PX_ANNForward` to output `(-nan, -nan)` on large inputs).
  - `PX_sigmoid(x)` evaluated `1 / (1 + PX_exp(-x))`:
    - Inherits `PX_exp` drift (up to 6 ULP on `[-10, 10]`, 182 ULP at `-700`, `1e-300` at `-1e300`) and prematurely underflows to `0.0` on `[-745, -709.7827]` where true sigmoid is a non-zero subnormal.

## 2. Step 2 & 3 — Proved Rattle Kernels (`rattle_opt/`)

- **Reused Shared Proofs:** `@rattle_dsp_proofs//dsp_core` + `@rattle_dsp_proofs//math_f64` (`exp_f64_scalar`, `exp_f64_batch_scalar`, `exp_f64_batch_floor`, `tanh_f64_scalar`, `tanh_f64_batch_scalar`, `tanh_f64_batch_floor`).
- **Crates Proved (`#![total]`, `proved = True`, 0 axioms, 0 `dsp_core` duplicates):**
  - `//base:painterengine_base` (`px_exp_base`, `px_tanh_base`, `px_sigmoid_base`, `px_exp_batch_base`, `px_tanh_batch_base`, `px_sigmoid_batch_base`): **PASS** (`//base:painterengine_base_test`)
  - `//opt:painterengine_opt` (`px_exp_batch_opt`, `px_tanh_batch_opt`, `px_sigmoid_batch_opt` — 16-wide 4-lane `f64x4` AVX2+FMA, proved **0-ULP scalar == SIMD**): **PASS** (`//opt:painterengine_opt_test`)
  - `//:painterengine_bridge` + `//:libpainterengine_rattle.so`: **PASS**
- **Audits:**
  - `dup_scan.py --min 2 --extra rattle_opt`: **0 duplicates**
  - Axiom audit: **0 axioms**
  - `objdump -d libpainterengine_rattle.so`: **0 `ud2` traps** across all exported/inner kernels; `math_f64::exp_f64_batch_floor` (135 FMA, 571 `%ymm`), `math_f64::tanh_f64_batch_floor` (252 FMA, 1128 `%ymm`), `painterengine_rattle_sigmoid_batch_opt` (15 FMA, 156 `%ymm` + calls `exp_f64_batch_floor`).
  - **Rattle Planted-Bug Checks:**
    1. `base/src/lib.rt` `px_sigmoid_base` (`1.0_f64` -> `2.0_f64`): **REJECTED** by Rattle theorem checker.
    2. `opt/src/lib.rt` `sigmoid_post_f64x4` (`one_v + e` -> `one_v - e`): **REJECTED** by Rattle theorem checker.
  - **Direct C FFI Parity (`libpainterengine_rattle.so`, 100,072 points + 11 tail lengths `0..25`):**
    - `rattle-base` vs `rattle-opt`: **0 ULP** (`exp=0`, `tanh=0`, `sigmoid=0`).
    - Scalar FFI vs Batch FFI: **0 ULP**.

## 3. Step 4 — Optimization Triage & Native Backport (`perf/px-exp-tanh-sigmoid`, `527f34b`)

### Bucket Triage
- **Bucket A (Backported to `core/PX_Typedef.c`, zero `<math.h>`, zero UB, freestanding C11):**
  - `PX_exp`: Cody-Waite range reduction (`neg_ln2_hi` 36-bit exact so `qf * neg_ln2_hi` is exact without FMA for `|qf| <= 1076 < 2^11`) + degree-13 Estrin Taylor polynomial for `expm1(r)` + single/split power-of-2 scaling via `memcpy` (hosted) / C11 `union` (freestanding) bit-casts.
  - `PX_tanh`: sign-symmetric magnitude split — saturation to `±1.0` for `|x| >= 20`, degree-25 odd Remez Estrin polynomial for `|x| < 0.5625` (eliminating cancellation), and `1 - 2 / (y*scale + (scale + 1))` via Cody-Waite `expm1` for `0.5625 <= |x| < 20`.
  - `PX_sigmoid`: overflow-safe `num / (1 + e)` using `e = PX_exp(-|x|)` (`num = e` for `x < 0`, `1.0` for `x >= 0`).
- **Bucket B (Rattle-only, kept on `rattle-opt`):**
  - 16-wide explicit AVX2+FMA `f64x4` batch slice API (`exp_f64_batch_floor`, `tanh_f64_batch_floor`, `px_sigmoid_batch_opt`) and formal `x86-model` refinement proofs. (PainterEngine exposes scalar `px_double PX_exp(px_double)` APIs.)

### Multi-Target Verification Matrix

| Target / Check | Method / Flags | Status | Result |
|---|---|---|---|
| x86-64 Linux GCC 16.2.1 (`66/66 core/*.c`) | `-std=c11 -O2` and `-O3 -fno-math-errno -Wall -Wextra` | **Run (compile)** | 66/66 PASS; 0 warnings in new helpers |
| x86-64 Linux Clang 23.1.5 (`66/66 core/*.c`) | `-std=c11 -O2` and `-O3 -fno-math-errno -Wall -Wextra` | **Run (compile)** | 66/66 PASS; 0 warnings in new helpers |
| Freestanding zero-`-lm` build & link | `gcc -ffreestanding -U__linux__ -fno-math-errno`; link without `-lm` | **Run** | PASS; 0 `<math.h>` symbols in `nm -u` |
| Direct C FFI parity (`100,072` pts) | GCC/Clang `-O3 -ffp-contract=off` vs `libpainterengine_rattle.so` | **Run** | PASS (`max_ulp`: `exp=1, tanh=2, sigmoid=2` vs FMA Rattle; **0 ULP** with `clang -O3 -mfma`) |
| Accuracy vs glibc `libm` (`100,072` pts) | GCC/Clang `-O3 -ffp-contract=off` & `-mfma` | **Run** | PASS (`max_ulp`: `exp=1, tanh=1, sigmoid=2`; 0 monotonicity / 0 range / 0 odd-symmetry violations) |
| Two-reference vs 60-digit `Decimal` (`5,040` pts) | Unmodified `6428218` vs `527f34b` vs 60-digit `Decimal` | **Run** | PASS (`PX_exp`: max 1 ULP, 3,960 closer / 63 farther; `PX_tanh`: max 1 ULP, 1,651 closer / 60 farther; `PX_sigmoid`: max 2 ULP, 2,049 closer / 119 farther) |
| ASan + UBSan | GCC & Clang `-O2 -g -fsanitize=address,undefined -fno-sanitize-recover=all` | **Run** | PASS (0 errors across 100,072 pts + `PX_ANNForward`/`PX_ANNTrain`) |
| Native Planted-Bug Check | 13 mutations covering every guard, threshold, sign, constant | **Run** | **13/13 caught** (`exp_nan_guard`, `exp_overflow_guard`, `exp_underflow_guard`, `exp_cw_lo_term`, `exp_split_scale`, `expm1_poly_c0`, `tanh_nan_guard`, `tanh_sat_guard`, `tanh_small_thresh`, `tanh_small_poly_p0`, `tanh_sign_restore`, `sigmoid_neg_branch`, `sigmoid_abs_neg`) |
| ARM64 (`aarch64-linux-musl`) `-ffp-contract=off` | `zig cc -O3` + `qemu-aarch64-static` (`100,072` pts) | **Run** | PASS (**0 diffs / 0 ULP** vs x86-64 `-ffp-contract=off`; no ARM speed claims) |
| ARM64 (`aarch64-linux-musl`) default FP contraction | `zig cc -O3` + `qemu-aarch64-static` (`100,072` pts) | **Run** | PASS (`max_ulp` vs x86-64 noc: `e=1, t=2, s=2`; vs musl libm: `e=1, t=2, s=2` where musl `tanh(-0.7158)` is +1 ULP and `PX_tanh` is -1 ULP from exact) |
| WebAssembly (`wasm32-wasi`) | `zig cc -target wasm32-wasi -O3 -std=c11 -c core/PX_Typedef.c` | **Compiled only** | PASS |
| ARM Cortex-M0 (`thumb-freestanding-eabi`) | `zig cc -mcpu=cortex_m0 -Os -ffreestanding -c core/PX_Typedef.c` | **Compiled only** | PASS (standard soft-FP `__aeabi_*` helpers only, zero `<math.h>`) |
| macOS / Windows / UEFI / FPGA-GPU | Host hardware unavailable | **Not tested** | Covered by portable C11 + AArch64/freestanding checks |

### Two-Reference Worst Individual Cases (5,040 pts vs 60-digit `Decimal`)

| Function | Worst Candidate Error | Largest Compatibility Diff vs Upstream |
|---|---|---|
| `PX_exp` | `x = 1`: up=`2.7182818284590451` (0 ULP), cand=`2.7182818284590455` (1 ULP), exact=`2.7182818284590451` | `x = 1e300`: up=`1e300`, cand=`inf`, exact=`inf` (upstream returned `huge=1e300` instead of `inf`) |
| `PX_tanh` | `x = 0.5625`: up=`0.50982997373525651` (1 ULP), cand=`0.50982997373525651` (1 ULP), exact=`0.50982997373525663` | `x = 710`: up=`-nan`, cand=`1`, exact=`1` (upstream overflowed `exp(710)` to `inf/inf = NaN`) |
| `PX_sigmoid` | `x = -24.525`: up=`2.2332010908249061e-11` (9 ULP), cand=`2.2332010908249039e-11` (2 ULP), exact=`2.2332010908249032e-11` | `x = -1e300`: up=`1e-300`, cand=`0`, exact=`0` |

## 4. Step 5 — Pinned CPU-0 Multi-Arm Benchmarks & Complete Cost

- **Machine:** Linux `7.3.6-11-omarchy` x86-64, AMD Ryzen 9 7900X3D 12-Core Processor, pinned to CPU 0 (`taskset -c 0`).
- **Protocol:** Median of 25 rounds after warm-up, `N = 16,384` elements (`varied` uniform in `[-10, 10]`, `repeated` 16-entry cycle), plus end-to-end `PX_ANNTrain` (16→64 tanh→32 sigmoid→8 sigmoid, 200 training steps).

### Scalar & End-to-End `PX_ANN` Speedups (Native C vs Shipped Upstream)

| Compiler / Flags | Workload | `upstream` | `native` (`527f34b`) | Speedup |
|---|---|---:|---:|---:|
| GCC 16.2.1 `-std=c11 -O2 -fno-fast-math` (default) | `PX_exp` varied (ns/elem) | 35.88 | **4.01** | **8.95x** |
| GCC 16.2.1 `-std=c11 -O2 -fno-fast-math` (default) | `PX_tanh` varied (ns/elem) | 38.21 | **6.44** | **5.93x** |
| GCC 16.2.1 `-std=c11 -O2 -fno-fast-math` (default) | `PX_sigmoid` varied (ns/elem) | 38.20 | **6.01** | **6.36x** |
| GCC 16.2.1 `-std=c11 -O2 -fno-fast-math` (default) | `PX_exp` repeated (ns/elem) | 24.55 | **6.57** | **3.74x** |
| GCC 16.2.1 `-std=c11 -O2 -fno-fast-math` (default) | `PX_tanh` repeated (ns/elem) | 27.51 | **5.46** | **5.04x** |
| GCC 16.2.1 `-std=c11 -O2 -fno-fast-math` (default) | `PX_sigmoid` repeated (ns/elem) | 27.15 | **6.01** | **4.52x** |
| GCC 16.2.1 `-std=c11 -O2 -fno-fast-math` (default) | `PX_ANNTrain` 200 steps (µs) | 3046.21 | **1314.78** | **2.32x** |
| GCC 16.2.1 `-std=c11 -O3 -fno-fast-math` | `PX_exp` varied (ns/elem) | 42.43 | **4.06** | **10.45x** |
| GCC 16.2.1 `-std=c11 -O3 -fno-fast-math` | `PX_tanh` varied (ns/elem) | 39.31 | **6.40** | **6.14x** |
| GCC 16.2.1 `-std=c11 -O3 -fno-fast-math` | `PX_sigmoid` varied (ns/elem) | 37.50 | **5.87** | **6.39x** |
| GCC 16.2.1 `-std=c11 -O3 -fno-fast-math` | `PX_exp` repeated (ns/elem) | 31.36 | **4.05** | **7.74x** |
| GCC 16.2.1 `-std=c11 -O3 -fno-fast-math` | `PX_tanh` repeated (ns/elem) | 35.80 | **5.31** | **6.74x** |
| GCC 16.2.1 `-std=c11 -O3 -fno-fast-math` | `PX_sigmoid` repeated (ns/elem) | 34.18 | **5.87** | **5.82x** |
| GCC 16.2.1 `-std=c11 -O3 -fno-fast-math` | `PX_ANNTrain` 200 steps (µs) | 2760.41 | **1041.36** | **2.65x** |
| Clang 23.1.5 `-std=c11 -O2 -fno-fast-math` | `PX_exp` varied (ns/elem) | 28.88 | **5.88** | **4.91x** |
| Clang 23.1.5 `-std=c11 -O2 -fno-fast-math` | `PX_tanh` varied (ns/elem) | 37.72 | **7.70** | **4.90x** |
| Clang 23.1.5 `-std=c11 -O2 -fno-fast-math` | `PX_sigmoid` varied (ns/elem) | 38.56 | **7.66** | **5.03x** |
| Clang 23.1.5 `-std=c11 -O2 -fno-fast-math` | `PX_ANNTrain` 200 steps (µs) | 4219.81 | **1828.35** | **2.31x** |
| Clang 23.1.5 `-std=c11 -O3 -fno-fast-math` | `PX_exp` varied (ns/elem) | 37.96 | **6.71** | **5.66x** |
| Clang 23.1.5 `-std=c11 -O3 -fno-fast-math` | `PX_tanh` varied (ns/elem) | 40.75 | **7.82** | **5.21x** |
| Clang 23.1.5 `-std=c11 -O3 -fno-fast-math` | `PX_sigmoid` varied (ns/elem) | 39.19 | **7.78** | **5.04x** |
| Clang 23.1.5 `-std=c11 -O3 -fno-fast-math` | `PX_ANNTrain` 200 steps (µs) | 3899.44 | **1524.61** | **2.56x** |

### Rattle FFI Batch Reference Ceiling (`libpainterengine_rattle.so`, x86-64 Linux, varied `N = 16,384`)

| Arm | `exp` (ns/elem) | `tanh` (ns/elem) | `sigmoid` (ns/elem) |
|---|---:|---:|---:|
| `rattle-base-ffi` (batch scalar) | 1.15 | 1.97 | 1.60 |
| `rattle-opt-ffi` (batch AVX2+FMA `f64x4`) | **0.79** | **1.75** | **1.27** |

Gap attribution: `rattle-opt-ffi` operates on contiguous 16-wide `f64x4` AVX2+FMA slices with one FFI call per 16,384 elements, whereas PainterEngine's public C API is scalar per-element (`px_double PX_exp(px_double)`).

### Complete Cost (`gcc -std=c11 -O3 -ffunction-sections -fdata-sections -Wl,--gc-sections -fno-math-errno`)

| Metric | Upstream (`6428218`) | Candidate (`527f34b`) | Delta |
|---|---:|---:|---:|
| Minimal linked `.text` calling `PX_exp`, `PX_tanh`, `PX_sigmoid` | 6,556 B | **5,127 B** | **-1,429 B (-21.8%)** |
| Minimal linked `data` / `bss` | 512 B / 16 B | 512 B / 16 B | 0 B |
| New runtime helpers (`nm` diff) | `__px_pow_dd`, `PX_scalbn`, `PX_sqrtd` | `PX_exp.part.0` only | **-3 helpers, 0 libm** |
| Stack frame (`-fstack-usage`) `PX_exp` / `PX_tanh` / `PX_sigmoid` | 8 B / 8 B / 8 B | **8 B / 8 B / 8 B** | **0 B** |
| Maintenance (LoC diff in `core/PX_Typedef.c`) | — | +150 / -8 (+142 net) | 0 new headers, 0 new options |
