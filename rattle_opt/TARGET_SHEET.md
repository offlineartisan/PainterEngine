# Target Sheet: `matrixcascade/PainterEngine`

## 1. Repository & Upstream Policy

- **Upstream URL:** `https://github.com/matrixcascade/PainterEngine`
- **Fork URL:** `https://github.com/offlineartisan/PainterEngine`
- **Upstream Base Commit Audited:** `6428218` (`upstream/master`)
- **License Audit:**
  - Root `LICENSE`: **MIT License** (`Copyright (c) 2023 DBinary`).
  - Target source files (`core/PX_Typedef.c`, `core/PX_Typedef.h`, `core/PX_ANN.c`, `core/PX_ANN.h`, `core/PX_BaseGeo.c`, `core/PX_Piano.c`): no conflicting or copyleft per-file license headers; all governed by the root MIT license.
  - Optional copyleft build flags: none in `CMakeLists.txt` or `cmake/platform.cmake` (`depend/freeglut` is MIT/X11).
  - Copyleft boundary: **Permissive (MIT)** — cleanroom proofs and `rattle-opt` have no copyleft restriction.
- **PR Base Branch:** `master` (verified via `git branch -r` and recent merged PRs #143–#151).
- **Branch Naming:** Clean descriptive topic branch off `upstream/master` (e.g., `perf/px-exp-tanh-sigmoid`); Rattle proofs and harnesses isolated strictly on local branch `rattle-opt` under `rattle_opt/`.
- **AI Policy:** None stated in `README.md`, `README(ENGLISH).md`, or repository docs (no `CONTRIBUTING.md` or `.github/` templates exist). Per `rattlecage-pr`, include explicit AI disclosure in any PR body.
- **Issue-First Rule:** None stated.
- **Formatter / Linter:** No `.clang-format` or CI workflow configured in upstream. Match surrounding `core/PX_Typedef.c` C11 conventions: `px_double`, `px_int64`, `px_uint64`, `static` internal helpers prefixed `__px_`, tab indentation, zero libc `<math.h>` dependency.
- **Compiler Warning Gates:** `CMakeLists.txt` sets `CMAKE_C_STANDARD 11` (`-std=c11`) and `-Wall -Wextra` (MSVC `/W4`). Target zero warnings in `core/PX_Typedef.c` on GCC 16.2.1 and Clang 23.1.5 under `-std=c11 -O2/-O3 -Wall -Wextra`.
- **Test Suite Status:** Upstream ships no unit test suite (`ENABLE_TESTING` in `CMakeLists.txt` is unused, and `depend/freeglut` submodule uses an SSH URL and is uninitialized). All `66/66` `core/*.c` files compile standalone with `-std=c11 -O2 -Icore`. Verification uses a standalone C parity, accuracy, edge-case, `PX_ANN` integration, and benchmark harness linked against `core/PX_Typedef.c`, `core/PX_Log.c`, `core/PX_MemoryPool.c`, and `core/PX_ANN.c`.
- **Work in Flight (Open & Recently Merged PRs):**
  - Open PR #133: `kernel/PX_Lexer.c` (no overlap)
  - Open PR #125: `kernel/PX_Object_Firework.c`, `runtime/PainterEngine_Application.c` (no overlap)
  - Recently merged PR #151 (`core/PX_GPU.c`), #150 (`platform/.vscode/tasks.json`), #148 (`core/PX_3D.c`, `core/PX_BaseGeo.c`), #145 (`platform/macos/`), #144 (`platform/webassembly/`), #143 (`core/PX_Typedef.h` color format macro only, `platform/uefi/`).
  - **Conflict assessment:** Zero open or recent PRs touch `core/PX_Typedef.c` or `PX_exp` / `PX_tanh` / `PX_sigmoid`.

## 2. Intended Execution Environments & Build Matrix

PainterEngine is a self-contained cross-platform C11 graphics/DSP/UI/ANN engine whose `core/` layer is designed to work on desktop OSes, mobile, WebAssembly, UEFI, and bare-metal embedded targets without requiring `<math.h>`.

| Target / Preset | Hot-Path Backend | Compiler / Arch | Default FP Contraction | Stack Constraints | Verification Method |
|---|---|---|---|---|---|
| Linux x86-64 desktop (default) | Scalar C11 in `core/PX_Typedef.c` (zero `-lm`) | GCC 16.2.1 & Clang 23.1.5, x86-64 | GCC `-O2/-O3`: fast/off (`-mfma` off by default on baseline x86-64); Clang: on (with FMA if enabled) | Standard desktop stack | **Run** natively (66/66 compile, parity, ASan+UBSan, pinned CPU-0 bench) |
| Linux x86-64 freestanding (`-ffreestanding`) | Scalar C11 (`PX_HAS_LIBC` unset, union bit-cast) | GCC 16.2.1 & Clang 23.1.5, x86-64 | Same as above | Small / bare-metal stack | **Run** compile + freestanding object check (`nm -u` zero libc math helpers) |
| Linux ARM64 (`aarch64-linux-musl`) | Scalar C11 in `core/PX_Typedef.c` | `zig cc` (Clang/LLVM), AArch64 | Default ON (`fmadd`), also checked with `-ffp-contract=off` | Standard / embedded | **Run** correctness via `zig cc` + `qemu-aarch64-static` (no ARM speed claims) |
| WebAssembly (`wasm32-wasi`) | Scalar C11 in `core/PX_Typedef.c` | `zig cc -target wasm32-wasi -O3` | Clang default | Limited WASM stack | **Compiled only** (`-O3 -std=c11 -Wall -Wextra`) |
| Embedded ARM Cortex-M0 (`thumb-freestanding-eabi`) | Scalar C11 (`PX_HAS_LIBC` unset) | `zig cc -target thumb-freestanding-eabi -mcpu=cortex_m0 -Os -ffreestanding` | Soft-FP | Tight SRAM stack | **Compiled only** (inspect `nm -u` helper symbols) |
| macOS / Windows / Android / UEFI / FPGA-GPU | Scalar C11 in `core/PX_Typedef.c` | Apple Clang / MSVC / NDK / EDK2 / Xilinx | Platform default | UEFI / MCU small stack | **Not tested** on host hardware (covered by portable C11 + AArch64/freestanding checks) |

## 3. Configuration Options

`core/PX_Typedef.c` has only one preprocessor option affecting compilation of math helpers:

| Option | Default | Effect on Output | Effect on Speed or Memory | Upstream Tests |
|---|---|---|---|---|
| `PX_HAS_LIBC` | Defined (`1`) when `__STDC_HOSTED__ == 1` or `_MSC_VER`/`_WIN32`/`__linux__`/`__APPLE__`; undefined on bare-metal/UEFI `-ffreestanding` | Identical (`0 ULP` — selects `memcpy` vs C11 `union` bit-cast in `__px_double_to_bits` / `__px_bits_to_double`) | Both compile to a single register move (`vmovq`/`movq`/`fmov`) at `-O2`/`-O3` | Tested both hosted (default) and `-ffreestanding` |
| Optimization level (`-O2` / `-O3`) | Release `-O2` / `-O3` | Identical when `-ffp-contract=off`; `<= 1 ULP` under default contraction | Major impact on Estrin polynomial scheduling | Tested at both `-O2` and `-O3` on GCC and Clang |

No caches, memoization tables, rounding-mode flags, or SIMD dispatch macros exist in `core/PX_Typedef.c`.

## 4. Shipped-Build Impact Truth Table

Every PainterEngine target links `core/PX_Typedef.c` unconditionally; there is no external BLAS/LAPACK or `<math.h>` bypass for `PX_exp`, `PX_tanh`, or `PX_sigmoid`.

| Symbol (`core/PX_Typedef.c`) | Upstream Callers | Reached on Default Shipped Build? |
|---|---|---|
| `PX_exp` | `core/PX_BaseGeo.c:4017` (Gaussian brush/glow per pixel), `core/PX_Piano.c:431,432,435,578,579,585` (piano synthesis model), `core/PX_Typedef.c:3907` (`PX_complexSin`), `core/PX_Typedef.c:5005` (`__px_pow_f`), `core/PX_Typedef.c:6068,6083` (`PX_Bessel`), `PX_sigmoid` | **Yes** — all platforms |
| `PX_tanh` | `core/PX_ANN.c:122,161,261,292` (ANN forward & backward tanh activation) | **Yes** — all platforms |
| `PX_sigmoid` | `core/PX_ANN.c:125,164,258,289` (ANN forward & backward sigmoid activation) | **Yes** — all platforms |

Note: `__px_pow_dd` in `core/PX_Typedef.c` is still called by `PX_pow` (`core/PX_Typedef.c:5014`), so `__px_pow_dd` is retained untouched.

## 5. Numerical & Cross-Backend API Contract

- **Precision Regime:** **Regime C** (near/estimate transcendental binary64: `<= 1 ULP` for `PX_exp` and `PX_tanh`, `<= 1.5 ULP` for `PX_sigmoid`, monotonic, exact special values).
- **Two References:**
  1. **Previous implementation (compatibility):** Unmodified upstream `PX_exp`, `PX_tanh`, `PX_sigmoid` at `6428218`.
     - Known upstream accuracy/domain defects observed during Step 1 oracle probing:
       - `PX_exp(x)` calls `__px_pow_dd(PX_e, x)`. Because `PX_e` is rounded to binary64 (~0.27 ULP below exact $e$), errors grow linearly with $|x|$: up to **5 ULP** on $[-10, 10]$, **310 ULP** at $x = 700$, and **340 ULP** near $x = 709.7827$. Also contains strict-aliasing UB (`*(1 + (px_int32*)&x)`).
       - `PX_tanh(x)` evaluates `(ex - 1/ex) / (ex + 1/ex)`. Near zero, catastrophic cancellation produces **3,690 ULP** error on $[-10, 10]$, **70,290,490 ULP** at $10^{-8}$, and returns `0.0` at $10^{-16}$. For $|x| > 709.7827$ (and $\pm\infty$), `ex` overflows to $+\infty$ or underflows so `1/ex` overflows to $+\infty$, yielding **`-NaN`** instead of $\pm 1.0$.
       - `PX_sigmoid(x)` evaluates `1 / (1 + PX_exp(-x))`, which inherits `PX_exp`'s drift (up to 6 ULP on $[-10, 10]$, 182 ULP at $-700$) and underflows prematurely to `0.0` for $x \in [-745, -709.7827]$ where true $\sigma(x) \approx e^x$ is a non-zero subnormal.
  2. **Independent reference (accuracy):** glibc `libm` (`exp`, `tanh`, `1/(1+exp(-x))` / `exp(x)/(1+exp(x))`) cross-checked against 50-digit arbitrary-precision Python `decimal.Decimal` (`Decimal.exp()`).
- **Behavior Change Documentation:**
  - On normal ranges, outputs improve strictly toward the exact mathematical value (from up to 340 ULP for `PX_exp` and 3,690+ ULP for `PX_tanh` down to `<= 1 ULP`).
  - For $|x| \ge 20$, `PX_tanh(x)` saturates cleanly to $\pm 1.0$ (eliminating `-NaN` for $|x| > 709.7827$ and $\pm\infty$) and preserves `-0.0` and odd symmetry `PX_tanh(-x) == -PX_tanh(x)`.
  - For $x < 0$, `PX_sigmoid(x)` uses `ex / (1.0 + ex)` with `ex = PX_exp(x)` so `PX_exp` never receives a positive overflowing argument and subnormal outputs in $[-745, -709.7827]$ are preserved accurately.

## 6. Stack Frame Budget

Measured with `gcc -O3 -std=c11 -Icore -fstack-usage -c core/PX_Typedef.c` on unmodified upstream `6428218`:
- `PX_exp`: **8 bytes** (`static`)
- `PX_tanh`: **8 bytes** (`static`)
- `PX_sigmoid`: **8 bytes** (`static`)
- `__px_pow_dd`: **8 bytes** (`static`)
- `PX_scalbn`: **8 bytes** (`static`)

**Budget:** Hard fail if any touched function grows by `> 32 KB` (or `> 4 KB` for wrapper); target **`<= 64 bytes`** static stack per function so embedded/UEFI/WASM callers suffer zero stack bloat.

## 7. Role of Rattle on Each Target

- **x86-64 Linux (`rattle-opt` branch only):** Formally proved (`#![total]`, `proved = True`, 0 axioms, 0 `dsp_core` duplicates) Rattle crates consuming `@rattle_dsp_proofs//math_f64` (`exp_f64_scalar`, `tanh_f64_scalar`, `exp_f64_batch_floor`, `tanh_f64_batch_floor`) + `sigmoid_f64_scalar` / `sigmoid_f64_batch_opt`, compiled to `libpainterengine_rattle.so` and verified via direct C FFI parity and benchmark harnesses. Proves 0-ULP scalar-vs-AVX2+FMA `f64x4` equivalence for batch `exp` and `tanh`.
- **All shipped targets (`perf/px-exp-tanh-sigmoid` branch):** Portable, freestanding, zero-`<math.h>`, zero-UB C11 scalar implementation in `core/PX_Typedef.c` with zero Rattle coupling. Rattle proofs cover the x86-64 Linux Rattle kernels in `rattle_opt/` only — never the C backport.
