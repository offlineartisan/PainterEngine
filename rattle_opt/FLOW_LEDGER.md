# Flow Ledger: `matrixcascade/PainterEngine` (`PX_exp` / `PX_tanh` / `PX_sigmoid`)

## 0. Upstream Rules & Metadata (`rattlecage-pr` §1)

- **Repository:** `matrixcascade/PainterEngine` (base branch `master`, audited commit `6428218`)
- **Effective License:** MIT (`LICENSE` at repo root; no conflicting headers in `core/PX_Typedef.c`, `core/PX_Typedef.h`, `core/PX_ANN.c`, `core/PX_BaseGeo.c`, `core/PX_Piano.c`). `rattle-opt` has no copyleft restriction.
- **AI Policy:** None stated in `README.md` or `README(ENGLISH).md`.
- **Issue-First Rule:** None stated.
- **Base Branch & PR Template:** `master`; no PR template present.
- **Required Tests / Changelog / Hardware:** No upstream test suite or changelog requirement (`ENABLE_TESTING` unused; `depend/freeglut` submodule uninitialized). Standalone C verification suite required.
- **Open / Recent PRs on Target Files:** None on `core/PX_Typedef.c` (open PRs #133 `kernel/PX_Lexer.c`, #125 `kernel/PX_Object_Firework.c` & `runtime/PainterEngine_Application.c`; merged #143 touched `core/PX_Typedef.h` color macros only).

## 1. Step 1 — Baseline Oracle, Independent Reference & Build Verification

- **Host:** Linux `7.3.6-11-omarchy` x86-64, AMD Ryzen 9 7900X3D 12-Core Processor (AVX2, FMA, AVX-512)
- **Compilers:** GCC `16.2.1 20260810`, Clang `23.1.5`, Zig `0.17.1`, QEMU `qemu-aarch64 11.1.3`, Bazel `9.4.0`
- **Baseline 66/66 `core/*.c` Compile:**
  - GCC `-std=c11 -O2 -Icore`: **66/66 PASS**
  - Clang `-std=c11 -O2 -Icore`: **66/66 PASS** (pre-existing `-Wunused-value` warnings only in `PX_FSM.c` and `PX_Log.c`; 0 warnings in `PX_Typedef.c`)
- **Baseline Stack Usage (`gcc -O3 -std=c11 -Icore -fstack-usage -c core/PX_Typedef.c`):**
  - `PX_exp`: 8 B static
  - `PX_tanh`: 8 B static
  - `PX_sigmoid`: 8 B static
  - `__px_pow_dd`: 8 B static
  - `PX_scalbn`: 8 B static
- **Baseline Accuracy vs `libm` (unmodified `6428218`):**
  - 100,001-point sweep on `[-10, 10]`:
    - `PX_exp`: max error **5 ULP** (at `x = -9.898`)
    - `PX_tanh`: max error **3,690 ULP** (at `x = 0.0002`, cancellation in `ex - 1/ex`)
    - `PX_sigmoid`: max error **6 ULP** (at `x = -9.9332`)
  - Extreme / edge inputs:
    - `PX_exp(700.0)` = `1.0142320547349667e+304` vs `libm` `1.0142320547350045e+304` (**310 ULP**)
    - `PX_exp(709.78271289338397)` = `1.7976931348622053e+308` vs `libm` `1.7976931348622732e+308` (**340 ULP**)
    - `PX_tanh(1e-16)` = `0.0` vs `libm` `1e-16`; `PX_tanh(1e-8)` = `9.9999998837141391e-09` (**70,290,490 ULP**)
    - `PX_tanh(710.0)` = `-NaN` (overflow in `PX_exp(710)`); `PX_tanh(-710.0)` = `-NaN`; `PX_tanh(±Inf)` = `-NaN`
    - `PX_sigmoid(-710.0)` = `0.0` vs exact subnormal `4.4762862256751298e-309`

## 2. Step 2 & 3 — Rattle Proofs (`rattle_opt/base/`, `rattle_opt/opt/`, `rattle_opt/src/`)

_Pending execution — will be updated upon Bazel proof check, `dup_scan.py`, planted-bug check, `objdump -d`, and C FFI parity._

## 3. Step 4 — Native Backport (`perf/px-exp-tanh-sigmoid`) & Multi-Target Verification

_Pending execution._

## 4. Step 5 — Pinned CPU-0 Benchmarks & Complete Cost

_Pending execution._
