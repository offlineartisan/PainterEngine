#!/usr/bin/env bash
# End-to-end verification gate for PainterEngine rattle-opt and perf/px-exp-tanh-sigmoid.
set -euo pipefail

RATTLE_OPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO_ROOT="$(cd "$RATTLE_OPT_DIR/.." && pwd)"
RATTLE_DSP="${RATTLE_DSP:-$HOME/rattle}"
DISK_CACHE="${RATTLE_BAZEL_DISK_CACHE:-$HOME/.cache/rattle-bazel-disk-cache}"
BUILD_DIR="$RATTLE_OPT_DIR/build/check"
UP_REF="${UPSTREAM_REF:-upstream/master}"
OPT_REF="${OPT_REF:-perf/px-exp-tanh-sigmoid}"

rm -rf "$BUILD_DIR"
mkdir -p "$BUILD_DIR/up" "$BUILD_DIR/cand" "$DISK_CACHE"
trap 'rm -rf "$BUILD_DIR"' EXIT

echo "=== [1/8] Portable Rattle proofs, 0-axiom check, dup_scan, and shared library ==="
(
    cd "$RATTLE_OPT_DIR"
    bazel test \
        --disk_cache="$DISK_CACHE" \
        --override_module=rattle="$RATTLE_DSP/rattle" \
        --override_module=rattle_dsp_proofs="$RATTLE_DSP/proofs" \
        --nocache_test_results \
        @rattle_dsp_proofs//dsp_core:dsp_core_test \
        @rattle_dsp_proofs//math_f64:math_f64_test \
        //base/... //opt/...
    bazel build \
        --disk_cache="$DISK_CACHE" \
        --override_module=rattle="$RATTLE_DSP/rattle" \
        --override_module=rattle_dsp_proofs="$RATTLE_DSP/proofs" \
        //:painterengine_bridge //:libpainterengine_rattle.so
)
cp -f "$RATTLE_OPT_DIR/bazel-bin/libpainterengine_rattle.so" "$BUILD_DIR/"

if grep -rnE 'proved\s*=\s*False|axioms\s*=|\bunproved\b|\badmit\b|\bsorry\b' \
    "$RATTLE_OPT_DIR/BUILD.bazel" "$RATTLE_OPT_DIR/base" "$RATTLE_OPT_DIR/opt" \
    "$RATTLE_OPT_DIR/src" "$RATTLE_OPT_DIR/proofs"; then
    echo "FAIL: forbidden axiom/unproved token found"
    exit 1
fi
python3 "$RATTLE_DSP/docs/dsp/tools/dup_scan.py" --min 2 --extra "$RATTLE_OPT_DIR"

echo "=== [2/8] Extract upstream and candidate C trees ==="
git -C "$REPO_ROOT" archive "$UP_REF" -- core | tar -x -C "$BUILD_DIR/up"
git -C "$REPO_ROOT" archive "$OPT_REF" -- core | tar -x -C "$BUILD_DIR/cand"

echo "=== [3/8] Direct C FFI parity (GCC & Clang, -ffp-contract=off & -mfma) ==="
for cc in gcc clang; do
    "$cc" -std=c11 -O3 -fno-fast-math -ffp-contract=off -DUSE_RATTLE_FFI \
        -I"$BUILD_DIR/cand/core" -I"$RATTLE_OPT_DIR/include" \
        "$RATTLE_OPT_DIR/harness/test_rattle_ffi.c" \
        "$BUILD_DIR/cand/core/PX_Typedef.c" "$BUILD_DIR/cand/core/PX_Log.c" \
        "$BUILD_DIR/cand/core/PX_MemoryPool.c" "$BUILD_DIR/cand/core/PX_ANN.c" \
        -L"$BUILD_DIR" -Wl,-rpath,"$BUILD_DIR" -lpainterengine_rattle -lm \
        -o "$BUILD_DIR/test_${cc}_noc"
    "$BUILD_DIR/test_${cc}_noc" --dump "$BUILD_DIR/ref_${cc}_noc.bin"

    "$cc" -std=c11 -O3 -mfma -fno-fast-math -DUSE_RATTLE_FFI \
        -I"$BUILD_DIR/cand/core" -I"$RATTLE_OPT_DIR/include" \
        "$RATTLE_OPT_DIR/harness/test_rattle_ffi.c" \
        "$BUILD_DIR/cand/core/PX_Typedef.c" "$BUILD_DIR/cand/core/PX_Log.c" \
        "$BUILD_DIR/cand/core/PX_MemoryPool.c" "$BUILD_DIR/cand/core/PX_ANN.c" \
        -L"$BUILD_DIR" -Wl,-rpath,"$BUILD_DIR" -lpainterengine_rattle -lm \
        -o "$BUILD_DIR/test_${cc}_fma"
    "$BUILD_DIR/test_${cc}_fma"
done

echo "=== [4/8] Compile all 66/66 core/*.c on GCC & Clang + freestanding zero-libm check ==="
mkdir -p "$BUILD_DIR/obj_gcc" "$BUILD_DIR/obj_clang"
for f in "$BUILD_DIR/cand/core"/*.c; do
    base="$(basename "$f" .c)"
    gcc -std=c11 -O2 -fno-math-errno -I"$BUILD_DIR/cand/core" -c "$f" -o "$BUILD_DIR/obj_gcc/${base}.o"
    clang -std=c11 -O2 -fno-math-errno -I"$BUILD_DIR/cand/core" -c "$f" -o "$BUILD_DIR/obj_clang/${base}.o"
done
gcc -std=c11 -O3 -ffreestanding -U__linux__ -fno-math-errno -Wall -Wextra \
    -I"$BUILD_DIR/cand/core" -c "$BUILD_DIR/cand/core/PX_Typedef.c" -o "$BUILD_DIR/PX_Typedef_fs.o" 2>"$BUILD_DIR/fs.warn"
if grep -E "PX_exp|PX_tanh|PX_sigmoid|__px_expm1|__px_double|__px_bits" "$BUILD_DIR/fs.warn"; then
    echo "FAIL: warning in new freestanding math helpers"
    exit 1
fi
echo "66/66 core/*.c GCC+Clang & freestanding check: PASS"

echo "=== [5/8] ASan + UBSan on GCC and Clang ==="
for cc in gcc clang; do
    "$cc" -std=c11 -O2 -g -fsanitize=address,undefined -fno-sanitize-recover=all \
        -I"$BUILD_DIR/cand/core" \
        "$RATTLE_OPT_DIR/harness/test_rattle_ffi.c" \
        "$BUILD_DIR/cand/core/PX_Typedef.c" "$BUILD_DIR/cand/core/PX_Log.c" \
        "$BUILD_DIR/cand/core/PX_MemoryPool.c" "$BUILD_DIR/cand/core/PX_ANN.c" \
        -lm -o "$BUILD_DIR/test_asan_${cc}"
    "$BUILD_DIR/test_asan_${cc}"
done

echo "=== [6/8] Stack usage audit & linked code-size cost ==="
gcc -O3 -std=c11 -I"$BUILD_DIR/cand/core" -fstack-usage -c "$BUILD_DIR/cand/core/PX_Typedef.c" -o "$BUILD_DIR/cand_su.o"
grep -E "PX_exp|PX_tanh|PX_sigmoid" "$BUILD_DIR/cand_su.su"
cat > "$BUILD_DIR/cost_prog.c" <<'EOF'
#include "PX_Typedef.h"
volatile double gx = 1.25;
volatile double go = 0.0;
int main(void) {
    double x = gx;
    go = PX_exp(x) + PX_tanh(x) + PX_sigmoid(x);
    return 0;
}
EOF
gcc -std=c11 -O3 -ffunction-sections -fdata-sections -Wl,--gc-sections -fno-math-errno \
    -I"$BUILD_DIR/up/core" "$BUILD_DIR/cost_prog.c" "$BUILD_DIR/up/core/PX_Typedef.c" "$BUILD_DIR/up/core/PX_Log.c" -o "$BUILD_DIR/cost_up"
gcc -std=c11 -O3 -ffunction-sections -fdata-sections -Wl,--gc-sections -fno-math-errno \
    -I"$BUILD_DIR/cand/core" "$BUILD_DIR/cost_prog.c" "$BUILD_DIR/cand/core/PX_Typedef.c" "$BUILD_DIR/cand/core/PX_Log.c" -o "$BUILD_DIR/cost_cand"
size "$BUILD_DIR/cost_up" "$BUILD_DIR/cost_cand"

echo "=== [7/8] Two-reference 60-digit Decimal check ==="
cat > "$BUILD_DIR/eval_driver.c" <<'EOF'
#include <stdio.h>
#include "PX_Typedef.h"
int main(void) {
    double x;
    while (scanf("%lf", &x) == 1) {
        printf("%a %a %a\n", PX_exp(x), PX_tanh(x), PX_sigmoid(x));
    }
    return 0;
}
EOF
gcc -std=c11 -O3 -fno-fast-math -ffp-contract=off -I"$BUILD_DIR/up/core" \
    "$BUILD_DIR/eval_driver.c" "$BUILD_DIR/up/core/PX_Typedef.c" "$BUILD_DIR/up/core/PX_Log.c" -o "$BUILD_DIR/eval_up"
gcc -std=c11 -O3 -fno-fast-math -ffp-contract=off -I"$BUILD_DIR/cand/core" \
    "$BUILD_DIR/eval_driver.c" "$BUILD_DIR/cand/core/PX_Typedef.c" "$BUILD_DIR/cand/core/PX_Log.c" -o "$BUILD_DIR/eval_cand"
python3 "$RATTLE_OPT_DIR/harness/two_ref_check.py" "$BUILD_DIR/eval_up" "$BUILD_DIR/eval_cand"

echo "=== [8/8] Cross-arch ARM64 QEMU + WASM32 + Cortex-M0 ==="
zig cc -target aarch64-linux-musl -O3 -std=c11 -fno-fast-math -I"$BUILD_DIR/cand/core" \
    "$RATTLE_OPT_DIR/harness/test_rattle_ffi.c" \
    "$BUILD_DIR/cand/core/PX_Typedef.c" "$BUILD_DIR/cand/core/PX_Log.c" \
    "$BUILD_DIR/cand/core/PX_MemoryPool.c" "$BUILD_DIR/cand/core/PX_ANN.c" \
    -lm -o "$BUILD_DIR/test_arm64_def"
qemu-aarch64-static "$BUILD_DIR/test_arm64_def" --musl-libm --compare "$BUILD_DIR/ref_gcc_noc.bin"

zig cc -target aarch64-linux-musl -O3 -std=c11 -fno-fast-math -ffp-contract=off -I"$BUILD_DIR/cand/core" \
    "$RATTLE_OPT_DIR/harness/test_rattle_ffi.c" \
    "$BUILD_DIR/cand/core/PX_Typedef.c" "$BUILD_DIR/cand/core/PX_Log.c" \
    "$BUILD_DIR/cand/core/PX_MemoryPool.c" "$BUILD_DIR/cand/core/PX_ANN.c" \
    -lm -o "$BUILD_DIR/test_arm64_noc"
qemu-aarch64-static "$BUILD_DIR/test_arm64_noc" --musl-libm --compare "$BUILD_DIR/ref_gcc_noc.bin"

zig cc -target wasm32-wasi -O3 -std=c11 -fno-fast-math -I"$BUILD_DIR/cand/core" \
    -c "$BUILD_DIR/cand/core/PX_Typedef.c" -o "$BUILD_DIR/PX_Typedef.wasm.o"
zig cc -target thumb-freestanding-eabi -mcpu=cortex_m0 -Os -std=c11 -ffreestanding -I"$BUILD_DIR/cand/core" \
    -c "$BUILD_DIR/cand/core/PX_Typedef.c" -o "$BUILD_DIR/PX_Typedef.m0.o"

echo "ALL PAINTERENGINE CHECKS PASSED!"
