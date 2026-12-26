#!/usr/bin/env bash
# Portable pinned CPU-0 multi-arm benchmark for PainterEngine PX_exp / PX_tanh / PX_sigmoid / PX_ANN.
# Compares unmodified upstream/master vs perf/px-exp-tanh-sigmoid vs proved Rattle FFI kernels.
set -euo pipefail

RATTLE_OPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO_ROOT="$(cd "$RATTLE_OPT_DIR/.." && pwd)"
RATTLE_DSP="${RATTLE_DSP:-$HOME/rattle}"
DISK_CACHE="${RATTLE_BAZEL_DISK_CACHE:-$HOME/.cache/rattle-bazel-disk-cache}"
BUILD_DIR="$RATTLE_OPT_DIR/build/bench"
UP_REF="${UPSTREAM_REF:-upstream/master}"
OPT_REF="${OPT_REF:-perf/px-exp-tanh-sigmoid}"

rm -rf "$BUILD_DIR"
mkdir -p "$BUILD_DIR/up" "$BUILD_DIR/cand" "$DISK_CACHE"

git -C "$REPO_ROOT" archive "$UP_REF" -- core | tar -x -C "$BUILD_DIR/up"
git -C "$REPO_ROOT" archive "$OPT_REF" -- core | tar -x -C "$BUILD_DIR/cand"

(
    cd "$RATTLE_OPT_DIR"
    bazel build \
        --disk_cache="$DISK_CACHE" \
        --override_module=rattle="$RATTLE_DSP/rattle" \
        --override_module=rattle_dsp_proofs="$RATTLE_DSP/proofs" \
        //:painterengine_bridge //:libpainterengine_rattle.so
)
cp -f "$RATTLE_OPT_DIR/bazel-bin/libpainterengine_rattle.so" "$BUILD_DIR/"

for cc in gcc clang; do
    for opt in -O2 -O3; do
        "$cc" -std=c11 "$opt" -fno-fast-math -I"$BUILD_DIR/up/core" \
            "$RATTLE_OPT_DIR/harness/bench_rattle_ffi.c" \
            "$BUILD_DIR/up/core/PX_Typedef.c" \
            "$BUILD_DIR/up/core/PX_Log.c" \
            "$BUILD_DIR/up/core/PX_MemoryPool.c" \
            "$BUILD_DIR/up/core/PX_ANN.c" \
            -lm -o "$BUILD_DIR/bench_up_${cc}_${opt#-}"

        extra_flags=()
        if [[ "$cc" == "gcc" && "$opt" == "-O3" ]]; then
            extra_flags=(-DUSE_RATTLE_FFI -I"$RATTLE_OPT_DIR/include" -L"$BUILD_DIR" -Wl,-rpath,"$BUILD_DIR" -lpainterengine_rattle)
        fi
        "$cc" -std=c11 "$opt" -fno-fast-math -I"$BUILD_DIR/cand/core" \
            "$RATTLE_OPT_DIR/harness/bench_rattle_ffi.c" \
            "$BUILD_DIR/cand/core/PX_Typedef.c" \
            "$BUILD_DIR/cand/core/PX_Log.c" \
            "$BUILD_DIR/cand/core/PX_MemoryPool.c" \
            "$BUILD_DIR/cand/core/PX_ANN.c" \
            "${extra_flags[@]}" -lm -o "$BUILD_DIR/bench_cand_${cc}_${opt#-}"
    done
done

echo "=== Pinned CPU-0 Multi-Arm Benchmark (25 rounds, N=16384) ==="
echo "CPU: $(lscpu | awk -F: '/Model name/{gsub(/^ +/,"",$2); print $2; exit}')"
echo "GCC: $(gcc --version | head -n1)"
echo "Clang: $(clang --version | head -n1)"
for cc in gcc clang; do
    for opt in O2 O3; do
        taskset -c 0 "$BUILD_DIR/bench_up_${cc}_${opt}" "upstream-${cc}-${opt}"
        taskset -c 0 "$BUILD_DIR/bench_cand_${cc}_${opt}" "native-${cc}-${opt}"
    done
done
