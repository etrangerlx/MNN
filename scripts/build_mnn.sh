#!/bin/bash
# Build MNN for the Qwen3.5-0.8B MTP speculative-decoding work (prompt.md tasks 1-3).
#
# Targets:
#   host              x86_64 Linux build: llm_demo / llm_bench (CPU MTP correctness + perf tests)
#   android-hexagon   arm64 Android build: libMNN.so / llm_demo / llm_bench + Hexagon DSP skeleton (v81)
#
# Usage:
#   ./build_mnn.sh host [BUILD_DIR]
#   ./build_mnn.sh android-hexagon [BUILD_DIR]
#
# Env overrides:
#   ANDROID_NDK     default /workspace/software/android-ndk-r26c
#   HEXAGON_SDK     default /workspace/software/Hexagon_SDK/6.6.0.0
#   DSP_ARCH        default v81 (Snapdragon 8397 HVX)
#   BUILD_TYPE      default Release
set -euo pipefail

MNN_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TARGET="${1:-host}"
JOBS="$(nproc)"
NDK="${ANDROID_NDK:-/workspace/software/android-ndk-r26c}"
HEXAGON_SDK="${HEXAGON_SDK:-/workspace/software/Hexagon_SDK/6.6.0.0}"
DSP_ARCH="${DSP_ARCH:-v81}"
BUILD_TYPE="${BUILD_TYPE:-Release}"

# Options shared by every target: MTP needs the transformer-fuse path and low-memory (weight quant).
# OMNI enables the vision pipeline the image test cases need (visual.mnn runs on CPU via mllm).
# SEP_BUILD stays at its default (ON): with SEP_BUILD=OFF the llm target becomes an OBJECT
# library, which breaks the Android header-copy POST_BUILD in transformers/llm/engine.
COMMON_OPTS=(-DMNN_BUILD_LLM=ON -DMNN_LOW_MEMORY=ON -DMNN_SUPPORT_TRANSFORMER_FUSE=ON
             -DMNN_BUILD_LLM_OMNI=ON
             -DMNN_BUILD_SHARED_LIBS=ON -DMNN_BUILD_TEST=OFF)

case "$TARGET" in
  host)
    BUILD_DIR="${2:-$MNN_ROOT/build_mtp_host}"
    mkdir -p "$BUILD_DIR" && cd "$BUILD_DIR"
    cmake "$MNN_ROOT" -DCMAKE_BUILD_TYPE="$BUILD_TYPE" "${COMMON_OPTS[@]}"
    make llm_demo llm_bench -j"$JOBS"
    echo "[build_mnn] host tools ready: $BUILD_DIR/llm_demo, $BUILD_DIR/llm_bench"
    ;;

  android-hexagon)
    BUILD_DIR="${2:-$MNN_ROOT/build.android.arm64-v8a}"
    mkdir -p "$BUILD_DIR" && cd "$BUILD_DIR"
    cmake "$MNN_ROOT" \
      -DCMAKE_TOOLCHAIN_FILE="$NDK/build/cmake/android.toolchain.cmake" \
      -DANDROID_ABI=arm64-v8a -DANDROID_NATIVE_API_LEVEL=android-30 -DANDROID_STL=c++_shared \
      -DCMAKE_BUILD_TYPE="$BUILD_TYPE" \
      -DMNN_HEXAGON=ON -DMNN_ARM82=ON -DMNN_USE_LOGCAT=ON \
      "${COMMON_OPTS[@]}"
    make MNN llm_demo llm_bench -j"$JOBS"
    # MNN's Android layout puts shared libs under OFF/$ANDROID_ABI (NATIVE_LIBRARY_OUTPUT=OFF).
    echo "[build_mnn] android libs: $BUILD_DIR/{llm_demo,llm_bench,OFF/arm64-v8a/libMNN.so,OFF/arm64-v8a/libllm.so}"
    # DSP skeleton is built by the separate Hexagon toolchain (hexagon-clang), not NDK.
    # Optional: sourcing the SDK env may fail on read-only SDK trees; a previously built
    # skel (unchanged DSP code) can be reused on-device instead.
    if [ ! -f "$HEXAGON_SDK/setup_sdk_env.source" ]; then
      echo "[build_mnn] WARN: Hexagon SDK env not found at $HEXAGON_SDK/setup_sdk_env.source; skipping DSP skeleton" >&2
    elif ! HTP_OPS_SDK_ENV="$HEXAGON_SDK/setup_sdk_env.source" \
        bash "$MNN_ROOT/source/backend/hexagon/htp-ops-lib/build.sh" "$DSP_ARCH"; then
      echo "[build_mnn] WARN: DSP skeleton build failed; reuse an existing libMNN_htpops_skel${DSP_ARCH}.so on device" >&2
    else
      echo "[build_mnn] DSP skeleton ($DSP_ARCH) built under htp-ops-lib/outputs"
    fi
    ;;

  *)
    echo "[build_mnn] unknown target '$TARGET' (use: host | android-hexagon)" >&2
    exit 1
    ;;
esac