#!/usr/bin/env bash
# Build gcntest + spmmtest with the Android NDK and run them on a connected device/emulator.
#
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# Settings come from tensorf.toml [android]/[build] through tf_config; ABI=, API=, ANDROID_NDK_HOME=, REMOTE= still override.
TF="$ROOT/bin/tf_config"
if [ ! -x "$TF" ] || [ "$ROOT/include/tools/Config.hpp" -nt "$TF" ] || [ "$ROOT/include/tools/ConfigEmit.hpp" -nt "$TF" ] || [ "$ROOT/tools/tf_config.cpp" -nt "$TF" ]; then
  mkdir -p "$ROOT/bin" && "${HOST_CXX:-g++}" -std=c++20 -O1 -I"$ROOT/include" "$ROOT/tools/tf_config.cpp" -o "$TF"
fi
eval "$(cd "$ROOT" && "$TF" --emit shell)"      # cwd = repo root, so ./tensorf.toml is found
export ANDROID_NDK_HOME="${ANDROID_NDK_HOME:-${TF_ANDROID_NDK_HOME:-$HOME/Android/Sdk/ndk/29.0.14206865}}"
export PATH=$HOME/Android/Sdk/platform-tools:$PATH
#   ./scripts/run_android.sh                   # arm64-v8a (real phones)
#   ABI=x86_64 ./scripts/run_android.sh        # x86_64 emulator: checks Android only, not ARM/NEON
#   BLAS=SHIM ./scripts/run_android.sh         # portable shim instead of OpenBLAS (slow; for comparison)
#   ./scripts/run_android.sh -DTENSORF_OPENBLAS_TARGET=CORTEXA76          # extra args go to cmake
#   ./scripts/run_android.sh -DTENSORF_OPENBLAS_DYNAMIC_ARCH=ON           # pick OpenBLAS kernels per CPU at run time
#   ./scripts/run_android.sh -DTENSORF_OPENBLAS_ROOT=/path/to/prebuilt    # skip the OpenBLAS source build
#
# By default OpenBLAS (static) is downloaded and cross-compiled for $ABI with the NDK on the first run (a few
# minutes, needs network + host gcc/make); it is cached in build-android-$ABI/ and reused after that.

set -euo pipefail

: "${ANDROID_NDK_HOME:?set ANDROID_NDK_HOME to your NDK folder}"
ABI="${ABI:-$TF_ANDROID_ABI}"
API="${API:-$TF_ANDROID_API}"
BUILD="$ROOT/build-android-$ABI"
REMOTE="${REMOTE:-$TF_ANDROID_REMOTE_DIR}"

[ -f "$ROOT/CMakeLists.txt" ] || { echo "No CMakeLists.txt in $ROOT (must be spelled exactly 'CMakeLists.txt')"; exit 1; }

# Reject OpenBLAS targets OpenBLAS does not know about.
for arg in "$@"; do
  case "$arg" in
    -DTENSORF_OPENBLAS_TARGET=*)
      t="${arg#-DTENSORF_OPENBLAS_TARGET=}"
      case "$t" in
        CORTEXA53|CORTEXA55|CORTEXA57|CORTEXA72|CORTEXA73|CORTEXA76|CORTEXA710|CORTEXA510|\
        CORTEXX1|VULCAN|THUNDERX|THUNDERX2T99|EMAG|ARMV8|ARMV7|NEHALEM) ;;
        *) echo "Unknown TENSORF_OPENBLAS_TARGET='$t'."; \
           echo "This phone is 2x A75 + 6x A55; use -DTENSORF_OPENBLAS_DYNAMIC_ARCH=ON, or TARGET=CORTEXA55."; \
           exit 1 ;;
      esac ;;
  esac
done

cmake -S "$ROOT" -B "$BUILD" -G "Unix Makefiles" \
  -DCMAKE_TOOLCHAIN_FILE="$ANDROID_NDK_HOME/build/cmake/android.toolchain.cmake" \
  -DANDROID_ABI="$ABI" -DANDROID_PLATFORM="android-$API" \
  -DCMAKE_BUILD_TYPE=Release ${BLAS:+-DTENSORF_BLAS=$BLAS} "$@"
cmake --build "$BUILD" -j"$(nproc)" --target blas_check gcntest spmmtest coratrain profiler_capability_test profiler_workload_test profiler_probe_test profiler_algorithm_factory_test profiler_memory_runtime_test profiler_android_test profiler_memory_nohook_test profiler_memory_test fed_mobile_sim gemm_parallel_test score_card_test

adb get-state >/dev/null            # fails early if no device is connected/authorised
echo "device ABI: $(adb shell getprop ro.product.cpu.abi | tr -d '\r')"
adb shell "mkdir -p $REMOTE"
TFENV=""
if [ -f "$ROOT/tensorf.toml" ]; then adb push "$ROOT/tensorf.toml" "$REMOTE/tensorf.toml" >/dev/null; TFENV="TENSORF_CONFIG=$REMOTE/tensorf.toml "; echo "using tensorf.toml on the device"; fi
adb push "$BUILD/bin/blas_check" "$BUILD/bin/gcntest" "$BUILD/bin/spmmtest" "$BUILD/bin/coratrain" "$BUILD/bin/fed_mobile_sim" "$BUILD/bin/gemm_parallel_test" "$BUILD/bin/score_card_test" "$REMOTE/"
adb push "$BUILD/bin/profiler_capability_test" "$BUILD/bin/profiler_workload_test" "$BUILD/bin/profiler_probe_test" "$BUILD/bin/profiler_algorithm_factory_test" "$BUILD/bin/profiler_memory_runtime_test" "$BUILD/bin/profiler_android_test" "$BUILD/bin/profiler_memory_nohook_test" "$BUILD/bin/profiler_memory_test" "$REMOTE/"
adb shell "chmod +x $REMOTE/gemm_parallel_test $REMOTE/score_card_test $REMOTE/blas_check $REMOTE/gcntest $REMOTE/spmmtest $REMOTE/coratrain $REMOTE/fed_mobile_sim $REMOTE/profiler_capability_test $REMOTE/profiler_workload_test $REMOTE/profiler_probe_test $REMOTE/profiler_algorithm_factory_test $REMOTE/profiler_memory_runtime_test $REMOTE/profiler_android_test $REMOTE/profiler_memory_nohook_test $REMOTE/profiler_memory_test"

echo "=== blas_check ==="; adb shell "$TFENV$REMOTE/blas_check " 
echo "=== gemm_parallel_test ==="; adb shell "$TFENV$REMOTE/gemm_parallel_test"
echo "=== score_card_test ==="; adb shell "$TFENV$REMOTE/score_card_test --quick"
echo "=== spmmtest ==="; adb shell "$TFENV$REMOTE/spmmtest"
echo "=== gcntest ===";  adb shell "$TFENV$REMOTE/gcntest"
echo "=== profiler_algorithm_factory_test ==="; adb shell "$TFENV$REMOTE/profiler_algorithm_factory_test"
# echo "=== profiler_android_test ===";   adb shell "$TFENV$REMOTE/profiler_android_test"
echo "=== profiler_workload_test ==="; adb shell "$TFENV$REMOTE/profiler_workload_test"
echo "=== profiler_probe_test ==="; adb shell "OPENBLAS_NUM_THREADS=1 $REMOTE/profiler_probe_test"
echo "=== profiler_memory_runtime_test ==="; adb shell "$TFENV$REMOTE/profiler_memory_runtime_test"
echo "=== profiler_capability_test ===";  adb shell "$TFENV$REMOTE/profiler_capability_test --quick"
# echo "=== profiler_memory_test ==="; adb shell "$TFENV$REMOTE/profiler_memory_test"
echo "=== profiler_memory_nohook_test ==="; adb shell "$TFENV$REMOTE/profiler_memory_nohook_test"

# Real data: Cora (run ./scripts/download_cora.sh first). Set CORA=0 to skip, EPOCHS=n to change length.
if [ "${CORA:-1}" = "1" ] && [ -s "$ROOT/Datasets/cora/cora.content" ]; then
  adb shell "mkdir -p $REMOTE/cora"
  adb push "$ROOT/Datasets/cora/cora.content" "$ROOT/Datasets/cora/cora.cites" "$REMOTE/cora/"
  echo "=== coratrain (Cora) ==="
  adb shell "OPENBLAS_NUM_THREADS=1 $REMOTE/coratrain $REMOTE/cora/cora.content $REMOTE/cora/cora.cites ${EPOCHS:-200}"
else
  echo "(skipping Cora: run ./scripts/download_cora.sh to enable)"
fi

# ── Federated (mobile) smoke test ────────────────────────────────────────────
# Loopback protocol tests ON THE PHONE (fp16 codec on ARM, threads, sockets):
echo "=== fed_mobile_sim (on device) ==="; adb shell "$TFENV$REMOTE/fed_mobile_sim"

