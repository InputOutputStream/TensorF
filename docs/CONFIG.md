# Configuration

Nobody should have to read the code to find a preprocessor macro, a make variable or an environment variable.
Every setting lives in **one schema** (`include/tools/Config.hpp`) and **one file**, `tensorf.toml`:

    cp tensorf.example.toml tensorf.toml        # commented, generated from the schema
    ./bin/<any program> --print-config          # every effective value and where it came from
    ./bin/<any program> --help-config           # every key, its default, and what it replaces
    make config                                 # the same for the build

## Precedence (low to high)

    defaults  <  tensorf.toml  <  environment  <  command line
    files:    ~/.config/tensorf/tensorf.toml  <  ./tensorf.toml  <  $TENSORF_CONFIG  <  --config FILE
    env:      TENSORF_<SECTION>_<KEY>                  e.g. TENSORF_PARALLEL_THREADS=4   (old names still work: see table)
    cli:      --section.key=value | --section.key value | --set section.key=value

Unknown keys and `--section.typo` flags are errors with a "did you mean"; values are type- and range-checked with
`file:line`; secrets (tokens, salt) are never read from the file, only from the environment.

## Two moments: run time and build time

* **Run time** (`[parallel] [gemm] [blas] [thermal] [profiler] [score] [gateway] [collector]`): every program calls
  `tensorf::config::init(argc, argv)` first (36 programs + the gateway are wired). Change a value, re-run.
* **Build time** (`[build] [android]`): a macro like `TENSORF_FAST_EXP` or a flag like `-ffast-math` cannot change
  while a program runs, so `make`, `cmake` and `scripts/run_android.sh` read the same file through `tf_config`
  (built from the same `Config.hpp`, so names and types cannot disagree). Change a value, **rebuild**. Make and CMake detect
  the change and recompile (the build stamp includes the flags). `make BLAS=shim`, `make FAST=1`, `-DTENSORF_BLAS=...`
  and `ABI=` still work and win over the file.

## Recipes

| I want | Run time | Build time |
|---|---|---|
| 1 OpenMP thread | `--parallel.threads=1` or `TENSORF_PARALLEL_THREADS=1` (OMP_NUM_THREADS is honoured when threads=0) | |
| 1 BLAS thread (GNN training: measured 69 ms vs 166 ms/epoch on Cora, x86) | `--blas.threads=1` | |
| no parallelism at all | `--parallel.enabled=false` | `build.parallel_backend = "serial"` |
| no OpenMP, own thread pool | | `build.parallel_backend = "std-threads"` |
| force the tiled GEMM | `--gemm.mode=tiled` | |
| fast math | | `build.math = "fast"` (read the warning in the table) |
| strict IEEE math | | `build.math = "strict"` |
| fast `exp` | | `build.fast_exp = true` |
| portable binary (no `-march=native`) | | `build.arch = ""` |
| debug + sanitizers | | `build.debug = true` or `build.sanitize = "tsan"` |
| disable the thermal limits | `--thermal.guard=false` | |
| another Android ABI / API | | `android.abi`, `android.api_level` |
| anything not listed | | `build.extra_cxxflags`, `build.extra_ldflags` |

## What is deliberately NOT in the file

* `TENSORF_MEMTRACK_IMPLEMENT`: defines the allocation hook in exactly one translation unit; it is code structure, not a setting.
* Derived or internal macros (`TENSORF_USE_OPENMP`, `TENSORF_USE_STDTHREADS`, `TENSORF_PAR_AVAILABLE`, `MATRIX_USE_BLAS`,
  `TENSORF_USE_OPENBLAS`, `TENSORF_BLAS_NAME`, `TENSORF_VERSION`, `TENSORF_NOINLINE`): the build derives them from `build.*`.
* Per-program workload flags (Cora epochs and patience, dataset paths, federated sizes): they stay program options. They sit
  next to the config flags (config flags are removed from `argv` first) and can move into a `[train]` section later.
* The data converters in `include/tools/` (ogb2tfg, planetoid2linqs, android_system_info) and the second gateway tree under
  `include/net/Gateway`: not wired; the Makefile builds `gateway/src/main.cpp`.
* Secrets: `TENSORF_COLLECTOR_TOKEN`, `TENSORF_COLLECTOR_UPLOAD_TOKEN`, `TENSORF_COLLECTOR_SALT`, `TENSORF_GATEWAY_TOKEN`.

## The phone app

`apk/` bundles `tensorf.toml` as an asset and passes it to the native profiler (`profiler.*` and `score.*` apply; the app's own
presets, e.g. 150 s total with the sustained probe, sit under the file). `[collector] url` is the default `collectorUrl`.

## All keys

| key | type | default | meaning | replaces |
|---|---|---|---|---|
| `parallel.enabled` | bool | `true` | master switch for parallel CPU kernels |  |
| `parallel.threads` | int | `0` | worker threads; 0 = let the backend decide (OMP_NUM_THREADS is honoured then, else all cores) | ParallelConfig::set_num_threads, OMP_NUM_THREADS |
| `parallel.min_parallel_size` | int | `16384` | element-wise ops below this many elements stay serial |  |
| `gemm.mode` | string | `auto` | auto | blas | tiled-blas | tiled  (auto: OpenBLAS alone when real, tiled otherwise) |  |
| `gemm.min_flops` | int | `4194304` | 2*M*N*K below this stays on the serial/BLAS path |  |
| `gemm.tile_m` | int | `64` | tile rows of C per task |  |
| `gemm.tile_n` | int | `256` | tile columns of C per task |  |
| `blas.threads` | int | `0` | OpenBLAS threads (global); 0 = leave the library default / OPENBLAS_NUM_THREADS | OPENBLAS_NUM_THREADS |
| `profiler.total_budget_s` | float | `60` | whole profile |  |
| `profiler.capability_budget_s` | float | `20` | capability stage |  |
| `profiler.sustained` | bool | `false` | run the sustained (throttling) probe: longest phase, needed for the thermal score |  |
| `profiler.run_probe` | bool | `true` | validate the workload model against real ops |  |
| `profiler.probe_budget_s` | float | `25` | validation stage |  |
| `profiler.parallel_scaling` | bool | `true` | measure tiled-GEMM scaling per thread count |  |
| `profiler.scaling_budget_s` | float | `8` | scaling stage |  |
| `profiler.measure_memory` | bool | `true` | tensor accounting stage (needs the allocation hook) |  |
| `profiler.scratch_dir` | string | `""` | writable directory for the storage probe; empty = skip it |  |
| `score.min_battery_pct` | float | `30` | eligibility gate: minimum battery when not charging |  |
| `score.max_psi` | float | `10` | eligibility gate: max memory stall % |  |
| `score.require_charging` | bool | `true` | eligibility gate: device must be charging |  |
| `score.require_unmetered` | bool | `true` | eligibility gate: network must be unmetered |  |
| `collector.url` | string | `http://127.0.0.1:8088` | server the clients / APK talk to |  |
| `collector.bind` | string | `127.0.0.1` | collector listen address (non-loopback requires TENSORF_COLLECTOR_TOKEN) |  |
| `collector.port` | int | `8088` | collector port |  |
| `collector.db` | string | `profiles.sqlite` | collector database file |  |
| `thermal.guard` | bool | `true` | stop profiling runs when a temperature limit is reached; false disables every limit | TENSORF_THERMAL_GUARD=off |
| `thermal.max_cpu_c` | float | `60` | stop when the hottest CPU-like sensor reaches this (deg C) | TENSORF_MAX_TEMP_C, --max-temp= |
| `thermal.max_battery_c` | float | `60` | stop when the battery reaches this while discharging (deg C) | TENSORF_MAX_BATTERY_TEMP_C, --max-battery-temp= |
| `thermal.max_rise_c` | float | `10` | stop when the hottest sensor rose this much since the start of the run (deg C) | TENSORF_MAX_RISE_C, --max-rise= |
| `gateway.port` | int | `8080` | gateway listen port | TENSORF_GATEWAY_PORT, --port, make PORT= |
| `gateway.bind` | string | `127.0.0.1` | gateway listen address (non-loopback requires TENSORF_GATEWAY_TOKEN) | TENSORF_GATEWAY_BIND, --bind |
| `gateway.origin` | string | `""` | allowed browser origin (CORS); empty = none | TENSORF_GATEWAY_ORIGIN |
| `gateway.bin_dir` | string | `""` | directory of the binaries the gateway may launch; empty = built-in default | TENSORF_BIN_DIR, --bin-dir |
| `build.blas` | string | `auto` | auto | openblas | shim | none | make BLAS=, -DTENSORF_BLAS= |
| `build.openblas_root` | string | `""` | existing OpenBLAS install (include/ + lib/); empty = system / build from source on Android | OPENBLAS_ROOT=, -DTENSORF_OPENBLAS_ROOT= |
| `build.parallel_backend` | string | `auto` | auto | openmp | std-threads | serial | make OPENMP=0|1, -DTENSORF_ENABLE_OPENMP, -DTENSORF_USE_OPENMP, -DTENSORF_NO_THREADS |
| `build.arch` | string | `native` | -march value for HOST builds; empty = portable binary (Android ignores it) | make ARCH= |
| `build.opt_level` | int | `3` | -O level | make OPT=, CMAKE_CXX_FLAGS_RELEASE |
| `build.math` | string | `safe` | safe: -fno-math-errno -fno-trapping-math | strict: no math flags | fast: -ffast-math. 'fast' lets the compiler assume no NaN/Inf: it breaks isnan/isinf/hasNaN, the fp8/fp16 codecs and the profiler JSON, so do not use it for tests or profilers | make FAST=1, -ffast-math |
| `build.debug` | bool | `false` | -O0 -g3 with AddressSanitizer + UBSan | make DEBUG=1, CMAKE_BUILD_TYPE=Debug |
| `build.sanitize` | string | `none` | none | asan-ubsan | tsan (debug=true implies asan-ubsan) | -fsanitize=... |
| `build.cxx_std` | int | `20` | C++ standard (the code needs 20 or newer) | -std=c++20 |
| `build.fast_exp` | bool | `false` | float exp via a vectorised polynomial (~5-8x faster, tiny error) | -DTENSORF_FAST_EXP |
| `build.ieee_division` | bool | `false` | vector division by zero follows IEEE (inf/NaN) instead of throwing | -DMATRIX_IEEE_DIVISION |
| `build.no_vector_operators` | bool | `false` | do not define global operators on std::vector | -DMATRIX_NO_VECTOR_OPERATORS |
| `build.openblas_concurrent_safe` | bool | `false` | your OpenBLAS is built for concurrent callers (USE_OPENMP=1 or USE_LOCKING=1): allows gemm.mode=tiled-blas | -DTENSORF_OPENBLAS_CONCURRENT_SAFE |
| `build.metis_root` | string | `/usr` | METIS install (include/metis.h, lib/libmetis) | make METIS_ROOT= |
| `build.scotch_inc` | string | `/usr/include/scotch` | Scotch include dir | make SCOTCH_INC= |
| `build.kaminpar_root` | string | `""` | KaMinPar source tree; empty = not used | make KAMINPAR_ROOT= |
| `build.kaminpar_build` | string | `""` | KaMinPar build dir; empty = <kaminpar_root>/build | make KMP_BUILD= |
| `build.extra_cxxflags` | string | `""` | anything else for the compiler, verbatim (escape hatch) | make CXXFLAGS+=... |
| `build.extra_ldflags` | string | `""` | anything else for the linker, verbatim (escape hatch) | make LDFLAGS+=... |
| `android.abi` | string | `arm64-v8a` | target ABI | ABI=, -DANDROID_ABI= |
| `android.api_level` | int | `24` | minimum Android API level | API=, -DANDROID_PLATFORM= |
| `android.ndk_home` | string | `""` | NDK folder; empty = $ANDROID_NDK_HOME, else ~/Android/Sdk/ndk/29.0.14206865 | ANDROID_NDK_HOME= |
| `android.remote_dir` | string | `/data/local/tmp/tensorf` | where run_android.sh pushes binaries on the device | REMOTE= (hard-coded) |
| `android.openblas_version` | string | `0.3.30` | OpenBLAS version built for Android | -DTENSORF_OPENBLAS_VERSION= |
| `android.openblas_target` | string | `""` | OpenBLAS TARGET (e.g. CORTEXA76); empty = per-ABI default | -DTENSORF_OPENBLAS_TARGET= |
| `android.openblas_dynamic_arch` | bool | `false` | pick OpenBLAS kernels per CPU at run time (bigger, slower to build) | -DTENSORF_OPENBLAS_DYNAMIC_ARCH= |
| `android.openblas_threads` | bool | `true` | multithreaded OpenBLAS | -DTENSORF_OPENBLAS_THREADS= |
| `android.openblas_max_threads` | int | `8` | max BLAS threads compiled in | -DTENSORF_OPENBLAS_NUM_THREADS= |
