# TensorF CPU parallel execution

TensorF has an optional OpenMP backend for independent CPU kernels. The backend
is deliberately optional: builds without an OpenMP runtime keep the same API and
execute the kernels serially.

## Build

CMake:

```sh
cmake -S . -B build -DTENSORF_ENABLE_OPENMP=ON
cmake --build build
```

`TENSORF_ENABLE_OPENMP` defaults to `ON`, but OpenMP is enabled only when CMake
finds a usable C++ OpenMP toolchain/runtime. Set it to `OFF` for a guaranteed
serial build.

Make:

```sh
make OPENMP=auto       # detect compiler + runtime (default)
make OPENMP=1          # require OpenMP
make OPENMP=0          # serial build
```

## Runtime controls

```cpp
#include "parallel/Parallel.hpp"

using tensorf::parallel::ParallelConfig;

ParallelConfig::set_enabled(true);          // runtime on/off switch
ParallelConfig::set_num_threads(4);          // 0 means runtime default
ParallelConfig::set_min_parallel_size(16384); // minimum number of iterations
```

The default minimum size is 16,384 elements to avoid paying OpenMP team startup
cost for small kernels. Configuration is process-wide and applies to TensorF's
OpenMP kernels.

## Current coverage

The first integration parallelizes the contiguous element-wise vector kernels
used by Matrix operations: unary maps, binary maps and in-place unary/binary
updates. The existing blocked serial loops are retained below the threshold and
when OpenMP is unavailable. `std::vector<bool>` remains serial because its
packed-bit representation does not support independent element writes safely.

Matrix multiplication, reductions, autograd scheduling, neural-network layer
scheduling and distributed execution are not yet parallelized by this backend.
They require separate work and, in particular, coordination with BLAS threading
to avoid nested parallelism and CPU oversubscription.

## Parallel GEMM and the backend abstraction

- `GemmParallel.hpp`: tiled OpenMP GEMM (`GemmConfig::set_mode`: Auto | Blas | TiledBlas | Tiled).
  Auto leaves real OpenBLAS alone (it owns its threads) and tiles when the BLAS is the shim / absent.
  TiledBlas pins OpenBLAS to 1 thread and runs one single-threaded sgemm/dgemm per tile: no oversubscription.
  `Matrix::gemm` / `gemm_t` (core) route through it, so autograd (`MatmulOperation`) and `nn` get it for free.
  Nested calls (inside an omp region) and 1-worker runs decline and use the serial/BLAS path.
- `ComputeBackend.hpp`: `tensorf::exec::Registry::set_active(backend)`. A vendor backend (Qualcomm QNN,
  Pixel accelerators, a distributed executor) implements `ComputeBackend::gemm_f32/f64`; returning false
  declines and the CPU path runs. Nothing outside this folder names OpenMP.
- Profiler: `framework_gemm_scaling()` in `Profiler/capability/CapabilityKernels.hpp`
  (speedup and efficiency per mode and thread count); demo: `tests/profiler_parallel_gemm_test.cpp`.
