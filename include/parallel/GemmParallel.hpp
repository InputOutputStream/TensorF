#pragma once
// Tiled, OpenMP-parallel GEMM with explicit coordination with the BLAS backend.
//
// Backend chain for GEMM: OpenMP -> the BLAS own threads (Auto + real OpenBLAS: BLAS runs alone) -> TensorF std::thread pool.
// Modes (GemmConfig::set_mode):
//   Auto       OpenBLAS  -> BLAS runs alone (it owns its thread pool; we never stack OpenMP on it)
//              shim/none -> tiled OpenMP kernel (the portable BLAS is single-threaded and slow)
//   Blas       always the BLAS / serial path, never parallelised here
//   TiledBlas  OpenMP over (row x column) tiles, each tile one *single-threaded* BLAS call;
//              the BLAS thread pool is pinned to 1 for the whole region (no oversubscription)
//   Tiled      OpenMP over tiles with TensorF's own cache-blocked kernel (no BLAS call)
// Nested use is safe: inside an omp parallel region, or with one worker, try_gemm() declines.
#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <mutex>
#include <string_view>
#include <type_traits>
#include "parallel/Parallel.hpp"
#include "tools/tensorf_blas.h"
#include "parallel/ComputeBackend.hpp"

namespace tensorf::parallel {

enum class GemmMode : int { Auto = 0, Blas = 1, TiledBlas = 2, Tiled = 3 };

class GemmConfig {
public:
    static void set_mode(GemmMode m) noexcept { mode_.store(static_cast<int>(m), std::memory_order_relaxed); }
    static GemmMode mode() noexcept { return static_cast<GemmMode>(mode_.load(std::memory_order_relaxed)); }
    // Minimum 2*M*N*K flops before parallel tiling is considered.
    static void set_min_flops(std::uint64_t f) noexcept { min_flops_.store(f, std::memory_order_relaxed); }
    static std::uint64_t min_flops() noexcept { return min_flops_.load(std::memory_order_relaxed); }
    static void set_tile(std::size_t mc, std::size_t nc) noexcept { mc_.store(mc ? mc : 64); nc_.store(nc ? nc : 256); }
    static std::size_t tile_m() noexcept { return mc_.load(std::memory_order_relaxed); }
    static std::size_t tile_n() noexcept { return nc_.load(std::memory_order_relaxed); }
    static const char* mode_name(GemmMode m) noexcept {
        switch (m) { case GemmMode::Auto: return "auto"; case GemmMode::Blas: return "blas";
                     case GemmMode::TiledBlas: return "tiled-blas"; default: return "tiled-omp"; }
    }
private:
    inline static std::atomic<int> mode_{0};
    inline static std::atomic<std::uint64_t> min_flops_{std::uint64_t(1) << 22};
    inline static std::atomic<std::size_t> mc_{64};
    inline static std::atomic<std::size_t> nc_{256};
};

// Workers available to TensorF's own kernels = configured threads minus cores that registered vendor
// backends keep busy (their pool is independent of OpenMP / OpenBLAS). Never below 1.
inline unsigned gemm_workers() {
    const unsigned n = ParallelConfig::num_threads(), r = tensorf::exec::Registry::reserved_cpu_threads();
    return n > r ? n - r : 1u;
}

// Gate for the exact row-split of non-BLAS element types (see Matrix::gemm_loops).
inline bool rows_parallel_ok(std::size_t M, std::size_t N, std::size_t K) {
#if TENSORF_PAR_AVAILABLE
    if (!ParallelConfig::enabled() || detail::in_parallel() || gemm_workers() < 2 || M < 2) return false;
    return 2.0 * double(M) * double(N) * double(K) >= double(GemmConfig::min_flops());
#else
    (void)M; (void)N; (void)K; return false;
#endif
}

namespace detail {

// Blocked kernel for one C tile [i0,i1) x [j0,j1). Accumulation order over k is fixed
// (ascending), so the result is independent of the thread count and tiling.
template <class T>
inline void tile_kernel(bool ta, bool tb, const T* A, const T* B, T* C, std::size_t M, std::size_t N, std::size_t K,
                        std::size_t i0, std::size_t i1, std::size_t j0, std::size_t j1) {
    constexpr std::size_t KC = 256;
    for (std::size_t i = i0; i < i1; ++i)
        for (std::size_t j = j0; j < j1; ++j) C[i * N + j] = T(0);
    for (std::size_t k0 = 0; k0 < K; k0 += KC) {
        const std::size_t k1 = std::min(K, k0 + KC);
        for (std::size_t i = i0; i < i1; ++i) {
            T* c = C + i * N;
            for (std::size_t k = k0; k < k1; ++k) {
                const T a = ta ? A[k * M + i] : A[i * K + k];
                if (!tb) { const T* b = B + k * N; for (std::size_t j = j0; j < j1; ++j) c[j] += a * b[j]; }
                else     { for (std::size_t j = j0; j < j1; ++j) c[j] += a * B[j * K + k]; }
            }
        }
    }
}

#if defined(MATRIX_USE_BLAS) || !defined(MATRIX_NO_BLAS)
template <class T>
inline void tile_blas(bool ta, bool tb, const T* A, const T* B, T* C, std::size_t M, std::size_t N, std::size_t K,
                      std::size_t i0, std::size_t i1, std::size_t j0, std::size_t j1) {
    const int m = int(i1 - i0), n = int(j1 - j0), k = int(K);
    const int lda = int(ta ? M : K), ldb = int(tb ? K : N), ldc = int(N);
    const T* a = ta ? A + i0 : A + i0 * K;          // op(A) rows [i0,i1)
    const T* b = tb ? B + j0 * K : B + j0;          // op(B) cols [j0,j1)
    T* c = C + i0 * N + j0;
    const CBLAS_TRANSPOSE TA = ta ? CblasTrans : CblasNoTrans, TB = tb ? CblasTrans : CblasNoTrans;
    if constexpr (std::is_same_v<T, float>) cblas_sgemm(CblasRowMajor, TA, TB, m, n, k, 1.0f, a, lda, b, ldb, 0.0f, c, ldc);
    else                                    cblas_dgemm(CblasRowMajor, TA, TB, m, n, k, 1.0,  a, lda, b, ldb, 0.0,  c, ldc);
}
#endif

} // namespace detail

// The mode that will actually run for element type T (what GemmConfig::mode() resolves to). Profilers use it so a
// request that is demoted (TiledBlas on a pthread OpenBLAS) is not reported under the wrong name.
template <class T>
inline GemmMode resolve_mode() {
    GemmMode mode = GemmConfig::mode();
    constexpr bool blas_type = std::is_same_v<T, float> || std::is_same_v<T, double>;
    const std::string_view be = tensorf::blas::backend();
    const bool real_blas = be == "openblas";
    const bool blas_ok = blas_type && be != "none";
    if (mode == GemmMode::Blas) return mode;
    if (mode == GemmMode::Auto) return (real_blas && blas_type) ? GemmMode::Blas : GemmMode::Tiled;   // OpenBLAS owns its threads
    if (mode == GemmMode::TiledBlas && !blas_ok) return GemmMode::Tiled;
    // OpenBLAS called concurrently from several threads: its FAQ requires a build coordinated with the
    // application's threading (USE_OPENMP=1, or USE_LOCKING=1 for a single-threaded build) and it keeps a fixed table
    // of per-thread buffers. A pthread build (the Android build) is therefore not assumed safe: TiledBlas is only
    // honoured on OpenBLAS when TENSORF_OPENBLAS_CONCURRENT_SAFE is defined.
#ifndef TENSORF_OPENBLAS_CONCURRENT_SAFE
    if (mode == GemmMode::TiledBlas && real_blas) return GemmMode::Tiled;
#endif
    return mode;
}

// Returns true if C was fully computed here; false = caller must run its own path.
template <class T>
inline bool try_gemm(bool ta, bool tb, const T* A, const T* B, T* C, std::size_t M, std::size_t N, std::size_t K) {
#if TENSORF_PAR_AVAILABLE
    static_assert(std::is_arithmetic_v<T>, "try_gemm: arithmetic types only");
    if (!ParallelConfig::enabled() || M == 0 || N == 0 || K == 0) return false;
    if (detail::in_parallel()) return false;                               // never nest
    unsigned workers = gemm_workers();
    // Auto never goes parallel with one worker; an explicit tiled mode honours the request (benchmarks measure 1 worker).
    if (workers < 2 && GemmConfig::mode() == GemmMode::Auto) return false;
    if (2.0 * double(M) * double(N) * double(K) < double(GemmConfig::min_flops())) return false;
    if (M > 0x7fffffffu || N > 0x7fffffffu || K > 0x7fffffffu) return false;

    const GemmMode mode = resolve_mode<T>();
    if (mode == GemmMode::Blas) return false;

    // Tile shape: aim for >= 4 tiles per worker for load balance, never below 8 rows / 32 cols.
    std::size_t mc = std::max<std::size_t>(8, GemmConfig::tile_m());
    std::size_t nc = std::max<std::size_t>(32, GemmConfig::tile_n());
    auto tiles = [&] { return ((M + mc - 1) / mc) * ((N + nc - 1) / nc); };
    while (tiles() < 4ull * workers && mc > 8) mc = std::max<std::size_t>(8, mc / 2);
    while (tiles() < 4ull * workers && nc > 32) nc = std::max<std::size_t>(32, nc / 2);
    const std::size_t tm = (M + mc - 1) / mc, tn = (N + nc - 1) / nc, total = tm * tn;

    // Pin OpenBLAS to one thread for the duration, *before* entering the region (the setting is global).
    tensorf::blas::ScopedThreads pin(1);
    std::exception_ptr err; std::mutex em;
    detail::run_dynamic(total, workers, [&](std::size_t t) {
        try {
            const std::size_t ti = t / tn, tj = t % tn;
            const std::size_t i0 = ti * mc, i1 = std::min(M, i0 + mc), j0 = tj * nc, j1 = std::min(N, j0 + nc);
#if defined(MATRIX_USE_BLAS) || !defined(MATRIX_NO_BLAS)
            if constexpr (std::is_same_v<T, float> || std::is_same_v<T, double>) {
                if (mode == GemmMode::TiledBlas) { detail::tile_blas<T>(ta, tb, A, B, C, M, N, K, i0, i1, j0, j1); return; }
            }
#endif
            detail::tile_kernel<T>(ta, tb, A, B, C, M, N, K, i0, i1, j0, j1);
        } catch (...) { std::lock_guard<std::mutex> l(em); if (!err) err = std::current_exception(); }
    });
    if (err) std::rethrow_exception(err);
    return true;
#else
    (void)ta; (void)tb; (void)A; (void)B; (void)C; (void)M; (void)N; (void)K;
    return false;
#endif
}

} // namespace tensorf::parallel
