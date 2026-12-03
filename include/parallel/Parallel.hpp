#pragma once

// TensorF's CPU parallel execution primitives.
//
// Backend chain (first available wins; reported by ParallelConfig::backend_name()):
//   1. OpenMP          -DTENSORF_USE_OPENMP (found/linked by CMake or the Makefile)
//   2. BLAS threads    GEMM only: a threaded OpenBLAS keeps running its own pool (see GemmParallel.hpp, Auto)
//   3. TensorF pool    "lil threading": a small std::thread pool, used when OpenMP is absent
//   4. serial          -DTENSORF_NO_THREADS, or a single hardware thread
// Everything above the backend (parallel_for, try_gemm, the kernels) is identical for 1 and 3.

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#ifdef TENSORF_USE_OPENMP
#include <omp.h>
#define TENSORF_PAR_AVAILABLE 1
#elif !defined(TENSORF_NO_THREADS)
#define TENSORF_USE_STDTHREADS 1
#define TENSORF_PAR_AVAILABLE 1
#else
#define TENSORF_PAR_AVAILABLE 0
#endif

namespace tensorf::parallel {

namespace detail {
inline thread_local bool tls_in_pool = false;        // true on a TensorF pool worker (or the caller inside run())

inline bool in_parallel() noexcept {
    if (tls_in_pool) return true;
#ifdef TENSORF_USE_OPENMP
    return omp_in_parallel() != 0;
#else
    return false;
#endif
}

#ifdef TENSORF_USE_STDTHREADS
// Small persistent pool. One job at a time (run() is serialised); the caller works too.
class StdPool {
public:
    static StdPool& instance() { static StdPool p; return p; }

    // Execute fn(t) for t in [0,total) on up to `workers` threads (caller included). Dynamic distribution.
    void run(std::size_t total, unsigned workers, const std::function<void(std::size_t)>& fn) {
        if (total == 0) return;
        if (workers < 2 || total < 2) { for (std::size_t t = 0; t < total; ++t) fn(t); return; }
        std::lock_guard<std::mutex> serial(run_mtx_);
        const unsigned helpers = ensure(workers - 1);
        job_.fn = &fn; job_.total = total; job_.next.store(0); job_.active.store(helpers + 1);
        {
            std::lock_guard<std::mutex> l(mtx_);
            job_.wanted = helpers; job_.taken = 0; ++job_.epoch;
        }
        cv_.notify_all();
        work();                                              // caller participates
        std::unique_lock<std::mutex> l(mtx_);
        done_cv_.wait(l, [&] { return job_.active.load() == 0; });
        job_.fn = nullptr;
    }
    ~StdPool() {
        { std::lock_guard<std::mutex> l(mtx_); stop_ = true; }
        cv_.notify_all();
        for (auto& t : threads_) if (t.joinable()) t.join();
    }
private:
    struct Job {
        const std::function<void(std::size_t)>* fn = nullptr;
        std::size_t total = 0; std::atomic<std::size_t> next{0}; std::atomic<unsigned> active{0};
        unsigned wanted = 0, taken = 0; std::uint64_t epoch = 0;
    } job_;
    std::mutex mtx_, run_mtx_; std::condition_variable cv_, done_cv_;
    std::vector<std::thread> threads_; bool stop_ = false;

    unsigned ensure(unsigned n) {
        while (threads_.size() < n) threads_.emplace_back([this] { loop(); });
        return n;
    }
    void work() {
        tls_in_pool = true;
        for (;;) {
            const std::size_t t = job_.next.fetch_add(1, std::memory_order_relaxed);
            if (t >= job_.total) break;
            (*job_.fn)(t);
        }
        tls_in_pool = false;
        if (job_.active.fetch_sub(1) == 1) { std::lock_guard<std::mutex> l(mtx_); done_cv_.notify_all(); }
    }
    void loop() {
        std::uint64_t seen = 0;
        for (;;) {
            {
                std::unique_lock<std::mutex> l(mtx_);
                cv_.wait(l, [&] { return stop_ || (job_.epoch != seen && job_.taken < job_.wanted); });
                if (stop_) return;
                seen = job_.epoch; ++job_.taken;
            }
            work();
        }
    }
};
#endif

// Run fn(t) for t in [0,total) with dynamic scheduling on the active backend. fn must not throw
// (callers wrap their body: C++ exceptions must not cross an OpenMP region or a pool worker).
template <class F>
inline void run_dynamic(std::size_t total, unsigned workers, F&& fn) {
#ifdef TENSORF_USE_OPENMP
    const std::int64_t n = static_cast<std::int64_t>(total);
    #pragma omp parallel for schedule(dynamic) num_threads(static_cast<int>(workers))
    for (std::int64_t t = 0; t < n; ++t) fn(static_cast<std::size_t>(t));
#elif defined(TENSORF_USE_STDTHREADS)
    StdPool::instance().run(total, workers, std::function<void(std::size_t)>(std::ref(fn)));
#else
    (void)workers; for (std::size_t t = 0; t < total; ++t) fn(t);
#endif
}
} // namespace detail

class ParallelConfig final {
public:
    // A zero thread count means "let the backend choose" (omp_get_max_threads / hardware_concurrency).
    static void set_num_threads(unsigned count) noexcept { thread_count_.store(count, std::memory_order_relaxed); }

    static unsigned num_threads() noexcept {
#if TENSORF_PAR_AVAILABLE
        const unsigned configured = thread_count_.load(std::memory_order_relaxed);
        if (configured != 0) return configured;
#ifdef TENSORF_USE_OPENMP
        return static_cast<unsigned>(omp_get_max_threads());
#else
        const unsigned hw = std::thread::hardware_concurrency();
        return hw ? hw : 1u;
#endif
#else
        return 1;
#endif
    }

    static void set_enabled(bool enabled) noexcept { enabled_.store(enabled, std::memory_order_relaxed); }
    static bool enabled() noexcept {
#if TENSORF_PAR_AVAILABLE
        return enabled_.load(std::memory_order_relaxed);
#else
        return false;
#endif
    }

    static void set_min_parallel_size(std::size_t size) noexcept { min_parallel_size_.store(size, std::memory_order_relaxed); }
    static std::size_t min_parallel_size() noexcept { return min_parallel_size_.load(std::memory_order_relaxed); }

    static constexpr bool openmp_available() noexcept {
#ifdef TENSORF_USE_OPENMP
        return true;
#else
        return false;
#endif
    }
    // Any TensorF-managed parallel backend (OpenMP or the std::thread pool).
    static constexpr bool parallel_available() noexcept { return TENSORF_PAR_AVAILABLE != 0; }
    static constexpr const char* backend_name() noexcept {
#ifdef TENSORF_USE_OPENMP
        return "openmp";
#elif defined(TENSORF_USE_STDTHREADS)
        return "std-threads";
#else
        return "serial";
#endif
    }

    static bool should_parallel(std::size_t count) noexcept { return enabled() && count >= min_parallel_size(); }

private:
    inline static std::atomic<unsigned> thread_count_{0};
    inline static std::atomic<bool> enabled_{true};
    inline static std::atomic<std::size_t> min_parallel_size_{16 * 1024};
};

// Execute [begin, end) on the active backend for sufficiently large ranges. Exceptions are caught in the
// worker and rethrown on the calling thread.
template <class Index, class Function>
inline void parallel_for(Index begin, Index end, Function&& function,
                         std::size_t min_parallel_size = ParallelConfig::min_parallel_size()) {
    static_assert(std::is_integral_v<Index>, "parallel_for index must be integral");
    if (end <= begin) return;
#if TENSORF_PAR_AVAILABLE
    const auto count = static_cast<std::uintmax_t>(end - begin);
    const unsigned workers = ParallelConfig::num_threads();
    if (ParallelConfig::enabled() && workers > 1 && count >= min_parallel_size && !detail::in_parallel() &&
        count <= static_cast<std::uintmax_t>(std::numeric_limits<std::int64_t>::max())) {
        std::exception_ptr error; std::mutex error_mutex; std::atomic<bool> failed{false};
        auto& fn = function;
        // Contiguous blocks (good locality for element-wise kernels); ~4 blocks per worker for balance.
        const std::size_t blocks = std::min<std::size_t>(static_cast<std::size_t>(count), std::size_t(workers) * 4);
        const std::size_t per = (static_cast<std::size_t>(count) + blocks - 1) / blocks;
        detail::run_dynamic(blocks, workers, [&](std::size_t b) {
            if (failed.load(std::memory_order_relaxed)) return;
            const std::size_t lo = b * per, hi = std::min<std::size_t>(static_cast<std::size_t>(count), lo + per);
            try {
                for (std::size_t i = lo; i < hi; ++i) fn(static_cast<Index>(begin + static_cast<Index>(i)));
            } catch (...) {
                std::lock_guard<std::mutex> lock(error_mutex);
                if (!error) error = std::current_exception();
                failed.store(true, std::memory_order_relaxed);
            }
        });
        if (error) std::rethrow_exception(error);
        return;
    }
#else
    (void)min_parallel_size;
#endif
    for (Index i = begin; i < end; ++i) function(i);
}

} // namespace tensorf::parallel

// Keep a small compatibility facade for the original placeholder API users.
class Parallel {
public:
    template <class Index, class Function>
    static void parallel_for(Index begin, Index end, Function&& fn,
                             std::size_t threshold = tensorf::parallel::ParallelConfig::min_parallel_size()) {
        tensorf::parallel::parallel_for(begin, end, std::forward<Function>(fn), threshold);
    }
};
