#pragma once
// Backend-neutral execution abstraction (vendor-pluggable).
//
// Framework code (Matrix, nn) never names OpenMP, QNN, Vulkan, ... It asks tensorf::exec::Registry.
// A vendor backend (Qualcomm QNN, Google Tensor/Pixel runtime, a distributed executor, ...)
//   * declares WHAT it can run (BackendCaps bitmask, per operation and dtype),
//   * declares HOW it uses the CPU (ThreadOwnership + cpu_threads_reserved), so the framework's
//     OpenMP layer can shrink its own worker budget and never oversubscribe cores,
//   * may decline any individual call (return false): the next backend, then the built-in CPU path, runs.
// Backends are tried by descending priority. They are independent of OpenBLAS / OpenMP: nothing here
// assumes how a backend parallelises internally.
#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <type_traits>
#include <mutex>
#include <string>
#include <vector>

namespace tensorf::exec {

enum Cap : std::uint32_t { CapGemmF32 = 1u << 0, CapGemmF64 = 1u << 1, CapGemmInt8 = 1u << 2, CapGemmF16 = 1u << 3 };

enum class ThreadOwnership {
    Framework,  // runs on caller / TensorF's OpenMP threads
    Backend     // brings its own threads, DSP/NPU/GPU queues or a pool independent of OpenMP and OpenBLAS
};

class ComputeBackend {
public:
    virtual ~ComputeBackend() = default;
    virtual std::string name() const = 0;
    virtual std::string vendor() const { return "generic"; }
    virtual std::uint32_t caps() const { return 0; }
    virtual ThreadOwnership thread_ownership() const { return ThreadOwnership::Framework; }
    // CPU cores this backend keeps busy while it runs (e.g. a vendor CPU fallback pool). The framework's
    // OpenMP layer subtracts it from its worker count. 0 for pure accelerators.
    virtual unsigned cpu_threads_reserved() const { return 0; }
    // Called once on registration / when the framework's thread budget changes (optional).
    virtual void on_thread_budget(unsigned /*framework_workers*/) {}

    // C[M,N] = op(A) * op(B), row-major contiguous (contract of mxd::gemm_t). Return false to decline.
    virtual bool gemm_f32(bool, bool, const float*, const float*, float*, std::size_t, std::size_t, std::size_t) { return false; }
    virtual bool gemm_f64(bool, bool, const double*, const double*, double*, std::size_t, std::size_t, std::size_t) { return false; }
};

class Registry {
public:
    // Register with a priority (higher first). Re-registering the same name replaces the entry.
    static void add(std::shared_ptr<ComputeBackend> b, int priority = 0) {
        if (!b) return;
        std::lock_guard<std::mutex> l(mtx());
        auto& v = list();
        v.erase(std::remove_if(v.begin(), v.end(), [&](const Entry& e) { return e.b->name() == b->name(); }), v.end());
        v.push_back({std::move(b), priority});
        std::stable_sort(v.begin(), v.end(), [](const Entry& x, const Entry& y) { return x.priority > y.priority; });
        count_.store(v.size(), std::memory_order_release);
    }
    static void remove(const std::string& name) {
        std::lock_guard<std::mutex> l(mtx());
        auto& v = list();
        v.erase(std::remove_if(v.begin(), v.end(), [&](const Entry& e) { return e.b->name() == name; }), v.end());
        count_.store(v.size(), std::memory_order_release);
    }
    static void clear() { std::lock_guard<std::mutex> l(mtx()); list().clear(); count_.store(0, std::memory_order_release); }
    // Backward-compatible single-backend API.
    static void set_active(std::shared_ptr<ComputeBackend> b) { clear(); if (b) add(std::move(b), 100); }

    static std::vector<std::string> names() {
        std::lock_guard<std::mutex> l(mtx()); std::vector<std::string> n;
        for (auto& e : list()) n.push_back(e.b->name());
        if (n.empty()) n.push_back("cpu");
        return n;
    }
    static std::string active_name() { return names().front(); }

    // Sum of CPU cores kept busy by registered backends (see cpu_threads_reserved()).
    static unsigned reserved_cpu_threads() {
        if (!has_any()) return 0;
        std::lock_guard<std::mutex> l(mtx()); unsigned r = 0;
        for (auto& e : list()) r += e.b->cpu_threads_reserved();
        return r;
    }
    static void notify_budget(unsigned workers) {
        if (!has_any()) return;
        std::lock_guard<std::mutex> l(mtx());
        for (auto& e : list()) e.b->on_thread_budget(workers);
    }

    template <class T>
    static bool dispatch_gemm(bool ta, bool tb, const T* A, const T* B, T* C, std::size_t M, std::size_t N, std::size_t K) {
        if (!has_any()) return false;
        std::vector<std::shared_ptr<ComputeBackend>> snap;
        { std::lock_guard<std::mutex> l(mtx()); for (auto& e : list()) snap.push_back(e.b); }
        for (auto& b : snap) {
            if constexpr (std::is_same_v<T, float>) { if ((b->caps() & CapGemmF32) && b->gemm_f32(ta, tb, A, B, C, M, N, K)) return true; }
            else                                    { if ((b->caps() & CapGemmF64) && b->gemm_f64(ta, tb, A, B, C, M, N, K)) return true; }
        }
        return false;
    }
    static bool has_any() { return count_.load(std::memory_order_acquire) != 0; }

private:
    struct Entry { std::shared_ptr<ComputeBackend> b; int priority; };
    static std::mutex& mtx() { static std::mutex m; return m; }
    static std::vector<Entry>& list() { static std::vector<Entry> v; return v; }
    inline static std::atomic<std::size_t> count_{0};
};

} // namespace tensorf::exec
