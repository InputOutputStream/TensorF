#pragma once

// Runtime memory instrumentation ported from the retired MemoryProfiler.
// This complements TensorAccounting: the latter tracks framework allocations,
// while this header provides categorized STL allocation tracking, phase peaks,
// process RSS/PSS/footprint, budget planning and a hysteretic runtime guard.

#include "Profiler/memory/TensorAccounting.hpp"
#include "Profiler/device/DeviceFingerprint.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#if defined(__APPLE__)
#include <mach/mach.h>
#include <mach/task_info.h>
#endif
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>
#endif

namespace tensorf::profile::mem {

// ─── Categorized allocation ledger ──────────────────────────────────────────

struct LedgerSnapshot {
    std::array<uint64_t, kCats> live{};
    std::array<uint64_t, kCats> peak{};
    uint64_t live_total = 0;
    uint64_t peak_total = 0;
    uint64_t allocs = 0;
    uint64_t frees = 0;
};

namespace runtime_detail {
inline void bump_max(std::atomic<uint64_t>& peak, uint64_t value) noexcept {
    uint64_t current = peak.load(std::memory_order_relaxed);
    while (value > current && !peak.compare_exchange_weak(current, value, std::memory_order_relaxed)) {}
}
inline Cat& tls_category() { thread_local Cat c = Cat::OTHER; return c; }
}

class ScopedCategory {
public:
    explicit ScopedCategory(Cat category) : previous_(runtime_detail::tls_category()) { runtime_detail::tls_category() = category; }
    ~ScopedCategory() { runtime_detail::tls_category() = previous_; }
    ScopedCategory(const ScopedCategory&) = delete;
    ScopedCategory& operator=(const ScopedCategory&) = delete;
private:
    Cat previous_;
};

inline Cat current_ledger_category() { return runtime_detail::tls_category(); }

class MemoryLedger {
public:
    static MemoryLedger& global() { static MemoryLedger ledger; return ledger; }

    void on_alloc(Cat category, uint64_t bytes) noexcept {
        const size_t index = static_cast<size_t>(category);
        const uint64_t live = live_[index].fetch_add(bytes, std::memory_order_relaxed) + bytes;
        runtime_detail::bump_max(peak_[index], live);
        runtime_detail::bump_max(phase_peak_[index], live);
        const uint64_t total = live_total_.fetch_add(bytes, std::memory_order_relaxed) + bytes;
        runtime_detail::bump_max(peak_total_, total);
        runtime_detail::bump_max(phase_peak_total_, total);
        allocs_.fetch_add(1, std::memory_order_relaxed);
    }

    void on_free(Cat category, uint64_t bytes) noexcept {
        live_[static_cast<size_t>(category)].fetch_sub(bytes, std::memory_order_relaxed);
        live_total_.fetch_sub(bytes, std::memory_order_relaxed);
        frees_.fetch_add(1, std::memory_order_relaxed);
    }

    LedgerSnapshot snapshot() const {
        LedgerSnapshot result;
        for (size_t i = 0; i < kCats; ++i) {
            result.live[i] = live_[i].load(std::memory_order_relaxed);
            result.peak[i] = peak_[i].load(std::memory_order_relaxed);
        }
        result.live_total = live_total_.load(std::memory_order_relaxed);
        result.peak_total = peak_total_.load(std::memory_order_relaxed);
        result.allocs = allocs_.load(std::memory_order_relaxed);
        result.frees = frees_.load(std::memory_order_relaxed);
        return result;
    }

    void reset_peaks() {
        for (size_t i = 0; i < kCats; ++i) peak_[i].store(live_[i].load(std::memory_order_relaxed));
        peak_total_.store(live_total_.load(std::memory_order_relaxed));
        reset_phase_peaks();
    }

    void reset_phase_peaks() {
        for (size_t i = 0; i < kCats; ++i) phase_peak_[i].store(live_[i].load(std::memory_order_relaxed));
        phase_peak_total_.store(live_total_.load(std::memory_order_relaxed));
    }

    LedgerSnapshot phase_snapshot() const {
        LedgerSnapshot result = snapshot();
        for (size_t i = 0; i < kCats; ++i) result.peak[i] = phase_peak_[i].load(std::memory_order_relaxed);
        result.peak_total = phase_peak_total_.load(std::memory_order_relaxed);
        return result;
    }

private:
    std::array<std::atomic<uint64_t>, kCats> live_{}, peak_{}, phase_peak_{};
    std::atomic<uint64_t> live_total_{0}, peak_total_{0}, phase_peak_total_{0}, allocs_{0}, frees_{0};
};

template <class T>
class LedgerAllocator {
public:
    using value_type = T;
    using propagate_on_container_copy_assignment = std::true_type;
    using propagate_on_container_move_assignment = std::true_type;
    using propagate_on_container_swap = std::true_type;
    using is_always_equal = std::false_type;

    LedgerAllocator() noexcept : category_(current_ledger_category()) {}
    explicit LedgerAllocator(Cat category) noexcept : category_(category) {}
    template <class U> LedgerAllocator(const LedgerAllocator<U>& other) noexcept : category_(other.category()) {}

    T* allocate(size_t count) {
        T* ptr = std::allocator<T>{}.allocate(count);
        MemoryLedger::global().on_alloc(category_, static_cast<uint64_t>(count) * sizeof(T));
        return ptr;
    }
    void deallocate(T* ptr, size_t count) noexcept {
        MemoryLedger::global().on_free(category_, static_cast<uint64_t>(count) * sizeof(T));
        std::allocator<T>{}.deallocate(ptr, count);
    }
    LedgerAllocator select_on_container_copy_construction() const { return LedgerAllocator(current_ledger_category()); }
    Cat category() const noexcept { return category_; }
    template <class U> bool operator==(const LedgerAllocator<U>& other) const noexcept { return category_ == other.category(); }
    template <class U> bool operator!=(const LedgerAllocator<U>& other) const noexcept { return !(*this == other); }
private:
    Cat category_;
};

template <class T> using TrackedVector = std::vector<T, LedgerAllocator<T>>;

struct PhaseRecord {
    std::string name;
    std::array<uint64_t, kCats> peak{};
    uint64_t peak_total = 0;
    uint64_t live_at_start = 0;
    uint64_t live_at_end = 0;
    double seconds = 0;
};

class PhaseRecorder {
public:
    class Scope {
    public:
        Scope(PhaseRecorder& recorder, std::string name)
            : recorder_(recorder), name_(std::move(name)), started_(std::chrono::steady_clock::now()) {
            auto& ledger = MemoryLedger::global();
            start_live_ = ledger.snapshot().live_total;
            ledger.reset_phase_peaks();
        }
        ~Scope() {
            const LedgerSnapshot snapshot = MemoryLedger::global().phase_snapshot();
            PhaseRecord record;
            record.name = name_; record.peak = snapshot.peak; record.peak_total = snapshot.peak_total;
            record.live_at_start = start_live_; record.live_at_end = snapshot.live_total;
            record.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started_).count();
            std::lock_guard<std::mutex> lock(recorder_.mutex_);
            recorder_.records_.push_back(std::move(record));
        }
        Scope(const Scope&) = delete;
        Scope& operator=(const Scope&) = delete;
    private:
        PhaseRecorder& recorder_;
        std::string name_;
        std::chrono::steady_clock::time_point started_;
        uint64_t start_live_ = 0;
    };

    Scope phase(std::string name) { return Scope(*this, std::move(name)); }
    std::vector<PhaseRecord> records() const { std::lock_guard<std::mutex> lock(mutex_); return records_; }
    uint64_t max_peak(const std::string& name) const {
        std::lock_guard<std::mutex> lock(mutex_);
        uint64_t peak = 0;
        for (const auto& record : records_) if (record.name == name) peak = std::max(peak, record.peak_total);
        return peak;
    }
private:
    mutable std::mutex mutex_;
    std::vector<PhaseRecord> records_;
};

// ─── Process memory: RSS, peak, swap, PSS and Apple footprint ────────────────

struct ProcessMemorySnapshot {
    bool ok = false;
    uint64_t rss = 0;
    uint64_t rss_peak = 0;
    uint64_t swap = 0;
    std::optional<uint64_t> pss;
    std::optional<uint64_t> footprint;
};

inline ProcessMemorySnapshot read_process_memory(bool want_pss = false, const std::string& root = "") {
    ProcessMemorySnapshot result;
#if defined(__APPLE__)
    task_vm_info_data_t info{};
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, reinterpret_cast<task_info_t>(&info), &count) == KERN_SUCCESS) {
        result.ok = true; result.rss = info.resident_size; result.rss_peak = info.resident_size;
        result.footprint = info.phys_footprint;
    }
    (void)want_pss; (void)root;
#elif defined(_WIN32)
    PROCESS_MEMORY_COUNTERS_EX counters{}; counters.cb = sizeof(counters);
    if (GetProcessMemoryInfo(GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&counters), sizeof(counters))) {
        result.ok = true; result.rss = counters.WorkingSetSize; result.rss_peak = counters.PeakWorkingSetSize;
        result.swap = counters.PagefileUsage;
    }
    (void)want_pss; (void)root;
#else
    const std::string status = read_file(root + "/proc/self/status");
    auto read_kb = [&](const char* key, uint64_t& out) {
        uint64_t kb = 0;
        if (meminfo_kb(status, key, kb)) { out = kb * 1024ull; return true; }
        return false;
    };
    result.ok = read_kb("VmRSS", result.rss);
    read_kb("VmHWM", result.rss_peak); read_kb("VmSwap", result.swap);
    if (result.rss_peak < result.rss) result.rss_peak = result.rss;
    if (want_pss) {
        const std::string rollup = read_file(root + "/proc/self/smaps_rollup");
        for (const auto& line : split_lines(rollup)) if (starts_with(trim(line), "Pss:")) {
            std::istringstream stream(line.substr(line.find(':') + 1));
            uint64_t kb = 0;
            if (stream >> kb) result.pss = kb * 1024ull;
            break;
        }
    }
#endif
    return result;
}

class RssSampler {
public:
    using Reader = std::function<std::optional<uint64_t>()>;
    RssSampler(Reader reader, std::chrono::milliseconds interval) : reader_(std::move(reader)), interval_(interval) {}
    ~RssSampler() { stop(); }
    void start() {
        if (thread_.joinable()) return;
        stop_ = false;
        if (auto value = reader_()) peak_.store(*value);
        thread_ = std::thread([this] {
            std::unique_lock<std::mutex> lock(mutex_);
            while (!stop_) {
                condition_.wait_for(lock, interval_, [this] { return stop_; });
                if (stop_) break;
                lock.unlock(); if (auto value = reader_()) runtime_detail::bump_max(peak_, *value); lock.lock();
            }
        });
    }
    uint64_t stop() {
        if (thread_.joinable()) {
            { std::lock_guard<std::mutex> lock(mutex_); stop_ = true; }
            condition_.notify_all(); thread_.join();
            if (auto value = reader_()) runtime_detail::bump_max(peak_, *value);
        }
        return peak_.load();
    }
    uint64_t peak() const { return peak_.load(); }
private:
    Reader reader_;
    std::chrono::milliseconds interval_;
    std::thread thread_;
    std::mutex mutex_;
    std::condition_variable condition_;
    bool stop_ = false;
    std::atomic<uint64_t> peak_{0};
};

struct AllocatorOverhead {
    uint64_t requested = 0;
    uint64_t rss_delta = 0;
    double factor = 1.25;
    bool valid = false;
};

inline AllocatorOverhead measure_allocator_overhead(const std::function<std::optional<uint64_t>()>& rss_reader,
                                                     uint64_t target_bytes = 24ull << 20) {
    AllocatorOverhead result;
    const auto before = rss_reader();
    if (!before) return result;
    std::vector<void*> allocations;
    uint64_t seed = 0xabcdef12345ull, requested = 0;
    while (requested < target_bytes) {
        seed ^= seed >> 12; seed ^= seed << 25; seed ^= seed >> 27;
        const double uniform = double((seed * 2685821657736338717ull) >> 11) / 9007199254740992.0;
        const size_t size = static_cast<size_t>(256.0 * std::pow(2.0, uniform * 12.0));
        void* ptr = std::malloc(size);
        if (!ptr) break;
        for (size_t offset = 0; offset < size; offset += 4096) static_cast<volatile char*>(ptr)[offset] = 1;
        static_cast<volatile char*>(ptr)[size - 1] = 1;
        allocations.push_back(ptr); requested += size;
    }
    const auto after = rss_reader();
    for (void* ptr : allocations) std::free(ptr);
    if (!after || *after < *before) return result;
    result.requested = requested; result.rss_delta = *after - *before;
    result.valid = requested >= (4ull << 20) && double(result.rss_delta) >= 0.9 * double(requested);
    if (result.valid) result.factor = std::max(1.0, double(result.rss_delta) / double(requested));
    return result;
}

// ─── Tensor and optimizer size estimates ─────────────────────────────────────

enum class TensorDtype { F32, F16, BF16, FP8, FP4, I32, I8 };
inline uint64_t tensor_bytes(TensorDtype dtype, uint64_t elements, int group = 32, int scale_bytes = 4) {
    const uint64_t blocks = group > 0 ? (elements + static_cast<uint64_t>(group) - 1) / static_cast<uint64_t>(group) : 0;
    switch (dtype) {
        case TensorDtype::F32: case TensorDtype::I32: return 4 * elements;
        case TensorDtype::F16: case TensorDtype::BF16: return 2 * elements;
        case TensorDtype::I8: return elements;
        case TensorDtype::FP8: return elements + blocks * static_cast<uint64_t>(scale_bytes);
        case TensorDtype::FP4: return (elements + 1) / 2 + blocks * static_cast<uint64_t>(scale_bytes);
    }
    return 4 * elements;
}

enum class OptimizerKind { SGD, Momentum, Adam };
inline uint64_t optimizer_state_bytes(OptimizerKind optimizer, uint64_t parameters, TensorDtype state = TensorDtype::F32) {
    switch (optimizer) {
        case OptimizerKind::SGD: return 0;
        case OptimizerKind::Momentum: return tensor_bytes(state, parameters);
        case OptimizerKind::Adam: return 2 * tensor_bytes(state, parameters);
    }
    return 0;
}

struct MemoryEstimate {
    std::array<uint64_t, kCats> bytes{};
    uint64_t& operator[](Cat category) { return bytes[static_cast<size_t>(category)]; }
    uint64_t operator[](Cat category) const { return bytes[static_cast<size_t>(category)]; }
    uint64_t total() const { uint64_t result = 0; for (uint64_t value : bytes) result += value; return result; }
    MemoryEstimate& operator+=(const MemoryEstimate& other) { for (size_t i = 0; i < kCats; ++i) bytes[i] += other.bytes[i]; return *this; }
};

// ─── Device-aware budget and fit check ───────────────────────────────────────

enum class RunMode { Background, Foreground };
struct BudgetPolicy {
    RunMode mode = RunMode::Background;
    double fraction = -1;
    double reserve_fraction_of_total = 0.08;
    uint64_t min_reserve_bytes = 128ull << 20;
    double overhead_factor = 1.25;
    double psi_soft = 10.0;
    double psi_hard = 25.0;
};
struct MemoryBudget {
    uint64_t available_now = 0;
    uint64_t reserve_bytes = 0;
    uint64_t headroom_bytes = 0;
    double fraction = 0;
    uint64_t max_additional_bytes = 0;
    double overhead_factor = 1.25;
    uint64_t tensor_budget_bytes = 0;
    uint64_t max_total_process_bytes = 0;
    bool pressured = false;
    std::vector<std::string> notes;
};

inline std::optional<double> read_memory_psi_avg10(const std::string& root = "") {
    const std::string text = read_file(root + "/proc/pressure/memory");
    for (const auto& line : split_lines(text)) if (starts_with(trim(line), "some ")) {
        const auto at = line.find("avg10=");
        if (at != std::string::npos) { double value = 0; if (parse_double(line.substr(at + 6), value)) return value; }
    }
    return std::nullopt;
}

inline MemoryBudget plan_budget(const DeviceFingerprint& fingerprint, const ProcessMemorySnapshot& process,
                                const BudgetPolicy& policy = {}, std::optional<double> psi_some_avg10 = std::nullopt) {
    MemoryBudget budget;
    budget.overhead_factor = std::max(1.0, policy.overhead_factor);
    const MemoryLimits& memory = fingerprint.memory;
    budget.available_now = memory.available_bytes;
    if (memory.total_bytes == 0 || memory.available_bytes == 0) {
        budget.notes.push_back("available memory unknown: budget is zero until it can be read");
        return budget;
    }
    uint64_t reserve = std::max<uint64_t>(policy.min_reserve_bytes,
        static_cast<uint64_t>(double(memory.total_bytes) * policy.reserve_fraction_of_total));
    if (memory.kernel_reserve_bytes) {
        reserve = std::max(reserve, memory.kernel_reserve_bytes * 2);
        budget.notes.push_back("reserve raised to account for the kernel free-memory floor");
    }
    if (memory.lmk_min_free_bytes) {
        reserve = std::max(reserve, memory.lmk_min_free_bytes * 2);
        budget.notes.push_back("reserve raised to stay clear of the Android low-memory-killer threshold");
    }
    budget.reserve_bytes = reserve;
    budget.headroom_bytes = memory.available_bytes > reserve ? memory.available_bytes - reserve : 0;
    double fraction = policy.fraction >= 0 ? policy.fraction : (policy.mode == RunMode::Background ? 0.40 : 0.65);
    fraction = std::clamp(fraction, 0.0, 1.0);
    if (!psi_some_avg10) psi_some_avg10 = memory.psi_some_avg10;
    if (psi_some_avg10) {
        if (*psi_some_avg10 >= policy.psi_hard) { fraction = 0; budget.pressured = true; budget.notes.push_back("memory pressure above hard limit: budget is zero"); }
        else if (*psi_some_avg10 >= policy.psi_soft) { fraction *= 0.5; budget.pressured = true; budget.notes.push_back("memory pressure: budget halved"); }
    }
    budget.fraction = fraction;
    budget.max_additional_bytes = static_cast<uint64_t>(double(budget.headroom_bytes) * fraction);
    budget.tensor_budget_bytes = static_cast<uint64_t>(double(budget.max_additional_bytes) / budget.overhead_factor);
    budget.max_total_process_bytes = (process.ok ? process.rss : 0) + budget.max_additional_bytes;
    if (memory.cgroup_limit_bytes) budget.notes.push_back("a container/cgroup memory limit applies");
    if (memory.swap_is_zram) budget.notes.push_back("swap is compressed RAM: it is not extra physical capacity");
    if (budget.headroom_bytes == 0) budget.notes.push_back("available memory is below the reserve: nothing can be added safely");
    return budget;
}

struct FitResult {
    bool fits = false;
    uint64_t required_tensor_bytes = 0;
    uint64_t tensor_budget_bytes = 0;
    double utilization = 0;
    Cat largest = Cat::OTHER;
};
inline FitResult check_fit(const MemoryEstimate& estimate, const MemoryBudget& budget) {
    FitResult result;
    result.required_tensor_bytes = estimate.total(); result.tensor_budget_bytes = budget.tensor_budget_bytes;
    result.fits = result.required_tensor_bytes <= result.tensor_budget_bytes;
    result.utilization = result.tensor_budget_bytes ? double(result.required_tensor_bytes) / double(result.tensor_budget_bytes)
                                                    : (result.required_tensor_bytes ? std::numeric_limits<double>::infinity() : 0.0);
    uint64_t largest = 0;
    for (size_t i = 0; i < kCats; ++i) if (estimate.bytes[i] > largest) { largest = estimate.bytes[i]; result.largest = static_cast<Cat>(i); }
    return result;
}

struct MemoryState {
    uint64_t available = 0;
    std::optional<double> psi_some_avg10;
};
inline MemoryState read_memory_state(const std::string& root = "") {
    MemoryState state;
    const DeviceFingerprint fingerprint = root.empty() ? detect_device() : detect_device_linux(root);
    state.available = fingerprint.memory.available_bytes;
    state.psi_some_avg10 = read_memory_psi_avg10(root);
    return state;
}

enum class MemAction { Ok, Shrink, Stop };
struct GuardConfig {
    uint64_t reserve_bytes = 0;
    double shrink_factor = 1.5;
    double psi_soft = 10.0;
    double psi_hard = 25.0;
    double recover_margin = 0.15;
};
class MemoryGuard {
public:
    using Reader = std::function<MemoryState()>;
    explicit MemoryGuard(GuardConfig config, Reader reader = [] { return read_memory_state(); })
        : config_(config), reader_(std::move(reader)) {}
    MemAction check() {
        const MemoryState state = reader_();
        const double reserve = static_cast<double>(config_.reserve_bytes);
        const double pressure = state.psi_some_avg10.value_or(0.0);
        const double available = static_cast<double>(state.available);
        const double recovery = 1.0 + config_.recover_margin;
        MemAction target = MemAction::Ok;
        if (available < reserve || pressure >= config_.psi_hard) target = MemAction::Stop;
        else if (available < reserve * config_.shrink_factor || pressure >= config_.psi_soft) target = MemAction::Shrink;
        if (static_cast<int>(target) < static_cast<int>(last_)) {
            bool recovered = true;
            if (last_ == MemAction::Stop) recovered = available >= reserve * recovery && pressure < config_.psi_hard / recovery;
            if (target == MemAction::Ok && recovered)
                recovered = available >= reserve * config_.shrink_factor * recovery && pressure < config_.psi_soft / recovery;
            if (!recovered) target = last_;
        }
        last_ = target;
        return target;
    }
    MemAction last() const { return last_; }
private:
    GuardConfig config_;
    Reader reader_;
    MemAction last_ = MemAction::Ok;
};

struct MemoryReport {
    ProcessMemorySnapshot process;
    LedgerSnapshot ledger;
    std::vector<PhaseRecord> phases;
    AllocatorOverhead overhead;
    MemoryBudget budget;
};

inline void to_json(Json& json, const MemoryReport& report, const char* key = "memory_runtime") {
    json.begin_object(key);
    json.begin_object("process");
    json.boolean("ok", report.process.ok).uinteger("rss", report.process.rss).uinteger("rss_peak", report.process.rss_peak)
        .uinteger("swap", report.process.swap);
    if (report.process.pss) json.uinteger("pss", *report.process.pss);
    if (report.process.footprint) json.uinteger("footprint", *report.process.footprint);
    json.end_object();
    json.begin_object("ledger");
    json.uinteger("live_total", report.ledger.live_total).uinteger("peak_total", report.ledger.peak_total)
        .uinteger("allocs", report.ledger.allocs).uinteger("frees", report.ledger.frees);
    json.begin_array("categories");
    for (size_t i = 0; i < kCats; ++i)
        json.begin_object().str("name", to_string(static_cast<Cat>(i))).uinteger("live", report.ledger.live[i])
            .uinteger("peak", report.ledger.peak[i]).end_object();
    json.end_array(); json.end_object();
    json.begin_array("phases");
    for (const auto& phase : report.phases) {
        json.begin_object().str("name", phase.name).uinteger("peak_total", phase.peak_total)
            .uinteger("live_at_start", phase.live_at_start).uinteger("live_at_end", phase.live_at_end)
            .num("seconds", phase.seconds);
        json.begin_array("peak_by_category");
        for (size_t i = 0; i < kCats; ++i)
            json.begin_object().str("category", to_string(static_cast<Cat>(i))).uinteger("bytes", phase.peak[i]).end_object();
        json.end_array();
        json.end_object();
    }
    json.end_array();
    json.begin_object("allocator_overhead");
    json.boolean("valid", report.overhead.valid).num("factor", report.overhead.factor)
        .uinteger("requested", report.overhead.requested).uinteger("rss_delta", report.overhead.rss_delta);
    json.end_object();
    json.begin_object("budget");
    json.uinteger("available_now", report.budget.available_now).uinteger("reserve_bytes", report.budget.reserve_bytes)
        .uinteger("headroom_bytes", report.budget.headroom_bytes).num("fraction", report.budget.fraction)
        .uinteger("max_additional_bytes", report.budget.max_additional_bytes)
        .uinteger("tensor_budget_bytes", report.budget.tensor_budget_bytes)
        .uinteger("max_total_process_bytes", report.budget.max_total_process_bytes)
        .num("overhead_factor", report.budget.overhead_factor).boolean("pressured", report.budget.pressured);
    json.begin_array("notes"); for (const auto& note : report.budget.notes) json.str(nullptr, note); json.end_array();
    json.end_object();
    json.end_object();
}

} // namespace tensorf::profile::mem
