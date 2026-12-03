#pragma once

/*
 * ProfilerSuite.hpp
 * =================
 * The orchestrator of the profiler rewrite. It replaces the old Profiler.hpp pipeline (which benchmarked one
 * operation and let one function guess a whole model) with the four layers of the design document:
 *
 *   1. device       DeviceFingerprint   facts only: core classes, caches, SIMD, safe memory budget, sensors
 *   2. memory       TensorAccounting    measured RSS-per-tensor-byte overhead factor (needs the allocation hook);
 *                                       runs BEFORE the heavy stages, because they leave freed pages resident
 *   3. capability   CapabilitySuite     roofline-style kernels -> a capability VECTOR, not one score
 *   4. validation   WorkloadProbe       the analytic model vs real Matrix/Tensor ops -> Calibration + honest error
 *
 * Usage:
 *
 *     ProfilerSuite suite;
 *     Profile p = suite.run();                                   // stages 1-4 under one time budget
 *     std::string payload = ProfilerSuite::to_json(p);
 *     ProfilerSuite::print_summary(p);
 *
 * Behaviour that matters on a phone:
 *   - ONE wall-clock budget for everything. Each stage gets what remains, never more than its own cap, and a
 *     stage that cannot run is recorded as skipped WITH A REASON; nothing disappears silently.
 *   - The thermal guard of the capability suite governs the run: if the device is hot at the start or heats up,
 *     the capability stage stops and every later stage is skipped. A profile of a throttling phone is worse than none.
 *   - The memory stage needs the allocation hook (define TENSORF_MEMTRACK_IMPLEMENT in exactly one translation
 *     unit). Without it the stage is skipped and the default overhead factor is retained.
 *
 * Needs the framework on the include path as well (it measures real ops): -Iinclude/core -Iinclude/
 */

#include <chrono>
#include <ctime>
#include <cmath>
#include <exception>
#include <functional>
#include <string>
#include <utility>
#include <vector>

#include "Profiler/capability/CapabilitySuite.hpp"
#include "Profiler/capability/StorageProbe.hpp"
#include "Profiler/device/DeviceFingerprint.hpp"
#include "Profiler/platform/android/AndroidCollector.hpp"
#include "Profiler/platform/android/AndroidRuntimeTelemetry.hpp"
#include "Profiler/platform/ios/IOSCollector.hpp"
#include "Profiler/memory/TensorAccounting.hpp"
#include "Profiler/memory/MemoryRuntime.hpp"
#include "Profiler/workload/WorkloadProbe.hpp"

namespace tensorf::profile {

struct ProfileOptions {
    double total_budget_s      = 60.0;     // everything
    double capability_budget_s = 20.0;     // cap for stage 3
    bool   capability_sustained = false;   // the throttling probe is the longest capability phase; opt in
    bool   run_probe           = true;     // stage 4
    double probe_budget_s      = 25.0;
    double probe_size_scale    = 1.0;
    bool   measure_memory      = true;     // stage 2 (needs the allocation hook)
    double min_stage_s         = 3.0;      // below this much remaining time a stage is skipped, not started
    ThermalLimits thermal      = thermal_limits();   // --max-temp=C etc.; see ProfilerCommon.hpp
    std::string sysroot;                   // "" = this machine; tests point it at a fixture
    bool   verbose             = false;
    bool   collect_process_pss = true;
    bool   run_parallel_scaling = true;    // stage 3b: tiled parallel GEMM speedup / efficiency per thread count
    double scaling_budget_s    = 8.0;
    // Live progress for a host UI: ("start"|"end", stage, status, seconds, note). Called on the profiling thread.
    std::function<void(const std::string&, const std::string&, const std::string&, double, const std::string&)> progress;
    std::string scratch_dir;               // non-empty: run the sequential storage probe in this directory
    mem::BudgetPolicy memory_budget_policy;
    std::function<void(android::RuntimeTelemetry&)> android_runtime_collector; // optional JNI/native host adapter
};

struct StageRecord {
    std::string name;
    std::string status;                    // "ok" | "skipped" | "stopped" | "failed"
    double      seconds = 0;
    std::string note;
};

struct Profile {
    DeviceFingerprint fp;
    android::AndroidSystem android; bool have_android = false;
    android::RuntimeTelemetry android_runtime;
    android::RuntimeTelemetry android_runtime_end; bool have_android_runtime = false;
    android::AndroidSystem android_end;
    ios::IOSSystem apple_end;
    ios::IOSSystem apple; bool have_ios = false;
    CapabilityVector  cv;           bool have_capability = false;
    std::vector<kernels::ParallelGemmPoint> gemm_scaling;   // framework_gemm_scaling(): per mode x thread count
    StorageIo storage_io;           bool have_storage_io = false;
    wl::ProbeReport   probe;        bool have_probe = false;
    mem::MemoryMeasurement memory;  bool have_memory = false;
    mem::MemoryReport memory_runtime; bool have_memory_runtime = false;
    mem::ProcessMemorySnapshot process_memory_end;
    mem::LedgerSnapshot ledger_end;
    double mem_overhead_factor = 1.25;     // measured when stage 2 succeeded, else the default
    bool   mem_factor_measured = false;
    std::vector<StageRecord> stages;
    std::string stopped_reason;
    double total_seconds = 0;

    // Null when no real measurement backs the model.
    const wl::Calibration* calibration() const { return have_probe && probe.usable > 0 ? &probe.calibration : nullptr; }
    const StageRecord* stage(const std::string& name) const {
        for (const auto& s : stages) if (s.name == name) return &s;
        return nullptr;
    }
};

namespace detail {

// One real training step of a two-layer MLP through Tensor autograd, sized so its memory growth clears the
// meaningful-ratio threshold of TensorAccounting. Returns a closure that owns the net.
struct MemoryStep { std::function<void()> step; double modelled_bytes = 0; size_t H = 0; };

inline MemoryStep make_memory_step(size_t H, size_t B = 256, size_t I = 784, size_t O = 10) {
    struct Net { Tensor_t<float> x, w1, w2; };
    auto n = std::make_shared<Net>();
    {
        mem::MemScope s(mem::Cat::PARAMS);
        n->w1 = make_tensor<float>(Matrix<float>::randu(-.05f, .05f, {I, H}));
        n->w2 = make_tensor<float>(Matrix<float>::randu(-.05f, .05f, {H, O}));
    }
    n->x = make_tensor<float>(Matrix<float>::randu(-1.f, 1.f, {B, I}));
    n->x->requires_grad = false;
    wl::RunSpec r; r.mode = wl::Mode::TRAIN; r.opt_states = 0;
    wl::Workload w;
    w.layers = {wl::dense((double)B, (double)I, (double)H, r, "fc1", false), wl::elementwise((double)(B * H), 1, 2, r, "relu"),
                wl::dense((double)B, (double)H, (double)O, r, "fc2", false), wl::elementwise((double)(B * O), 2, 2, r, "sq")};
    MemoryStep ms; ms.H = H; ms.modelled_bytes = wl::estimate_memory(w, 1.0).tensor_total;
    ms.step = [n] {
        auto y = n->x->matmul(n->w1)->relu()->matmul(n->w2);
        auto loss = (y * y)->sum();
        loss->backward(Matrix<float>(std::vector<float>{1.f}, shape_t{1}));
        n->w1->zero_grad(); n->w2->zero_grad();
    };
    return ms;
}

inline std::string utc_timestamp() {
    const std::time_t tt = std::chrono::system_clock::to_time_t(std::chrono::system_clock::now());
    char buf[32];
    std::tm tmv{};
#if defined(_WIN32)
    gmtime_s(&tmv, &tt);
#else
    gmtime_r(&tt, &tmv);
#endif
    std::strftime(buf, sizeof buf, "%Y-%m-%dT%H:%M:%SZ", &tmv);
    return buf;
}

}  // namespace detail

class ProfilerSuite {
public:
    Profile run(const ProfileOptions& opt = {}) const {
        Profile p;
        mem::PhaseRecorder phase_recorder;
        Stopwatch total;
        auto remaining = [&] { return opt.total_budget_s - total.elapsed(); };
        auto record = [&](const char* name, const char* status, double secs, const std::string& note) {
            if (opt.progress) { try { opt.progress("end", name, status, secs, note); } catch (...) {} }
            p.stages.push_back({name, status, secs, note});
            if (opt.verbose) std::printf("[profiler] %-11s %-8s %6.2fs  %s\n", name, status, secs, note.c_str());
        };

        // 1. device (always runs: cheap, and every later stage needs it)
        {
            auto phase = phase_recorder.phase("device");
            if (opt.progress) { try { opt.progress("start", "device", "", 0.0, ""); } catch (...) {} }
            Stopwatch sw;
            p.fp = opt.sysroot.empty() ? detect_device() : detect_device_linux(opt.sysroot);
            if (p.fp.os == OS::Android) {
                p.android = android::collect_android(opt.sysroot);
                p.have_android = p.android.android;
                if (opt.android_runtime_collector) {
                    try {
                        opt.android_runtime_collector(p.android_runtime);
                        p.have_android_runtime = p.android_runtime.available;
                        if (!p.have_android_runtime)
                            p.android.notes.push_back("Android runtime adapter ran but did not provide an available snapshot");
                    } catch (const std::exception& e) {
                        p.android.notes.push_back(std::string("Android runtime adapter failed: ") + e.what());
                    }
                } else {
                    p.android.notes.push_back("runtime battery/network/process telemetry requires the host Android JNI adapter");
                }
            }
#if defined(__APPLE__) && TARGET_OS_IPHONE
            p.fp.os = OS::Apple;
            p.apple = ios::collect_ios();
            p.have_ios = p.apple.available;
            if (p.have_ios) {
                p.fp.model_name = p.apple.model;
                p.fp.os_release = p.apple.os_version;
                p.fp.vendor = Vendor::APPLE;
#if defined(__aarch64__)
                p.fp.arch = Arch::ARM64;
                p.fp.microarch = "Apple Silicon";
#else
                p.fp.arch = Arch::X86_64;
                p.fp.microarch = "iOS Simulator CPU";
#endif
                p.fp.clusters.clear();
                p.fp.logical_cpus = p.apple.logical_cpu_count;
                p.fp.usable_threads = std::max(1, p.apple.active_cpu_count);
                p.fp.physical_cores = p.apple.logical_cpu_count; // physical topology is not publicly exposed
                p.fp.memory.total_bytes = p.apple.physical_memory_bytes;
                p.fp.memory.available_bytes = p.apple.process_available_bytes;
                p.fp.memory.safe_budget_bytes = p.apple.process_available_bytes;
                p.fp.simd.neon = p.apple.neon; p.fp.simd.fp16 = p.apple.fp16;
                p.fp.simd.dotprod = p.apple.dotprod; p.fp.simd.i8mm = p.apple.i8mm; p.fp.simd.bf16 = p.apple.bf16;
                int next_cpu = 0;
                for (size_t index = 0; index < p.apple.core_clusters.size(); ++index) {
                    const auto& source = p.apple.core_clusters[index];
                    CoreCluster cluster;
                    cluster.cls = p.apple.core_clusters.size() == 1 ? CoreClass::UNIFORM :
                                  (index + 1 == p.apple.core_clusters.size() ? CoreClass::PERFORMANCE : CoreClass::EFFICIENCY);
                    cluster.physical_cores = source.logical_cores;
                    cluster.part_name = source.name;
                    cluster.l1d_bytes = source.l1_data_cache_bytes;
                    cluster.l2_bytes = source.l2_cache_bytes;
                    cluster.l3_bytes = p.apple.l3_cache_bytes;
                    if (source.l1_data_cache_bytes) cluster.caches.push_back({1, "Data", source.l1_data_cache_bytes,
                        source.cache_line_bytes, source.l1_associativity, {}});
                    if (source.l2_cache_bytes) cluster.caches.push_back({2, "Unified", source.l2_cache_bytes,
                        source.cache_line_bytes, 0, {}});
                    for (int cpu = 0; cpu < source.logical_cores; ++cpu) cluster.cpus.push_back(next_cpu++);
                    p.fp.clusters.push_back(std::move(cluster));
                }
                if (p.fp.clusters.empty()) {
                    CoreCluster cluster; cluster.physical_cores = p.apple.logical_cpu_count;
                    cluster.l1d_bytes = p.apple.l1_data_cache_bytes; cluster.l2_bytes = p.apple.l2_cache_bytes;
                    cluster.l3_bytes = p.apple.l3_cache_bytes;
                    if (p.apple.l1_data_cache_bytes) cluster.caches.push_back({1, "Data", p.apple.l1_data_cache_bytes, 0, 0, {}});
                    if (p.apple.l2_cache_bytes) cluster.caches.push_back({2, "Unified", p.apple.l2_cache_bytes, 0, 0, {}});
                    for (int cpu = 0; cpu < p.apple.logical_cpu_count; ++cpu) cluster.cpus.push_back(cpu);
                    p.fp.clusters.push_back(std::move(cluster));
                }
                StorageDevice storage; storage.name = "iOS application filesystem";
                storage.size_bytes = p.apple.storage_total_bytes; p.fp.storage.push_back(std::move(storage));
                if (p.apple.battery_level >= 0.0) {
                    p.fp.battery.present = true;
                    p.fp.battery.level_pct = static_cast<int>(std::lround(p.apple.battery_level * 100.0));
                    p.fp.battery.status = p.apple.battery_state == "charging" ? "Charging" :
                                          p.apple.battery_state == "full" ? "Full" :
                                          p.apple.battery_state == "unplugged" ? "Discharging" : "Unknown";
                }
                for (const auto& unavailable : p.apple.unavailable_metrics) p.fp.notes.push_back(unavailable);
            }
#endif
            p.memory_runtime.process = mem::read_process_memory(opt.collect_process_pss, opt.sysroot);
            p.memory_runtime.ledger = mem::MemoryLedger::global().snapshot();
            p.memory_runtime.budget = mem::plan_budget(p.fp, p.memory_runtime.process, opt.memory_budget_policy,
                                                       mem::read_memory_psi_avg10(opt.sysroot));
            p.have_memory_runtime = true;
            record("device", "ok", sw.elapsed(), p.fp.model_name + " | " + p.fp.microarch +
                   (p.have_android ? " | Android platform details collected" : "") +
                   (p.have_ios ? " | iOS platform details collected" : ""));
        }

        // 2. memory overhead factor (needs the allocation hook).
        // Runs BEFORE the heavy stages on purpose: the capability suite and the probe touch hundreds of MB, and the
        // allocator keeps freed pages resident, so a later step would reuse them and peak RSS would not move.
        // Light (< 1 s) and thermally pre-checked.
        const std::string thermal_now = [&] {
            ThermalProbe tp(opt.sysroot);
            return thermal_verdict(tp.read(), tp.hottest_c(), p.fp.battery.charging(), [&] { SuiteConfig g; g.stop_cpu_c = opt.thermal.cpu_c; g.stop_battery_c = opt.thermal.battery_c; g.max_rise_c = opt.thermal.rise_c; return g; }());
        }();
        {
        auto phase = phase_recorder.phase("memory");
            if (opt.progress) { try { opt.progress("start", "memory", "", 0.0, ""); } catch (...) {} }
        if (!opt.measure_memory) record("memory", "skipped", 0, "disabled by options");
        else if (p.have_ios) record("memory", "skipped", 0, "iOS process-memory accounting backend is not implemented; native available-memory snapshot is included");
        else if (!thermal_now.empty()) record("memory", "skipped", 0, "device too hot: " + thermal_now);
        else if (!mem::hook_active()) record("memory", "skipped", 0, "allocation hook not linked (define TENSORF_MEMTRACK_IMPLEMENT in one translation unit); default overhead factor kept");
        else if (std::min(5.0, remaining()) < 1.0) record("memory", "skipped", 0, "not enough time budget left");
        else {
            Stopwatch sw;
            // Largest net that is safe: its modelled memory must stay under 10% of the device's safe budget and 96 MB.
            const uint64_t budget_bytes = p.memory_runtime.budget.tensor_budget_bytes > 0
                ? std::min(p.fp.memory.safe_budget_bytes, p.memory_runtime.budget.tensor_budget_bytes)
                : p.fp.memory.safe_budget_bytes;
            const double cap = budget_bytes > 0 ? std::min(0.10 * static_cast<double>(budget_bytes), 96.0 * 1048576.0)
                                                : 48.0 * 1048576.0;
            bool done = false;
            for (size_t H : {(size_t)768, (size_t)512, (size_t)256, (size_t)128}) {
                try {
                    detail::MemoryStep ms = detail::make_memory_step(H);
                    if (ms.modelled_bytes * 1.25 > cap) continue;
                    // COLD single step, on purpose: the peak a real run reaches is its first step in a fresh heap. A warm-up (or
                    // a second repeat) reuses pages the allocator already holds, so RSS barely rises and the ratio reads
                    // far too low (measured: 0.99 cold, 0.54 warmed, 0.17 after the heavy stages).
                    mem::MeasureOptions mo; mo.warmup = 0; mo.repeats = 1;
                    p.memory = mem::measure_memory(ms.step, mo);
                    p.have_memory = true;
                    done = true;
                    if (p.memory.factor_valid) {
                        p.mem_overhead_factor = p.memory.recommended_factor();
                        p.mem_factor_measured = true;
                        record("memory", "ok", sw.elapsed(), "overhead factor " + std::to_string(p.mem_overhead_factor).substr(0, 5) + " (H=" + std::to_string(H) + ")");
                    } else {
                        std::string why = p.memory.notes.empty() ? "no valid ratio" : p.memory.notes.front();
                        record("memory", "skipped", sw.elapsed(), "factor not measurable here: " + why + "; default kept");
                    }
                    break;
                } catch (const std::exception& e) {
                    record("memory", "failed", sw.elapsed(), std::string("exception: ") + e.what());
                    done = true;
                    break;
                }
            }
            if (!done) record("memory", "skipped", sw.elapsed(), "device memory budget too small for the reference step; default kept");
        }
        }

        // 3. capability
        {
            auto phase = phase_recorder.phase("capability");
            if (opt.progress) { try { opt.progress("start", "capability", "", 0.0, ""); } catch (...) {} }
            const double budget = std::min(opt.capability_budget_s, remaining());
            if (p.have_ios) {
                record("capability", "skipped", 0, "native iOS capability/thermal benchmark backend is not implemented yet");
            } else if (budget < opt.min_stage_s) {
                record("capability", "skipped", 0, "not enough time budget left");
                p.stopped_reason = "time budget exhausted before the capability stage";
            } else {
                Stopwatch sw;
                SuiteConfig sc;
                sc.time_budget_s = budget; sc.run_sustained = opt.capability_sustained; sc.sysroot = opt.sysroot; sc.verbose = false;
                sc.stop_cpu_c = opt.thermal.cpu_c; sc.stop_battery_c = opt.thermal.battery_c; sc.max_rise_c = opt.thermal.rise_c;
                p.cv = CapabilitySuite(sc).run(p.fp);
                p.have_capability = p.cv.compute_best_gflops() > 0;
                if (!p.cv.stopped_reason.empty()) {
                    const bool thermal = p.cv.stopped_reason.find("thermal") != std::string::npos;
                    record("capability", "stopped", sw.elapsed(), p.cv.stopped_reason);       // the guard working is a stop, not a failure
                    if (thermal) p.stopped_reason = p.cv.stopped_reason;
                } else {
                    record("capability", p.have_capability ? "ok" : "failed", sw.elapsed(),
                           p.have_capability ? "" : "no compute rate was measured");
                }
            }
        }
        const bool thermal_stop = p.stopped_reason.find("thermal") != std::string::npos;

        // 3b. parallel GEMM scaling of the framework's own backend (OpenMP / std pool / BLAS) on this device
        {
            auto phase = phase_recorder.phase("parallel_scaling");
            if (opt.progress) { try { opt.progress("start", "parallel_scaling", "", 0.0, ""); } catch (...) {} }
            const double budget = std::min(opt.scaling_budget_s, remaining());
            if (!opt.run_parallel_scaling) record("parallel_scaling", "skipped", 0, "disabled by options");
            else if (!p.have_capability || thermal_stop) record("parallel_scaling", "skipped", 0, thermal_stop ? "device too hot" : "no capability data");
            else if (budget < opt.min_stage_s) record("parallel_scaling", "skipped", 0, "not enough time budget left");
            else {
                Stopwatch sw;
                std::vector<int> ts{1};
                for (int t = 2; t < p.fp.usable_threads; t *= 2) ts.push_back(t);
                if (p.fp.usable_threads > 1) ts.push_back(p.fp.usable_threads);
                const double window = std::max(0.05, std::min(0.25, budget / (3.0 * ts.size() * 2.0 + 1.0)));
                try {
                    p.gemm_scaling = kernels::framework_gemm_scaling({512, 512, 512, "sq512"}, ts, window, 2, Deadline(budget),
                                                                   size_t(p.fp.memory.safe_budget_bytes ? p.fp.memory.safe_budget_bytes / 4 : (size_t(256) << 20)));
                    record("parallel_scaling", p.gemm_scaling.empty() ? "failed" : "ok", sw.elapsed(),
                           std::string("backend ") + tensorf::parallel::ParallelConfig::backend_name());
                } catch (const std::exception& e) { record("parallel_scaling", "failed", sw.elapsed(), e.what()); }
            }
        }
        // 3c. storage throughput (only when the host gives a writable scratch directory)
        if (!opt.scratch_dir.empty()) {
            Stopwatch sw;
            p.storage_io = storage_probe(opt.scratch_dir);
            p.have_storage_io = p.storage_io.ok;
            record("storage", p.storage_io.ok ? "ok" : "failed", sw.elapsed(), p.storage_io.note);
        }

        // 4. validation of the workload model against real ops
        {
        auto phase = phase_recorder.phase("validation");
            if (opt.progress) { try { opt.progress("start", "validation", "", 0.0, ""); } catch (...) {} }
        if (!opt.run_probe) record("validation", "skipped", 0, "disabled by options");
        else if (!p.have_capability) record("validation", "skipped", 0, thermal_stop ? "device too hot" : "no capability data to validate");
        else if (thermal_stop) record("validation", "skipped", 0, "device too hot");
        else if (std::min(opt.probe_budget_s, remaining()) < opt.min_stage_s) record("validation", "skipped", 0, "not enough time budget left");
        else {
            Stopwatch sw;
            wl::ProbeConfig pc;
            pc.time_budget_s = std::min(opt.probe_budget_s, remaining());
            pc.size_scale = opt.probe_size_scale; pc.sysroot = opt.sysroot; pc.guard.sysroot = opt.sysroot;
            pc.guard.stop_cpu_c = opt.thermal.cpu_c; pc.guard.stop_battery_c = opt.thermal.battery_c; pc.guard.max_rise_c = opt.thermal.rise_c;
            p.probe = wl::run_probe(p.fp, p.cv, pc);
            p.have_probe = p.probe.usable > 0;
            const std::string note = std::to_string(p.probe.usable) + " cases usable; leave-one-out error " +
                                     std::to_string((int)std::lround(p.probe.overall_loo_error * 100)) + "%" +
                                     (p.probe.stopped_reason.empty() ? "" : "; stopped: " + p.probe.stopped_reason);
            record("validation", !p.have_probe ? "failed" : p.probe.stopped_reason.empty() ? "ok" : "stopped", sw.elapsed(), note);
            if (p.probe.stopped_reason.find("thermal") != std::string::npos) p.stopped_reason = p.probe.stopped_reason;
        }
        }

        // End-of-run snapshots let the unified profile report deltas rather than pretending
        // a single reading is a rate or a temperature trend.
        if (p.have_android) {
            p.android_end = android::collect_android(opt.sysroot);
            if (opt.android_runtime_collector && p.have_android_runtime) {
                try { opt.android_runtime_collector(p.android_runtime_end); }
                catch (const std::exception& e) { p.android.notes.push_back(std::string("final Android runtime snapshot failed: ") + e.what()); }
            }
        }
#if defined(__APPLE__) && TARGET_OS_IPHONE
        if (p.have_ios) p.apple_end = ios::collect_ios();
#endif
        if (p.have_memory_runtime) {
            p.process_memory_end = mem::read_process_memory(false, opt.sysroot);
            p.ledger_end = mem::MemoryLedger::global().snapshot();
            p.memory_runtime.phases = phase_recorder.records();
        }
        p.total_seconds = total.elapsed();
        return p;
    }

    static std::string to_json(const Profile& p) {
        Json j;
        j.begin_object();
        j.str("schema", "tensorf.profile/3").str("timestamp", detail::utc_timestamp()).num("total_seconds", p.total_seconds)
         .str("stopped_reason", p.stopped_reason).num("memory_overhead_factor", p.mem_overhead_factor)
         .boolean("memory_overhead_measured", p.mem_factor_measured);
        j.begin_array("stages");
        for (const auto& s : p.stages) j.begin_object().str("name", s.name).str("status", s.status).num("seconds", s.seconds).str("note", s.note).end_object();
        j.end_array();
        ::tensorf::profile::to_json(j, p.fp);
        if (p.have_memory_runtime) {
            mem::to_json(j, p.memory_runtime);
            j.begin_object("memory_runtime_end");
            j.boolean("process_ok", p.process_memory_end.ok).uinteger("rss", p.process_memory_end.rss)
             .uinteger("rss_peak", p.process_memory_end.rss_peak).uinteger("swap", p.process_memory_end.swap)
             .uinteger("ledger_live_total", p.ledger_end.live_total).uinteger("ledger_peak_total", p.ledger_end.peak_total)
             .uinteger("ledger_allocs", p.ledger_end.allocs).uinteger("ledger_frees", p.ledger_end.frees);
            if (p.process_memory_end.rss >= p.memory_runtime.process.rss)
                j.uinteger("rss_growth_bytes", p.process_memory_end.rss - p.memory_runtime.process.rss);
            j.end_object();
        }
        if (p.have_android) {
            j.begin_object("android"); android::to_json(j, p.android); j.end_object();
            j.begin_object("android_end"); android::to_json(j, p.android_end); j.end_object();
            j.begin_array("thermal_change");
            for (const auto& first : p.android.thermal) {
                for (const auto& last : p.android_end.thermal) if (first.name == last.name) {
                    j.begin_object().str("sensor", first.name).num("start_c", first.temp_c)
                     .num("end_c", last.temp_c).num("delta_c", last.temp_c - first.temp_c).end_object();
                    break;
                }
            }
            j.end_array();
            if (p.android.battery.level_pct >= 0 && p.android_end.battery.level_pct >= 0)
                j.integer("battery_level_change_pct", p.android_end.battery.level_pct - p.android.battery.level_pct);
        }
        if (p.have_android_runtime) {
            const auto& a = p.android_runtime;
            j.begin_object("android_runtime");
            j.uinteger("captured_elapsed_realtime_ms", p.android_runtime.captured_elapsed_realtime_ms);
            j.integer("battery_level_pct", a.battery_level_pct).integer("battery_voltage_mv", a.battery_voltage_mv)
             .integer("battery_current_ua", a.battery_current_ua).num("battery_charge_counter_uah", static_cast<double>(a.battery_charge_counter_uah))
             .num("battery_energy_counter_nwh", static_cast<double>(a.battery_energy_counter_nwh))
             .str("battery_state", a.battery_state).str("thermal_status", a.thermal_status)
             .str("active_network_type", a.active_network_type).str("local_ip", a.local_ip).str("mac_address", a.mac_address)
             .integer("downstream_bandwidth_kbps", a.downstream_bandwidth_kbps).integer("upstream_bandwidth_kbps", a.upstream_bandwidth_kbps)
             .num("uid_rx_bytes", static_cast<double>(a.uid_rx_bytes)).num("uid_tx_bytes", static_cast<double>(a.uid_tx_bytes))
             .num("total_rx_bytes", static_cast<double>(a.total_rx_bytes)).num("total_tx_bytes", static_cast<double>(a.total_tx_bytes))
             .uinteger("app_rss_bytes", a.app_rss_bytes).uinteger("app_pss_bytes", a.app_pss_bytes)
             .uinteger("app_heap_used_bytes", a.app_heap_used_bytes).uinteger("app_heap_limit_bytes", a.app_heap_limit_bytes)
             .integer("app_process_count", a.app_process_count).integer("app_thread_count", a.app_thread_count);
            j.begin_array("unavailable_metrics"); for (const auto& n : a.unavailable_metrics) j.str(nullptr, n); j.end_array();
            j.end_object();
            if (p.android_runtime_end.available) {
                const double elapsed_s = p.android_runtime_end.captured_elapsed_realtime_ms > p.android_runtime.captured_elapsed_realtime_ms
                    ? (p.android_runtime_end.captured_elapsed_realtime_ms - p.android_runtime.captured_elapsed_realtime_ms) / 1000.0 : 0.0;
                j.begin_object("android_runtime_delta");
                j.num("measurement_seconds", elapsed_s);
                if (elapsed_s > 0 && p.android_runtime.uid_rx_bytes >= 0 && p.android_runtime_end.uid_rx_bytes >= p.android_runtime.uid_rx_bytes)
                    j.num("download_bytes_per_second", (p.android_runtime_end.uid_rx_bytes - p.android_runtime.uid_rx_bytes) / elapsed_s);
                if (elapsed_s > 0 && p.android_runtime.uid_tx_bytes >= 0 && p.android_runtime_end.uid_tx_bytes >= p.android_runtime.uid_tx_bytes)
                    j.num("upload_bytes_per_second", (p.android_runtime_end.uid_tx_bytes - p.android_runtime.uid_tx_bytes) / elapsed_s);
                if (elapsed_s > 0 && p.android_runtime.total_rx_bytes >= 0 && p.android_runtime_end.total_rx_bytes >= p.android_runtime.total_rx_bytes)
                    j.num("device_download_bytes_per_second", (p.android_runtime_end.total_rx_bytes - p.android_runtime.total_rx_bytes) / elapsed_s);
                if (elapsed_s > 0 && p.android_runtime.total_tx_bytes >= 0 && p.android_runtime_end.total_tx_bytes >= p.android_runtime.total_tx_bytes)
                    j.num("device_upload_bytes_per_second", (p.android_runtime_end.total_tx_bytes - p.android_runtime.total_tx_bytes) / elapsed_s);
                if (p.android_runtime.battery_energy_counter_nwh >= 0 && p.android_runtime_end.battery_energy_counter_nwh >= 0 &&
                    p.android_runtime.battery_energy_counter_nwh >= p.android_runtime_end.battery_energy_counter_nwh)
                    j.num("energy_consumed_nwh", static_cast<double>(p.android_runtime.battery_energy_counter_nwh - p.android_runtime_end.battery_energy_counter_nwh));
                if (p.android_runtime.battery_level_pct >= 0 && p.android_runtime_end.battery_level_pct >= 0)
                    j.integer("battery_level_change_pct", p.android_runtime_end.battery_level_pct - p.android_runtime.battery_level_pct);
                j.end_object();
            }
        }
        if (p.have_ios) {
            j.begin_object("ios");
            j.str("model", p.apple.model).str("os_version", p.apple.os_version)
             .str("battery_state", p.apple.battery_state).str("thermal_state", p.apple.thermal_state)
             .str("gpu_name", p.apple.gpu_name).str("mac_address", p.apple.mac_address).num("battery_level", p.apple.battery_level)
             .uinteger("physical_memory_bytes", p.apple.physical_memory_bytes)
             .uinteger("process_available_bytes", p.apple.process_available_bytes)
             .uinteger("storage_total_bytes", p.apple.storage_total_bytes)
             .uinteger("storage_available_bytes", p.apple.storage_available_bytes)
             .uinteger("l1_data_cache_bytes", p.apple.l1_data_cache_bytes)
             .uinteger("l2_cache_bytes", p.apple.l2_cache_bytes).uinteger("l3_cache_bytes", p.apple.l3_cache_bytes)
             .integer("logical_cpu_count", p.apple.logical_cpu_count).integer("active_cpu_count", p.apple.active_cpu_count)
             .boolean("neon", p.apple.neon).boolean("fp16", p.apple.fp16).boolean("dotprod", p.apple.dotprod)
             .boolean("i8mm", p.apple.i8mm).boolean("bf16", p.apple.bf16);
            j.begin_array("cpu_clusters");
            for (const auto& c : p.apple.core_clusters)
                j.begin_object().str("name", c.name).integer("logical_cores", c.logical_cores)
                 .uinteger("l1_data_cache_bytes", c.l1_data_cache_bytes).uinteger("l2_cache_bytes", c.l2_cache_bytes).end_object();
            j.end_array();
            j.begin_array("network_interfaces");
            for (const auto& n : p.apple.network) j.begin_object().str("name", n.name).uinteger("bytes_in", n.bytes_in).uinteger("bytes_out", n.bytes_out)
                 .str("ipv4_address", n.ipv4_address).str("ipv6_address", n.ipv6_address).end_object();
            j.end_array();
            j.begin_array("unavailable_metrics"); for (const auto& n : p.apple.unavailable_metrics) j.str(nullptr, n); j.end_array();
            j.end_object();
            uint64_t rx0 = 0, tx0 = 0, rx1 = 0, tx1 = 0;
            for (const auto& n : p.apple.network) { rx0 += n.bytes_in; tx0 += n.bytes_out; }
            for (const auto& n : p.apple_end.network) { rx1 += n.bytes_in; tx1 += n.bytes_out; }
            if (p.apple_end.available && p.total_seconds > 0 && rx1 >= rx0 && tx1 >= tx0) {
                j.begin_object("ios_network_delta");
                j.num("measurement_seconds", p.total_seconds)
                 .num("download_bytes_per_second", (rx1 - rx0) / p.total_seconds)
                 .num("upload_bytes_per_second", (tx1 - tx0) / p.total_seconds);
                if (p.apple.battery_level >= 0 && p.apple_end.battery_level >= 0)
                    j.num("battery_level_change", p.apple_end.battery_level - p.apple.battery_level);
                j.str("thermal_state_start", p.apple.thermal_state).str("thermal_state_end", p.apple_end.thermal_state);
                j.end_object();
            }
        }
        if (p.have_capability) ::tensorf::profile::to_json(j, p.cv);
        if (!p.gemm_scaling.empty()) {
            j.begin_array("parallel_scaling");
            for (const auto& g : p.gemm_scaling)
                j.begin_object().str("mode", g.mode).num("threads", g.threads).boolean("ok", g.ok).num("gflops", g.gflops).num("speedup", g.speedup).num("efficiency", g.efficiency).num("vs_blas", g.vs_blas).end_object();
            j.end_array();
            j.str("parallel_backend", tensorf::parallel::ParallelConfig::backend_name());
        }
        if (p.have_storage_io) j.begin_object("storage_io").num("seq_write_mbps", p.storage_io.seq_write_mbps).num("seq_read_mbps", p.storage_io.seq_read_mbps).boolean("read_cache_possible", p.storage_io.read_cache_possible).end_object();
        if (p.have_probe) wl::to_json(j, p.probe);
        if (p.have_memory) mem::to_json(j, p.memory);
        j.end_object();
        return j.finish();
    }

    static void print_summary(const Profile& p) {
        std::printf("\n══════════════════════════════════════════════════════\n  TensorF profile  (%.1f s)\n══════════════════════════════════════════════════════\n", p.total_seconds);
        std::printf("\n[ Device ]\n  %s  (%s)\n  %d logical / %d physical cores, %d usable threads, %zu cluster(s)\n  SIMD: %s\n  cache: L1d %llu KB, L2 %llu KB, L3 %llu MB\n  memory: %llu MB total, safe budget %llu MB\n",
                    p.fp.model_name.c_str(), p.fp.microarch.c_str(), p.fp.logical_cpus, p.fp.physical_cores, p.fp.usable_threads, p.fp.clusters.size(), p.fp.simd.summary().c_str(),
                    (unsigned long long)(p.fp.l1d_bytes() >> 10), (unsigned long long)(p.fp.l2_bytes() >> 10), (unsigned long long)(p.fp.l3_bytes() >> 20),
                    (unsigned long long)(p.fp.memory.total_bytes >> 20), (unsigned long long)(p.fp.memory.safe_budget_bytes >> 20));
        if (p.have_capability)
            std::printf("\n[ Capability ]\n  f32 GEMM %.1f GFLOP/s (skinny %.1f), int8 %.1f GOP/s\n  bandwidth: L1 %.0f / L2 %.0f / L3 %.0f / DRAM %.1f GB/s\n  latency: L1 %.1f / L2 %.1f / L3 %.1f / DRAM %.0f ns\n  gather %.2f GB/s, per-op %.0f ns, noise %.0f%%\n",
                        p.cv.f32_gflops_best, p.cv.f32_gflops_skinny, p.cv.i8_gops, p.cv.bw_l1_gbs, p.cv.bw_l2_gbs, p.cv.bw_l3_gbs, p.cv.bw_dram_gbs,
                        p.cv.lat_l1_ns, p.cv.lat_l2_ns, p.cv.lat_l3_ns, p.cv.lat_dram_ns, p.cv.gather_gbs, p.cv.tiny_op_ns, p.cv.noise * 100);
        if (p.have_capability && p.cv.fw.usable())
            std::printf("  framework (%s): f32 %.1f, skinny %.1f GFLOP/s; BLAS threads %s (x%.2f)\n", p.cv.fw.backend.c_str(), p.cv.fw.best_f32(),
                        p.cv.fw.gflops("f32_skinny"), p.cv.fw.threads_effective ? "help" : "do not help", p.cv.fw.max_speedup);
        if (p.have_probe) wl::print_report(p.probe);
        if (p.have_memory_runtime) {
            const std::string pss = p.memory_runtime.process.pss
                ? std::to_string(*p.memory_runtime.process.pss / 1048576.0) + " MB" : "unavailable";
            std::printf("\n[ Process memory ]\n  RSS %.1f MB, PSS %s, tensor budget %.1f MB\n",
                        p.memory_runtime.process.rss / 1048576.0, pss.c_str(),
                        p.memory_runtime.budget.tensor_budget_bytes / 1048576.0);
        }
        if (p.have_memory) std::printf("\n[ Tensor accounting ]\n  overhead factor %s%.2f   (tensor growth %.1f MB, RSS growth %.1f MB)\n", p.mem_factor_measured ? "" : "(default) ", p.mem_overhead_factor,
                                       p.memory.tensor_growth() / 1048576.0, p.memory.rss_growth() / 1048576.0);
        std::printf("\n[ Stages ]\n");
        for (const auto& s : p.stages) std::printf("  %-11s %-8s %6.2fs  %s\n", s.name.c_str(), s.status.c_str(), s.seconds, s.note.c_str());
        if (!p.stopped_reason.empty()) std::printf("  STOPPED: %s\n", p.stopped_reason.c_str());
    }
};

}  // namespace tensorf::profile
