#pragma once
// Turns raw profiler measurements into 0-10 scores per class, so decisions can read one number per
// concern. See SCORING.md for the justification of every anchor.
//
// Rules (they are the contract, tests rely on them):
//  * A score exists only if backed by a measurement. Unknown => NaN (serialised as absent), never 0.
//  * Every metric is mapped by a monotone function between two anchors (score 0 at `lo`, 10 at `hi`);
//    log scale for rates/sizes (a 2x gain matters equally at any level), linear for ratios/percentages.
//  * A class score is the weighted mean of its KNOWN metrics; `coverage` = known weight / total weight.
//  * Anchors are priors. Fleet data from the profiling experiment recalibrates them (SCORING.md, section 6);
//    they are echoed in the JSON so the server can recompute scores without the device.
//  * GPU / NPU: a device node or a name is not a measurement. They stay unscored until a throughput probe exists.
#include <algorithm>
#include <cmath>
#include <limits>
#include <string>
#include <vector>
#include "Profiler/ProfilerSuite.hpp"
#include "Profiler/capability/StorageProbe.hpp"

namespace tensorf::profile::score {

constexpr double NaN = std::numeric_limits<double>::quiet_NaN();
inline bool known(double v) { return std::isfinite(v); }

enum class Scale { Log, LogInv, Lin, Ordinal };

inline double map_score(double x, double lo, double hi, Scale s) {
    if (!known(x)) return NaN;
    auto clamp01 = [](double v) { return std::max(0.0, std::min(1.0, v)); };
    switch (s) {
        case Scale::Log:    return x <= 0 ? 0.0 : 10.0 * clamp01(std::log(x / lo) / std::log(hi / lo));
        case Scale::LogInv: return x <= 0 ? 10.0 : 10.0 * clamp01(std::log(lo / x) / std::log(lo / hi));  // lo = worst (score 0), hi = best (10)
        case Scale::Lin:
        case Scale::Ordinal: return 10.0 * clamp01((x - lo) / (hi - lo));
    }
    return NaN;
}

struct Metric {
    std::string id, unit, why;
    double value = NaN, score = NaN, weight = 1.0, lo = 0, hi = 1;
    Scale scale = Scale::Log;
    std::string confidence = "measured";    // "measured" | "link-advertised" | "device-level" | "derived"
};

struct ClassScore {
    std::string name;
    std::vector<Metric> metrics;
    double score = NaN, coverage = 0;
    std::string note;
    void finish() {
        double sw = 0, ss = 0, all = 0;
        for (const auto& m : metrics) { all += m.weight; if (known(m.score)) { sw += m.weight; ss += m.weight * m.score; } }
        score = sw > 0 ? ss / sw : NaN;
        coverage = all > 0 ? sw / all : 0;
    }
};

struct Gate { std::string id; std::string state; std::string detail; };   // state: "pass" | "fail" | "unknown"

struct NetworkMeasurement {              // measured against the central server by the host app
    bool ok = false;
    double up_mbps = NaN, down_mbps = NaN, rtt_ms = NaN;
    bool metered = false, metered_known = false;
    std::string type;                    // "wifi" | "cellular" | ...
};

struct ScoreInputs {
    NetworkMeasurement net;
    StorageIo storage;                   // storage_probe() result, if run
    double idle_power_w = NaN;           // power with the device idle and screen state equal to the run's
    bool device_idle = false, device_idle_known = false;
    // Eligibility policy, after the FL production-system criteria (idle, charging, unmetered).
    bool require_charging = true, require_unmetered = true;
    double min_battery_pct = 30, max_psi_some_avg10 = 10;
};

struct ScoreCard {
    int version = 1;
    std::vector<ClassScore> classes;
    std::vector<Gate> gates;
    bool eligible = false;               // every gate is "pass"
    double overall = NaN, overall_coverage = 0;
    const ClassScore* get(const std::string& n) const { for (auto& c : classes) if (c.name == n) return &c; return nullptr; }
};

namespace detail {
inline Metric M(const char* id, const char* unit, double v, double lo, double hi, Scale s, double w, const char* why,
                const char* conf = "measured") {
    Metric m; m.id = id; m.unit = unit; m.value = v; m.lo = lo; m.hi = hi; m.scale = s; m.weight = w; m.why = why; m.confidence = conf;
    m.score = map_score(v, lo, hi, s);
    return m;
}
inline std::string lower(std::string s) { for (auto& c : s) c = (char)std::tolower((unsigned char)c); return s; }
inline double thermal_status_value(const std::string& raw) {   // Android PowerManager thermal status ladder
    const std::string s = lower(raw);
    if (s.find("none") != std::string::npos) return 0;
    if (s.find("light") != std::string::npos) return 1;
    if (s.find("moderate") != std::string::npos) return 2;
    if (s.find("severe") != std::string::npos) return 3;
    if (s.find("critical") != std::string::npos) return 4;
    if (s.find("emergency") != std::string::npos) return 5;
    if (s.find("shutdown") != std::string::npos) return 6;
    return NaN;
}
inline double ml_isa_count(const SimdFeatures& f) {
    return f.neon || f.fp16 || f.dotprod || f.i8mm || f.bf16 || f.sve2
        ? double(f.dotprod) + f.i8mm + f.fp16 + f.bf16 + f.sve2
        : double(f.avx2 && f.fma) + f.avx512f + f.avx512_vnni + f.avx512_bf16 + f.amx;
}
}  // namespace detail

// Incremental device power (W) over the profiling run from the battery energy counter (device-level).
inline double run_power_w(const Profile& p, bool* charging = nullptr) {
    const auto& a = p.android_runtime; const auto& b = p.android_runtime_end;
    if (!p.have_android_runtime || !a.available || !b.available) return NaN;
    if (charging) *charging = detail::lower(a.battery_state).find("charg") != std::string::npos;
    if (a.battery_energy_counter_nwh < 0 || b.battery_energy_counter_nwh < 0) return NaN;
    if (b.captured_elapsed_realtime_ms <= a.captured_elapsed_realtime_ms) return NaN;
    const double s = double(b.captured_elapsed_realtime_ms - a.captured_elapsed_realtime_ms) / 1000.0;
    const double nwh = double(a.battery_energy_counter_nwh - b.battery_energy_counter_nwh);   // remaining energy falls
    if (nwh <= 0 || s < 5.0) return NaN;                                                      // charging / too short to resolve
    return nwh * 1e-9 * 3600.0 / s;
}

inline ScoreCard evaluate(const Profile& p, const ScoreInputs& in = {}) {
    using namespace detail;
    ScoreCard sc;
    const CapabilityVector& cv = p.cv;
    const bool cap = p.have_capability;

    // 1. compute ─ what one thread / the instruction set can do
    {
        ClassScore c; c.name = "compute";
        const double f32 = !cap ? NaN : (cv.blas_f32_gflops > 0 ? cv.blas_f32_gflops : cv.f32_gflops_best > 0 ? cv.f32_gflops_best : NaN);
        c.metrics.push_back(M("f32_gemm_1t", "GFLOP/s", f32, 1, 50, Scale::Log, 3, "training is f32 GEMM-bound; framework rate (BLAS) preferred over the portable loop"));
        c.metrics.push_back(M("f32_gemm_skinny_1t", "GFLOP/s", !cap ? NaN : (cv.blas_f32_gflops_skinny > 0 ? cv.blas_f32_gflops_skinny : cv.f32_gflops_skinny > 0 ? cv.f32_gflops_skinny : NaN),
                              0.3, 20, Scale::Log, 1, "small-batch / decode shape: where mobile GEMMs actually live"));
        c.metrics.push_back(M("int8_gops_1t", "GOP/s", cap && cv.i8_gops > 0 ? cv.i8_gops : NaN, 2, 200, Scale::Log, 1.5, "quantised inference and int8 training paths"));
        c.metrics.push_back(M("gather_efficiency", "ratio", cap && cv.gather_efficiency > 0 ? cv.gather_efficiency : NaN, 0.02, 0.4, Scale::Log, 1, "GNN / sparse workloads: irregular access vs streaming bandwidth"));
        if (p.fp.simd.neon || p.fp.simd.avx2 || p.fp.simd.sse2)
            c.metrics.push_back(M("ml_isa_features", "count", ml_isa_count(p.fp.simd), 0, 4, Scale::Ordinal, 0.5, "dotprod/i8mm/fp16/bf16/sve2 (Arm) or avx2+fma/avx512/vnni/amx (x86)", "derived"));
        c.finish(); sc.classes.push_back(c);
    }
    // 2. parallel ─ does using more cores pay off on THIS device
    {
        ClassScore c; c.name = "parallel";
        const double sp = cap && cv.fw.usable() ? cv.fw.max_speedup : NaN;
        const bool multi = p.fp.usable_threads >= 2;
        if (!multi) c.note = "single usable thread: nothing to parallelise, class not applicable";
        if (multi) {
        c.metrics.push_back(M("blas_thread_speedup", "x", sp, 1.0, 6.0, Scale::Lin, 2, "best framework GEMM speedup over 1 thread (BLAS threads)"));
        double tiled = NaN;
        for (const auto& g : p.gemm_scaling) if (g.ok && g.mode != "blas") tiled = known(tiled) ? std::max(tiled, g.speedup) : g.speedup;
        c.metrics.push_back(M("tiled_gemm_speedup", "x", tiled, 1.0, 6.0, Scale::Lin, 2, "best speedup of TensorF's tiled parallel GEMM (pool/OpenMP)"));
        c.metrics.push_back(M("cluster_mixing", "bool", cap && cv.scaling.size() > 1 ? (cv.mixing_hurts ? 0.0 : 1.0) : NaN, 0, 1, Scale::Ordinal, 1, "big.LITTLE: using all clusters together must not be slower than the best cluster"));
        c.metrics.push_back(M("barrier_roundtrip_us", "us", cap && cv.barrier_roundtrip_us > 0 ? cv.barrier_roundtrip_us : NaN, 200, 5, Scale::LogInv, 1, "synchronisation cost bounds how fine parallel work can be"));
        }
        c.finish(); sc.classes.push_back(c);
    }
    // 3. memory
    {
        ClassScore c; c.name = "memory";
        const double gib = 1073741824.0;
        c.metrics.push_back(M("safe_budget_gib", "GiB", p.fp.memory.safe_budget_bytes ? p.fp.memory.safe_budget_bytes / gib : NaN, 0.25, 4, Scale::Log, 3, "what a tensor workload can use without the LMK killing it (never total RAM)"));
        c.metrics.push_back(M("dram_triad_gbs", "GB/s", cap && cv.triad_max_gbs > 0 ? cv.triad_max_gbs : NaN, 4, 40, Scale::Log, 2, "streaming bandwidth: bounds elementwise ops, SpMM and low-intensity layers"));
        c.metrics.push_back(M("dram_latency_ns", "ns", cap && cv.lat_dram_ns > 0 ? cv.lat_dram_ns : NaN, 250, 90, Scale::LogInv, 1, "pointer-chasing latency: sparse and graph access"));
        c.metrics.push_back(M("psi_some_avg10", "%", p.fp.memory.psi_some_avg10 ? *p.fp.memory.psi_some_avg10 : NaN, 20, 0, Scale::Lin, 1, "memory stall pressure right now"));
        c.finish(); sc.classes.push_back(c);
    }
    // 4. storage
    {
        ClassScore c; c.name = "storage";
        const StorageIo& st = in.storage.ok ? in.storage : p.storage_io;
        const double free_b = p.have_android && p.android.data_fs.read ? double(p.android.data_fs.avail_bytes) : NaN;   // Android only: other OSes leave it unscored
        c.metrics.push_back(M("free_gib", "GiB", known(free_b) ? free_b / 1073741824.0 : NaN, 1, 32, Scale::Log, 1, "room for datasets, checkpoints and model shards"));
        c.metrics.push_back(M("seq_write_mbps", "MB/s", st.ok ? st.seq_write_mbps : NaN, 20, 500, Scale::Log, 2, "fsync'd sequential write; ~100 MB/s is the Android performance-class floor"));
        c.metrics.push_back(M("seq_read_mbps", "MB/s", st.ok ? st.seq_read_mbps : NaN, 50, 1500, Scale::Log, 1, "sequential read, may be cache-assisted", "device-level"));
        c.finish(); sc.classes.push_back(c);
    }
    // 5. network ─ measured against the central server, link capability only as a weak fallback
    {
        ClassScore c; c.name = "network";
        const auto& rt = p.android_runtime_end.available ? p.android_runtime_end : p.android_runtime;
        c.metrics.push_back(M("upload_mbps", "Mbit/s", in.net.ok ? in.net.up_mbps : NaN, 0.5, 50, Scale::Log, 3, "model updates travel upstream: the bottleneck of distributed training"));
        c.metrics.push_back(M("download_mbps", "Mbit/s", in.net.ok ? in.net.down_mbps : NaN, 1, 100, Scale::Log, 1.5, "global model / shard download"));
        c.metrics.push_back(M("rtt_ms", "ms", in.net.ok ? in.net.rtt_ms : NaN, 500, 20, Scale::LogInv, 1.5, "round-trip to the server: per-round latency floor"));
        c.metrics.push_back(M("link_upstream_mbps", "Mbit/s", rt.available && rt.upstream_bandwidth_kbps > 0 ? rt.upstream_bandwidth_kbps / 1000.0 : NaN, 0.5, 50, Scale::Log, 0.5, "advertised by Android, NOT measured", "link-advertised"));
        c.finish(); sc.classes.push_back(c);
    }
    // 6. thermal ─ sustained behaviour, the thing a short benchmark hides
    {
        ClassScore c; c.name = "thermal";
        c.metrics.push_back(M("sustained_fraction", "ratio", cap && cv.sustained.ok ? cv.sustained.fraction : NaN, 0.5, 1.0, Scale::Lin, 3, "last/first GEMM throughput under sustained load (1.0 = no throttling)"));
        const double rise = cap && known(cv.temp_start_c) && known(cv.temp_end_c) ? cv.temp_end_c - cv.temp_start_c : NaN;
        c.metrics.push_back(M("temp_rise_c", "C", rise, 15, 0, Scale::Lin, 1.5, "temperature gained during the run"));
        const auto& rt = p.android_runtime_end.available ? p.android_runtime_end : p.android_runtime;
        c.metrics.push_back(M("thermal_status", "0-6", rt.available ? thermal_status_value(rt.thermal_status) : NaN, 4, 0, Scale::Lin, 1.5, "Android thermal status at the end (NONE=0 .. SHUTDOWN=6)"));
        c.finish(); sc.classes.push_back(c);
    }
    // 7. battery ─ state and reserve
    {
        ClassScore c; c.name = "battery";
        const int lvl = p.have_android_runtime && p.android_runtime.battery_level_pct >= 0 ? p.android_runtime.battery_level_pct : p.fp.battery.level_pct;
        c.metrics.push_back(M("level_pct", "%", lvl >= 0 ? lvl : NaN, 10, 100, Scale::Lin, 2, "energy reserve to finish a round without dying"));
        const double mah = p.have_android_runtime && p.android_runtime.battery_charge_counter_uah > 0 ? p.android_runtime.battery_charge_counter_uah / 1000.0 : NaN;
        c.metrics.push_back(M("charge_mah", "mAh", mah, 300, 4500, Scale::Log, 1, "remaining charge in absolute terms (level % hides battery size)"));
        c.finish(); sc.classes.push_back(c);
    }
    // 8. energy ─ cost of the work
    {
        ClassScore c; c.name = "energy";
        bool charging = false;
        double w = run_power_w(p, &charging);
        if (known(w) && known(in.idle_power_w)) w = std::max(0.0, w - in.idle_power_w);
        const double gf = cap ? (cv.fw.usable() ? cv.fw.best_f32() * std::max(1.0, cv.fw.max_speedup) : cv.sync_all_gflops) : NaN;
        const double j_per_gflop = (known(w) && known(gf) && gf > 0 && w > 0) ? w / gf : NaN;
        c.metrics.push_back(M("joule_per_gflop", "J/GFLOP", j_per_gflop, 2.0, 0.05, Scale::LogInv, 1, "incremental device power / multi-thread throughput; device-level energy, run-average, low confidence", "device-level"));
        c.note = charging ? "device was charging: battery energy counter cannot give consumption" : "";
        c.finish(); sc.classes.push_back(c);
    }
    // 9-10. gpu / npu ─ presence is not performance
    for (const char* n : {"gpu", "npu"}) {
        ClassScore c; c.name = n;
        const bool gpu = std::string(n) == "gpu";
        const bool present = gpu ? (!p.android.gpu.model.empty() || !p.android.gpu.kernel_nodes.empty())
                                 : (!p.android.npu.device_nodes.empty() || !p.android.npu.devfreq_domains.empty() || !p.android.dsp.present.empty());
        c.note = std::string(present ? "candidate present" : "nothing detected") + "; no throughput probe yet, so no score (needs " + (gpu ? "a Vulkan/OpenCL probe" : "the vendor runtime, e.g. QNN") + ")";
        c.finish(); sc.classes.push_back(c);
    }

    // gates ─ eligibility to run a training round (idle, charging, unmetered: Bonawitz et al. 2019)
    {
        bool charging_known = p.have_android_runtime && p.android_runtime.available;
        const bool charging = charging_known ? lower(p.android_runtime.battery_state).find("charg") != std::string::npos : p.fp.battery.charging();
        if (charging_known || p.fp.battery.present)
            sc.gates.push_back({"charging", (!in.require_charging || charging) ? "pass" : "fail", charging ? "charging" : "on battery"});
        else sc.gates.push_back({"charging", "unknown", "no battery state"});
        const int lvl = p.have_android_runtime && p.android_runtime.battery_level_pct >= 0 ? p.android_runtime.battery_level_pct : p.fp.battery.level_pct;
        sc.gates.push_back({"battery_level", lvl < 0 ? "unknown" : (lvl >= in.min_battery_pct || charging) ? "pass" : "fail", std::to_string(lvl) + "%"});
        sc.gates.push_back({"unmetered_network", !in.net.metered_known ? "unknown" : (!in.require_unmetered || !in.net.metered) ? "pass" : "fail", in.net.type});
        sc.gates.push_back({"device_idle", !in.device_idle_known ? "unknown" : in.device_idle ? "pass" : "fail", ""});
        const auto& rt = p.android_runtime_end.available ? p.android_runtime_end : p.android_runtime;
        const double ts = rt.available ? thermal_status_value(rt.thermal_status) : NaN;
        sc.gates.push_back({"thermal_ok", !known(ts) ? "unknown" : ts <= 1 ? "pass" : "fail", rt.thermal_status});
        const double psi = p.fp.memory.psi_some_avg10 ? *p.fp.memory.psi_some_avg10 : NaN;
        sc.gates.push_back({"memory_pressure_ok", !known(psi) ? "unknown" : psi <= in.max_psi_some_avg10 ? "pass" : "fail", ""});
        sc.eligible = true; for (auto& g : sc.gates) if (g.state != "pass") sc.eligible = false;
    }

    // overall ─ default weights for distributed training; renormalised over classes that were measured
    static const std::pair<const char*, double> W[] = {{"compute", 0.22}, {"parallel", 0.08}, {"memory", 0.20}, {"thermal", 0.15},
        {"network", 0.15}, {"storage", 0.05}, {"battery", 0.05}, {"energy", 0.05}, {"gpu", 0.0}, {"npu", 0.0}};
    double sw = 0, ss = 0, all = 0;
    for (auto& w : W) { all += w.second; if (auto* c = sc.get(w.first)) if (known(c->score)) { sw += w.second; ss += w.second * c->score; } }
    sc.overall = sw > 0 ? ss / sw : NaN; sc.overall_coverage = all > 0 ? sw / all : 0;
    return sc;
}

inline void write_scorecard(Json& j, const ScoreCard& sc) {
    j.begin_object("scorecard").num("version", sc.version).boolean("eligible", sc.eligible).num("overall_coverage", sc.overall_coverage);
    if (known(sc.overall)) j.num("overall", sc.overall);
    j.begin_array("classes");
    for (const auto& c : sc.classes) {
        j.begin_object().str("name", c.name).num("coverage", c.coverage).str("note", c.note);
        if (known(c.score)) j.num("score", c.score);
        j.begin_array("metrics");
        for (const auto& m : c.metrics) {
            j.begin_object().str("id", m.id).str("unit", m.unit).str("confidence", m.confidence).num("weight", m.weight).num("lo", m.lo).num("hi", m.hi)
             .str("scale", m.scale == Scale::Log ? "log" : m.scale == Scale::LogInv ? "log-inv" : m.scale == Scale::Lin ? "lin" : "ordinal");
            if (known(m.value)) j.num("value", m.value);
            if (known(m.score)) j.num("score", m.score);
            j.end_object();
        }
        j.end_array().end_object();
    }
    j.end_array();
    j.begin_array("gates");
    for (const auto& g : sc.gates) j.begin_object().str("id", g.id).str("state", g.state).str("detail", g.detail).end_object();
    j.end_array().end_object();
}

// Profile JSON with the scorecard spliced in (keeps ProfilerSuite free of a dependency on this module).
inline std::string to_json_scored(const Profile& p, const ScoreInputs& in = {}) {
    std::string base = ProfilerSuite::to_json(p);
    const ScoreCard sc = evaluate(p, in);
    Json j; j.begin_object(); write_scorecard(j, sc); j.end_object();
    std::string extra = j.finish();                       // {"scorecard":{...}}
    if (extra.size() < 2 || base.empty() || base.back() != '}') return base;
    return base.substr(0, base.size() - 1) + "," + extra.substr(1);
}

}  // namespace tensorf::profile::score
