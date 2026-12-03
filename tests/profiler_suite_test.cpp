/*
 * profiler_suite_test.cpp
 * =======================
 * Tests for ProfilerSuite.hpp: the orchestrator. Defines TENSORF_MEMTRACK_IMPLEMENT (the allocation hook is
 * linked), so the memory stage can run. tests/profiler_suite_nohook_test.cpp covers the program without it.
 *
 *   g++ -std=c++20 -O2 -Wall -Wextra -Iinclude -Iinclude/core -Iinclude/tools \
 *       tests/profiler_suite_test.cpp -o bin/profiler_suite_test -pthread
 *   ./bin/profiler_suite_test            # ~35 s: one full live profile
 *   ./bin/profiler_suite_test --quick    # ~3 s: fixtures and budgets only
 */
#define TENSORF_MEMTRACK_IMPLEMENT
#include "Profiler/ProfilerSuite.hpp"

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>

using namespace tensorf::profile;
namespace fs = std::filesystem;

static int g_checks = 0, g_failed = 0;
#define CHECK(cond) do { ++g_checks; if (!(cond)) { ++g_failed; std::printf("  FAIL %s:%d  %s\n", __FILE__, __LINE__, #cond); } } while (0)
#define SECTION(name) std::printf("[%s]\n", name)

class FakeRoot {
public:
    FakeRoot() { path_ = (fs::temp_directory_path() / ("tensorf_suite_" + std::to_string((long long)(now_s() * 1e6)))).string(); fs::create_directories(path_); }
    ~FakeRoot() { std::error_code ec; fs::remove_all(path_, ec); }
    const std::string& root() const { return path_; }
    void thermal(const char* type, long millideg) const {
        const fs::path d = fs::path(path_) / "sys/class/thermal/thermal_zone0"; fs::create_directories(d);
        std::ofstream(d / "type") << type << "\n"; std::ofstream(d / "temp") << millideg << "\n";
    }
private:
    std::string path_;
};

static bool balanced_clean(const std::string& s) {
    int brace = 0, brack = 0; bool in_str = false, esc = false;
    for (char ch : s) {
        if (in_str) { if (esc) esc = false; else if (ch == '\\') esc = true; else if (ch == '"') in_str = false; continue; }
        if (ch == '"') in_str = true;
        else if (ch == '{') ++brace; else if (ch == '}') --brace;
        else if (ch == '[') ++brack; else if (ch == ']') --brack;
        if (brace < 0 || brack < 0) return false;
    }
    const std::string low = to_lower(s);
    for (const char* bad : {":nan", ":-nan", ":inf", ":-inf", ",nan", ",inf", "[nan", "[inf"}) if (low.find(bad) != std::string::npos) return false;
    return !in_str && brace == 0 && brack == 0;
}

static void test_hot_device() {
    SECTION("hot device: the profile stops cleanly and says why");
    FakeRoot fx; fx.thermal("cpu-0-0", 62000);
    ProfileOptions o; o.sysroot = fx.root(); o.total_budget_s = 30;
    o.thermal = ThermalLimits{}; o.thermal.cpu_c = 60.0;   // the fixture reads 62 C: explicit limit, independent of the platform default
    Stopwatch sw;
    Profile p = ProfilerSuite().run(o);
    CHECK(sw.elapsed() < 5.0);                                                      // nothing heavy ran
    CHECK(p.stopped_reason.find("thermal") != std::string::npos);
    CHECK(!p.have_capability && !p.have_probe && !p.have_memory);
    CHECK(p.calibration() == nullptr);
    CHECK(p.stages.size() == 5);   // device, memory, capability, parallel_scaling, validation
    CHECK(p.stage("device") && p.stage("device")->status == "ok");
    CHECK(p.stage("capability") && p.stage("capability")->status == "stopped");     // a guard stop is not a failure
    CHECK(p.stage("validation") && p.stage("validation")->status == "skipped");
    CHECK(p.stage("memory") && p.stage("memory")->status == "skipped");
    CHECK(p.stage("memory")->note.find("too hot") != std::string::npos);            // even the light stage respects the thermal guard
    for (const auto& s : p.stages) if (s.status != "ok") CHECK(!s.note.empty());    // every non-ok stage explains itself

    const std::string j = ProfilerSuite::to_json(p);
    CHECK(balanced_clean(j));
    CHECK(j.find("\"schema\":\"tensorf.profile/3\"") != std::string::npos);
    CHECK(j.find("\"stopped_reason\":\"thermal") != std::string::npos);
    CHECK(j.find("\"capability\":{") == std::string::npos);                         // no capability OBJECT is invented (the stage name still appears)
    ProfilerSuite::print_summary(p);                                                // must cope with a mostly empty profile
}

static void test_budgets() {
    SECTION("budgets: stages that cannot start are skipped with a reason");
    {
        ProfileOptions o; o.total_budget_s = 1.0;                                    // below min_stage_s for capability
        Stopwatch sw;
        Profile p = ProfilerSuite().run(o);
        CHECK(sw.elapsed() < 3.0);
        CHECK(p.stage("capability")->status == "skipped");
        CHECK(p.stage("capability")->note.find("time budget") != std::string::npos);
        CHECK(!p.stopped_reason.empty());
        CHECK(p.stage("validation")->status == "skipped" && p.stage("memory")->status == "skipped");
        CHECK(balanced_clean(ProfilerSuite::to_json(p)));
    }
    {
        ProfileOptions o; o.run_probe = false; o.measure_memory = false; o.capability_budget_s = 14; o.total_budget_s = 30;
        Profile p = ProfilerSuite().run(o);
        CHECK(p.stage("validation")->status == "skipped" && p.stage("validation")->note.find("disabled") != std::string::npos);
        CHECK(p.stage("memory")->status == "skipped" && p.stage("memory")->note.find("disabled") != std::string::npos);
        CHECK(p.have_capability && p.calibration() == nullptr);
        CHECK(!p.mem_factor_measured && p.mem_overhead_factor == 1.25);
    }
}

static void test_full_live(bool quick) {
    SECTION("a full live profile on this machine");
    if (quick) { std::printf("  (skipped: --quick)\n"); return; }
    ProfileOptions o; o.total_budget_s = 45; o.capability_budget_s = 14; o.probe_budget_s = 14; o.probe_size_scale = 0.5;
    Stopwatch sw;
    Profile p = ProfilerSuite().run(o);
    const double wall = sw.elapsed();
    ProfilerSuite::print_summary(p);

    CHECK(wall < o.total_budget_s + 3.0);                                           // one budget for everything
    CHECK(p.total_seconds <= wall + 0.01);
    CHECK(p.stages.size() == 5);   // device, memory, capability, parallel_scaling, validation
    const char* order[] = {"device", "memory", "capability", "parallel_scaling", "validation"};   // memory runs before the heavy stages (heap pollution)
    for (size_t i = 0; i < 5 && i < p.stages.size(); ++i) CHECK(p.stages[i].name == order[i]);
    double sum = 0; for (const auto& s : p.stages) sum += s.seconds;
    CHECK(sum <= p.total_seconds + 0.05);                                           // stage times account for the total
    CHECK(p.stage("device")->status == "ok");
    for (const auto& s : p.stages) if (s.status != "ok") CHECK(!s.note.empty());

    if (!p.stopped_reason.empty()) { tensorf::profile::note_thermal_skip("suite live run", p.stopped_reason); return; }
    CHECK(p.stage("capability")->status == "ok" && p.have_capability);
    CHECK(p.stage("validation")->status == "ok" && p.have_probe);
    CHECK(p.calibration() != nullptr);
    CHECK(p.probe.usable >= 12);
    CHECK(p.mem_overhead_factor >= 1.0 && p.mem_overhead_factor <= 4.0);
    // Run first, in a fresh heap, the memory stage can measure the factor (it could not when it ran last: freed pages stay resident).
    if (p.memory.hwm_reset) {
        CHECK(p.stage("memory")->status == "ok");
        CHECK(p.mem_factor_measured && p.have_memory && p.memory.factor_valid);
        CHECK(p.memory.rss_growth() > 0);
    } else std::printf("  (info) this machine cannot reset the kernel peak counter: factor stays at the default\n");

    const std::string j = ProfilerSuite::to_json(p);
    CHECK(balanced_clean(j));
    for (const char* key : {"\"schema\"", "\"stages\"", "\"device\"", "\"capability\"", "\"validation\"", "\"memory_overhead_factor\"", "\"timestamp\""})
        CHECK(j.find(key) != std::string::npos);
    CHECK(j.size() > 2500);
}

#include "tools/RuntimeConfig.hpp"   // central config: --print-config, --help-config, tensorf.toml, TENSORF_* (docs/CONFIG.md)
int main(int argc, char** argv) {
    tensorf::config::init(argc, argv);

    tensorf::profile::parse_thermal_args(argc, argv);   // --max-temp=65 etc. apply to the live runs only
    const bool quick = argc > 1 && std::strcmp(argv[1], "--quick") == 0;
    test_hot_device();
    test_budgets();
    test_full_live(quick);
    tensorf::profile::report_thermal_skips();
    std::printf("\n%d checks, %d failed\n", g_checks, g_failed);
    return g_failed ? 1 : 0;
}
