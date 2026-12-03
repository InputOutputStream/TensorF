// ScoreCard contract tests + one short live profile through the new scaling/storage stages.
//   g++ -std=c++20 -O2 -Iinclude -Iinclude/core -Iinclude/tools tests/score_card_test.cpp -o bin/score_card_test -pthread
#include <cstdio>
#include <filesystem>
#include "Profiler/score/ScoreCard.hpp"
using namespace tensorf::profile; using namespace tensorf::profile::score;
static int g_f = 0, g_n = 0;
#define CHECK(c) do { ++g_n; if (!(c)) { ++g_f; std::printf("  FAIL %s:%d  %s\n", __FILE__, __LINE__, #c); } } while (0)
static bool near(double a, double b, double e = 1e-9) { return std::fabs(a - b) < e; }

#include "tools/RuntimeConfig.hpp"   // central config: --print-config, --help-config, tensorf.toml, TENSORF_* (docs/CONFIG.md)
int main(int argc, char** argv) {
    tensorf::config::init(argc, argv);

    const bool live = !(argc > 1 && std::string(argv[1]) == "--quick");
    // mapping
    CHECK(near(map_score(10, 1, 100, Scale::Log), 5.0));
    CHECK(near(map_score(1, 1, 100, Scale::Log), 0.0) && near(map_score(1e6, 1, 100, Scale::Log), 10.0));
    CHECK(near(map_score(90, 250, 90, Scale::LogInv), 10.0) && near(map_score(250, 250, 90, Scale::LogInv), 0.0));
    CHECK(near(map_score(0, 20, 0, Scale::Lin), 10.0) && near(map_score(20, 20, 0, Scale::Lin), 0.0) && near(map_score(10, 20, 0, Scale::Lin), 5.0));
    CHECK(!known(map_score(NaN, 1, 100, Scale::Log)));
    // doubling a rate always adds the same number of points (log scale)
    CHECK(near(map_score(8, 1, 64, Scale::Log) - map_score(4, 1, 64, Scale::Log), map_score(32, 1, 64, Scale::Log) - map_score(16, 1, 64, Scale::Log)));

    // nothing measured => nothing scored (no invented zeros), never eligible
    { Profile p; auto sc = evaluate(p);
      for (auto& c : sc.classes) CHECK(!known(c.score) || c.name == "compute" || c.name == "parallel" || c.name == "memory" || c.name == "thermal" || c.name == "battery");
      CHECK(!known(sc.get("gpu")->score) && !known(sc.get("npu")->score) && !known(sc.get("network")->score) && !known(sc.get("energy")->score));
      CHECK(!sc.eligible); CHECK(!known(sc.overall) || sc.overall_coverage < 0.5); }

    // fixture: strong device vs weak device
    auto mk = [](double gf, double gb, double sust, double mem_gib) {
        Profile p; p.have_capability = true;
        p.cv.blas_f32_gflops = gf; p.cv.f32_gflops_skinny = gf / 4; p.cv.i8_gops = gf * 4; p.cv.triad_max_gbs = gb; p.cv.lat_dram_ns = 120;
        p.cv.sustained.ok = true; p.cv.sustained.fraction = sust;
        p.fp.memory.safe_budget_bytes = (uint64_t)(mem_gib * 1073741824.0);
        return p; };
    ScoreInputs in; in.net.ok = true; in.net.up_mbps = 20; in.net.down_mbps = 80; in.net.rtt_ms = 40; in.net.metered_known = true; in.net.metered = false;
    auto hi = evaluate(mk(45, 35, 0.95, 3.5), in), lo = evaluate(mk(3, 6, 0.55, 0.5), in);
    CHECK(hi.get("compute")->score > lo.get("compute")->score + 4);
    CHECK(hi.get("memory")->score > lo.get("memory")->score + 4);
    CHECK(hi.get("thermal")->score > 8.5 && lo.get("thermal")->score < 2);
    CHECK(near(evaluate(mk(45, 35, 0.75, 3), in).get("thermal")->score, 5.0));        // 0.75 on [0.5,1] => 5
    CHECK(hi.overall > lo.overall);
    // coverage reflects missing metrics
    CHECK(hi.get("compute")->coverage < 1.0 && hi.get("compute")->coverage > 0.4);
    // gates: unknown is not pass
    CHECK(!hi.eligible); bool saw_unknown = false; for (auto& g : hi.gates) if (g.state == "unknown") saw_unknown = true; CHECK(saw_unknown);
    // JSON is valid-looking and carries the anchors (so the server can recompute)
    { Json j; j.begin_object(); write_scorecard(j, hi); j.end_object(); auto s = j.finish();
      CHECK(s.find("\"scorecard\"") != std::string::npos && s.find("\"lo\"") != std::string::npos && s.find("\"gates\"") != std::string::npos);
      int d = 0; for (char c : s) { d += (c == '{') - (c == '}'); } CHECK(d == 0); }

    if (live) {
        namespace fs = std::filesystem;
        const std::string scratch = (fs::temp_directory_path() / "tensorf_score_scratch").string(); fs::create_directories(scratch);
        ProfileOptions o; o.total_budget_s = 30; o.capability_budget_s = 8; o.run_probe = false; o.measure_memory = false; o.scaling_budget_s = 6; o.scratch_dir = scratch;
        Profile p = ProfilerSuite().run(o);
        std::string json = to_json_scored(p, in);
        CHECK(json.find("\"scorecard\"") != std::string::npos);
        CHECK(p.stage("parallel_scaling") != nullptr && p.stage("storage") != nullptr);
        CHECK(p.have_storage_io && p.storage_io.seq_write_mbps > 0);
        auto sc = evaluate(p, in);
        std::printf("live: backend=%s scaling points=%zu storage write %.0f MB/s read %.0f MB/s\n", tensorf::parallel::ParallelConfig::backend_name(), p.gemm_scaling.size(), p.storage_io.seq_write_mbps, p.storage_io.seq_read_mbps);
        for (auto& c : sc.classes) std::printf("  %-9s %s  coverage %.0f%%  %s\n", c.name.c_str(), known(c.score) ? (std::to_string(c.score).substr(0, 4)).c_str() : " n/a", c.coverage * 100, c.note.c_str());
        std::printf("  overall %s (coverage %.0f%%), eligible=%d\n", known(sc.overall) ? std::to_string(sc.overall).substr(0, 4).c_str() : "n/a", sc.overall_coverage * 100, (int)sc.eligible);
        fs::remove_all(scratch);
    }
    std::printf("score_card_test: %d checks, %d failed\n", g_n, g_f);
    return g_f ? 1 : 0;
}
