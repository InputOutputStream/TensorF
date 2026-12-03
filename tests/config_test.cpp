// Config layering, validation and runtime wiring.
//   g++ -std=c++20 -O2 -Iinclude -Iinclude/core -Iinclude/tools tests/config_test.cpp -o bin/config_test -pthread
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include "tools/TensorfConfig.hpp"
#include "tools/ConfigEmit.hpp"
using namespace tensorf::config;
namespace fs = std::filesystem;
static int g_f = 0, g_n = 0;
#define CHECK(c) do { ++g_n; if (!(c)) { ++g_f; std::printf("  FAIL line %d: %s\n", __LINE__, #c); } } while (0)
static std::string write(const fs::path& p, const std::string& t) { std::ofstream(p) << t; return p.string(); }
template <class F> static std::string err(F f) { try { f(); } catch (const ConfigError& e) { return e.what(); } return ""; }
static void clear_env() { for (const auto& s : schema()) unsetenv(tensorf::config::detail::env_name(s.key).c_str()); unsetenv("TENSORF_CONFIG"); }

int main() {
    const fs::path dir = fs::temp_directory_path() / "tensorf_cfg_test"; fs::create_directories(dir);
    const std::string old_cwd = fs::current_path().string(); fs::current_path(dir);   // no stray ./tensorf.toml
    setenv("XDG_CONFIG_HOME", (dir / "xdg").c_str(), 1); clear_env();

    // schema defaults must equal what the code does when nobody configures anything (no silent behaviour change)
    { Config d; auto& t = tensorf::profile::thermal_limits();
      CHECK(t.cpu_c == d.d("thermal.max_cpu_c") && t.battery_c == d.d("thermal.max_battery_c") && t.rise_c == d.d("thermal.max_rise_c"));
      CHECK(tensorf::parallel::ParallelConfig::min_parallel_size() == (size_t)d.i("parallel.min_parallel_size"));
      CHECK(tensorf::parallel::GemmConfig::min_flops() == (uint64_t)d.i("gemm.min_flops") && tensorf::parallel::GemmConfig::tile_m() == (size_t)d.i("gemm.tile_m") && tensorf::parallel::GemmConfig::tile_n() == (size_t)d.i("gemm.tile_n"));
#if TENSORF_PAR_AVAILABLE
      CHECK(tensorf::parallel::ParallelConfig::enabled() == d.b("parallel.enabled"));   // (a serial build is never "enabled")
#endif
    }

    // policy: every key is documented, and every directive that used to live elsewhere says what it replaces
    for (const auto& sp : schema()) {
        CHECK(std::string(sp.doc).size() > 3);
        std::string k = sp.key; const bool must = k.rfind("build.", 0) == 0 || k.rfind("android.", 0) == 0 || k.rfind("thermal.", 0) == 0 || k.rfind("gateway.", 0) == 0;
        if (must) CHECK(std::string(sp.legacy).size() > 0);
    }

    // defaults
    { Config c; CHECK(c.i("parallel.threads") == 0 && c.s("gemm.mode") == "auto" && c.b("parallel.enabled")); CHECK(c.source("gemm.mode") == "default"); }

    // file: parsing, comments, quoted strings, int accepted for float, source carries file:line
    { auto f = write(dir / "a.toml", "# top\n[parallel]\nthreads = 2   # inline comment\n[gemm]\nmode = \"tiled\"\n[profiler]\ntotal_budget_s = 90\nscratch_dir = \"/tmp/a#b\"\n");
      Config c; c.load_file(f);
      CHECK(c.i("parallel.threads") == 2 && c.s("gemm.mode") == "tiled" && c.d("profiler.total_budget_s") == 90.0 && c.s("profiler.scratch_dir") == "/tmp/a#b");
      CHECK(c.source("parallel.threads").find("a.toml:3") != std::string::npos); }

    // precedence: file < env < cli, and removing a layer falls back to the next one
    { auto f = write(dir / "p.toml", "[parallel]\nthreads = 2\n");
      setenv("TENSORF_PARALLEL_THREADS", "3", 1);
      char a0[] = "prog", a1[] = "--config", a2[] = "p.toml", a3[] = "--parallel.threads=5", a4[] = "--epochs", a5[] = "7";
      char* argv[] = {a0, a1, a2, a3, a4, a5, nullptr}; int argc = 6;
      Config c1; CHECK(!c1.load_standard(argc, argv)); CHECK(c1.i("parallel.threads") == 5 && c1.source("parallel.threads") == "cli");
      CHECK(argc == 3 && std::string(argv[1]) == "--epochs" && std::string(argv[2]) == "7");   // program args survive, config args consumed
      Config c2; c2.load_file(f); c2.load_env(); CHECK(c2.i("parallel.threads") == 3 && c2.source("parallel.threads").rfind("env:", 0) == 0);
      unsetenv("TENSORF_PARALLEL_THREADS"); Config c3; c3.load_file(f); c3.load_env(); CHECK(c3.i("parallel.threads") == 2);
      // space form and --set
      char b0[] = "prog", b1[] = "--gemm.min_flops", b2[] = "1000", b3[] = "--set", b4[] = "blas.threads=2"; char* bv[] = {b0, b1, b2, b3, b4, nullptr}; int bc = 5;
      Config c4; c4.load_standard(bc, bv); CHECK(c4.i("gemm.min_flops") == 1000 && c4.i("blas.threads") == 2 && bc == 1); }

    // discovered files: user (XDG) < project (./tensorf.toml)
    { fs::create_directories(dir / "xdg" / "tensorf");
      write(dir / "xdg" / "tensorf" / "tensorf.toml", "[parallel]\nthreads = 1\n[gemm]\ntile_m = 32\n");
      write(dir / "tensorf.toml", "[parallel]\nthreads = 4\n");
      char a0[] = "prog"; char* av[] = {a0, nullptr}; int ac = 1; Config c; c.load_standard(ac, av);
      CHECK(c.i("parallel.threads") == 4 && c.i("gemm.tile_m") == 32); fs::remove(dir / "tensorf.toml"); }

    // errors are precise
    { auto e = err([&] { Config c; c.load_file(write(dir / "e1.toml", "[parallel]\nthread = 2\n")); });
      CHECK(e.find("e1.toml:2") != std::string::npos && e.find("did you mean 'parallel.threads'") != std::string::npos);
      e = err([&] { Config c; c.load_file(write(dir / "e2.toml", "[parallel]\nthreads = \"many\"\n")); }); CHECK(e.find("must be an integer") != std::string::npos);
      e = err([&] { Config c; c.set_cli("collector.port", "70000"); }); CHECK(e.find("outside") != std::string::npos);
      e = err([&] { Config c; c.set_cli("gemm.mode", "fast"); }); CHECK(e.find("auto|blas|tiled-blas|tiled") != std::string::npos);
      e = err([&] { Config c; c.load_file(write(dir / "e3.toml", "[collector]\ntoken = \"abc\"\n")); }); CHECK(e.find("environment only") != std::string::npos);
      e = err([&] { Config c; c.load_file(write(dir / "e4.toml", "[gemm]\nmode = tiled\n")); }); CHECK(e.find("must be quoted") != std::string::npos || e.find("strings must be quoted") != std::string::npos);
      e = err([&] { Config c; c.load_file(write(dir / "e5.toml", "[parallel]\nthreads = [1,2]\n")); }); CHECK(e.find("arrays") != std::string::npos);
      e = err([&] { Config c; c.set_cli("parallel.enabled", "maybe"); }); CHECK(e.find("boolean") != std::string::npos);
      e = err([&] { Config c; c.load_file((dir / "nope.toml").string()); }); CHECK(e.find("cannot open") != std::string::npos); }

    // a typo in a --section.key flag is an error, an unrelated program flag is left alone
    { char a0[] = "prog", a1[] = "--parallel.thraeds=3"; char* av[] = {a0, a1, nullptr}; int ac = 2; Config c;
      auto e = err([&] { c.load_standard(ac, av); }); CHECK(e.find("did you mean 'parallel.threads'") != std::string::npos);
      char b1[] = "--my.flag=1"; char* bv[] = {a0, b1, nullptr}; int bc = 2; Config d; d.load_standard(bc, bv); CHECK(bc == 2); }

    // dump shows values and sources; example file loads and equals the defaults
    { Config c; c.set_cli("parallel.threads", "6"); auto d = c.dump(true);
      CHECK(d.find("threads = 6    # cli") != std::string::npos && d.find("[collector]") != std::string::npos); }
    { std::string ex = old_cwd + "/tensorf.example.toml"; if (fs::exists(ex)) { Config c, def; c.load_file(ex); CHECK(c.dump(false) == def.dump(false)); } else std::printf("  (skipped: %s not found)\n", ex.c_str()); }

    // program presets sit under files/env/cli
    { Config c; c.preset("apk", {{"profiler.total_budget_s", "150"}, {"profiler.sustained", "true"}});
      CHECK(c.d("profiler.total_budget_s") == 150.0 && c.source("profiler.sustained") == "preset:apk");
      c.set_cli("profiler.total_budget_s", "90"); CHECK(c.d("profiler.total_budget_s") == 90.0);
      auto f = write(dir / "pre.toml", "[profiler]\nsustained = false\n"); c.load_file(f); CHECK(!c.b("profiler.sustained")); }

    // legacy environment names still work; the canonical name wins over the alias
    { setenv("TENSORF_MAX_TEMP_C", "71", 1); Config c; c.load_env();
      CHECK(c.d("thermal.max_cpu_c") == 71.0 && c.source("thermal.max_cpu_c") == "env:TENSORF_MAX_TEMP_C");
      setenv("TENSORF_THERMAL_MAX_CPU_C", "72", 1); Config c2; c2.load_env();
      CHECK(c2.d("thermal.max_cpu_c") == 72.0 && c2.source("thermal.max_cpu_c") == "env:TENSORF_THERMAL_MAX_CPU_C");
      unsetenv("TENSORF_MAX_TEMP_C"); unsetenv("TENSORF_THERMAL_MAX_CPU_C");
      setenv("TENSORF_THERMAL_GUARD", "off", 1); Config c3; c3.load_env(); CHECK(!c3.b("thermal.guard")); unsetenv("TENSORF_THERMAL_GUARD");
      Config g; g.set_cli("thermal.guard", "false"); apply_runtime(g);
      CHECK(std::isinf(tensorf::profile::thermal_limits().cpu_c)); apply_runtime(Config()); CHECK(tensorf::profile::thermal_limits().cpu_c == TENSORF_THERMAL_DEF_CPU_C); }

    // build dialects: the former -D macros, make variables and CMake options come out of the same keys
    { Config c; auto mk = emit_make(c);
      CHECK(mk.find("MATH ?= safe") != std::string::npos && mk.find("OPENMP ?= auto") != std::string::npos && mk.find("TF_DEFS ?= \n") != std::string::npos && mk.find("ARCH ?= native") != std::string::npos);
      c.set_cli("build.math", "fast"); c.set_cli("build.fast_exp", "true"); c.set_cli("build.parallel_backend", "serial"); c.set_cli("build.extra_cxxflags", "-DX=1 # note $v");
      mk = emit_make(c);
      CHECK(mk.find("MATH ?= fast") != std::string::npos && mk.find("OPENMP ?= 0") != std::string::npos);
      CHECK(mk.find("-DTENSORF_FAST_EXP") != std::string::npos && mk.find("-DTENSORF_NO_THREADS") != std::string::npos);
      CHECK(mk.find("\\# note $$v") != std::string::npos);                     // make metacharacters are escaped
      auto cm = emit_cmake(c);
      CHECK(cm.find("tf_default(TENSORF_BLAS \"AUTO\"") != std::string::npos && cm.find("TENSORF_ENABLE_OPENMP OFF") != std::string::npos && cm.find("set(TF_CFG_MATH \"fast\")") != std::string::npos);
      Config d; d.set_cli("build.debug", "true"); CHECK(emit_make(d).find("SANITIZE ?= asan-ubsan") != std::string::npos);
      Config q; q.set_cli("android.ndk_home", "/o'brien/ndk"); CHECK(emit_shell(q).find("'/o'\\''brien/ndk'") != std::string::npos);
      CHECK(emit_markdown().find("`build.fast_exp`") != std::string::npos); }

    // wiring: the values reach the runtime
    { Config c; c.set_cli("parallel.threads", "3"); c.set_cli("gemm.mode", "tiled"); c.set_cli("gemm.min_flops", "123"); c.set_cli("parallel.enabled", "false");
      apply_runtime(c);
      CHECK(tensorf::parallel::GemmConfig::mode() == tensorf::parallel::GemmMode::Tiled && tensorf::parallel::GemmConfig::min_flops() == 123);
      CHECK(!tensorf::parallel::ParallelConfig::enabled());
      tensorf::profile::ProfileOptions o; c.set_cli("profiler.sustained", "true"); c.set_cli("profiler.scratch_dir", "/tmp/x"); apply(c, o);
      CHECK(o.capability_sustained && o.scratch_dir == "/tmp/x" && o.run_parallel_scaling);
      tensorf::profile::score::ScoreInputs in; c.set_cli("score.require_charging", "false"); apply(c, in); CHECK(!in.require_charging); }

    fs::current_path(old_cwd); fs::remove_all(dir);
    std::printf("config_test: %d checks, %d failed\n", g_n, g_f);
    return g_f ? 1 : 0;
}
