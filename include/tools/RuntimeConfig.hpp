#pragma once
// Light glue every program can include: init() reads the layered config (file < env < CLI), applies the runtime
// knobs, and returns the Config. Config flags are removed from argv; the program's own flags are left untouched.
//   int main(int argc, char** argv) { auto cfg = tensorf::config::init(argc, argv);  /* ... */ }
// --print-config / --help-config print and exit(0); a config error prints a precise message and exit(2).
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <utility>
#include <vector>
#include "tools/Config.hpp"
#include "parallel/Parallel.hpp"
#include "parallel/GemmParallel.hpp"
#include "Profiler/core/ProfilerCommon.hpp"

namespace tensorf::config {

inline parallel::GemmMode gemm_mode_from(const std::string& s) {
    if (s == "blas") return parallel::GemmMode::Blas;
    if (s == "tiled-blas") return parallel::GemmMode::TiledBlas;
    if (s == "tiled") return parallel::GemmMode::Tiled;
    return parallel::GemmMode::Auto;
}

// parallel.*, gemm.*, blas.*, thermal.*  ->  the process-wide runtime knobs
inline void apply_runtime(const Config& c) {
    using namespace tensorf::parallel;
    ParallelConfig::set_enabled(c.b("parallel.enabled"));
    ParallelConfig::set_num_threads((unsigned)c.i("parallel.threads"));
    ParallelConfig::set_min_parallel_size((std::size_t)c.i("parallel.min_parallel_size"));
    GemmConfig::set_mode(gemm_mode_from(c.s("gemm.mode")));
    GemmConfig::set_min_flops((std::uint64_t)c.i("gemm.min_flops"));
    GemmConfig::set_tile((std::size_t)c.i("gemm.tile_m"), (std::size_t)c.i("gemm.tile_n"));
    if (c.i("blas.threads") > 0) tensorf::blas::set_threads((int)c.i("blas.threads"));
    tensorf::exec::Registry::notify_budget(ParallelConfig::num_threads());

    auto& t = tensorf::profile::thermal_limits();
    const double inf = std::numeric_limits<double>::infinity();
    if (c.b("thermal.guard")) { t.cpu_c = c.d("thermal.max_cpu_c"); t.battery_c = c.d("thermal.max_battery_c"); t.rise_c = c.d("thermal.max_rise_c"); }
    else t.cpu_c = t.battery_c = t.rise_c = inf;
}

inline Config& current() { static Config c; return c; }   // the Config init() built (defaults if init() was never called)

inline Config& init(int& argc, char** argv, const std::vector<std::pair<std::string, std::string>>& presets = {},
                    const char* preset_name = "program") {
    Config c;
    try {
        if (!presets.empty()) c.preset(preset_name, presets);
        if (c.load_standard(argc, argv)) std::exit(0);
    }
    catch (const ConfigError& e) {
#if defined(__ANDROID__)
        throw;      // inside an app a process exit is a silent crash: the JNI layer turns this into a Java exception
#else
        std::fprintf(stderr, "config error: %s\n(see --help-config)\n", e.what()); std::exit(2);
#endif
    }
    apply_runtime(c);
    current() = c;
    return current();
}
inline Config& init() { int argc = 0; char* argv[] = {nullptr}; return init(argc, argv); }   // env + files only
inline Config& init(const std::vector<std::pair<std::string, std::string>>& presets, const char* preset_name) { int argc = 0; char* argv[] = {nullptr}; return init(argc, argv, presets, preset_name); }

}  // namespace tensorf::config
