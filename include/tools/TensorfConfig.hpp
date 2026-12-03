#pragma once
// Glue: applies a tensorf::config::Config to the runtime. Include it from an executable that wants config support.
#include "tools/RuntimeConfig.hpp"
#include "Profiler/ProfilerSuite.hpp"
#include "Profiler/score/ScoreCard.hpp"

namespace tensorf::config {

// profiler.*  ->  ProfileOptions
inline void apply(const Config& c, profile::ProfileOptions& o) {
    o.total_budget_s = c.d("profiler.total_budget_s");
    o.capability_budget_s = c.d("profiler.capability_budget_s");
    o.capability_sustained = c.b("profiler.sustained");
    o.run_probe = c.b("profiler.run_probe");
    o.probe_budget_s = c.d("profiler.probe_budget_s");
    o.run_parallel_scaling = c.b("profiler.parallel_scaling");
    o.scaling_budget_s = c.d("profiler.scaling_budget_s");
    o.measure_memory = c.b("profiler.measure_memory");
    o.scratch_dir = c.s("profiler.scratch_dir");
}

// score.*  ->  eligibility policy
inline void apply(const Config& c, profile::score::ScoreInputs& in) {
    in.min_battery_pct = c.d("score.min_battery_pct");
    in.max_psi_some_avg10 = c.d("score.max_psi");
    in.require_charging = c.b("score.require_charging");
    in.require_unmetered = c.b("score.require_unmetered");
}

}  // namespace tensorf::config
