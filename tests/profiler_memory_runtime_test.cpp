#include "Profiler/memory/MemoryRuntime.hpp"

#include <cstdio>
#include <vector>

using namespace tensorf::profile;
using namespace tensorf::profile::mem;

#include "tools/RuntimeConfig.hpp"   // central config: --print-config, --help-config, tensorf.toml, TENSORF_* (docs/CONFIG.md)
int main(int argc, char** argv) {
    tensorf::config::init(argc, argv);

    int checks = 0, failed = 0;
#define CHECK(x) do { ++checks; if (!(x)) { ++failed; std::printf("FAIL: %s\n", #x); } } while (0)

    auto& ledger = MemoryLedger::global();
    ledger.reset_peaks();
    ledger.on_alloc(Cat::DATA, 128);
    auto snap = ledger.snapshot();
    CHECK(snap.live[static_cast<size_t>(Cat::DATA)] == 128);
    CHECK(snap.live_total == 128 && snap.peak_total >= 128 && snap.allocs >= 1);
    ledger.on_free(Cat::DATA, 128);
    CHECK(ledger.snapshot().live_total == 0);

    PhaseRecorder phases;
    {
        auto phase = phases.phase("unit");
        ledger.on_alloc(Cat::ACTIVATIONS, 512);
        ledger.on_free(Cat::ACTIVATIONS, 512);
    }
    CHECK(phases.records().size() == 1);
    CHECK(phases.records()[0].name == "unit" && phases.records()[0].peak_total >= 512);
    CHECK(phases.max_peak("unit") >= 512);

    {
        ScopedCategory category(Cat::DATA);
        TrackedVector<int> values;
        values.resize(64);
        CHECK(ledger.snapshot().live[static_cast<size_t>(Cat::DATA)] >= 64 * sizeof(int));
    }
    CHECK(ledger.snapshot().live_total == 0);

    CHECK(tensor_bytes(TensorDtype::F32, 100) == 400);
    CHECK(tensor_bytes(TensorDtype::FP8, 32) == 36);
    CHECK(tensor_bytes(TensorDtype::FP4, 33) == 25);
    CHECK(optimizer_state_bytes(OptimizerKind::SGD, 100) == 0);
    CHECK(optimizer_state_bytes(OptimizerKind::Momentum, 100) == 400);
    CHECK(optimizer_state_bytes(OptimizerKind::Adam, 100) == 800);

    DeviceFingerprint fp;
    fp.memory.total_bytes = 4ull << 30;
    fp.memory.available_bytes = 3ull << 30;
    fp.memory.kernel_reserve_bytes = 100ull << 20;
    fp.memory.cgroup_limit_bytes = 2ull << 30;
    ProcessMemorySnapshot process; process.ok = true; process.rss = 500ull << 20;
    BudgetPolicy policy; policy.min_reserve_bytes = 128ull << 20;
    MemoryBudget budget = plan_budget(fp, process, policy, 12.0);
    CHECK(budget.available_now == (3ull << 30));
    CHECK(budget.pressured && budget.fraction == 0.20);
    CHECK(budget.tensor_budget_bytes > 0 && budget.max_total_process_bytes > process.rss);
    CHECK(!budget.notes.empty());

    MemoryEstimate estimate; estimate[Cat::PARAMS] = 100; estimate[Cat::ACTIVATIONS] = 200;
    MemoryBudget small; small.tensor_budget_bytes = 400;
    CHECK(check_fit(estimate, small).fits);
    small.tensor_budget_bytes = 200;
    CHECK(!check_fit(estimate, small).fits && check_fit(estimate, small).largest == Cat::ACTIVATIONS);

    std::vector<MemoryState> states = {{50, 30.0}, {110, 30.0}, {160, 12.0}, {400, 2.0}};
    size_t index = 0;
    MemoryGuard guard({100, 1.5, 10.0, 25.0, 0.15}, [&] { return states[std::min(index++, states.size() - 1)]; });
    CHECK(guard.check() == MemAction::Stop);
    CHECK(guard.check() == MemAction::Stop); // hysteresis: recovery has not cleared the stop threshold
    CHECK(guard.check() == MemAction::Shrink);
    CHECK(guard.check() == MemAction::Ok);

    MemoryReport report; report.process = process; report.ledger = ledger.snapshot(); report.phases = phases.records(); report.budget = budget;
    Json json; json.begin_object(); to_json(json, report); json.end_object();
    const std::string serialized = json.finish();
    CHECK(serialized.find("allocator_overhead") != std::string::npos);
    CHECK(serialized.find("phases") != std::string::npos);

    std::printf("%d checks, %d failed\n", checks, failed);
    return failed ? 1 : 0;
}
