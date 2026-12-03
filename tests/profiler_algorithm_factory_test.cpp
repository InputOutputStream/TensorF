#include "Profiler/workload/algorithms/GNNAlgorithms.hpp"

#include <cstdio>
#include <string>
#include <vector>

using namespace tensorf::profile::wl;

#include "tools/RuntimeConfig.hpp"   // central config: --print-config, --help-config, tensorf.toml, TENSORF_* (docs/CONFIG.md)
int main(int argc, char** argv) {
    tensorf::config::init(argc, argv);

    int checks = 0, failed = 0;
#define CHECK(x) do { ++checks; if (!(x)) { ++failed; std::printf("FAIL: %s\n", #x); } } while (0)

    const std::vector<std::string> expected = {"mlp", "graphsage", "gcn", "gat", "graphsaint", "gin", "rgcn", "appnp", "cluster_gcn"};
    CHECK(algorithms::names() == expected);
    for (const auto& name : expected) {
        Algorithm a = algorithms::make(name);
        CHECK(a.name == name);
        CHECK(static_cast<bool>(a.build));
        Workload w = a.build({});
        CHECK(!w.layers.empty());
        CHECK(w.units_per_step() > 0);
        CHECK(totals(w).bytes > 0);
    }

    const auto has_kind = [](const Workload& w, OpKind kind) {
        for (const auto& layer : w.layers) if (layer.kind == kind) return true;
        return false;
    };
    CHECK(has_kind(algorithms::graphsage().build({}), OpKind::SPMM));
    CHECK(has_kind(algorithms::gcn().build({}), OpKind::SPMM));
    CHECK(has_kind(algorithms::gat().build({}), OpKind::ATTENTION));
    CHECK(has_kind(algorithms::graphsaint().build({}), OpKind::SPMM));

    CHECK(to_op_kind(LegacyKernel::Gemm) == OpKind::DENSE);
    CHECK(to_op_kind(LegacyKernel::Conv) == OpKind::CONV2D);
    CHECK(to_op_kind(LegacyKernel::Gather) == OpKind::SPMM);
    CHECK(to_op_kind(LegacyKernel::Recurrent) == OpKind::RECURRENT);
    CHECK(to_op_kind(LegacyKernel::Pairwise) == OpKind::PARTICLE);
    CHECK(to_op_kind(LegacyKernel::Stream) == OpKind::STREAM);
    CHECK(to_op_kind(LegacyKernel::Chase) == OpKind::CHASE);

    std::printf("%d checks, %d failed\n", checks, failed);
    return failed ? 1 : 0;
}
