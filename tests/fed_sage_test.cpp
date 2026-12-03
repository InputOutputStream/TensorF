// SAGE2 policy inside the federated node-classifier layer: registry, handshake identity,
// parameter layout, and learning (full neighbourhood and fan-out sampling), on a synthetic graph
// fed through the same adjacency the task passes to every model (GCN-normalised, self loops).
#include "net/Mobile/BuiltinTasks.hpp"
#include <random>
#include <cstdio>
using namespace tf::fed;
static int fails = 0;
#define CHECK(c, m) do { if (!(c)) { std::printf("FAIL: %s\n", m); fails++; } else std::printf("ok:   %s\n", m); } while (0)

static double train_acc(const TaskOptions& o, double* sec) {
    const size_t PER = 40, C = 2, F = 8, N = PER * C; std::mt19937 r(7); std::normal_distribution<float> nz(0.f, 0.35f);
    Graph<float> g(F, N);
    for (size_t c = 0; c < C; c++) for (size_t i = 0; i < PER; i++) { std::vector<float> x(F); for (size_t k = 0; k < F; k++) x[k] = nz(r) + ((k % C == c) ? 1.5f : 0.f); g.add_node(x, int(c)); }
    g.connect_by_similarity(0.8f); g.build();
    graph::SAGE2 m(F, C, o, 3u); std::vector<char> tr(N, 1);
    auto X = features_tensor(g); auto Y = onehot_targets(g, C, tr); auto adj = g.adjacency_shared();
    Optimizer<float> opt(m.parameters(), 0.05f, ADAM, true);
    for (int e = 0; e < 120; e++) {
        opt.zero_grad(); auto out = m.forward(adj, X, true, r)->softmax();
        auto l = Tensor<float>::cross_entropy(Y, out) + m.regularizer(5e-4f);
        l->backward(make_tensor<float>(1.0f)); opt.step(); l->reset_graph();
    }
    mxd::NoGrad ng; auto out = m.forward(adj, X, false, r); size_t ok = 0;
    for (size_t i = 0; i < N; i++) ok += (out->val.data[i * C + 1] > out->val.data[i * C]) == (size_t)g.labels()[i];
    if (sec) *sec = 0; return 100.0 * ok / N;
}

#include "tools/RuntimeConfig.hpp"   // central config: --print-config, --help-config, tensorf.toml, TENSORF_* (docs/CONFIG.md)
int main(int argc, char** argv) {
    tensorf::config::init(argc, argv);

    register_builtin_tasks();
    TaskOptions o; o.kv["features"] = "8"; o.kv["classes"] = "2"; o.kv["hidden"] = "16";
    auto& reg = TaskRegistry::get();
    auto sage = reg.find("sage").server(o), gcn = reg.find("gcn").server(o);
    CHECK(sage.spec.algo == "sage" && gcn.spec.algo == "gcn", "registry exposes sage and gcn with their own algo names");
    CHECK(sage.spec.param_count == 2 * (8 * 16 + 16 * 2) && sage.initial.size() == sage.spec.param_count, "sage params = w_self+w_neigh per layer (no bias by default)");
    CHECK(sage.spec.fingerprint != gcn.spec.fingerprint, "sage and gcn have different fingerprints (cannot be averaged by mistake)");
    TaskOptions o2 = o; o2.kv["fanout"] = "5";
    double a0 = train_acc(o, nullptr), a5 = train_acc(o2, nullptr);
    std::printf("accuracy full neighbourhood %.1f%%, fanout 5 %.1f%%\n", a0, a5);
    CHECK(a0 >= 95.0, "SAGE2 learns with full neighbourhood");
    CHECK(a5 >= 95.0, "SAGE2 learns with fan-out 5 sampling (eval on full neighbourhood)");
    std::printf(fails ? "FAILURES %d\n" : "all passed (%d failures)\n", fails); return fails != 0;
}
