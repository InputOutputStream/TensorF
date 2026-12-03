// GraphSAGE checks: (1) finite-difference gradients, (2) sparse == dense reference,
// (3) sampler properties, (4) training, (5) timing full vs sampled aggregation.
#include "core/DataStructures/Graph.hpp"
#include "nn/Modules/GCNLayer.hpp"
#include "nn/Modules/SAGELayer.hpp"
#include "nn/Modules/Optimizer.hpp"
#include <iostream>
#include <random>
#include <chrono>
static int failures = 0;
#define CHECK(c, m) do { if (!(c)) { std::cout << "FAIL: " << m << "\n"; failures++; } else std::cout << "ok:   " << m << "\n"; } while (0)

static Graph<double> rgraph(size_t N, size_t F, size_t deg, unsigned seed) {
    std::mt19937 r(seed); std::normal_distribution<double> nz(0, 1);
    Graph<double> g(F, N);
    for (size_t i = 0; i < N; i++) { std::vector<double> x(F); for (auto& v : x) v = nz(r); g.add_node(x, int(i % 3)); }
    std::uniform_int_distribution<size_t> p(0, N - 1);
    for (size_t e = 0; e < N * deg / 2; e++) g.add_edge(node_t(p(r)), node_t(p(r)));
    g.build(); 
    return g;
}

#include "tools/RuntimeConfig.hpp"   // central config: --print-config, --help-config, tensorf.toml, TENSORF_* (docs/CONFIG.md)
int main(int argc, char** argv) {
    tensorf::config::init(argc, argv);

    const size_t N = 40, F = 5, H = 4;
    auto g = rgraph(N, F, 6, 11);
    auto A = mean_adjacency<double>(g);

    // (2) dense reference computed independently with plain loops
    SAGELayer<double> L(F, H, true, 5u);
    auto X = features_tensor(g);
    auto out = L.forward(A, X);
    double d = 0;
    for (size_t i = 0; i < N; i++) for (size_t o = 0; o < H; o++) {
        double ref = L.bias->val.data[o];
        for (size_t f = 0; f < F; f++) ref += g.features()[i * F + f] * L.w_self->val.data[f * H + o];
        for (size_t k = A->row_ptr[i]; k < A->row_ptr[i + 1]; k++)
            for (size_t f = 0; f < F; f++) ref += A->values[k] * g.features()[A->col_idx[k] * F + f] * L.w_neigh->val.data[f * H + o];
        d = std::max(d, std::abs(ref - out->val.data[i * H + o]));
    }
    out->reset_graph();
    CHECK(d < 1e-9, "SAGE forward == independent loop reference, diff " + std::to_string(d));

    // (1) finite-difference gradient w.r.t. every parameter
    auto loss_of = [&](bool back) { L.zero_grad(); auto o = L.forward(A, X); auto l = (o * o)->sum();
        if (back) l->backward(make_tensor<double>(1.0)); 
        double v = l->val.data[0]; 
        std::vector<std::vector<double>> gr; 
        if (back) for (auto p : L.parameters()) gr.push_back(p->grad.data);
        l->reset_graph(); 
        return std::make_pair(v, gr); 
    };
    
    auto an = loss_of(true).second; double worst = 0; size_t pi = 0;
    for (auto p : L.parameters()) {
        for (size_t i = 0; i < p->val.data.size(); i++) {
            const double h = 1e-6, s = p->val.data[i];
            p->val.data[i] = s + h; 
            double lp = loss_of(false).first;
            
            p->val.data[i] = s - h; 
            double lm = loss_of(false).first;
            
            p->val.data[i] = s; 
            worst = std::max(worst, std::abs((lp - lm) / (2 * h) - an[pi][i]));
        }
        pi++;
    }
    CHECK(worst < 1e-5, "SAGE finite-difference gradients (w_self, w_neigh, bias), max diff " + std::to_string(worst));

    // (3) sampler properties
    std::mt19937 rng(1); std::vector<node_t> fr = {0, 3, 7, 9};
    auto S = sample_neighbors<double>(*A, fr, 2, rng);
    bool ok = true;
    for (size_t i = 0; i < N; i++) {
        size_t deg = S->row_ptr[i + 1] - S->row_ptr[i], full = A->row_ptr[i + 1] - A->row_ptr[i];
        bool infr = std::find(fr.begin(), fr.end(), node_t(i)) != fr.end();
        if (!infr && deg) ok = false;
        if (infr && deg != std::min<size_t>(2, full)) ok = false;
        double sum = 0; for (size_t k = S->row_ptr[i]; k < S->row_ptr[i + 1]; k++) {
            sum += S->values[k];
            if (!std::binary_search(A->col_idx.begin() + A->row_ptr[i], A->col_idx.begin() + A->row_ptr[i + 1], S->col_idx[k])) ok = false; }
        if (deg && std::abs(sum - 1) > 1e-12) ok = false;
    }
    CHECK(ok, "sampler: frontier rows only, <= fanout, subset of true neighbours, weights sum to 1");
    // unbiasedness: average of sampled aggregates -> full mean
    {
        const size_t T_ = 4000; std::vector<double> acc(N * H, 0);
        auto XW = X->matmul(L.w_neigh); 
        for (size_t t = 0; t < T_; t++) { std::vector<node_t> all(N); std::iota(all.begin(), all.end(), 0);
            auto Sm = sample_neighbors<double>(*A, all, 2, rng); 
            auto y = spmm<double>(Sm, XW);
            for (size_t i = 0; i < N * H; i++) acc[i] += y->val.data[i] / T_; 
            y->reset_graph(); 
        }
        auto yf = spmm<double>(A, XW); double e = 0; for (size_t i = 0; i < N * H; i++) e = std::max(e, std::abs(acc[i] - yf->val.data[i]));
        yf->reset_graph();
        CHECK(e < 0.1, "sampled aggregation is an unbiased estimate of the full mean (max dev " + std::to_string(e) + " over 4000 draws)");
    }

    // (4) training, 2 layers, fan-out sampling per epoch
    {
        const size_t PER = 30, C = 2, M = PER * C, Fd = 8; 
        std::mt19937 r(7); 
        std::normal_distribution<double> nz(0, .35);
        Graph<double> gg(Fd, M);
        for (size_t c = 0; c < C; c++) for (size_t i = 0; i < PER; i++) { std::vector<double> x(Fd); for (size_t k = 0; k < Fd; k++) x[k] = nz(r) + ((k % C == c) ? 1.5 : 0); gg.add_node(x, int(c)); }
        gg.connect_by_similarity(0.8); gg.build();
        auto Af = mean_adjacency<double>(gg); std::vector<char> tr(M, 1);
        auto Xg = features_tensor(gg); auto Y = onehot_targets(gg, C, tr);
        SAGELayer<double> l1(Fd, 8, true, 3u), l2(8, C, true, 4u); std::vector<Tensor_t<double>> ps;
        for (auto p : l1.parameters()) ps.push_back(p); 
        for (auto p : l2.parameters()) ps.push_back(p);
        Optimizer<double> opt(ps, 0.05, ADAM, true); std::vector<node_t> all(M); std::iota(all.begin(), all.end(), 0);
        double last = 0; size_t good = 0;
        for (int e = 0; e < 120; e++) {
            auto S1 = sample_neighbors<double>(*Af, all, 5, r);
            opt.zero_grad(); auto o = l2.forward(S1, l1.forward(S1, Xg)->relu())->softmax();
            auto l = Tensor<double>::cross_entropy(Y, o); l->backward(make_tensor<double>(1.0)); opt.step(); last = l->val.data[0];
            l->reset_graph(); }
        auto o = l2.forward(Af, l1.forward(Af, Xg)->relu())->softmax();
        for (size_t i = 0; i < M; i++) good += (o->val.data[i * C + 1] > o->val.data[i * C]) == (size_t)gg.labels()[i];
        o->reset_graph();
        CHECK(good >= M * 95 / 100, "SAGE trains with fan-out 5 sampling, full-graph eval accuracy " + std::to_string(100.0 * good / M) + "% (loss " + std::to_string(last) + ")");
    }

    // (5) timing: aggregation only, N=20000 deg 20, F=64
    {
        auto gb = rgraph(20000, 64, 20, 2); auto Ab = mean_adjacency<double>(gb); auto Xb = features_tensor(gb);
        std::mt19937 r(3); std::vector<node_t> fr2; for (node_t i = 0; i < 1024; i++) fr2.push_back(i);
        auto time_it = [&](auto&& a) { auto t0 = std::chrono::steady_clock::now(); for (int k = 0; k < 10; k++) { auto y = spmm<double>(a, Xb); y->reset_graph(); }
            return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 10; };
        auto S10 = sample_neighbors<double>(*Ab, fr2, 10, r);
        std::cout << "aggregation N=20000 nnz=" << Ab->nnz() << ": full " << time_it(Ab) << " ms | 1024 seeds fanout10 (nnz=" << S10->nnz() << ") " << time_it(S10) << " ms\n";
    }
    std::cout << (failures ? "FAILURES: " : "all passed, failures=") << failures << "\n";
    return failures != 0;
}
