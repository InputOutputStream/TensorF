#ifndef __TENSORF_SAGELAYER_HPP_
#define __TENSORF_SAGELAYER_HPP_

// GraphSAGE (mean aggregator, Hamilton et al. 2017):
//     out_i = x_i * W_self + mean_{j in N(i)} x_j * W_neigh + b
// plus a uniform neighbour sampler that builds the (non-symmetric, row-mean-normalised) CSR
// consumed by spmm().
//
// LIMITATION (v1): the sampled CSR keeps global node ids and size N x N; rows of nodes that are
// not in the frontier are empty. Correct and cheap in the aggregation (O(sampled edges * F)), but
// the dense X*W products still touch all N rows. A compacted "block" (relabelled nodes) is the
// next step for real mini-batch savings.

#include "Types/types.hpp"
#include "DataStructures/Tensor.hpp"
#include "Module.hpp"
#include "core/DataStructures/Graph.hpp"
#include <cmath>
#include <random>
#include <algorithm>
#include <numeric>

// Raw neighbour structure of g: CSR of g WITHOUT self loops, weights = 1/deg (row mean).
// Works on any CSR (self loops are dropped, remaining neighbours get weight 1/deg), e.g. the
// GCN-normalised adjacency that Graph::build() produces.
template <typename T>
std::shared_ptr<const CSR<T>> mean_adjacency(const CSR<T>& a) {
    auto m = std::make_shared<CSR<T>>();
    m->n = a.n; m->symmetric = false; m->row_ptr.assign(a.n + 1, 0);
    for (size_t i = 0; i < a.n; i++) {
        size_t deg = 0;
        for (size_t k = a.row_ptr[i]; k < a.row_ptr[i + 1]; k++) if (a.col_idx[k] != i) deg++;
        for (size_t k = a.row_ptr[i]; k < a.row_ptr[i + 1]; k++)
            if (a.col_idx[k] != i) { m->col_idx.push_back(a.col_idx[k]); m->values.push_back(T(1.0 / double(deg))); }
        m->row_ptr[i + 1] = m->col_idx.size();
    }
    return m;
}
template <typename T>
std::shared_ptr<const CSR<T>> mean_adjacency(const Graph<T>& g) { return mean_adjacency<T>(g.adjacency()); }

// Uniform sampling WITHOUT replacement of at most `fanout` neighbours for each node in `frontier`.
// Other rows are empty. Weights are 1/(number sampled) (unbiased estimate of the mean).
template <typename T>
std::shared_ptr<const CSR<T>> sample_neighbors(const CSR<T>& full_mean, const std::vector<node_t>& frontier,
                                               size_t fanout, std::mt19937& rng) {
    std::vector<char> in(full_mean.n, 0);
    for (node_t v : frontier) in[v] = 1;
    auto s = std::make_shared<CSR<T>>();
    s->n = full_mean.n; s->symmetric = false; s->row_ptr.assign(full_mean.n + 1, 0);
    std::vector<size_t> idx;
    for (size_t i = 0; i < full_mean.n; i++) {
        if (in[i]) {
            const size_t b = full_mean.row_ptr[i], deg = full_mean.row_ptr[i + 1] - b;
            const size_t take = (fanout == 0 || fanout >= deg) ? deg : fanout;
            idx.resize(deg); std::iota(idx.begin(), idx.end(), size_t(0));
            for (size_t t = 0; t < take; t++) {                       // partial Fisher-Yates
                std::uniform_int_distribution<size_t> d(t, deg - 1);
                std::swap(idx[t], idx[d(rng)]);
            }
            std::sort(idx.begin(), idx.begin() + take);
            for (size_t t = 0; t < take; t++) { s->col_idx.push_back(full_mean.col_idx[b + idx[t]]); s->values.push_back(T(1.0 / double(take))); }
        }
        s->row_ptr[i + 1] = s->col_idx.size();
    }
    return s;
}

template <typename T>
class SAGELayer : public Module<T> {
public:
    Tensor_t<T> w_self, w_neigh, bias;
    bool use_bias;

    SAGELayer(size_t in_features, size_t out_features, bool use_bias = true, std::optional<unsigned int> seed = std::nullopt) : use_bias(use_bias) {
        T limit = std::sqrt(T(6) / T(in_features + out_features));
        w_self  = make_tensor<T>(Matrix<T>::randu(-limit, limit, {in_features, out_features}, seed));
        w_neigh = make_tensor<T>(Matrix<T>::randu(-limit, limit, {in_features, out_features}, seed ? std::optional<unsigned int>(*seed + 1) : seed));
        this->register_parameter(w_self);
        this->register_parameter(w_neigh);
        bias = make_tensor<T>(Matrix<T>::zeros({out_features}));
        if (use_bias) this->register_parameter(bias);
    }

    // mean_adj: row-mean-normalised CSR without self loops (full or sampled)
    Tensor_t<T> forward(std::shared_ptr<const CSR<T>> mean_adj, Tensor_t<T> x, size_t num_threads = 1) {
        Tensor_t<T> h = x->matmul(w_self) + spmm<T>(std::move(mean_adj), x->matmul(w_neigh), num_threads);
        return use_bias ? h + bias : h;
    }
};

#endif
