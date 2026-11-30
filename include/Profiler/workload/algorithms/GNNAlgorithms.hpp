#pragma once

// Prebuilt training workload factories for MLP and graph neural networks.
// These are analytical workload descriptions; they do not execute the models.
#include "Profiler/workload/WorkloadModel.hpp"

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

namespace tensorf::profile::wl::algorithms {

inline double get(const Config& c, const char* key, double fallback) {
    const auto it = c.find(key);
    return it == c.end() ? fallback : it->second;
}

inline Dtype dtype(const Config& c) {
    const int v = static_cast<int>(get(c, "dtype", static_cast<double>(static_cast<int>(Dtype::F32))));
    return static_cast<Dtype>(std::clamp(v, 0, static_cast<int>(Dtype::I4)));
}

inline RunSpec training_spec(const Config& c) {
    RunSpec r;
    r.mode = Mode::TRAIN;
    r.dtype = dtype(c);
    r.grad_dtype = Dtype::F32;
    r.opt_states = static_cast<int>(get(c, "optimizer_states", 2));
    return r;
}

inline void add_common_tunables(Algorithm& a) {
    a.tunables.push_back({"batch", {16, 32, 64, 128, 256, 512, 1024}, true, "target samples/nodes per training step"});
    a.tunables.push_back({"dtype", {0, 2, 3}, true, "F32, F16 or BF16 storage"});
    a.tunables.push_back({"micro_steps", {1, 2, 4, 8}, true, "gradient accumulation steps"});
}

inline Algorithm mlp(int input_features = 128, int hidden_features = 256, int classes = 10, int depth = 2) {
    Algorithm a;
    a.name = "mlp";
    add_common_tunables(a);
    a.build = [=](const Config& c) {
        const double batch = std::max(1.0, get(c, "batch", 128));
        const int layers = std::max(1, depth);
        const int steps = std::max(1, static_cast<int>(get(c, "micro_steps", 1)));
        RunSpec r = training_spec(c);
        Workload w; w.name = "MLP training"; w.unit = "sample"; w.units_per_micro_step = batch; w.micro_steps = steps;
        int in = input_features;
        for (int i = 0; i < layers; ++i) {
            const int out = (i + 1 == layers) ? classes : hidden_features;
            r.need_input_grad = i != 0;
            w.layers.push_back(dense(batch, in, out, r, "mlp.dense." + std::to_string(i)));
            if (i + 1 != layers) w.layers.push_back(elementwise(batch * out, 2.0, 2.0, r, "mlp.activation." + std::to_string(i)));
            in = out;
        }
        RunSpec opt = r; opt.mode = Mode::INFER;
        auto update = optimizer_update(static_cast<double>(input_features * hidden_features * std::max(1, depth)), opt, "mlp.optimizer");
        update.once_per_step = true; w.layers.push_back(update);
        return w;
    };
    return a;
}

// GraphSAGE: sampled neighborhood aggregation followed by a learned projection.
inline Algorithm graphsage(int input_features = 128, int hidden_features = 128, int classes = 10,
                           int depth = 2, double graph_nodes = 1e6) {
    Algorithm a; a.name = "graphsage"; add_common_tunables(a);
    a.tunables.push_back({"fanout", {5, 10, 15, 25}, true, "sampled neighbors per target node per layer"});
    a.build = [=](const Config& c) {
        const double batch = std::max(1.0, get(c, "batch", 256));
        const int layers = std::max(1, depth);
        const double fanout = std::max(1.0, get(c, "fanout", 10));
        const int steps = std::max(1, static_cast<int>(get(c, "micro_steps", 1)));
        RunSpec r = training_spec(c); Workload w;
        w.name = "GraphSAGE training"; w.unit = "target_node"; w.units_per_micro_step = batch; w.micro_steps = steps;
        std::vector<double> frontier(static_cast<size_t>(layers) + 1, batch);
        for (int l = 1; l <= layers; ++l) frontier[l] = std::min(graph_nodes, frontier[l - 1] * fanout);
        w.layers.push_back(embedding(frontier.back(), graph_nodes, input_features, r, false, "graphsage.feature_gather"));
        int features = input_features;
        for (int l = 0; l < layers; ++l) {
            const double targets = frontier[static_cast<size_t>(layers - l - 1)];
            const double sampled_edges = targets * fanout;
            w.layers.push_back(spmm_aggregate(targets, sampled_edges, features, r, "graphsage.aggregate." + std::to_string(l)));
            r.need_input_grad = true;
            const int out = l + 1 == layers ? classes : hidden_features;
            w.layers.push_back(dense(targets, features * 2.0, out, r, "graphsage.combine." + std::to_string(l)));
            if (l + 1 < layers) w.layers.push_back(elementwise(targets * out, 2.0, 2.0, r, "graphsage.relu." + std::to_string(l)));
            features = out;
        }
        return w;
    };
    return a;
}

// GCN: normalized sparse graph propagation followed by dense feature transforms.
inline Algorithm gcn(int input_features = 128, int hidden_features = 128, int classes = 10,
                     int depth = 2, double average_degree = 10.0) {
    Algorithm a; a.name = "gcn"; add_common_tunables(a);
    a.tunables.push_back({"nodes", {256, 512, 1024, 2048, 4096}, true, "nodes in the sampled training subgraph"});
    a.build = [=](const Config& c) {
        const double nodes = std::max(1.0, get(c, "nodes", 1024));
        const int layers = std::max(1, depth);
        const int steps = std::max(1, static_cast<int>(get(c, "micro_steps", 1)));
        RunSpec r = training_spec(c); Workload w;
        w.name = "GCN training"; w.unit = "node"; w.units_per_micro_step = nodes; w.micro_steps = steps;
        int features = input_features;
        for (int l = 0; l < layers; ++l) {
            w.layers.push_back(spmm_aggregate(nodes, nodes * average_degree, features, r, "gcn.propagation." + std::to_string(l)));
            r.need_input_grad = l != 0;
            const int out = l + 1 == layers ? classes : hidden_features;
            w.layers.push_back(dense(nodes, features, out, r, "gcn.linear." + std::to_string(l)));
            if (l + 1 < layers) w.layers.push_back(elementwise(nodes * out, 2.0, 2.0, r, "gcn.relu." + std::to_string(l)));
            features = out;
        }
        return w;
    };
    return a;
}

// GAT: graph attention coefficients plus sparse neighborhood aggregation and projection.
inline Algorithm gat(int input_features = 128, int hidden_features = 64, int classes = 10,
                     int heads = 4, int depth = 2, double average_degree = 10.0) {
    Algorithm a; a.name = "gat"; add_common_tunables(a);
    a.tunables.push_back({"nodes", {128, 256, 512, 1024, 2048}, true, "nodes in the sampled training subgraph"});
    a.tunables.push_back({"heads", {1, 2, 4, 8}, true, "attention heads"});
    a.build = [=](const Config& c) {
        const double nodes = std::max(1.0, get(c, "nodes", 512));
        const int layers = std::max(1, depth);
        const double h = std::max(1.0, get(c, "heads", heads));
        const int steps = std::max(1, static_cast<int>(get(c, "micro_steps", 1)));
        RunSpec r = training_spec(c); Workload w;
        w.name = "GAT training"; w.unit = "node"; w.units_per_micro_step = nodes; w.micro_steps = steps;
        int features = input_features;
        for (int l = 0; l < layers; ++l) {
            const int out = l + 1 == layers ? classes : hidden_features;
            w.layers.push_back(dense(nodes, features, static_cast<double>(out) * h, r, "gat.projection." + std::to_string(l)));
            w.layers.push_back(attention(nodes, h, 1.0, average_degree, out, r, false, true, "gat.attention." + std::to_string(l)));
            w.layers.push_back(spmm_aggregate(nodes, nodes * average_degree, out * h, r, "gat.aggregate." + std::to_string(l)));
            if (l + 1 < layers) w.layers.push_back(elementwise(nodes * out * h, 2.0, 2.0, r, "gat.elu." + std::to_string(l)));
            features = out * static_cast<int>(h);
        }
        return w;
    };
    return a;
}

// GraphSAINT uses sampled subgraphs/minibatches rather than a fixed fanout tree.
inline Algorithm graphsaint(int input_features = 128, int hidden_features = 128, int classes = 10,
                            int depth = 2, double average_degree = 10.0) {
    Algorithm a; a.name = "graphsaint"; add_common_tunables(a);
    a.tunables.push_back({"subgraph_nodes", {256, 512, 1024, 2048, 4096, 8192}, true, "sampled subgraph size"});
    a.tunables.push_back({"edge_multiplier", {4, 8, 12, 16}, true, "sampled edges per node; changes sampling variance"});
    a.build = [=](const Config& c) {
        const double nodes = std::max(1.0, get(c, "subgraph_nodes", 1024));
        const int layers = std::max(1, depth);
        const double degree = std::max(1.0, get(c, "edge_multiplier", average_degree));
        const int steps = std::max(1, static_cast<int>(get(c, "micro_steps", 1)));
        RunSpec r = training_spec(c); Workload w;
        w.name = "GraphSAINT training"; w.unit = "sampled_node"; w.units_per_micro_step = nodes; w.micro_steps = steps;
        int features = input_features;
        for (int l = 0; l < layers; ++l) {
            w.layers.push_back(spmm_aggregate(nodes, nodes * degree, features, r, "graphsaint.sampled_aggregate." + std::to_string(l)));
            const int out = l + 1 == layers ? classes : hidden_features;
            w.layers.push_back(dense(nodes, features, out, r, "graphsaint.linear." + std::to_string(l)));
            if (l + 1 < layers) w.layers.push_back(elementwise(nodes * out, 2.0, 2.0, r, "graphsaint.relu." + std::to_string(l)));
            features = out;
        }
        return w;
    };
    return a;
}

// GIN: sum aggregation followed by an MLP, with a separate self-feature path.
inline Algorithm gin(int input_features = 128, int hidden_features = 128, int classes = 10,
                     int depth = 2, double average_degree = 10.0) {
    Algorithm a; a.name = "gin"; add_common_tunables(a);
    a.tunables.push_back({"nodes", {128, 256, 512, 1024, 2048}, true, "nodes in the sampled training subgraph"});
    a.build = [=](const Config& c) {
        const double nodes = std::max(1.0, get(c, "nodes", 512));
        const int layers = std::max(1, depth);
        const int steps = std::max(1, static_cast<int>(get(c, "micro_steps", 1)));
        RunSpec r = training_spec(c); Workload w;
        w.name = "GIN training"; w.unit = "node"; w.units_per_micro_step = nodes; w.micro_steps = steps;
        int features = input_features;
        for (int l = 0; l < layers; ++l) {
            w.layers.push_back(spmm_aggregate(nodes, nodes * average_degree, features, r, "gin.sum_aggregate." + std::to_string(l)));
            const int out = l + 1 == layers ? classes : hidden_features;
            w.layers.push_back(dense(nodes, features, hidden_features, r, "gin.mlp1." + std::to_string(l)));
            w.layers.push_back(elementwise(nodes * hidden_features, 2.0, 2.0, r, "gin.relu." + std::to_string(l)));
            w.layers.push_back(dense(nodes, hidden_features, out, r, "gin.mlp2." + std::to_string(l)));
            features = out;
        }
        return w;
    };
    return a;
}

// R-GCN: relation-specific sparse message passing and relation-specific projections.
inline Algorithm rgcn(int input_features = 128, int hidden_features = 128, int classes = 10,
                      int depth = 2, int relations = 8, double average_degree = 10.0) {
    Algorithm a; a.name = "rgcn"; add_common_tunables(a);
    a.tunables.push_back({"nodes", {128, 256, 512, 1024, 2048}, true, "nodes in the sampled relational subgraph"});
    a.tunables.push_back({"relations", {2, 4, 8, 16, 32}, true, "number of edge relation types"});
    a.build = [=](const Config& c) {
        const double nodes = std::max(1.0, get(c, "nodes", 512));
        const int layers = std::max(1, depth);
        const int relation_count = std::max(1, static_cast<int>(get(c, "relations", relations)));
        const int steps = std::max(1, static_cast<int>(get(c, "micro_steps", 1)));
        RunSpec r = training_spec(c); Workload w;
        w.name = "R-GCN training"; w.unit = "node"; w.units_per_micro_step = nodes; w.micro_steps = steps;
        int features = input_features;
        for (int l = 0; l < layers; ++l) {
            for (int rel = 0; rel < relation_count; ++rel) {
                w.layers.push_back(spmm_aggregate(nodes, nodes * average_degree / relation_count, features, r,
                    "rgcn.relation_aggregate." + std::to_string(l) + "." + std::to_string(rel)));
                const int out = l + 1 == layers ? classes : hidden_features;
                w.layers.push_back(dense(nodes, features, out, r,
                    "rgcn.relation_projection." + std::to_string(l) + "." + std::to_string(rel)));
            }
            features = l + 1 == layers ? classes : hidden_features;
        }
        return w;
    };
    return a;
}

// APPNP: an MLP prediction head followed by repeated personalized-propagation steps.
inline Algorithm appnp(int input_features = 128, int hidden_features = 128, int classes = 10,
                       int propagation_steps = 10, double average_degree = 10.0) {
    Algorithm a; a.name = "appnp"; add_common_tunables(a);
    a.tunables.push_back({"nodes", {128, 256, 512, 1024, 2048}, true, "nodes in the sampled training subgraph"});
    a.tunables.push_back({"propagation_steps", {5, 10, 20, 30}, true, "personalized propagation iterations"});
    a.build = [=](const Config& c) {
        const double nodes = std::max(1.0, get(c, "nodes", 512));
        const int iterations = std::max(1, static_cast<int>(get(c, "propagation_steps", propagation_steps)));
        const int steps = std::max(1, static_cast<int>(get(c, "micro_steps", 1)));
        RunSpec r = training_spec(c); Workload w;
        w.name = "APPNP training"; w.unit = "node"; w.units_per_micro_step = nodes; w.micro_steps = steps;
        w.layers.push_back(dense(nodes, input_features, hidden_features, r, "appnp.mlp.hidden"));
        w.layers.push_back(elementwise(nodes * hidden_features, 2.0, 2.0, r, "appnp.mlp.activation"));
        w.layers.push_back(dense(nodes, hidden_features, classes, r, "appnp.mlp.output"));
        for (int i = 0; i < iterations; ++i)
            w.layers.push_back(spmm_aggregate(nodes, nodes * average_degree, classes, r, "appnp.propagation." + std::to_string(i)));
        return w;
    };
    return a;
}

// Cluster-GCN: each minibatch is a sampled dense-ish graph cluster.
inline Algorithm cluster_gcn(int input_features = 128, int hidden_features = 128, int classes = 10,
                             int depth = 2, double average_degree = 16.0) {
    Algorithm a; a.name = "cluster_gcn"; add_common_tunables(a);
    a.tunables.push_back({"cluster_nodes", {256, 512, 1024, 2048, 4096}, true, "nodes in each sampled graph cluster"});
    a.tunables.push_back({"edge_multiplier", {4, 8, 16, 24}, true, "sampled edges per cluster node"});
    a.build = [=](const Config& c) {
        const double nodes = std::max(1.0, get(c, "cluster_nodes", 1024));
        const double degree = std::max(1.0, get(c, "edge_multiplier", average_degree));
        const int layers = std::max(1, depth);
        const int steps = std::max(1, static_cast<int>(get(c, "micro_steps", 1)));
        RunSpec r = training_spec(c); Workload w;
        w.name = "Cluster-GCN training"; w.unit = "cluster_node"; w.units_per_micro_step = nodes; w.micro_steps = steps;
        int features = input_features;
        for (int l = 0; l < layers; ++l) {
            w.layers.push_back(spmm_aggregate(nodes, nodes * degree, features, r, "cluster_gcn.aggregate." + std::to_string(l)));
            const int out = l + 1 == layers ? classes : hidden_features;
            w.layers.push_back(dense(nodes, features, out, r, "cluster_gcn.linear." + std::to_string(l)));
            if (l + 1 < layers) w.layers.push_back(elementwise(nodes * out, 2.0, 2.0, r, "cluster_gcn.relu." + std::to_string(l)));
            features = out;
        }
        return w;
    };
    return a;
}

inline Algorithm make(const std::string& name) {
    if (name == "mlp") return mlp();
    if (name == "graphsage") return graphsage();
    if (name == "gcn") return gcn();
    if (name == "gat") return gat();
    if (name == "graphsaint") return graphsaint();
    if (name == "gin") return gin();
    if (name == "rgcn") return rgcn();
    if (name == "appnp") return appnp();
    if (name == "cluster_gcn") return cluster_gcn();
    return {};
}

inline std::vector<std::string> names() { return {"mlp", "graphsage", "gcn", "gat", "graphsaint", "gin", "rgcn", "appnp", "cluster_gcn"}; }

} // namespace tensorf::profile::wl::algorithms
