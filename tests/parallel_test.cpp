#include <cstddef>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/Overloads/VectorMath.hpp"
#include "parallel/Parallel.hpp"

#include "tools/RuntimeConfig.hpp"   // central config: --print-config, --help-config, tensorf.toml, TENSORF_* (docs/CONFIG.md)
int main(int argc, char** argv) {
    tensorf::config::init(argc, argv);

    using tensorf::parallel::ParallelConfig;

    constexpr std::size_t n = 100'003;
    std::vector<float> a(n), b(n);
    for (std::size_t i = 0; i < n; ++i) {
        a[i] = static_cast<float>(i) * 0.25f;
        b[i] = static_cast<float>(i) * 0.5f;
    }

    ParallelConfig::set_min_parallel_size(1);
    ParallelConfig::set_num_threads(2);
    ParallelConfig::set_enabled(true);
    const auto parallel_sum = vecmath::add(a, b);
    for (std::size_t i = 0; i < n; ++i) {
        if (parallel_sum[i] != a[i] + b[i]) {
            std::cerr << "parallel addition mismatch at " << i << '\n';
            return 1;
        }
    }

    // The runtime switch must preserve identical results in serial mode.
    ParallelConfig::set_enabled(false);
    const auto serial_product = vecmath::mul(a, b);
    for (std::size_t i = 0; i < n; ++i) {
        if (serial_product[i] != a[i] * b[i]) {
            std::cerr << "serial multiplication mismatch at " << i << '\n';
            return 1;
        }
    }

    // Exceptions raised by a worker must be rethrown on the caller thread.
    ParallelConfig::set_enabled(true);
    bool caught = false;
    try {
        tensorf::parallel::parallel_for<std::size_t>(0, n, [](std::size_t i) {
            if (i == 17) throw std::runtime_error("worker failure");
        }, 1);
    } catch (const std::runtime_error& e) {
        caught = std::string(e.what()) == "worker failure";
    }
    if (!caught) {
        std::cerr << "worker exception was not rethrown\n";
        return 1;
    }

    std::cout << "parallel_test: PASS (OpenMP="
              << (ParallelConfig::openmp_available() ? "enabled" : "serial fallback")
              << ", threads=" << ParallelConfig::num_threads() << ")\n";
    return 0;
}
