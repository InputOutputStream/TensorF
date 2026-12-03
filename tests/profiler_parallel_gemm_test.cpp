// Prints the parallel GEMM scaling table through the profiler kernel.
#include <iostream>
#include <thread>
#include <iomanip>
#include "core/DataStructures/Matrix.hpp"
#include "Profiler/capability/CapabilityKernels.hpp"
#include "tools/TensorfConfig.hpp"
#include "tools/RuntimeConfig.hpp"   // central config: --print-config, --help-config, tensorf.toml, TENSORF_* (docs/CONFIG.md)
int main(int argc, char** argv) {
    tensorf::config::init(argc, argv);

    // Settings: defaults < tensorf.toml < TENSORF_* env < command line (--print-config shows the result).
    auto& cfg = tensorf::config::current(); (void)cfg;
    using namespace tensorf::profile; using namespace tensorf::profile::kernels;
    Deadline dl; 
    std::vector<int> ts = {1, 2, 4, 8};
    auto r = framework_gemm_scaling({512, 512, 512, "sq512"}, ts, 0.15, 2, dl, size_t(1) << 30);
    std::cout << "parallel backend: " << tensorf::parallel::ParallelConfig::backend_name() << ", cpu threads available: " << std::thread::hardware_concurrency() << "\n";
    std::cout << "blas backend: " << tensorf::blas::describe() << "\n";
    for (auto& p : r) std::cout << std::setw(11) << p.mode << " t=" << p.threads << "  " << std::fixed << std::setprecision(2)
        << p.gflops << " GFLOP/s  speedup " << p.speedup << "  eff " << p.efficiency << "  vs blas-1t " << p.vs_blas << (p.ok ? "" : "  (not ok)") << "\n";
    return r.empty() ? 1 : 0;
}
