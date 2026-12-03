// Correctness of tiled OpenMP GEMM across modes, transposes, awkward shapes, nesting, exceptions.
#include <cmath>
#include <iostream>
#include <random>
#include <thread>
#include <atomic>
#include <vector>
#include "core/DataStructures/Matrix.hpp"
#include "parallel/GemmParallel.hpp"
using namespace tensorf::parallel;

template <class T>
static void ref(bool ta, bool tb, const T* A, const T* B, T* C, size_t M, size_t N, size_t K) {
    for (size_t i = 0; i < M; ++i) for (size_t j = 0; j < N; ++j) {
        double s = 0;
        for (size_t k = 0; k < K; ++k)
            s += double(ta ? A[k * M + i] : A[i * K + k]) * double(tb ? B[j * K + k] : B[k * N + j]);
        C[i * N + j] = T(s);
    }
}
template <class T>
static int check(GemmMode mode, bool ta, bool tb, size_t M, size_t N, size_t K) {
    std::mt19937 g(7); std::uniform_real_distribution<float> d(-1, 1);
    std::vector<T> A(M * K), B(K * N), C(M * N, T(99)), R(M * N);
    for (auto& x : A) x = T(d(g)); for (auto& x : B) x = T(d(g));
    GemmConfig::set_mode(mode); GemmConfig::set_min_flops(1);
    mxd::gemm_t<T>(ta, tb, A.data(), B.data(), C.data(), M, N, K);
    ref<T>(ta, tb, A.data(), B.data(), R.data(), M, N, K);
    const double tol = std::is_same_v<T, float> ? 1e-3 : 1e-9;
    for (size_t i = 0; i < C.size(); ++i)
        if (std::fabs(double(C[i]) - double(R[i])) > tol * (1 + std::fabs(double(R[i])))) {
            std::cerr << "FAIL mode=" << GemmConfig::mode_name(mode) << " ta=" << ta << " tb=" << tb
                      << " " << M << "x" << N << "x" << K << " at " << i << "\n"; return 1; }
    return 0;
}
#include "tools/RuntimeConfig.hpp"   // central config: --print-config, --help-config, tensorf.toml, TENSORF_* (docs/CONFIG.md)
int main(int argc, char** argv) {
    tensorf::config::init(argc, argv);

    std::cout << "parallel backend: " << ParallelConfig::backend_name() << "\n";
    ParallelConfig::set_enabled(true); ParallelConfig::set_num_threads(4);
    int bad = 0;
    const size_t shapes[][3] = {{1,1,1},{7,5,3},{64,64,64},{129,131,67},{300,17,513},{3,400,9},{257,257,257}};
    for (GemmMode m : {GemmMode::Auto, GemmMode::Blas, GemmMode::TiledBlas, GemmMode::Tiled})
        for (auto& s : shapes) for (int t = 0; t < 4; ++t) {
            bad += check<float>(m, t & 1, t & 2, s[0], s[1], s[2]);
            bad += check<double>(m, t & 1, t & 2, s[0], s[1], s[2]);
        }
    // Thread-count independence (deterministic tiling for the own kernel).
    std::vector<float> A(200*150), B(150*180), C1(200*180), C2(200*180);
    std::mt19937 g(3); std::uniform_real_distribution<float> d(-1,1);
    for (auto& x : A) x = d(g); for (auto& x : B) x = d(g);
    GemmConfig::set_mode(GemmMode::Tiled); GemmConfig::set_min_flops(1);
    ParallelConfig::set_num_threads(2); mxd::gemm<float>(A.data(), B.data(), C1.data(), 200, 180, 150);
    ParallelConfig::set_num_threads(7); mxd::gemm<float>(A.data(), B.data(), C2.data(), 200, 180, 150);
    if (C1 != C2) { std::cerr << "FAIL: result depends on thread count\n"; ++bad; }
    // Nested: from inside parallel_for (any backend) gemm must decline and still be right.
    {
        std::atomic<int> nbad{0};
        tensorf::parallel::parallel_for(0, 6, [&](int) {
            std::vector<float> c(200*180); mxd::gemm<float>(A.data(), B.data(), c.data(), 200, 180, 150);
            for (size_t i = 0; i < c.size(); i += 97) if (std::fabs(c[i]-C1[i]) > 1e-3f) { ++nbad; break; }
        }, 1);
        if (nbad) { std::cerr << "FAIL nested\n"; ++bad; }
    }
    // Integer / low-precision path: exact row split must be bit-identical to serial.
    {
        const size_t M = 96, N = 80, K = 70;
        std::vector<int32_t> A(M*K), B(K*N), S(M*N), P(M*N);
        for (size_t i = 0; i < A.size(); ++i) A[i] = int32_t(i % 13) - 6;
        for (size_t i = 0; i < B.size(); ++i) B[i] = int32_t(i % 7) - 3;
        GemmConfig::set_min_flops(1);
        ParallelConfig::set_num_threads(1); mxd::gemm<int32_t>(A.data(), B.data(), S.data(), M, N, K);
        ParallelConfig::set_num_threads(4); mxd::gemm<int32_t>(A.data(), B.data(), P.data(), M, N, K);
        if (S != P) { std::cerr << "FAIL: int32 parallel != serial\n"; ++bad; }
        std::vector<int8_t> a8(M*K), b8(K*N), s8(M*N), p8(M*N);
        for (size_t i = 0; i < a8.size(); ++i) a8[i] = int8_t(i % 9) - 4;
        for (size_t i = 0; i < b8.size(); ++i) b8[i] = int8_t(i % 5) - 2;
        ParallelConfig::set_num_threads(1); mxd::gemm<int8_t>(a8.data(), b8.data(), s8.data(), M, N, K);
        ParallelConfig::set_num_threads(4); mxd::gemm<int8_t>(a8.data(), b8.data(), p8.data(), M, N, K);
        if (s8 != p8) { std::cerr << "FAIL: int8 parallel != serial\n"; ++bad; }
    }
    // Vendor backend plug-in: priority, decline, reserved CPU threads.
    {
        struct Mock : tensorf::exec::ComputeBackend {
            std::string n; bool accept; unsigned res; std::atomic<int>* hits;
            Mock(std::string n_, bool a, unsigned r, std::atomic<int>* h) : n(n_), accept(a), res(r), hits(h) {}
            std::string name() const override { return n; }
            std::uint32_t caps() const override { return tensorf::exec::CapGemmF32; }
            tensorf::exec::ThreadOwnership thread_ownership() const override { return tensorf::exec::ThreadOwnership::Backend; }
            unsigned cpu_threads_reserved() const override { return res; }
            bool gemm_f32(bool, bool, const float*, const float*, float* C, size_t M, size_t N, size_t) override {
                ++*hits; if (!accept) return false; for (size_t i = 0; i < M*N; ++i) C[i] = 42.f; return true; }
        };
        std::atomic<int> hi{0}, lo{0};
        tensorf::exec::Registry::add(std::make_shared<Mock>("lowprio", true, 0, &lo), 1);
        tensorf::exec::Registry::add(std::make_shared<Mock>("declines", false, 3, &hi), 50);
        float a[4] = {1,2,3,4}, b[4] = {1,0,0,1}, c[4] = {};
        mxd::gemm<float>(a, b, c, 2, 2, 2);
        if (hi != 1 || lo != 1 || c[0] != 42.f) { std::cerr << "FAIL: registry priority/decline\n"; ++bad; }
        ParallelConfig::set_num_threads(4);
        if (gemm_workers() != 1) { std::cerr << "FAIL: reserved threads not subtracted (" << gemm_workers() << ")\n"; ++bad; }
        tensorf::exec::Registry::clear();
        
#if TENSORF_PAR_AVAILABLE
        if (gemm_workers() != 4) { std::cerr << "FAIL: budget not restored\n"; ++bad; }
#endif
    }
    std::cout << (bad ? "gemm_parallel_test FAILED\n" : "gemm_parallel_test OK\n");
    return bad ? 1 : 0;
}
