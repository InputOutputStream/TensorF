# Sources of the methods used in tensorf::parallel

Each entry was checked online (publisher / author / arXiv page) on 2026-12-02.
"Used for" says exactly what TensorF takes from the source, so claims in a paper can be scoped to it.

| Method in TensorF | Source (verified) | Used for |
|---|---|---|
| Cache-blocked GEMM, partition of C into panels/blocks, k-blocking (`tile_kernel`, KC=256) | K. Goto, R. A. van de Geijn, "Anatomy of High-Performance Matrix Multiplication", ACM TOMS 34(3), Art. 12, 2008. DOI 10.1145/1356052.1356053 | Blocking of the three loops around an inner kernel so operands live in cache. TensorF's kernel is a simplified, auto-vectorised variant: NO packing, NO register micro-kernel, so it does not reach Goto-level performance. |
| Parallelising GEMM over independent loops / tiles of C (`try_gemm`) | T. M. Smith, R. van de Geijn, M. Smelyanskiy, J. R. Hammond, F. G. Van Zee, "Anatomy of High-Performance Many-Threaded Matrix Multiplication", IPDPS 2014, pp. 1049-1059. DOI 10.1109/IPDPS.2014.110 | The paper analyses parallelism in the five loops around the BLIS micro-kernel. TensorF parallelises the two outer loops (row x column tiles of C), the choice with no write conflicts on C. |
| Row-panel / task decomposition of GEMM for multithreaded CPUs | B. Marker, F. G. Van Zee, K. Goto, G. Quintana-Orti, R. van de Geijn, "Toward Scalable Matrix Multiply on Multithreaded Architectures", Euro-Par 2007 | Background for splitting GEMM into independent sequential GEPP-style tasks. |
| Hierarchy of GEMM building blocks (gemm/gepp/gebp ...) | J. A. Gunnels, G. M. Henry, R. A. van de Geijn, "A Family of High-Performance Matrix Multiplication Algorithms", ICCS 2001, LNCS 2073, pp. 51-60 | Background for the tile-shape reasoning (large m,n with blocked k). |
| Wide (int32) accumulators for 8-bit GEMM (`gemm_loops`, `store_t<T>`) | B. Jacob et al., "Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference", CVPR 2018, pp. 2704-2713. arXiv:1712.05877 | uint8 operands with a 32-bit accumulator. TensorF keeps the existing wide accumulator and does not requantise. |
| Reduced-precision inputs with FP32 accumulation | P. Micikevicius et al., "Mixed Precision Training", ICLR 2018. arXiv:1710.03740 | FP16 products accumulated in FP32. Justifies accumulating FP16/BF16 GEMM in float. |
| Integer FMA accumulating INT16 into INT32 | D. Das et al., "Mixed Precision Training of Convolutional Neural Networks using Integer Operations", ICLR 2018. arXiv:1802.00930 | Same principle for integer training. |
| Error growth of recursive summation, motivation for a wide accumulator and a fixed k-order | N. J. Higham, "The Accuracy of Floating Point Summation", SIAM J. Sci. Comput. 14(4), 783-799, 1993. DOI 10.1137/0914050 | Recursive-sum error bound grows with n; TensorF keeps ascending-k order so results do not depend on thread count. |
| Do not stack a multithreaded BLAS under an application's own threads | OpenBLAS FAQ, "How can I use OpenBLAS in multi-threaded applications?" (github.com/OpenMathLib/OpenBLAS/wiki/faq; docs/faq.md) | Set `openblas_set_num_threads(1)` / `OPENBLAS_NUM_THREADS=1`; a build with `USE_OPENMP=1` for OpenMP applications; `USE_LOCKING=1` for single-threaded builds called concurrently. |
| Known hazards of concurrent OpenBLAS calls | OpenBLAS issues #5958, #2543, #3321 (github.com/OpenMathLib/OpenBLAS) | Fixed per-thread buffer table; nested-region hang detection. Reason `TiledBlas` is disabled on real OpenBLAS unless `TENSORF_OPENBLAS_CONCURRENT_SAFE` is defined. Issue reports, not peer-reviewed. |

## Not verified online (do not cite as sourced)
- Speedup / parallel efficiency definitions (Amdahl 1967, Gustafson 1988): standard, not re-checked here.
- OpenMP `schedule(dynamic)` semantics: refer to the OpenMP specification of your compiler.
- The thresholds (min flops 2^22, KC=256, tile 64x256) are engineering defaults, NOT taken from a paper; tune with `framework_gemm_scaling`.
- BLIS and OpenBLAS are cited for ideas, not for TensorF's code: TensorF contains no code from them.

## Added with the Android / profiler work (verified online 2026-12-02)
| Item | Source | Used for |
|---|---|---|
| Static OpenMP on Android (`-static-openmp`; older clang: `-Wl,-Bstatic -lomp -Wl,-Bdynamic`) | LLVM review D67200 (flag semantics: with the NDK the linker prefers the shared runtime unless asked for static); Android NDK issue #1028; AOSP NDK `openmp.mk` (the NDK only packages `libomp.so` when `-static-openmp` is absent) | Fix for `library "libomp.so" not found` on the device. No download is needed: `libomp.a` ships with the NDK. |
| FL device eligibility: idle, charging, unmetered network | K. Bonawitz et al., "Towards Federated Learning at Scale: A System Design", MLSys 2019, arXiv:1902.01046 | Readiness gates in `ScoreCard`. The paper also notes the resulting participation bias (some regions rarely have unmetered networks): keep it in mind when reading fleet statistics. |
| Android performance class (RAM and storage floors) | Android CDD "Media Performance Class" (S/12 and later). Numbers read from XDA Developers' coverage, a *secondary* source that disagrees with itself between articles (120 vs 150 MB/s sequential write for class 12); confirm in the CDD before citing | Mid-point anchor of the storage and memory scores only. |

## Configuration design (verified online 2026-12-02)
| Item | Source | Used for |
|---|---|---|
| Config separated from code; env vars as granular, orthogonal controls; a host environment value wins over a `.env` file | The Twelve-Factor App, factor III "Config" (12factor.net/config) | Layer order file < environment; `TENSORF_<SECTION>_<KEY>`; secrets only from the environment. Note the same text warns that env-only config becomes brittle as deployments multiply, hence the file layer. |
| Hierarchical config composed from files and overridden from the command line with dotted keys (`db.user=root`) | O. Yadan, Hydra (hydra.cc, github.com/facebookresearch/hydra; BibTeX in its docs) | `--section.key=value` overrides and `--print-config`-style inspection. TensorF does not implement Hydra's composition (defaults lists, config groups, multirun). |
