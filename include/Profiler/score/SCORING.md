# Device scoring (0-10)

Code: `score/ScoreCard.hpp`. Tests: `tests/score_card_test.cpp`. Every anchor below is a **prior**, not a measured
truth: section 6 explains how the fleet experiment replaces them with data.

## 1. Rules
1. A score exists only if a measurement backs it. Unknown = absent (never 0, never guessed).
2. Each metric maps to 0-10 between two anchors `lo`(0) and `hi`(10): **log** for rates and sizes (doubling a rate is worth
   the same points anywhere on the scale), **linear** for ratios and percentages, inverse variants when lower is better.
3. Class score = weighted mean of the *known* metrics; `coverage` = known weight / total weight. A class with coverage
   below ~50% should not drive a decision alone.
4. `confidence` is kept per metric: `measured`, `link-advertised` (what Android claims), `device-level` (not attributable
   to our process), `derived`.
5. The JSON carries `lo`, `hi`, `scale`, `weight` for every metric, so the server can recompute scores after recalibration.

## 2. Classes (your list, corrected)
Your list (battery, energy, network, CPU, memory, GPU, NPU, storage, speed) covers the hardware. Changes:
- **speed** is not a class: it is what compute/memory/network measure. Dropped as a separate class.
- **CPU** is split in two: `compute` (what a thread/ISA can do) and `parallel` (do more cores pay off here, big.LITTLE).
- **thermal** added: a 10-second benchmark hides throttling; sustained throughput is what training sees.
- **battery** (reserve/state) and **energy** (cost of the work) are kept separate: a full battery can still be an inefficient SoC.
- **readiness gates** added (not a score): charging, battery level, unmetered network, idle, thermal, memory pressure. These
  follow the eligibility criteria of Google's production FL system (devices that are idle, charging and on an unmetered
  network; Bonawitz et al., MLSys 2019).
- **gpu / npu**: kept as classes but **unscored**: a device node or a name is not a throughput measurement.

| class | metrics (weight) |
|---|---|
| compute | f32 GEMM 1 thread (3), skinny GEMM (1), int8 GOP/s (1.5), gather efficiency (1), ML ISA features (0.5) |
| parallel | BLAS thread speedup (2), tiled-GEMM speedup (2), cluster mixing (1), barrier round-trip (1); n/a if 1 usable thread |
| memory | safe budget GiB (3), DRAM triad GB/s (2), DRAM latency (1), PSI stall (1) |
| storage | free GiB (1), seq write MB/s fsync'd (2), seq read MB/s (1) |
| network | measured upload (3), download (1.5), RTT (1.5) to the collector; advertised upstream (0.5, weak) |
| thermal | sustained fraction (3), temperature rise (1.5), Android thermal status (1.5) |
| battery | level % (2), remaining charge mAh (1) |
| energy | incremental J per GFLOP (1) |
| gpu, npu | unscored (note says what probe is missing) |

Overall (distributed-training weights, renormalised over measured classes): compute .22, memory .20, thermal .15,
network .15, parallel .08, storage/battery/energy .05 each. `overall_coverage` says how much of that weight was measured.

## 3. Audit of what the profiler collects
| collected | decision | why |
|---|---|---|
| f32 GEMM (framework/BLAS) | **keep** | training is GEMM-bound; the portable loop is only a fallback (duplicate) |
| f32 GEMM portable loop | merge | same quantity, kept only if the framework rate is missing |
| skinny GEMM, int8, gather efficiency | keep | small-batch, quantised and sparse/GNN regimes |
| f64 GFLOP/s, N-body | **drop from scoring** | not used by TensorF training; synthetic; stay in raw JSON |
| L1/L2/L3 bandwidth and latency | drop from scoring | redundant with cache sizes; the scheduler needs DRAM and the working-set fit |
| DRAM triad, DRAM latency | keep | bound elementwise ops / sparse access |
| FMA latency, RNN step | drop from scoring | only meaningful for recurrent models |
| thread spawn, tiny-op ns | drop from scoring | diagnostics; the barrier round-trip stays (sync cost) |
| independent weak scaling | keep for cluster mixing only | three scaling measurements existed; BLAS-thread speedup and tiled speedup score, weak scaling feeds `mixing_hurts` |
| sustained fraction, temperature, thermal status | keep | the only view of throttling |
| free/total storage | keep free | total is static; free decides if data fits |
| storage throughput | **added** | was missing: dataset/checkpoint I/O |
| measured network to the server | **added** | was missing: only counters and advertised link speed existed |
| link-advertised bandwidth | keep, low weight | not a measurement |
| battery level, charge, energy counter | keep | needed for gates and energy class |
| MAC, local IP, interface list | **do not upload** | identifying, useless for scoring (also dropped server-side) |

## 4. Anchors and why
Priors derived from first principles where possible; the engineering-judgement ones are marked.
- **f32 GEMM 1 thread, 1 -> 50 GFLOP/s**: 1 is below the portable shim (broken build or very weak core); 50 is about 60% of the
  peak of one modern big Arm core (lanes x 2 flops x FMA pipes x clock ~ 100 GFLOP/s) which is what a tuned BLAS reaches. *Judgement.*
- **int8 2 -> 200 GOP/s**, **skinny 0.3 -> 20**: same reasoning with dot-product instructions; *judgement*.
- **DRAM triad 4 -> 40 GB/s**: LPDDR4 phones sustain single-digit GB/s; a 64-bit LPDDR5-6400 bus peaks at 51.2 GB/s and
  achievable triad is well below peak. *Derived from bus arithmetic.*
- **DRAM latency 250 -> 90 ns (lower better)**: typical mobile loaded pointer-chase range. *Judgement.*
- **safe budget 0.25 -> 4 GiB**: the usable tensor budget after LMK/cgroup limits; Android's media performance class asks for
  at least 6 GB total RAM, whose safe budget is roughly 3-4 GiB. *Anchored on the performance class (secondary source for the numbers).*
- **storage write 20 -> 500 MB/s (log)**: 100 MB/s, the Android performance-class floor, lands at 5.0. *Anchored on the performance class.*
- **upload 0.5 -> 50 Mbit/s, download 1 -> 100, RTT 500 -> 20 ms**: a model update of tens of MB is upload-bound: 1 MB/s upload
  moves 20 MB in 20 s. *Judgement; the fleet will replace it.*
- **sustained fraction 0.5 -> 1.0 (lin)**: 1.0 = no throttling; below 0.5 the device lost half its speed. *Judgement.*
- **temperature rise 15 -> 0 C**, **thermal status NONE..SEVERE (0..4)**: *judgement*; status ladder is Android's PowerManager one (not re-verified online).
- **energy 2 -> 0.05 J/GFLOP**: 0.5-20 GFLOP/s per watt. Energy is device-level and averaged over the run; low confidence,
  weight 1, idle power subtracted when the app measured it.

## 5. Known limits (do not hide them in a paper)
- Energy: the battery counter is device-wide, includes the screen, and needs discharge; while charging the class is unscored.
- Storage read can be cache-assisted without root. Write (fsync) is the reliable number.
- `parallel` and `compute` were validated on a 1-core x86 sandbox only; no Arm phone data yet.
- Gate `device_idle` is unknown unless the host app supplies it.

## 6. Recalibration from the experiment
`tools/profile_collector/calibrate_anchors.py profiles.sqlite` takes, per metric, the fleet p10 as score 0 and p95 as score 10
(reversed for lower-is-better), requires >= 30 samples, and prints a diff against the anchors used. Change anchors only for
metrics where the fleet is representative (watch device-model skew: a few popular phones can dominate). Old profiles are
rescored from the stored `lo/hi/value`, so no data is lost.
