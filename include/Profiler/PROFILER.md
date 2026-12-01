# TensorF Profiler — mobile-first architecture

The active profiler API is under `tensorf::profile`. The umbrella include is
`Profiler/Profiler.hpp`; the orchestrator is `Profiler/ProfilerSuite.hpp`.

## Active components

| Area | Header | Responsibility |
|---|---|---|
| Core | `core/ProfilerCommon.hpp` | Timing, parsing, JSON and thermal utilities |
| Device | `device/DeviceFingerprint.hpp` | CPU topology and usable-thread quota, detailed cache metadata, memory/cgroup/LMK/PSI limits, OS and storage baseline |
| Android | `platform/android/AndroidCollector.hpp`, `AndroidRuntimeTelemetry.hpp`, `AndroidTelemetryCollector.kt`, `AndroidJniBridge.hpp` | SoC, CPU clocks, GPU/DSP/NPU candidates, RAM, storage, thermal, battery, network, app memory and process telemetry |
| iOS | `platform/ios/IOSCollector.hpp` + `.mm` | Native iOS model, OS, memory, cache, storage, battery, thermal, Metal GPU and interface counters |
| Capability | `capability/CapabilityKernels.hpp`, `CapabilitySuite.hpp` | Compute, memory bandwidth and latency probes |
| Framework | `capability/FrameworkBench.hpp` | TensorF operation benchmarks |
| Workload | `workload/WorkloadModel.hpp`, `WorkloadProbe.hpp` | `OpKind`, `wl::Algorithm`, analytical cost and calibration |
| Algorithms | `workload/algorithms/GNNAlgorithms.hpp` | MLP, GraphSAGE, GCN, GAT, GraphSAINT, GIN, R-GCN, APPNP and Cluster-GCN factories |
| Memory | `memory/TensorAccounting.hpp`, `memory/MemoryRuntime.hpp` | Tensor allocation accounting, categorized STL ledger, phase peaks, RSS/PSS/footprint, allocator overhead, memory budgets and runtime guard |
| Orchestration | `ProfilerSuite.hpp` | Unified profile and JSON serialization (`tensorf.profile/3`) |

## Namespaces

All active profiler APIs use `tensorf::profile`. The workload library is
`tensorf::profile::wl`, algorithm factories are
`tensorf::profile::wl::algorithms`, memory accounting is
`tensorf::profile::mem`, and Android collection is
`tensorf::profile::android`.

## Algorithm factories

`wl::algorithms::make(name)` currently recognizes `mlp`, `graphsage`, `gcn`,
`gat`, `graphsaint`, `gin`, `rgcn`, `appnp`, and `cluster_gcn`. These factories
construct analytical training workloads; they do not execute or validate the corresponding model code.

The legacy kernel mapping is exposed as `wl::LegacyKernel` and
`wl::to_op_kind()`. GEMM, convolution, gather, recurrent and pairwise map to
DENSE, CONV2D, SPMM, RECURRENT and PARTICLE. STREAM and CHASE retain distinct
OpKind values because they are hardware microbenchmarks rather than model
layers.

## Platform integration notes

### Android

`AndroidCollector.hpp` is a C++ sysfs/proc collector. It also distinguishes DSP
RPC nodes from candidate NPU/AI devfreq domains; a candidate node is not proof
of a usable NPU or a measured accelerator. Its fixture tests run on a Linux
host, but this does not establish access to every node on a production Android
build. SELinux, OEM kernels and Android app sandbox restrictions can make
individual values unavailable. Unreadable values must remain unavailable,
not be inferred.

The current Android collector is integrated into `ProfilerSuite` when the
fingerprint identifies Android. Battery, thermal and GPU details depend on
what the device exposes. Last-charge timestamps and stable MAC addresses are
not reliably available through public Android APIs; dedicated mobile VRAM is
not generally exposed, and NPU discovery is candidate-node detection rather
than a confirmed accelerator inventory. `AndroidTelemetryCollector.kt` gathers
framework-level battery current/charge/energy counters, thermal status, per-UID
and total network byte counters, advertised link bandwidth, app memory and app
process/thread counts. The host app needs the Android `ACCESS_NETWORK_STATE`
permission for active-network and link-capability fields. The host should map its snapshots into `RuntimeTelemetry`
through the optional `ProfileOptions::android_runtime_collector` callback.
Android NDK callers can create it with
`android::make_android_runtime_collector(env, context)` from
`platform/android/AndroidJniBridge.hpp`. The callback is invoked at both the
start and end of profiling, allowing per-UID download/upload byte rates, battery
changes and device battery-energy-counter deltas to be derived.
The energy counter is device-level energy, not energy attributable only to the
profiler process. Advertised link bandwidth is kept distinct from measured byte
rates. App process/thread counts are scoped to processes visible to the app UID,
not system-wide process enumeration. The callback is optional because the core
profiler does not own an Android `Context` or `JNIEnv`.

### iOS

`IOSCollector.mm` uses public Apple APIs. The host iOS application must compile
and link this Objective-C++ source. The C++ header is platform-neutral. iOS
does not provide third-party applications with public APIs for system-wide
energy counters, last-charge timestamps, system-wide process enumeration,
Neural Engine utilization or a separate VRAM figure.
These are serialized as unavailable metrics rather than fabricated values.

The iOS collector also imports performance/efficiency CPU clusters and
available SIMD feature flags from Apple sysctl properties. It does not infer
unpublished CPU/GPU details. The current generic capability suite is not yet a
fully native iOS benchmark backend. The native iOS collector is the first
platform-information layer. The suite takes a second snapshot after profiling
to derive interface byte rates, battery-level change and thermal-state change;
it does not claim that these interface counters are application-only traffic.


## Metric availability and interpretation

| Metric | Android | iOS |
|---|---|---|
| CPU model, cores, cache, OS and device model | Native sysfs/proc + properties | Apple sysctl and native APIs; some per-core details are hidden |
| GPU | Driver/sysfs nodes and properties where exposed | Metal device name |
| NPU/APU | Candidate device/devfreq nodes; not proof of runtime availability | Neural Engine identity/utilization unavailable publicly |
| RAM/process memory | MemAvailable, RSS/PSS, app RSS/PSS and heap | Physical memory, process available memory and physical footprint |
| Storage | Data filesystem total/free where exposed | App filesystem volume total/free |
| Temperature | Thermal-zone values and start/end deltas where readable | Thermal state only; numeric sensor temperatures are unavailable |
| Energy | Battery energy-counter delta when supported; device-level | No public system energy counter |
| Battery | Level, state, voltage, current and charge/energy counters where supported | Level and charging state |
| Network | Per-UID and total byte counters; measured rates from two snapshots; advertised link bandwidth | Interface byte counters and rates; system/interface-wide, not app-only |
| IP/MAC | Local IP; MAC may be hidden/randomized | Local interface IP; MAC not reliably exposed |
| Processes/tasks | App-UID-visible process count and app thread count | System-wide process enumeration unavailable |
| VRAM | Dedicated mobile VRAM generally not separately exposed | Unified memory; no separate VRAM figure |

A metric that the OS or device does not expose is omitted or explicitly marked
unavailable. Link bandwidth estimates, measured traffic rates, device energy,
and application-attributed energy are distinct quantities and must not be
interchanged. Linux and Windows remain secondary targets in this migration.

## Memory migration

The legacy memory ledger, tracked allocator, named phase recorder, RSS/PSS sampler,
allocator-overhead measurement, tensor/optimizer byte estimators, LMK/PSI-aware
budget planner, fit check, hysteretic memory-pressure guard and memory report
have been ported to `memory/MemoryRuntime.hpp` under `tensorf::profile::mem`.
`ProfilerSuite` now includes process memory, ledger state and a device-aware
memory budget in the unified JSON profile. `TensorAccounting.hpp` remains the
allocation-hook and Tensor graph census implementation.

## Advisor removal

Both advisor implementations and their tests have been removed from the
active tree. The profiler reports measurements and calibrated workload
predictions; it does not recommend hyperparameters or tune model parameters.

## Migration staging

Superseded `HardwareFingerprint`, `DeviceBenchmark`, `AlgorithmProfiler`, and
`MemoryProfiler` headers are outside the active profiler tree under
`migration_staging/Profiler/` while their unique behavior is audited. They are
not included by the active umbrella and are not part of the new public API.
The staging directory is temporary migration material, not a second supported
profiler.

## Build limitations

The supplied archive does not contain the TensorF framework headers or the
project build configuration. The profiler test sources therefore cannot be
compiled from this archive alone. Build and runtime validation must be done in
the complete TensorF repository, including a real Android device and an iOS
application target.

## Excluded client/server programs

No profiler-owned client/server implementation existed in `Profiler.zip`. The
standalone `fed_mobile_client.cpp` and `fed_mobile_server.cpp` programs from the
test archive were removed from the active test set. The GPT client/server source
files were left byte-for-byte untouched but moved under
`migration_staging/tests/GPT/` because they include the removed legacy profiler
APIs; they are not part of the new profiler build.
