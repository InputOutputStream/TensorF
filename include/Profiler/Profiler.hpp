#pragma once
// TensorF mobile-first profiler public entry point.
// All public profiler APIs live in namespace tensorf::profile.
#include "Profiler/core/ProfilerCommon.hpp"
#include "Profiler/device/DeviceFingerprint.hpp"
#include "Profiler/platform/android/AndroidCollector.hpp"
#include "Profiler/platform/android/AndroidRuntimeTelemetry.hpp"
#include "Profiler/platform/ios/IOSCollector.hpp"
#include "Profiler/capability/FrameworkBench.hpp"
#include "Profiler/capability/CapabilityKernels.hpp"
#include "Profiler/capability/CapabilitySuite.hpp"
#include "Profiler/workload/WorkloadModel.hpp"
#include "Profiler/workload/WorkloadProbe.hpp"
#include "Profiler/workload/algorithms/GNNAlgorithms.hpp"
#include "Profiler/memory/TensorAccounting.hpp"
#include "Profiler/memory/MemoryRuntime.hpp"
#include "Profiler/ProfilerSuite.hpp"
