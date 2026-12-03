#pragma once
// Single source of truth for the platform-dependent thermal-guard defaults (used by ProfilerCommon.hpp and Config.hpp).
// Phones throttle and get uncomfortable early; a laptop/desktop CPU routinely sits at 60-75 C under load and is rated
// to ~100 C, so host builds default to 85 C and a 30 C rise. Override with TENSORF_PHONE_THERMAL=1 at compile time.
#if defined(__APPLE__)
#  include <TargetConditionals.h>
#endif
#if defined(__ANDROID__) || defined(TENSORF_PHONE_THERMAL) || (defined(TARGET_OS_IPHONE) && TARGET_OS_IPHONE)
#  define TENSORF_THERMAL_DEF_CPU_C   60.0
#  define TENSORF_THERMAL_DEF_RISE_C  10.0
#  define TENSORF_THERMAL_DEF_CPU_STR  "60"
#  define TENSORF_THERMAL_DEF_RISE_STR "10"
#else
#  define TENSORF_THERMAL_DEF_CPU_C   85.0
#  define TENSORF_THERMAL_DEF_RISE_C  30.0
#  define TENSORF_THERMAL_DEF_CPU_STR  "85"
#  define TENSORF_THERMAL_DEF_RISE_STR "30"
#endif
