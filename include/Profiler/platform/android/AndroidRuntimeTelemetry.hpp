#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace tensorf::profile::android {

// Runtime data supplied by the Android host layer through JNI. The NDK/sysfs collector
// deliberately does not shell out to dumpsys or bypass application sandbox boundaries.
struct RuntimeTelemetry {
    bool available = false;
    uint64_t captured_elapsed_realtime_ms = 0;
    int battery_level_pct = -1;
    int battery_voltage_mv = -1;
    int battery_current_ua = 0;
    int64_t battery_charge_counter_uah = -1;
    int64_t battery_energy_counter_nwh = -1;
    std::string battery_state = "unknown";
    std::string thermal_status = "unknown";
    std::string active_network_type = "unknown";
    std::string local_ip;
    std::string mac_address; // may be unavailable/randomized by Android
    int downstream_bandwidth_kbps = -1; // link capability, not measured throughput
    int upstream_bandwidth_kbps = -1;   // link capability, not measured throughput
    int64_t uid_rx_bytes = -1;
    int64_t uid_tx_bytes = -1;
    int64_t total_rx_bytes = -1;
    int64_t total_tx_bytes = -1;
    uint64_t app_rss_bytes = 0;
    uint64_t app_pss_bytes = 0;
    uint64_t app_heap_used_bytes = 0;
    uint64_t app_heap_limit_bytes = 0;
    int app_process_count = -1;
    int app_thread_count = -1;
    std::vector<std::string> unavailable_metrics;
};

} // namespace tensorf::profile::android
