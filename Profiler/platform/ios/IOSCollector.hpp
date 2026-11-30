#pragma once

#include <cstdint>
#include <string>
#include <vector>
#if defined(__APPLE__)
#include <TargetConditionals.h>
#endif

namespace tensorf::profile::ios {

struct CoreCluster {
    std::string name;
    int logical_cores = 0;
    uint64_t l1_data_cache_bytes = 0;
    uint64_t l2_cache_bytes = 0;
    uint32_t cache_line_bytes = 0;
    uint32_t l1_associativity = 0;
};

struct NetworkInterface {
    std::string name;
    uint64_t bytes_in = 0;
    uint64_t bytes_out = 0;
    std::string ipv4_address;
    std::string ipv6_address;
};

struct IOSSystem {
    bool available = false;
    std::string model;
    std::string os_version;
    std::string battery_state = "unknown";
    std::string thermal_state = "unknown";
    std::string gpu_name;
    std::string mac_address; // not reliably available to third-party iOS apps
    double battery_level = -1.0;       // -1 means unavailable
    uint64_t physical_memory_bytes = 0;
    uint64_t process_available_bytes = 0;
    uint64_t storage_total_bytes = 0;
    uint64_t storage_available_bytes = 0;
    uint64_t l1_data_cache_bytes = 0;
    uint64_t l2_cache_bytes = 0;
    uint64_t l3_cache_bytes = 0;
    int logical_cpu_count = 0;
    int active_cpu_count = 0;
    bool neon = false;
    bool fp16 = false;
    bool dotprod = false;
    bool i8mm = false;
    bool bf16 = false;
    std::vector<CoreCluster> core_clusters;
    std::vector<NetworkInterface> network;
    std::vector<std::string> unavailable_metrics;
};

// Implemented in IOSCollector.mm and linked by the iOS host application.
// iOS intentionally does not expose system-wide energy counters, last-charge timestamps,
// arbitrary process enumeration, or a public Neural Engine utilization API to third-party apps.
IOSSystem collect_ios();

} // namespace tensorf::profile::ios
