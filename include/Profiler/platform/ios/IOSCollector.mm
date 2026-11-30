#import <Foundation/Foundation.h>
#import <UIKit/UIKit.h>
#import <Metal/Metal.h>
#import <TargetConditionals.h>
#import <mach/mach.h>
#import <mach/mach_host.h>
#import <os/proc.h>
#import <sys/sysctl.h>
#import <ifaddrs.h>
#import <arpa/inet.h>
#import <net/if.h>
#import <net/if_dl.h>
#import <net/if_var.h>

#include "Profiler/platform/ios/IOSCollector.hpp"

#include <algorithm>
#include <iterator>
#include <string>
#include <utility>

namespace tensorf::profile::ios {
namespace {

uint64_t sysctl_u64(const char* key) {
    uint64_t value = 0; size_t size = sizeof(value);
    return sysctlbyname(key, &value, &size, nullptr, 0) == 0 ? value : 0;
}

std::string sysctl_string(const char* key) {
    char value[256] = {}; size_t size = sizeof(value);
    if (sysctlbyname(key, value, &size, nullptr, 0) != 0) return {};
    return std::string(value);
}

} // namespace

IOSSystem collect_ios() {
    @autoreleasepool {
        IOSSystem out;
#if TARGET_OS_IPHONE
        out.available = true;
        out.model = sysctl_string("hw.machine");
        out.os_version = std::string(UIDevice.currentDevice.systemName.UTF8String ?: "iOS") + " " +
                         (UIDevice.currentDevice.systemVersion.UTF8String ?: "unknown");
        out.physical_memory_bytes = NSProcessInfo.processInfo.physicalMemory;
        if (@available(iOS 13.0, *)) out.process_available_bytes = os_proc_available_memory();
        else out.unavailable_metrics.push_back("process available memory requires iOS 13 or later");
        out.logical_cpu_count = (int)NSProcessInfo.processInfo.processorCount;
        out.active_cpu_count = (int)NSProcessInfo.processInfo.activeProcessorCount;
        out.l1_data_cache_bytes = sysctl_u64("hw.l1dcachesize");
        out.l2_cache_bytes = sysctl_u64("hw.l2cachesize");
        out.l3_cache_bytes = sysctl_u64("hw.l3cachesize");
        const uint64_t perf_levels = sysctl_u64("hw.nperflevels");
        int next_cpu = 0;
        for (int level = static_cast<int>(perf_levels) - 1; level >= 0; --level) {
            const std::string prefix = "hw.perflevel" + std::to_string(level) + ".";
            CoreCluster cluster;
            cluster.logical_cores = static_cast<int>(sysctl_u64((prefix + "logicalcpu").c_str()));
            if (cluster.logical_cores <= 0) continue;
            cluster.name = sysctl_string((prefix + "name").c_str());
            cluster.l1_data_cache_bytes = sysctl_u64((prefix + "l1dcachesize").c_str());
            cluster.l2_cache_bytes = sysctl_u64((prefix + "l2cachesize").c_str());
            cluster.cache_line_bytes = static_cast<uint32_t>(sysctl_u64("hw.cachelinesize"));
            cluster.l1_associativity = static_cast<uint32_t>(sysctl_u64((prefix + "l1dcacheassoc").c_str()));
            out.core_clusters.push_back(std::move(cluster));
            next_cpu += out.core_clusters.back().logical_cores;
        }
        (void)next_cpu;
        auto feature = [](const char* name) { return sysctl_u64((std::string("hw.optional.") + name).c_str()) != 0; };
#if defined(__aarch64__)
        out.neon = true;
#else
        out.neon = feature("neon");
#endif
        out.fp16 = feature("arm.FEAT_FP16");
        out.dotprod = feature("arm.FEAT_DotProd");
        out.i8mm = feature("arm.FEAT_I8MM");
        out.bf16 = feature("arm.FEAT_BF16");

        UIDevice.currentDevice.batteryMonitoringEnabled = YES;
        out.battery_level = UIDevice.currentDevice.batteryLevel;
        switch (UIDevice.currentDevice.batteryState) {
            case UIDeviceBatteryStateCharging: out.battery_state = "charging"; break;
            case UIDeviceBatteryStateFull: out.battery_state = "full"; break;
            case UIDeviceBatteryStateUnplugged: out.battery_state = "unplugged"; break;
            default: out.battery_state = "unknown"; break;
        }
        if (@available(iOS 11.0, *)) {
            switch (NSProcessInfo.processInfo.thermalState) {
                case NSProcessInfoThermalStateNominal: out.thermal_state = "nominal"; break;
                case NSProcessInfoThermalStateFair: out.thermal_state = "fair"; break;
                case NSProcessInfoThermalStateSerious: out.thermal_state = "serious"; break;
                case NSProcessInfoThermalStateCritical: out.thermal_state = "critical"; break;
                default: out.thermal_state = "unknown"; break;
            }
        } else {
            out.thermal_state = "unavailable_before_ios_11";
        }

        NSDictionary* attrs = [[NSFileManager defaultManager] attributesOfFileSystemForPath:NSHomeDirectory() error:nil];
        out.storage_total_bytes = [attrs[NSFileSystemSize] unsignedLongLongValue];
        out.storage_available_bytes = [attrs[NSFileSystemFreeSize] unsignedLongLongValue];

        id<MTLDevice> gpu = MTLCreateSystemDefaultDevice();
        if (gpu) out.gpu_name = gpu.name.UTF8String ?: "";

        struct ifaddrs* addrs = nullptr;
        if (getifaddrs(&addrs) == 0) {
            for (struct ifaddrs* it = addrs; it; it = it->ifa_next) {
                if (!it->ifa_name || !it->ifa_addr || !(it->ifa_flags & IFF_UP) || (it->ifa_flags & IFF_LOOPBACK)) continue;
                auto found = std::find_if(out.network.begin(), out.network.end(), [&](const NetworkInterface& n) { return n.name == it->ifa_name; });
                if (found == out.network.end()) {
                    NetworkInterface n; n.name = it->ifa_name; out.network.push_back(std::move(n)); found = std::prev(out.network.end());
                }
                if (it->ifa_addr->sa_family == AF_LINK && it->ifa_data) {
                    const auto* data = static_cast<const struct if_data*>(it->ifa_data);
                    found->bytes_in = data->ifi_ibytes; found->bytes_out = data->ifi_obytes;
                } else if (it->ifa_addr->sa_family == AF_INET) {
                    char address[INET_ADDRSTRLEN] = {};
                    const auto* sin = reinterpret_cast<const struct sockaddr_in*>(it->ifa_addr);
                    if (inet_ntop(AF_INET, &sin->sin_addr, address, sizeof(address))) found->ipv4_address = address;
                } else if (it->ifa_addr->sa_family == AF_INET6) {
                    char address[INET6_ADDRSTRLEN] = {};
                    const auto* sin6 = reinterpret_cast<const struct sockaddr_in6*>(it->ifa_addr);
                    if (inet_ntop(AF_INET6, &sin6->sin6_addr, address, sizeof(address))) found->ipv6_address = address;
                }
            }
            freeifaddrs(addrs);
        }
        out.unavailable_metrics = {
            "system-wide energy consumption: no public iOS API",
            "last charge timestamp / charge history: no public iOS API",
            "system-wide process enumeration: sandbox restriction",
            "Neural Engine identity/utilization: no public third-party API",
            "GPU dedicated VRAM: unified-memory architecture; no separate VRAM figure",
            "battery temperature: not exposed by public UIDevice API",
            "MAC address: not reliably exposed to third-party iOS apps"
        };
#else
        out.unavailable_metrics.push_back("iOS collector compiled for a non-iOS Apple target");
#endif
        return out;
    }
}

} // namespace tensorf::profile::ios
