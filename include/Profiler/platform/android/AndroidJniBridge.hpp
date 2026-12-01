#pragma once

// Android-only bridge between the Kotlin framework collector and the portable
// C++ RuntimeTelemetry structure. Include this from an Android NDK translation
// unit; do not include it in desktop builds.
#if !defined(__ANDROID__)
#error "AndroidJniBridge.hpp is only available in Android NDK builds"
#endif

#include "Profiler/platform/android/AndroidRuntimeTelemetry.hpp"

#include <jni.h>
#include <algorithm>
#include <cstdint>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>

namespace tensorf::profile::android {
namespace jni_detail {

class GlobalContext {
public:
    GlobalContext(JNIEnv* env, jobject context) {
        if (!env || !context || env->GetJavaVM(&vm_) != JNI_OK) throw std::runtime_error("invalid Android JNI context");
        context_ = env->NewGlobalRef(context);
        if (!context_) throw std::runtime_error("could not retain Android Context");
        jclass local = env->FindClass("tensorf/profile/android/AndroidTelemetryCollector");
        if (env->ExceptionCheck() || !local) {
            if (env->ExceptionCheck()) env->ExceptionClear();
            env->DeleteGlobalRef(context_); context_ = nullptr;
            throw std::runtime_error("AndroidTelemetryCollector class not found");
        }
        collector_class_ = static_cast<jclass>(env->NewGlobalRef(local));
        env->DeleteLocalRef(local);
        if (!collector_class_) {
            if (env->ExceptionCheck()) env->ExceptionClear();
            env->DeleteGlobalRef(context_); context_ = nullptr;
            throw std::runtime_error("could not retain AndroidTelemetryCollector class");
        }
    }
    ~GlobalContext() {
        if (!vm_ || !context_) return;
        JNIEnv* env = nullptr; bool attached = false;
        if (vm_->GetEnv(reinterpret_cast<void**>(&env), JNI_VERSION_1_6) == JNI_EDETACHED) {
            if (vm_->functions->AttachCurrentThread(vm_, reinterpret_cast<void**>(&env), nullptr) != JNI_OK) return;
            attached = true;
        }
        if (env) { if (collector_class_) env->DeleteGlobalRef(collector_class_); if (context_) env->DeleteGlobalRef(context_); }
        if (attached) vm_->functions->DetachCurrentThread(vm_);
    }
    JavaVM* vm() const { return vm_; }
    jobject context() const { return context_; }
    jclass collector_class() const { return collector_class_; }
private:
    JavaVM* vm_ = nullptr;
    jobject context_ = nullptr;
    jclass collector_class_ = nullptr;
};

class EnvScope {
public:
    explicit EnvScope(JavaVM* vm) : vm_(vm) {
        if (!vm_ || vm_->GetEnv(reinterpret_cast<void**>(&env_), JNI_VERSION_1_6) != JNI_OK) {
            if (vm_->functions->AttachCurrentThread(vm_, reinterpret_cast<void**>(&env_), nullptr) != JNI_OK) throw std::runtime_error("could not attach profiler thread to JVM");
            attached_ = true;
        }
    }
    ~EnvScope() { if (attached_) vm_->functions->DetachCurrentThread(vm_); }
    JNIEnv* get() const { return env_; }
private:
    JavaVM* vm_ = nullptr;
    JNIEnv* env_ = nullptr;
    bool attached_ = false;
};

inline void check(JNIEnv* env, const char* operation) {
    if (env->ExceptionCheck()) {
        env->ExceptionClear();
        throw std::runtime_error(std::string("Java exception while ") + operation);
    }
}

inline jmethodID method(JNIEnv* env, jclass cls, const char* name, const char* signature) {
    jmethodID id = env->GetMethodID(cls, name, signature);
    check(env, name);
    if (!id) throw std::runtime_error(std::string("missing Kotlin getter: ") + name);
    return id;
}

inline std::string string_value(JNIEnv* env, jstring value) {
    if (!value) return {};
    const char* chars = env->GetStringUTFChars(value, nullptr);
    if (!chars) { check(env, "reading Kotlin string"); return {}; }
    std::string result(chars);
    env->ReleaseStringUTFChars(value, chars);
    env->DeleteLocalRef(value);
    return result;
}

} // namespace jni_detail

// Construct once from the Android native entry point and keep the returned
// callback in ProfileOptions. ProfilerSuite invokes it at start and end.
inline std::function<void(RuntimeTelemetry&)> make_android_runtime_collector(JNIEnv* env, jobject context) {
    auto retained = std::make_shared<jni_detail::GlobalContext>(env, context);
    return [retained](RuntimeTelemetry& out) {
        jni_detail::EnvScope scope(retained->vm());
        JNIEnv* e = scope.get();
        jclass collector_cls = retained->collector_class();
        jmethodID ctor = e->GetMethodID(collector_cls, "<init>", "(Landroid/content/Context;)V");
        jni_detail::check(e, "finding AndroidTelemetryCollector constructor");
        if (!ctor) throw std::runtime_error("AndroidTelemetryCollector constructor missing");
        jobject collector = e->NewObject(collector_cls, ctor, retained->context());
        jni_detail::check(e, "constructing AndroidTelemetryCollector");
        jmethodID collect = e->GetMethodID(collector_cls, "collect", "()Ltensorf/profile/android/AndroidTelemetryCollector$Snapshot;");
        jni_detail::check(e, "finding AndroidTelemetryCollector.collect");
        if (!collect) throw std::runtime_error("AndroidTelemetryCollector.collect missing");
        jobject snapshot = e->CallObjectMethod(collector, collect);
        jni_detail::check(e, "collecting Android runtime telemetry");
        if (!snapshot) throw std::runtime_error("AndroidTelemetryCollector returned a null snapshot");
        jclass snapshot_cls = e->GetObjectClass(snapshot);

        auto get_int = [&](const char* name) {
            const jint value = e->CallIntMethod(snapshot, jni_detail::method(e, snapshot_cls, name, "()I"));
            jni_detail::check(e, name); return value;
        };
        auto get_long = [&](const char* name) {
            const jlong value = e->CallLongMethod(snapshot, jni_detail::method(e, snapshot_cls, name, "()J"));
            jni_detail::check(e, name); return static_cast<int64_t>(value);
        };
        auto get_string = [&](const char* name) {
            jstring value = static_cast<jstring>(e->CallObjectMethod(snapshot,
                jni_detail::method(e, snapshot_cls, name, "()Ljava/lang/String;")));
            jni_detail::check(e, name); return jni_detail::string_value(e, value);
        };

        out = RuntimeTelemetry{};
        out.available = true;
        out.captured_elapsed_realtime_ms = static_cast<uint64_t>(get_long("getCapturedElapsedRealtimeMs"));
        out.battery_level_pct = get_int("getBatteryLevelPct");
        out.battery_voltage_mv = get_int("getBatteryVoltageMv");
        out.battery_current_ua = get_int("getBatteryCurrentUa");
        out.battery_charge_counter_uah = get_long("getBatteryChargeCounterUah");
        out.battery_energy_counter_nwh = get_long("getBatteryEnergyCounterNwh");
        out.battery_state = get_string("getBatteryState");
        out.thermal_status = get_string("getThermalStatus");
        out.active_network_type = get_string("getActiveNetworkType");
        out.local_ip = get_string("getLocalIp");
        out.mac_address = get_string("getMacAddress");
        out.downstream_bandwidth_kbps = get_int("getDownstreamBandwidthKbps");
        out.upstream_bandwidth_kbps = get_int("getUpstreamBandwidthKbps");
        out.uid_rx_bytes = get_long("getUidRxBytes");
        out.uid_tx_bytes = get_long("getUidTxBytes");
        out.total_rx_bytes = get_long("getTotalRxBytes");
        out.total_tx_bytes = get_long("getTotalTxBytes");
        out.app_rss_bytes = static_cast<uint64_t>(std::max<int64_t>(0, get_long("getAppRssBytes")));
        out.app_pss_bytes = static_cast<uint64_t>(std::max<int64_t>(0, get_long("getAppPssBytes")));
        out.app_heap_used_bytes = static_cast<uint64_t>(std::max<int64_t>(0, get_long("getAppHeapUsedBytes")));
        out.app_heap_limit_bytes = static_cast<uint64_t>(std::max<int64_t>(0, get_long("getAppHeapLimitBytes")));
        out.app_process_count = get_int("getAppProcessCount");
        out.app_thread_count = get_int("getAppThreadCount");

        jobject unavailable = e->CallObjectMethod(snapshot, jni_detail::method(e, snapshot_cls, "getUnavailableMetrics", "()Ljava/util/List;"));
        jni_detail::check(e, "reading unavailable Android metrics");
        if (unavailable) {
            jclass list_cls = e->FindClass("java/util/List");
            jmethodID size = e->GetMethodID(list_cls, "size", "()I");
            jmethodID item = e->GetMethodID(list_cls, "get", "(I)Ljava/lang/Object;");
            const jint count = e->CallIntMethod(unavailable, size);
            for (jint i = 0; i < count; ++i) {
                jobject value = e->CallObjectMethod(unavailable, item, i);
                if (value) out.unavailable_metrics.push_back(jni_detail::string_value(e, static_cast<jstring>(value)));
            }
            e->DeleteLocalRef(list_cls); e->DeleteLocalRef(unavailable);
        }
        jni_detail::check(e, "finishing Android telemetry conversion");
        e->DeleteLocalRef(snapshot_cls); e->DeleteLocalRef(snapshot); e->DeleteLocalRef(collector); e->DeleteLocalRef(collector_cls);
    };
}

} // namespace tensorf::profile::android
