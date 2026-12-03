// JNI entry: runs the TensorF profile, streams stage progress to Kotlin, returns the scored JSON.
#define TENSORF_MEMTRACK_IMPLEMENT          // enables the allocation hook (memory stage); exactly one TU may define it
#include <jni.h>
#include <cmath>
#include <string>
#include "Profiler/ProfilerSuite.hpp"
#include "Profiler/score/ScoreCard.hpp"
#include "tools/TensorfConfig.hpp"
#include "Profiler/platform/android/AndroidJniBridge.hpp"

using namespace tensorf::profile;

static std::string to_std(JNIEnv* e, jstring s) {
    if (!s) return {};
    const char* c = e->GetStringUTFChars(s, nullptr); std::string r(c ? c : ""); if (c) e->ReleaseStringUTFChars(s, c); return r;
}

static jstring run_impl(JNIEnv* env, jobject context, jstring jscratch, jboolean sustained,
        jdouble idle_power_w, jboolean net_ok, jdouble up, jdouble down, jdouble rtt, jboolean metered_known, jboolean metered,
        jstring jnet_type, jboolean idle_known, jboolean idle, jstring jclient, jstring jconfig_path, jobject listener) {
    jclass lc = env->GetObjectClass(listener);
    jmethodID on_stage = env->GetMethodID(lc, "onStage", "(Ljava/lang/String;Ljava/lang/String;Ljava/lang/String;DLjava/lang/String;)V");

    // Settings: APK presets < bundled tensorf.toml (copied from the app assets) < TENSORF_* env. The same file and keys as on a PC.
    const std::string cfg_path = to_std(env, jconfig_path);
    if (!cfg_path.empty()) setenv("TENSORF_CONFIG", cfg_path.c_str(), 1);
    auto& cfg = tensorf::config::init({{"profiler.total_budget_s", "150"}, {"profiler.capability_budget_s", "70"},
                                       {"profiler.sustained", sustained ? "true" : "false"}, {"profiler.probe_budget_s", "25"},
                                       {"profiler.scaling_budget_s", "8"}, {"profiler.scratch_dir", to_std(env, jscratch)}}, "apk");
    ProfileOptions opt;
    tensorf::config::apply(cfg, opt);
    opt.android_runtime_collector = android::make_android_runtime_collector(env, context);
    opt.progress = [&](const std::string& ev, const std::string& stage, const std::string& status, double secs, const std::string& note) {
        // Called on this (JVM-attached) thread, so `env` is valid.
        jstring a = env->NewStringUTF(ev.c_str()), b = env->NewStringUTF(stage.c_str()), c = env->NewStringUTF(status.c_str()), d = env->NewStringUTF(note.c_str());
        env->CallVoidMethod(listener, on_stage, a, b, c, (jdouble)secs, d);
        if (env->ExceptionCheck()) env->ExceptionClear();
        env->DeleteLocalRef(a); env->DeleteLocalRef(b); env->DeleteLocalRef(c); env->DeleteLocalRef(d);
    };

    Profile p = ProfilerSuite().run(opt);

    score::ScoreInputs in;
    in.idle_power_w = idle_power_w;
    in.net.ok = net_ok; in.net.up_mbps = up; in.net.down_mbps = down; in.net.rtt_ms = rtt;
    in.net.metered_known = metered_known; in.net.metered = metered; in.net.type = to_std(env, jnet_type);
    in.device_idle_known = idle_known; in.device_idle = idle;
    tensorf::config::apply(cfg, in);                      // score.* gates from the same file
    std::string json = score::to_json_scored(p, in);

    // Splice the client block (anonymous install id, app version, upload id, ...) built by Kotlin.
    const std::string client = to_std(env, jclient);
    if (!client.empty() && !json.empty() && json.back() == '}') json = json.substr(0, json.size() - 1) + ",\"client\":" + client + "}";
    return env->NewStringUTF(json.c_str());
}

// A C++ exception that escapes a JNI function aborts the whole process with no Java-visible message ("the app just
// closed"). Catch everything here and rethrow it as a Java RuntimeException, which MainActivity shows as "Failed: ...".
extern "C" JNIEXPORT jstring JNICALL
Java_org_tensorf_profiler_NativeProfiler_run(JNIEnv* env, jobject /*thiz*/, jobject context, jstring jscratch, jboolean sustained,
        jdouble idle_power_w, jboolean net_ok, jdouble up, jdouble down, jdouble rtt, jboolean metered_known, jboolean metered,
        jstring jnet_type, jboolean idle_known, jboolean idle, jstring jclient, jstring jconfig_path, jobject listener) {
    std::string what;
    try {
        return run_impl(env, context, jscratch, sustained, idle_power_w, net_ok, up, down, rtt, metered_known, metered,
                        jnet_type, idle_known, idle, jclient, jconfig_path, listener);
    } catch (const std::exception& e) { what = std::string("native profiler: ") + e.what(); }
      catch (...) { what = "native profiler: unknown C++ exception"; }
    if (!env->ExceptionCheck()) {
        jclass ex = env->FindClass("java/lang/RuntimeException");
        if (ex) env->ThrowNew(ex, what.c_str());
    }
    return nullptr;
}
