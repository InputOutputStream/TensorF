#pragma once
// One configuration for all of TensorF: a single schema, one TOML file, layered like mature tools do.
//
//   precedence (low -> high):  built-in defaults < config files < environment < command line
//     files        ~/.config/tensorf/tensorf.toml  <  ./tensorf.toml  <  $TENSORF_CONFIG  <  --config FILE (repeatable)
//     environment  TENSORF_<SECTION>_<KEY>           e.g. TENSORF_PARALLEL_THREADS=4
//     command line --set section.key=value   |   --section.key=value   |   --section.key value
//     inspection   --print-config  (effective values + where each came from),  --help-config  (schema)
//
// Rules: every key lives in schema(); unknown keys are errors with a "did you mean"; values are type- and range-
// checked at load time with file:line in the message; secrets (tokens, salts) are NEVER read from a file, only from the
// environment; the file is a strict TOML subset (sections, scalars, # comments), so Python's tomllib reads the same file.
#include "tools/ThermalDefaults.hpp"
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace tensorf::config {

struct ConfigError : std::runtime_error { using std::runtime_error::runtime_error; };

enum class Type { Bool, Int, Double, String };

struct Spec {
    const char* key; Type type; const char* def; const char* doc;
    double lo = -std::numeric_limits<double>::infinity(), hi = std::numeric_limits<double>::infinity();
    const char* choices = "";            // "a|b|c" for enumerations
    const char* legacy = "";             // how this was set before the central file (macro, make/cmake variable, env, flag)
    const char* env_alias = "";          // older environment variable still honoured (the canonical TENSORF_<SECTION>_<KEY> wins)
};

inline const std::vector<Spec>& schema() {
    static const std::vector<Spec> s = {
        {"parallel.enabled",          Type::Bool,   "true",  "master switch for parallel CPU kernels"},
        {"parallel.threads",          Type::Int,    "0",     "worker threads; 0 = let the backend decide (OMP_NUM_THREADS is honoured then, else all cores)", 0, 1024, "", "ParallelConfig::set_num_threads, OMP_NUM_THREADS"},
        {"parallel.min_parallel_size",Type::Int,    "16384", "element-wise ops below this many elements stay serial", 1, 1e12},
        {"gemm.mode",                 Type::String, "auto",  "auto | blas | tiled-blas | tiled  (auto: OpenBLAS alone when real, tiled otherwise)", 0, 0, "auto|blas|tiled-blas|tiled"},
        {"gemm.min_flops",            Type::Int,    "4194304","2*M*N*K below this stays on the serial/BLAS path", 1, 1e15},
        {"gemm.tile_m",               Type::Int,    "64",    "tile rows of C per task", 8, 4096},
        {"gemm.tile_n",               Type::Int,    "256",   "tile columns of C per task", 32, 65536},
        {"blas.threads",              Type::Int,    "0",     "OpenBLAS threads (global); 0 = leave the library default / OPENBLAS_NUM_THREADS", 0, 1024, "", "OPENBLAS_NUM_THREADS"},
        {"profiler.total_budget_s",   Type::Double, "60",    "whole profile", 5, 3600},
        {"profiler.capability_budget_s",Type::Double,"20",   "capability stage", 1, 3600},
        {"profiler.sustained",        Type::Bool,   "false", "run the sustained (throttling) probe: longest phase, needed for the thermal score"},
        {"profiler.run_probe",        Type::Bool,   "true",  "validate the workload model against real ops"},
        {"profiler.probe_budget_s",   Type::Double, "25",    "validation stage", 1, 3600},
        {"profiler.parallel_scaling", Type::Bool,   "true",  "measure tiled-GEMM scaling per thread count"},
        {"profiler.scaling_budget_s", Type::Double, "8",     "scaling stage", 1, 3600},
        {"profiler.measure_memory",   Type::Bool,   "true",  "tensor accounting stage (needs the allocation hook)"},
        {"profiler.scratch_dir",      Type::String, "",      "writable directory for the storage probe; empty = skip it"},
        {"score.min_battery_pct",     Type::Double, "30",    "eligibility gate: minimum battery when not charging", 0, 100},
        {"score.max_psi",             Type::Double, "10",    "eligibility gate: max memory stall %", 0, 100},
        {"score.require_charging",    Type::Bool,   "true",  "eligibility gate: device must be charging"},
        {"score.require_unmetered",   Type::Bool,   "true",  "eligibility gate: network must be unmetered"},
        {"collector.url",             Type::String, "http://127.0.0.1:8088", "server the clients / APK talk to"},
        {"collector.bind",            Type::String, "127.0.0.1", "collector listen address (non-loopback requires TENSORF_COLLECTOR_TOKEN)"},
        {"collector.port",            Type::Int,    "8088",  "collector port", 1, 65535},
        {"collector.db",              Type::String, "profiles.sqlite", "collector database file"},

        // ---- parallel / gemm / blas: legacy notes -----------------------------------------------------------------
        // ---- thermal guard (profilers): replaces TENSORF_MAX_TEMP_C & co and the --max-temp flags -------------------
        {.key="thermal.guard",         .type=Type::Bool,   .def="true", .doc="stop profiling runs when a temperature limit is reached; false disables every limit",
         .legacy="TENSORF_THERMAL_GUARD=off", .env_alias="TENSORF_THERMAL_GUARD"},
        {.key="thermal.max_cpu_c",     .type=Type::Double, .def=TENSORF_THERMAL_DEF_CPU_STR,   .doc="stop when the hottest CPU-like sensor reaches this (deg C)", .lo=20, .hi=120,
         .legacy="TENSORF_MAX_TEMP_C, --max-temp=", .env_alias="TENSORF_MAX_TEMP_C"},
        {.key="thermal.max_battery_c", .type=Type::Double, .def="60",   .doc="stop when the battery reaches this while discharging (deg C)", .lo=20, .hi=120,
         .legacy="TENSORF_MAX_BATTERY_TEMP_C, --max-battery-temp=", .env_alias="TENSORF_MAX_BATTERY_TEMP_C"},
        {.key="thermal.max_rise_c",    .type=Type::Double, .def=TENSORF_THERMAL_DEF_RISE_STR,   .doc="stop when the hottest sensor rose this much since the start of the run (deg C)", .lo=1, .hi=100,
         .legacy="TENSORF_MAX_RISE_C, --max-rise=", .env_alias="TENSORF_MAX_RISE_C"},
        // ---- gateway (the token is a secret: TENSORF_GATEWAY_TOKEN, environment only) ------------------------------
        {.key="gateway.port",          .type=Type::Int,    .def="8080", .doc="gateway listen port", .lo=1, .hi=65535, .legacy="TENSORF_GATEWAY_PORT, --port, make PORT="},
        {.key="gateway.bind",          .type=Type::String, .def="127.0.0.1", .doc="gateway listen address (non-loopback requires TENSORF_GATEWAY_TOKEN)", .legacy="TENSORF_GATEWAY_BIND, --bind"},
        {.key="gateway.origin",        .type=Type::String, .def="",     .doc="allowed browser origin (CORS); empty = none", .legacy="TENSORF_GATEWAY_ORIGIN"},
        {.key="gateway.bin_dir",       .type=Type::String, .def="",     .doc="directory of the binaries the gateway may launch; empty = built-in default", .legacy="TENSORF_BIN_DIR, --bin-dir", .env_alias="TENSORF_BIN_DIR"},
        // ---- build (compile time: read by make / cmake through tf_config, NOT by a running program) ----------------
        {.key="build.blas",            .type=Type::String, .def="auto", .doc="auto | openblas | shim | none", .choices="auto|openblas|shim|none", .legacy="make BLAS=, -DTENSORF_BLAS="},
        {.key="build.openblas_root",   .type=Type::String, .def="",     .doc="existing OpenBLAS install (include/ + lib/); empty = system / build from source on Android", .legacy="OPENBLAS_ROOT=, -DTENSORF_OPENBLAS_ROOT="},
        {.key="build.parallel_backend",.type=Type::String, .def="auto", .doc="auto | openmp | std-threads | serial", .choices="auto|openmp|std-threads|serial",
         .legacy="make OPENMP=0|1, -DTENSORF_ENABLE_OPENMP, -DTENSORF_USE_OPENMP, -DTENSORF_NO_THREADS"},
        {.key="build.arch",            .type=Type::String, .def="native", .doc="-march value for HOST builds; empty = portable binary (Android ignores it)", .legacy="make ARCH="},
        {.key="build.opt_level",       .type=Type::Int,    .def="3",    .doc="-O level", .lo=0, .hi=3, .legacy="make OPT=, CMAKE_CXX_FLAGS_RELEASE"},
        {.key="build.math",            .type=Type::String, .def="safe", .doc="safe: -fno-math-errno -fno-trapping-math | strict: no math flags | fast: -ffast-math. 'fast' lets the compiler assume no NaN/Inf: it breaks isnan/isinf/hasNaN, the fp8/fp16 codecs and the profiler JSON, so do not use it for tests or profilers",
         .choices="safe|strict|fast", .legacy="make FAST=1, -ffast-math"},
        {.key="build.debug",           .type=Type::Bool,   .def="false",.doc="-O0 -g3 with AddressSanitizer + UBSan", .legacy="make DEBUG=1, CMAKE_BUILD_TYPE=Debug"},
        {.key="build.sanitize",        .type=Type::String, .def="none", .doc="none | asan-ubsan | tsan (debug=true implies asan-ubsan)", .choices="none|asan-ubsan|tsan", .legacy="-fsanitize=..."},
        {.key="build.cxx_std",         .type=Type::Int,    .def="20",   .doc="C++ standard (the code needs 20 or newer)", .lo=20, .hi=26, .legacy="-std=c++20"},
        {.key="build.fast_exp",        .type=Type::Bool,   .def="false",.doc="float exp via a vectorised polynomial (~5-8x faster, tiny error)", .legacy="-DTENSORF_FAST_EXP"},
        {.key="build.ieee_division",   .type=Type::Bool,   .def="false",.doc="vector division by zero follows IEEE (inf/NaN) instead of throwing", .legacy="-DMATRIX_IEEE_DIVISION"},
        {.key="build.no_vector_operators",.type=Type::Bool,.def="false",.doc="do not define global operators on std::vector", .legacy="-DMATRIX_NO_VECTOR_OPERATORS"},
        {.key="build.openblas_concurrent_safe",.type=Type::Bool,.def="false",.doc="your OpenBLAS is built for concurrent callers (USE_OPENMP=1 or USE_LOCKING=1): allows gemm.mode=tiled-blas", .legacy="-DTENSORF_OPENBLAS_CONCURRENT_SAFE"},
        {.key="build.metis_root",      .type=Type::String, .def="/usr", .doc="METIS install (include/metis.h, lib/libmetis)", .legacy="make METIS_ROOT="},
        {.key="build.scotch_inc",      .type=Type::String, .def="/usr/include/scotch", .doc="Scotch include dir", .legacy="make SCOTCH_INC="},
        {.key="build.kaminpar_root",   .type=Type::String, .def="",     .doc="KaMinPar source tree; empty = not used", .legacy="make KAMINPAR_ROOT="},
        {.key="build.kaminpar_build",  .type=Type::String, .def="",     .doc="KaMinPar build dir; empty = <kaminpar_root>/build", .legacy="make KMP_BUILD="},
        {.key="build.extra_cxxflags",  .type=Type::String, .def="",     .doc="anything else for the compiler, verbatim (escape hatch)", .legacy="make CXXFLAGS+=..."},
        {.key="build.extra_ldflags",   .type=Type::String, .def="",     .doc="anything else for the linker, verbatim (escape hatch)", .legacy="make LDFLAGS+=..."},
        // ---- android (scripts/run_android.sh and the CMake cross build) -------------------------------------------
        {.key="android.abi",           .type=Type::String, .def="arm64-v8a", .doc="target ABI", .choices="arm64-v8a|armeabi-v7a|x86_64", .legacy="ABI=, -DANDROID_ABI="},
        {.key="android.api_level",     .type=Type::Int,    .def="24",   .doc="minimum Android API level", .lo=21, .hi=40, .legacy="API=, -DANDROID_PLATFORM="},
        {.key="android.ndk_home",      .type=Type::String, .def="",     .doc="NDK folder; empty = $ANDROID_NDK_HOME, else ~/Android/Sdk/ndk/29.0.14206865", .legacy="ANDROID_NDK_HOME="},
        {.key="android.remote_dir",    .type=Type::String, .def="/data/local/tmp/tensorf", .doc="where run_android.sh pushes binaries on the device", .legacy="REMOTE= (hard-coded)"},
        {.key="android.openblas_version",.type=Type::String,.def="0.3.30",.doc="OpenBLAS version built for Android", .legacy="-DTENSORF_OPENBLAS_VERSION="},
        {.key="android.openblas_target",.type=Type::String,.def="",     .doc="OpenBLAS TARGET (e.g. CORTEXA76); empty = per-ABI default", .legacy="-DTENSORF_OPENBLAS_TARGET="},
        {.key="android.openblas_dynamic_arch",.type=Type::Bool,.def="false",.doc="pick OpenBLAS kernels per CPU at run time (bigger, slower to build)", .legacy="-DTENSORF_OPENBLAS_DYNAMIC_ARCH="},
        {.key="android.openblas_threads",.type=Type::Bool, .def="true", .doc="multithreaded OpenBLAS", .legacy="-DTENSORF_OPENBLAS_THREADS="},
        {.key="android.openblas_max_threads",.type=Type::Int,.def="8",  .doc="max BLAS threads compiled in", .lo=1, .hi=64, .legacy="-DTENSORF_OPENBLAS_NUM_THREADS="},
    };
    return s;
}

namespace detail {
inline std::string trim(const std::string& s) {
    size_t a = 0, b = s.size();
    while (a < b && std::isspace((unsigned char)s[a])) ++a;
    while (b > a && std::isspace((unsigned char)s[b - 1])) --b;
    return s.substr(a, b - a);
}
inline std::string upper(std::string s) { for (auto& c : s) c = (char)std::toupper((unsigned char)c); return s; }
inline std::string env_name(const std::string& key) {
    std::string n = "TENSORF_" + upper(key); for (auto& c : n) if (c == '.') c = '_'; return n;
}
inline size_t edit_distance(const std::string& a, const std::string& b) {
    std::vector<size_t> prev(b.size() + 1), cur(b.size() + 1);
    for (size_t j = 0; j <= b.size(); ++j) prev[j] = j;
    for (size_t i = 1; i <= a.size(); ++i) {
        cur[0] = i;
        for (size_t j = 1; j <= b.size(); ++j)
            cur[j] = std::min({prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a[i - 1] == b[j - 1] ? 0 : 1)});
        std::swap(prev, cur);
    }
    return prev[b.size()];
}
inline const Spec* find_spec(const std::string& key) {
    for (const auto& s : schema()) if (key == s.key) return &s;
    return nullptr;
}
inline std::string suggest(const std::string& key) {
    const Spec* best = nullptr; size_t bd = 99;
    for (const auto& s : schema()) { size_t d = edit_distance(key, s.key); if (d < bd) { bd = d; best = &s; } }
    return (best && bd <= 3) ? std::string(" (did you mean '") + best->key + "'?)" : "";
}
inline bool is_secret_name(const std::string& key) {
    std::string k = key; for (auto& c : k) c = (char)std::tolower((unsigned char)c);
    for (const char* w : {"token", "salt", "secret", "password", "passwd", "apikey", "api_key"}) if (k.find(w) != std::string::npos) return true;
    return false;
}
}  // namespace detail

class Config {
public:
    Config() { for (const auto& s : schema()) values_[s.key] = {s.def, "default"}; }

    // ---- typed access (values were validated when set) ----------------------------------------------------------
    bool b(const std::string& k) const { return raw(k) == "true"; }
    long long i(const std::string& k) const { return std::stoll(raw(k)); }
    double d(const std::string& k) const { return std::stod(raw(k)); }
    const std::string& s(const std::string& k) const { return raw(k); }
    const std::string& source(const std::string& k) const { return entry(k).second; }

    // ---- layers -------------------------------------------------------------------------------------------------
    void load_file(const std::string& path) {
        std::ifstream f(path);
        if (!f) throw ConfigError("cannot open config file '" + path + "'");
        std::string line, section; int ln = 0;
        while (std::getline(f, line)) {
            ++ln;
            const std::string where = path + ":" + std::to_string(ln);
            std::string t = detail::trim(strip_comment(line));
            if (t.empty()) continue;
            if (t[0] == '[') {
                if (t.size() < 3 || t.back() != ']' || t[1] == '[') throw ConfigError(where + ": unsupported or malformed table header '" + t + "'");
                section = detail::trim(t.substr(1, t.size() - 2));
                if (section.empty() || section.find('.') != std::string::npos || section.find(' ') != std::string::npos)
                    throw ConfigError(where + ": section names are single words (got '" + section + "')");
                continue;
            }
            size_t eq = t.find('=');
            if (eq == std::string::npos) throw ConfigError(where + ": expected key = value");
            std::string key = detail::trim(t.substr(0, eq)), val = detail::trim(t.substr(eq + 1));
            if (key.empty()) throw ConfigError(where + ": empty key");
            const std::string full = section.empty() ? key : section + "." + key;
            if (detail::is_secret_name(full))
                throw ConfigError(where + ": '" + full + "' looks like a secret; secrets are read from the environment only (" + detail::env_name(full) + ")");
            set_typed(full, parse_toml_value(val, where), where);
        }
    }
    void load_env() {
        for (const auto& sp : schema()) {
            const std::string n = detail::env_name(sp.key);
            if (const char* v = std::getenv(n.c_str())) set_text(sp.key, v, "env:" + n);
            else if (sp.env_alias[0]) if (const char* a = std::getenv(sp.env_alias)) set_text(sp.key, a, std::string("env:") + sp.env_alias);
        }
    }
    void set_cli(const std::string& key, const std::string& value) { set_text(key, value, "cli"); }
    // A program's own defaults (e.g. the phone app wants longer profiling budgets than the generic default). Applied
    // first, so files, environment and the command line still override it. Source shows as "preset:<name>".
    void preset(const std::string& name, const std::vector<std::pair<std::string, std::string>>& kv) {
        for (const auto& e : kv) set_text(e.first, e.second, "preset:" + name);
    }

    // Loads the standard layers. `argv` entries that belong to the config system are consumed (argc is updated);
    // everything else is left for the program. Returns true if --print-config / --help-config was handled (caller exits).
    bool load_standard(int& argc, char** argv, bool print_and_report = true) {
        std::vector<std::string> files, sets; bool print = false, help = false;
        std::vector<char*> kept; if (argc > 0) kept.push_back(argv[0]);
        for (int a = 1; a < argc; ++a) {
            const std::string x = argv[a];
            auto next = [&](const std::string& flag) -> std::string {
                if (a + 1 >= argc) throw ConfigError(flag + " needs a value");
                return argv[++a]; };
            if (x == "--config") files.push_back(next(x));
            else if (x.rfind("--config=", 0) == 0) files.push_back(x.substr(9));
            else if (x == "--set") sets.push_back(next(x));
            else if (x == "--print-config") print = true;
            else if (x == "--help-config") help = true;
            else if (x.rfind("--", 0) == 0 && detail::find_spec(x.substr(2, x.find('=') == std::string::npos ? std::string::npos : x.find('=') - 2))) {
                const size_t eq = x.find('=');                       // --section.key=value  |  --section.key value
                sets.push_back(eq == std::string::npos ? x.substr(2) + "=" + next(x) : x.substr(2));
            } else if (x.rfind("--", 0) == 0 && looks_like_config_key(x)) {   // --parallel.thraeds=3: a typo, not a program flag
                std::string k = x.substr(2, x.find('=') == std::string::npos ? std::string::npos : x.find('=') - 2);
                throw ConfigError("cli: unknown key '" + k + "'" + detail::suggest(k));
            } else kept.push_back(argv[a]);                          // not ours: leave it for the program
        }
        for (size_t k = 0; k < kept.size(); ++k) argv[k] = kept[k];  // compact argv in place
        argc = (int)kept.size();
        for (const std::string& p : default_files()) { std::ifstream t(p); if (t) load_file(p); }
        if (const char* e = std::getenv("TENSORF_CONFIG")) load_file(e);
        for (const auto& f : files) load_file(f);
        load_env();
        for (const auto& kv : sets) {
            size_t eq = kv.find('=');
            if (eq == std::string::npos) throw ConfigError("--set expects key=value (got '" + kv + "')");
            set_cli(detail::trim(kv.substr(0, eq)), kv.substr(eq + 1));
        }
        if (help && print_and_report) { std::fputs(help_text().c_str(), stdout); return true; }
        if (print && print_and_report) { std::fputs(dump(true).c_str(), stdout); return true; }
        return false;
    }

    // ---- inspection ---------------------------------------------------------------------------------------------
    std::string dump(bool with_sources = true) const {
        std::ostringstream o; std::string sec;
        for (const auto& sp : schema()) {
            std::string k = sp.key; size_t dot = k.find('.');
            if (k.substr(0, dot) != sec) { sec = k.substr(0, dot); o << (o.tellp() > 0 ? "\n" : "") << "[" << sec << "]\n"; }
            const auto& e = entry(k);
            o << k.substr(dot + 1) << " = " << (sp.type == Type::String ? "\"" + e.first + "\"" : e.first);
            if (with_sources) o << "    # " << e.second;
            o << "\n";
        }
        return o.str();
    }
    static std::string help_text() {
        std::ostringstream o; o << "TensorF configuration (file: tensorf.toml; env: TENSORF_<SECTION>_<KEY>; cli: --section.key=value)\n\n";
        for (const auto& sp : schema()) {
            const char* ty = sp.type == Type::Bool ? "bool" : sp.type == Type::Int ? "int" : sp.type == Type::Double ? "float" : "string";
            o << "  " << sp.key << "  (" << ty << ", default " << (sp.def[0] ? sp.def : "\"\"") << ")  " << sp.doc << "\n";
            if (sp.legacy[0]) o << "      replaces: " << sp.legacy << "\n";
        }
        return o.str();
    }
    static std::vector<std::string> default_files() {
        std::vector<std::string> f;
        if (const char* x = std::getenv("XDG_CONFIG_HOME")) f.push_back(std::string(x) + "/tensorf/tensorf.toml");
        else if (const char* h = std::getenv("HOME")) f.push_back(std::string(h) + "/.config/tensorf/tensorf.toml");
        f.push_back("tensorf.toml");
        return f;
    }

private:
    static bool looks_like_config_key(const std::string& x) {   // "--<known section>.<anything>"
        std::string n = x.substr(2, x.find('=') == std::string::npos ? std::string::npos : x.find('=') - 2);
        size_t dot = n.find('.'); if (dot == std::string::npos) return false;
        const std::string sec = n.substr(0, dot) + ".";
        for (const auto& sp : schema()) if (std::string(sp.key).rfind(sec, 0) == 0) return true;
        return false;
    }
    std::map<std::string, std::pair<std::string, std::string>> values_;    // key -> (canonical text, source)
    struct TomlVal { Type kind; std::string text; };

    const std::pair<std::string, std::string>& entry(const std::string& k) const {
        auto it = values_.find(k); if (it == values_.end()) throw ConfigError("unknown key '" + k + "'" + detail::suggest(k));
        return it->second;
    }
    const std::string& raw(const std::string& k) const { return entry(k).first; }

    static std::string strip_comment(const std::string& l) {
        bool q = false;
        for (size_t k = 0; k < l.size(); ++k) {
            if (l[k] == '\\' && q) { ++k; continue; }
            if (l[k] == '"') q = !q;
            else if (l[k] == '#' && !q) return l.substr(0, k);
        }
        return l;
    }
    static TomlVal parse_toml_value(const std::string& v, const std::string& where) {
        if (v.empty()) throw ConfigError(where + ": missing value");
        if (v[0] == '"') {
            std::string out; size_t k = 1;
            for (; k < v.size(); ++k) {
                if (v[k] == '\\' && k + 1 < v.size()) { char c = v[++k]; out += c == 'n' ? '\n' : c == 't' ? '\t' : c; }
                else if (v[k] == '"') break;
                else out += v[k];
            }
            if (k >= v.size()) throw ConfigError(where + ": unterminated string");
            if (!detail::trim(v.substr(k + 1)).empty()) throw ConfigError(where + ": trailing characters after string");
            return {Type::String, out};
        }
        if (v == "true" || v == "false") return {Type::Bool, v};
        if (v[0] == '[' || v[0] == '{') throw ConfigError(where + ": arrays and inline tables are not supported");
        std::string n; for (char c : v) if (c != '_') n += c;
        try {
            size_t pos = 0; long long iv = std::stoll(n, &pos);
            if (pos == n.size()) return {Type::Int, std::to_string(iv)};
        } catch (...) {}
        try {
            size_t pos = 0; double dv = std::stod(n, &pos);
            if (pos == n.size() && std::isfinite(dv)) { std::ostringstream o; o << dv; return {Type::Double, o.str()}; }
        } catch (...) {}
        throw ConfigError(where + ": cannot parse value '" + v + "' (strings must be quoted)");
    }

    void set_typed(const std::string& key, const TomlVal& v, const std::string& where) {
        const Spec* sp = detail::find_spec(key);
        if (!sp) throw ConfigError(where + ": unknown key '" + key + "'" + detail::suggest(key));
        const bool ok = v.kind == sp->type || (sp->type == Type::Double && v.kind == Type::Int);
        if (!ok) throw ConfigError(where + ": '" + key + "' must be " + type_name(sp->type));
        store(*sp, v.text, where);
    }
    void set_text(const std::string& key, const std::string& text, const std::string& source) {
        const Spec* sp = detail::find_spec(key);
        if (!sp) throw ConfigError(source + ": unknown key '" + key + "'" + detail::suggest(key));
        std::string t = detail::trim(text), canon = t;
        switch (sp->type) {
            case Type::Bool: {
                std::string l; for (char c : t) l += (char)std::tolower((unsigned char)c);
                if (l == "true" || l == "1" || l == "yes" || l == "on") canon = "true";
                else if (l == "false" || l == "0" || l == "no" || l == "off") canon = "false";
                else throw ConfigError(source + ": '" + key + "' must be a boolean (true/false), got '" + t + "'");
                break; }
            case Type::Int: try { size_t p = 0; canon = std::to_string(std::stoll(t, &p)); if (p != t.size()) throw 1; } catch (...) { throw ConfigError(source + ": '" + key + "' must be an integer, got '" + t + "'"); } break;
            case Type::Double: try { size_t p = 0; double dv = std::stod(t, &p); if (p != t.size() || !std::isfinite(dv)) throw 1; std::ostringstream o; o << dv; canon = o.str(); } catch (...) { throw ConfigError(source + ": '" + key + "' must be a number, got '" + t + "'"); } break;
            case Type::String: canon = text; break;
        }
        store(*sp, canon, source);
    }
    static const char* type_name(Type t) { return t == Type::Bool ? "a boolean" : t == Type::Int ? "an integer" : t == Type::Double ? "a number" : "a quoted string"; }
    void store(const Spec& sp, const std::string& canon, const std::string& where) {
        if (sp.type == Type::Int || sp.type == Type::Double) {
            const double v = std::stod(canon);
            if (v < sp.lo || v > sp.hi) throw ConfigError(where + ": '" + sp.key + "' = " + canon + " is outside [" + std::to_string((long long)sp.lo) + ", " + std::to_string((long long)sp.hi) + "]");
        }
        if (sp.choices[0]) {
            std::string c = std::string("|") + sp.choices + "|";
            if (c.find("|" + canon + "|") == std::string::npos) throw ConfigError(where + ": '" + sp.key + "' must be one of " + sp.choices + ", got '" + canon + "'");
        }
        values_[sp.key] = {canon, where};
    }
};

}  // namespace tensorf::config
