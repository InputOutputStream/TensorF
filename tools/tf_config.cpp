// tf_config: reads tensorf.toml + TENSORF_* + flags (same layers as every program) and prints them for build systems.
//   tf_config --emit make|cmake|shell|toml|markdown [--config FILE] [--section.key=value ...]
//   tf_config --get section.key       tf_config --print-config
// Built from the same Config.hpp as the runtime, so build and run time can never disagree about names or types.
#include <cstdio>
#include <cstring>
#include "tools/ConfigEmit.hpp"
using namespace tensorf::config;
int main(int argc, char** argv) {
    std::string emit, get;
    std::vector<char*> rest{argv[0]};
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--emit") && i + 1 < argc) emit = argv[++i];
        else if (!std::strcmp(argv[i], "--get") && i + 1 < argc) get = argv[++i];
        else rest.push_back(argv[i]);
    }
    int rc = (int)rest.size();
    try {
        Config c;
        if (c.load_standard(rc, rest.data())) return 0;       // --print-config / --help-config
        if (!get.empty()) { std::puts(c.s(get).c_str()); return 0; }
        if (emit == "make") std::fputs(emit_make(c).c_str(), stdout);
        else if (emit == "cmake") std::fputs(emit_cmake(c).c_str(), stdout);
        else if (emit == "shell") std::fputs(emit_shell(c).c_str(), stdout);
        else if (emit == "toml") std::fputs(emit_toml_example().c_str(), stdout);
        else if (emit == "markdown") std::fputs(emit_markdown().c_str(), stdout);
        else { std::fputs("usage: tf_config --emit make|cmake|shell|toml|markdown | --get key | --print-config\n", stderr); return 2; }
    } catch (const ConfigError& e) { std::fprintf(stderr, "config error: %s\n", e.what()); return 2; }
    return 0;
}
