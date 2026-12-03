# ══════════════════════════════════════════════════════════════════════════════
#  TensorF — Master Makefile
#  Structure attendue:
#    ./ (racine)           ← CPP sources + ce Makefile
#    ./include/            ← tous les headers
#    ./bin/                ← executables produits (créé automatiquement)
# ══════════════════════════════════════════════════════════════════════════════

CXX   := g++

# ── Configuration ────────────────────────────────────────────────────────────────────────────────────────────────
# Build settings come from ONE place: tensorf.toml [build] (+ TENSORF_BUILD_* env, + TF_ARGS="--build.math=strict").
# `tf_config` (tools/tf_config.cpp, same parser as the runtime) writes bin/tensorf_config.mk with "VAR ?= value" lines, so
# the old knobs still win:  make BLAS=shim | ARCH= | FAST=1 | DEBUG=1 | OPENMP=0 ...   See docs/CONFIG.md, `make config`.
TF_TOOL := ./bin/tf_config
TF_BUILT := $(shell mkdir -p bin; if [ ! -x $(TF_TOOL) ] || [ include/tools/Config.hpp -nt $(TF_TOOL) ] || [ include/tools/ConfigEmit.hpp -nt $(TF_TOOL) ] || [ tools/tf_config.cpp -nt $(TF_TOOL) ]; then $(CXX) -std=c++20 -O1 -Iinclude tools/tf_config.cpp -o $(TF_TOOL) 2>&1 || echo FAILED; fi)
ifneq ($(findstring FAILED,$(TF_BUILT)),)
    $(warning tf_config could not be built: using the built-in defaults, tensorf.toml is ignored)
else
    TF_RC := $(shell $(TF_TOOL) --emit make $(TF_ARGS) > bin/tensorf_config.mk; echo $$?)
    ifneq ($(TF_RC),0)
        $(error invalid configuration (tensorf.toml, TENSORF_* or TF_ARGS), see the message above; `make help-config` lists the keys)
    endif
    include bin/tensorf_config.mk
endif

comma := ,
CXX_STD ?= 20
STD   := -std=c++$(CXX_STD)
# ARCH: -march value. native = fastest on THIS machine (binaries will not run on older CPUs). ARCH= (empty) = portable build.
# Cross-compiling for Android? Use the NDK toolchain (CXX=aarch64-linux-android24-clang++ ARCH=) rather than this g++.
ARCH  ?= native
# MATH=safe   -fno-math-errno -fno-trapping-math (default)      MATH=strict  no math flags
# MATH=fast   adds -ffast-math (FAST=1 is the old spelling). Do NOT use it for the tests or the profilers: it lets the
# compiler assume no NaN/Inf, so std::isnan/isinf/isfinite, Matrix::hasNaN, the fp8/fp16 codecs and the profiler JSON
# (NaN -> null) silently break.
FAST  ?= 0
MATH  ?= safe
OPT_LEVEL ?= 3
ifeq ($(FAST),1)
    MATH := fast
endif
ifeq ($(MATH),fast)
    $(warning MATH=fast: -ffast-math assumes no NaN/Inf; tests and profilers can silently misbehave)
endif
MATH_FLAGS := $(if $(filter safe,$(MATH)),-fno-math-errno -fno-trapping-math)$(if $(filter fast,$(MATH)),-ffast-math)
OPT   := -O$(OPT_LEVEL) $(if $(ARCH),-march=$(ARCH)) $(MATH_FLAGS)
WARN  := -Wall -Wextra -Wno-unused-parameter
DEBUG ?= 0
SANITIZE ?= none

SAN := $(SANITIZE)
ifeq ($(DEBUG),1)
    OPT := -O0 -g3
    ifeq ($(SAN),none)
        SAN := asan-ubsan
    endif
endif
SAN_FLAG := $(if $(filter asan-ubsan,$(SAN)),-fsanitize=address$(comma)undefined)$(if $(filter tsan,$(SAN)),-fsanitize=thread)
LSAN := $(SAN_FLAG)
OPT += $(SAN_FLAG)

ROOT := .
BIN  := $(ROOT)/bin

# ── Include paths ─────────────────────────────────────────────────────────────

INC := \
    -I$(ROOT) \
    -I$(ROOT)/include \
    -I$(ROOT)/include/core \
    -I$(ROOT)/include/nn \
    -I$(ROOT)/include/data \
    -I$(ROOT)/include/net \
    -I$(ROOT)/include/profiler \
    -I$(ROOT)/include/parallel \
    -I$(ROOT)/include/tools

# ── Librairies système ────────────────────────────────────────────────────────
LIBS     := -lpthread

# ── BLAS ─────────────────────────────────────────────────────────────────────
#   make BLAS=auto       (défaut) OpenBLAS si trouvé, sinon le shim portable
#   make BLAS=openblas   OpenBLAS obligatoire (erreur s'il est absent)
#   make BLAS=shim       boucles portables de include/tools/cblas_shim.h (lent, aucune lib)
#   make BLAS=none       Matrix sans BLAS (boucles internes)
#   OPENBLAS_ROOT=/opt/OpenBLAS   OpenBLAS hors des chemins système (include/ et lib/)
# Le choix est transmis au code par -DTENSORF_USE_OPENBLAS (voir include/tools/tensorf_blas.h).
# Plus de repli sur -lblas : c'est le BLAS de référence, plus lent que le shim.
BLAS ?= auto
ifneq ($(OPENBLAS_ROOT),)
    OPENBLAS_CFLAGS := -I$(OPENBLAS_ROOT)/include
    OPENBLAS_LIBS   := -L$(OPENBLAS_ROOT)/lib -Wl,-rpath,$(OPENBLAS_ROOT)/lib -lopenblas
else
    OPENBLAS_CFLAGS := $(shell pkg-config --cflags openblas 2>/dev/null)
    OPENBLAS_LIBS   := $(shell pkg-config --libs openblas 2>/dev/null)
endif
ifeq ($(BLAS),auto)
    ifneq ($(OPENBLAS_LIBS),)
        BLAS := openblas
    else
        BLAS := shim
        $(warning OpenBLAS introuvable (pkg-config) : BLAS=shim, GEMM lent. sudo apt install libopenblas-dev)
    endif
endif
ifeq ($(BLAS),openblas)
    ifeq ($(OPENBLAS_LIBS),)
        $(error BLAS=openblas mais OpenBLAS est introuvable. sudo apt install libopenblas-dev, ou OPENBLAS_ROOT=...)
    endif
    BLAS_INC    := $(OPENBLAS_CFLAGS)
    BLAS_DEFS   := -DTENSORF_USE_OPENBLAS
    LIBS        += $(OPENBLAS_LIBS)
else ifeq ($(BLAS),none)
    BLAS_DEFS   := -DMATRIX_NO_BLAS
else ifneq ($(BLAS),shim)
    $(error BLAS doit valoir auto, openblas, shim ou none (reçu : $(BLAS)))
endif
$(info [BLAS] backend = $(BLAS))

# nlohmann/json — header-only
JSON_INC := $(shell pkg-config --cflags nlohmann_json 2>/dev/null)
INC      += $(JSON_INC)

# Optional OpenMP backend: OPENMP=1 forces it, OPENMP=0 disables it,
# OPENMP=auto enables it only when the compiler and runtime are available.
OPENMP ?= auto
ifeq ($(OPENMP),1)
    OPENMP_FLAGS := -fopenmp -DTENSORF_USE_OPENMP
else ifeq ($(OPENMP),auto)
    OPENMP_SUPPORTED := $(shell printf 'int main(){return 0;}\n' | $(CXX) -x c++ -fopenmp -o /dev/null - >/dev/null 2>&1 && echo yes)
    ifeq ($(OPENMP_SUPPORTED),yes)
        OPENMP_FLAGS := -fopenmp -DTENSORF_USE_OPENMP
    else
        $(info [PAR] OpenMP unavailable (install libgomp / libomp-dev): using the BLAS threads for GEMM and TensorF's own std::thread pool)
    endif
else ifneq ($(OPENMP),0)
    $(error OPENMP must be auto, 0 or 1)
endif

CXXFLAGS := $(STD) $(OPT) $(WARN) $(INC) $(BLAS_INC) $(BLAS_DEFS) $(OPENMP_FLAGS) $(TF_DEFS) $(TF_EXTRA_CXXFLAGS)
LDFLAGS  := $(LIBS) $(LSAN) $(OPENMP_FLAGS) $(TF_EXTRA_LDFLAGS)

$(shell mkdir -p $(BIN))

# ══════════════════════════════════════════════════════════════════════════════
.PHONY: config help-config lib install uninstall all gpt2 llama smollm transformer benchmark tests blas-check elementwise-check elementwise-bench  FORCE datasets gcn-bench \
        gateway fed-mobile fed-mobile-test run-gateway clean install-deps check-deps help

all: check-deps gpt2 smollm transformer benchmark tests gateway


# # ── GPT-GPT-2 inference ───────────────────────────────────────────────────────────
# gpt2: $(BIN)/gpt2
# $(BIN)/gpt2: examples/GPT2.cpp
# 	@echo "[CXX] $< → $@"
# 	$(CXX) $(CXXFLAGS) $< -o $@ $(LDFLAGS)

# # ── LLAMA-SmolLM2 inference ─────────────────────────────────────────────────────────
# smollm: $(BIN)/smollm
# $(BIN)/smollm: examples/SmollLLM.cpp
# 	@echo "[CXX] $< → $@"
# 	$(CXX) $(CXXFLAGS) $< -o $@ $(LDFLAGS)

# # ── Character-level Llama training ───────────────────────────────────────────
# transformer: $(BIN)/transformer
# $(BIN)/transformer: examples/transformer.cpp
# 	@echo "[CXX] $< → $@"
# 	$(CXX) $(CXXFLAGS) $< -o $@ $(LDFLAGS)

# Optional METIS (Apache-2.0) for capacity-aware partitioning on the SERVER side; the phone never needs it.
# Auto-detected (apt install libmetis-dev) or set METIS_ROOT=/path. Without it the builtin partitioner is used.
METIS_ROOT ?= /usr
ifneq ($(wildcard $(METIS_ROOT)/include/metis.h),)
FED_METIS_CXX := -DTENSORF_WITH_METIS -I$(METIS_ROOT)/include
FED_METIS_LD  := -L$(METIS_ROOT)/lib -Wl,-rpath,$(METIS_ROOT)/lib -lmetis
endif

# Optional Scotch (CeCILL-C; apt install libscotch-dev): maps onto a weighted target architecture.
SCOTCH_INC ?= /usr/include/scotch
ifneq ($(wildcard $(SCOTCH_INC)/scotch.h),)
FED_METIS_CXX += -DTENSORF_WITH_SCOTCH -I$(SCOTCH_INC)
FED_METIS_LD  += -lscotch -lscotcherr
endif
# Optional KaMinPar (MIT): set KAMINPAR_ROOT=/path/to/KaMinPar (source) after `cmake --build build --target KaMinPar` in it.
KAMINPAR_ROOT ?=
ifneq ($(KAMINPAR_ROOT),)
KMP_BUILD ?= $(KAMINPAR_ROOT)/build
FED_METIS_CXX += -DTENSORF_WITH_KAMINPAR -I$(KAMINPAR_ROOT)/include -I$(KMP_BUILD)
FED_METIS_LD  += $(shell find $(KMP_BUILD) -name 'libKaMinPar*.a' -o -name 'libkaminpar*.a' 2>/dev/null | tr '\n' ' ') -ltbb -ltbbmalloc -lnuma
endif

# Effective configuration and where each value comes from (default / file:line / env / cli); keys: `make help-config`.
config:
	@$(TF_TOOL) --print-config $(TF_ARGS)
help-config:
	@$(TF_TOOL) --help-config

# ── Mobile federated layer (model-agnostic, no BLAS needed) ───────────────────
fed-mobile: $(BIN)/fed_mobile_sim $(BIN)/fed_gcn_baseline $(BIN)/fed_task_test $(BIN)/fed_partition_bench $(BIN)/ogb2tfg
$(BIN)/fed_mobile_sim $(BIN)/fed_gcn_baseline $(BIN)/fed_task_test $(BIN)/fed_partition_bench: $(BIN)/%: tests/%.cpp $(wildcard include/net/Mobile/*.hpp include/net/Mobile/graph/*.hpp) include/net/Network/io_utils.hpp
	@mkdir -p $(BIN)
	@echo "[CXX] $< → $@"
	$(CXX) $(CXXFLAGS) $(FED_METIS_CXX) -pthread $< -o $@ $(LDFLAGS) $(FED_METIS_LD)
$(BIN)/ogb2tfg: tools/ogb2tfg.cpp include/net/Mobile/graph/TfgFormat.hpp
	@mkdir -p $(BIN)
	$(CXX) -std=c++17 -O2 -Iinclude $< -o $@

fed-mobile-test: $(BIN)/fed_mobile_sim $(BIN)/fed_task_test
	$(BIN)/fed_mobile_sim
	$(BIN)/fed_task_test

# ── Tests unitaires ───────────────────────────────────────────────────────────
tests: $(BIN)/basic_tests
$(BIN)/basic_tests: tests/basic_tests.cpp
	@echo "[CXX] $< → $@"
	$(CXX) $(CXXFLAGS) $< -o $@ $(LDFLAGS)
	@echo "[RUN] $(BIN)/basic_tests"
# 	$(BIN)/basic_tests

# ── GNN Tests ───────────────────────────────────────────────────────────

# ── gcntest  ───────────────────────────────────────────────────────────
tests: $(BIN)/gcntest
$(BIN)/gcntest: tests/gcntest.cpp
	@echo "[CXX] $< → $@"
	$(CXX) $(CXXFLAGS) $< -o $@ $(LDFLAGS)
	@echo "[RUN] $(BIN)/gcntest"
# 	$(BIN)/gcntest

# ── spmmtest  ───────────────────────────────────────────────────────────

tests: $(BIN)/spmmtest
$(BIN)/spmmtest: tests/spmmtest.cpp
	@echo "[CXX] $< → $@"
	$(CXX) $(CXXFLAGS) $< -o $@ $(LDFLAGS)
	@echo "[RUN] $(BIN)/spmmtest"
# 	$(BIN)/spmmtest

# ── coratrain  ───────────────────────────────────────────────────────────

tests: $(BIN)/coratrain
$(BIN)/coratrain: tests/coratrain.cpp
	@echo "[CXX] $< → $@"
	$(CXX) $(CXXFLAGS) $< -o $@ $(LDFLAGS)
	@echo "[RUN] $(BIN)/coratrain"
# 	$(BIN)/coratrain

# ── Datasets + GCN benchmark ───────────────────────────────────────────────
#   make datasets                          télécharge cora, citeseer, pubmed (et décompresse nell)
#   make datasets DATASETS="cora pubmed"   seulement ceux-là
#   make gcn-bench                         coratrain sur cora/citeseer/pubmed, 5 graines, résumé
#   make gcn-bench BENCH_ARGS="-p 0"       sans arrêt anticipé (voir scripts/run_gcn_benchmarks.sh)
# Citeseer et Pubmed n'existent qu'en pickles Planetoid : include/tools/planetoid2linqs.hpp les
# convertit au format LINQS lu par load_linqs (outil en ligne de commande : include/tools/planetoid2linqs.cpp).
DATASETS   ?=
BENCH_ARGS ?=

datasets: $(BIN)/planetoid2linqs
	scripts/download_datasets.sh $(DATASETS)

$(BIN)/planetoid2linqs: include/tools/planetoid2linqs.cpp include/tools/planetoid2linqs.hpp
	@echo "[CXX] $< → $@"
	$(CXX) $(STD) -O2 $(WARN) -Iinclude/data $< -o $@

gcn-bench: $(BIN)/coratrain
	scripts/run_gcn_benchmarks.sh $(BENCH_ARGS)

# ── contract  ───────────────────────────────────────────────────────────

tests: $(BIN)/contract
$(BIN)/contract: tests/contract.cpp
	@echo "[CXX] $< → $@"
	$(CXX) $(CXXFLAGS) $< -o $@ $(LDFLAGS)
	@echo "[RUN] $(BIN)/contract"
# 	$(BIN)/contract

# ── diff_ops  ───────────────────────────────────────────────────────────

tests: $(BIN)/diff_ops
$(BIN)/diff_ops: tests/diff_ops.cpp
	@echo "[CXX] $< → $@"
	$(CXX) $(CXXFLAGS) $< -o $@ $(LDFLAGS)
	@echo "[RUN] $(BIN)/diff_ops"
# 	$(BIN)/diff_ops


# ── parallel_test ───────────────────────────────────────────────────────────
tests: $(BIN)/parallel_test
$(BIN)/parallel_test: tests/parallel_test.cpp
	@echo "[CXX] $< → $@"
	$(CXX) $(CXXFLAGS) $< -o $@ $(LDFLAGS)
	@echo "[RUN] $(BIN)/parallel_test"
# 	$(BIN)/parallel_test

# ── gemm_parallel_test ───────────────────────────────────────────────────────────
tests: $(BIN)/gemm_parallel_test
$(BIN)/gemm_parallel_test: tests/gemm_parallel_test.cpp
	@echo "[CXX] $< → $@"
	$(CXX) $(CXXFLAGS) $< -o $@ $(LDFLAGS)
	@echo "[RUN] $(BIN)/gemm_parallel_test"
# 	$(BIN)/gemm_parallel_test

# ── score_card_test ───────────────────────────────────────────────────────────
tests: $(BIN)/score_card_test
$(BIN)/score_card_test: tests/score_card_test.cpp
	@echo "[CXX] $< → $@"
	$(CXX) $(CXXFLAGS) $< -o $@ $(LDFLAGS)
	@echo "[RUN] $(BIN)/score_card_test"
# 	$(BIN)/score_card_test

# ── config_test ───────────────────────────────────────────────────────────
tests: $(BIN)/config_test
$(BIN)/config_test: tests/config_test.cpp
	@echo "[CXX] $< → $@"
	$(CXX) $(CXXFLAGS) $< -o $@ $(LDFLAGS)
	@echo "[RUN] $(BIN)/config_test"
# 	$(BIN)/config_test

# ── profiler_parallel_gemm_test ───────────────────────────────────────────────────────────
tests: $(BIN)/profiler_parallel_gemm_test
$(BIN)/profiler_parallel_gemm_test: tests/profiler_parallel_gemm_test.cpp
	@echo "[CXX] $< → $@"
	$(CXX) $(CXXFLAGS) $< -o $@ $(LDFLAGS)
	@echo "[RUN] $(BIN)/profiler_parallel_gemm_test"
# 	$(BIN)/profiler_parallel_gemm_test

# ── matrix_tests  ───────────────────────────────────────────────────────────

tests: $(BIN)/matrix_tests
$(BIN)/matrix_tests: tests/matrix_tests.cpp
	@echo "[CXX] $< → $@"
	$(CXX) $(CXXFLAGS) $< -o $@ $(LDFLAGS)
	@echo "[RUN] $(BIN)/matrix_tests"
# 	$(BIN)/matrix_tests

# ── scope_test  ───────────────────────────────────────────────────────────

tests: $(BIN)/scope_test
$(BIN)/scope_test: tests/scope_test.cpp
	@echo "[CXX] $< → $@"
	$(CXX) $(CXXFLAGS) $< -o $@ $(LDFLAGS)
	@echo "[RUN] $(BIN)/scope_test"
# 	$(BIN)/scope_test

# ── support_tests  ───────────────────────────────────────────────────────────

tests: $(BIN)/support_tests
$(BIN)/support_tests: tests/support_tests.cpp
	@echo "[CXX] $< → $@"
	$(CXX) $(CXXFLAGS) $< -o $@ $(LDFLAGS)
	@echo "[RUN] $(BIN)/support_tests"
# 	$(BIN)/support_tests

# ── lowprec_tests  ───────────────────────────────────────────────────────────

tests: $(BIN)/lowprec_tests
$(BIN)/lowprec_tests: tests/lowprec_tests.cpp
	@echo "[CXX] $< → $@"
	$(CXX) $(CXXFLAGS) $< -o $@ $(LDFLAGS)
	@echo "[RUN] $(BIN)/lowprec_tests"
# 	$(BIN)/lowprec_tests

# ── backprop_test  ───────────────────────────────────────────────────────────

tests: $(BIN)/backprop_test
$(BIN)/backprop_test: tests/backprop_test.cpp
	@echo "[CXX] $< → $@"
	$(CXX) $(CXXFLAGS) $< -o $@ $(LDFLAGS)
	@echo "[RUN] $(BIN)/backprop_test"
# 	$(BIN)/backprop_test

# # ── profiler_probe_test  ───────────────────────────────────────────────────────────

tests: $(BIN)/profiler_probe_test
$(BIN)/profiler_probe_test: tests/profiler_probe_test.cpp
	@echo "[CXX] $< → $@"
	$(CXX) $(CXXFLAGS) $< -o $@ $(LDFLAGS)
	@echo "[RUN] $(BIN)/profiler_probe_test"
# 	$(BIN)/profiler_probe_test

# ── profiler_capability_test  ───────────────────────────────────────────────────────────

tests: $(BIN)/profiler_capability_test
$(BIN)/profiler_capability_test: tests/profiler_capability_test.cpp
	@echo "[CXX] $< → $@"
	$(CXX) $(CXXFLAGS) $< -o $@ $(LDFLAGS)
	@echo "[RUN] $(BIN)/profiler_capability_test"
# 	$(BIN)/profiler_capability_test

# ── profiler_workload_test  ───────────────────────────────────────────────────────────

tests: $(BIN)/profiler_workload_test
$(BIN)/profiler_workload_test: tests/profiler_workload_test.cpp
	@echo "[CXX] $< → $@"
	$(CXX) $(CXXFLAGS) $< -o $@ $(LDFLAGS)
	@echo "[RUN] $(BIN)/profiler_workload_test"
# 	$(BIN)/profiler_workload_test

# ── profiler_memory_nohook_test  ───────────────────────────────────────────────────────────

tests: $(BIN)/profiler_memory_nohook_test
$(BIN)/profiler_memory_nohook_test: tests/profiler_memory_nohook_test.cpp
	@echo "[CXX] $< → $@"
	$(CXX) $(CXXFLAGS) $< -o $@ $(LDFLAGS)
	@echo "[RUN] $(BIN)/profiler_memory_nohook_test"
# 	$(BIN)/profiler_memory_nohook_test

# ── profiler_memory_test  ───────────────────────────────────────────────────────────

tests: $(BIN)/profiler_memory_test
$(BIN)/profiler_memory_test: tests/profiler_memory_test.cpp
	@echo "[CXX] $< → $@"
	$(CXX) $(CXXFLAGS) $< -o $@ $(LDFLAGS)
	@echo "[RUN] $(BIN)/profiler_memory_test"
# 	$(BIN)/profiler_memory_test

# ── profiler_algorithm_factory_test  ───────────────────────────────────────────────────────────

tests: $(BIN)/profiler_algorithm_factory_test
$(BIN)/profiler_algorithm_factory_test: tests/profiler_algorithm_factory_test.cpp
	@echo "[CXX] $< → $@"
	$(CXX) $(CXXFLAGS) $< -o $@ $(LDFLAGS)
	@echo "[RUN] $(BIN)/profiler_algorithm_factory_test"
# 	$(BIN)/profiler_algorithm_factory_test

# ── profiler_memory_runtime_test  ───────────────────────────────────────────────────────────

tests: $(BIN)/profiler_memory_runtime_test
$(BIN)/profiler_memory_runtime_test: tests/profiler_memory_runtime_test.cpp
	@echo "[CXX] $< → $@"
	$(CXX) $(CXXFLAGS) $< -o $@ $(LDFLAGS)
	@echo "[RUN] $(BIN)/profiler_memory_runtime_test"
# 	$(BIN)/profiler_memory_runtime_test

# ── profiler_android_test  ───────────────────────────────────────────────────────────

tests: $(BIN)/profiler_android_test
$(BIN)/profiler_android_test: tests/profiler_android_test.cpp
	@echo "[CXX] $< → $@"
	$(CXX) $(CXXFLAGS) $< -o $@ $(LDFLAGS)
	@echo "[RUN] $(BIN)/profiler_android_test"
# 	$(BIN)/profiler_android_test

# ── framework_bench_test  ───────────────────────────────────────────────────────────

tests: $(BIN)/framework_bench_test
$(BIN)/framework_bench_test: tests/framework_bench_test.cpp
	@echo "[CXX] $< → $@"
	$(CXX) $(CXXFLAGS) $< -o $@ $(LDFLAGS)
	@echo "[RUN] $(BIN)/framework_bench_test"
# 	$(BIN)/framework_bench_test

# ── profiler_suite_test  ───────────────────────────────────────────────────────────

tests: $(BIN)/profiler_suite_test
$(BIN)/profiler_suite_test: tests/profiler_suite_test.cpp
	@echo "[CXX] $< → $@"
	$(CXX) $(CXXFLAGS) $< -o $@ $(LDFLAGS)
	@echo "[RUN] $(BIN)/profiler_suite_test"
# 	$(BIN)/profiler_suite_test

# ── profiler_suite_nohook_test  ───────────────────────────────────────────────────────────

tests: $(BIN)/profiler_suite_nohook_test
$(BIN)/profiler_suite_nohook_test: tests/profiler_suite_nohook_test.cpp
	@echo "[CXX] $< → $@"
	$(CXX) $(CXXFLAGS) $< -o $@ $(LDFLAGS)
	@echo "[RUN] $(BIN)/profiler_suite_nohook_test"
# 	$(BIN)/profiler_suite_nohook_test

# ── Web dashboard gateway (REST + WebSocket) ──────────────────────────────────
GATEWAY_SRC := gateway/src/main.cpp
GATEWAY_INC := -Igateway/include

gateway: $(BIN)/tensorf-gateway
$(BIN)/tensorf-gateway: $(GATEWAY_SRC) gateway/include/JobManager.hpp gateway/include/WsHub.hpp
	@echo "[CXX] $< → $@"
	$(CXX) $(CXXFLAGS) $(GATEWAY_INC) $< -o $@ $(LDFLAGS)

# Run the gateway. Override PORT / TENSORF_BIN_DIR as needed:
#   PORT=9090 make run-gateway
PORT ?= 8080
TENSORF_BIN_DIR ?= $(abspath $(BIN))

run-gateway: gateway
	TENSORF_BIN_DIR=$(TENSORF_BIN_DIR) $(BIN)/tensorf-gateway --port $(PORT)

# ── Network  ───────────────────────────────────────────────────────────

examples: gpt2 smollm transformer

# ── blas_check : prouve quel BLAS est réellement lié, vérifie les résultats, mesure les GFLOP/s ──
blas-check: $(BIN)/blas_check
	$(BIN)/blas_check $(if $(filter openblas shim none,$(BLAS)),--expect=$(BLAS))
$(BIN)/blas_check: tests/blas_check.cpp
	@echo "[CXX] $< → $@"
	$(CXX) $(CXXFLAGS) $< -o $@ $(LDFLAGS)

# ── Opérations élément par élément : équivalence bit à bit, précision de exp rapide, benchmark ─────────────
#   make elementwise-check   équivalence (anciennes références scalaires) + précision de TENSORF_FAST_EXP
#   make elementwise-bench   ns/élément des opérations Matrix/Tensor (ajouter CXXFLAGS=-DTENSORF_FAST_EXP pour comparer)
elementwise-check: $(BIN)/elementwise_equiv_test $(BIN)/fast_exp_test
	$(BIN)/elementwise_equiv_test | tail -1
	$(BIN)/fast_exp_test | tail -1
elementwise-bench: $(BIN)/elementwise_bench
	$(BIN)/elementwise_bench
$(BIN)/elementwise_equiv_test: tests/elementwise_equiv_test.cpp
	@echo "[CXX] $< → $@"
	$(CXX) $(CXXFLAGS) $< -o $@ $(LDFLAGS)
$(BIN)/fast_exp_test: tests/fast_exp_test.cpp
	@echo "[CXX] $< → $@"
	$(CXX) $(CXXFLAGS) -DTENSORF_FAST_EXP $< -o $@ $(LDFLAGS)
$(BIN)/elementwise_bench: tests/elementwise_bench.cpp
	@echo "[CXX] $< → $@"
	$(CXX) $(CXXFLAGS) $< -o $@ $(LDFLAGS)

# ── Le backend BLAS fait partie des dépendances de chaque binaire ─────────────
# Sans ça, installer OpenBLAS (ou changer BLAS=) laisserait de vieux binaires « shim » en place.
BLAS_STAMP := $(BIN)/.blas_stamp
$(BLAS_STAMP): FORCE
	@echo "$(BLAS) $(BLAS_INC) $(OPENBLAS_LIBS) $(STD) $(OPT) $(OPENMP_FLAGS) $(TF_DEFS) $(TF_EXTRA_CXXFLAGS) $(TF_EXTRA_LDFLAGS)" | cmp -s - $@ || echo "$(BLAS) $(BLAS_INC) $(OPENBLAS_LIBS) $(STD) $(OPT) $(OPENMP_FLAGS) $(TF_DEFS) $(TF_EXTRA_CXXFLAGS) $(TF_EXTRA_LDFLAGS)" > $@
FORCE:
BIN_TARGETS := gpt2 smollm transformer basic_tests gcntest spmmtest coratrain contract diff_ops \
               matrix_tests scope_test support_tests lowprec_tests backprop_test profiler_probe_test \
               profiler_capability_test profiler_workload_test \
               profiler_memory_nohook_test profiler_memory_test profiler_algorithm_factory_test profiler_memory_runtime_test profiler_android_test blas_check tensorf-gateway \
               framework_bench_test parallel_test gemm_parallel_test profiler_parallel_gemm_test score_card_test config_test profiler_suite_test profiler_suite_nohook_test elementwise_equiv_test fast_exp_test elementwise_bench
# Headers are dependencies too: the profiler is header-only, so editing it must rebuild the tests.
HEADERS := $(shell find include -name '*.hpp' -o -name '*.h' 2>/dev/null)
$(addprefix $(BIN)/,$(BIN_TARGETS)): $(BLAS_STAMP) $(HEADERS)

# ══════════════════════════════════════════════════════════════════════════════
#  Bibliothèque statique + installation :  make && sudo make install
#  Ensuite, depuis n'importe quel dossier :
#      g++ -std=c++20 prog.cpp $(pkg-config --cflags --libs tensorf) -o prog
#  (ou à la main : -I$(PREFIX)/include/tensorf ... -L$(PREFIX)/lib -ltensorf)
#  PREFIX=$HOME/.local make install   → sans sudo (ajouter PKG_CONFIG_PATH=$HOME/.local/lib/pkgconfig)
# ══════════════════════════════════════════════════════════════════════════════
# TensorF est surtout des templates en en-têtes : ils sont compilés dans VOTRE programme, avec VOS options.
# libtensorf.a contient le code non-template (src/*.cpp, plus src/tensorf_lib.cpp : version + informations
# de build) ; le fichier tensorf.pc transporte le choix BLAS (-DTENSORF_USE_OPENBLAS, -lopenblas, -lpthread),
# qui DOIT être le même dans la bibliothèque et dans le programme. Statique ≠ plus rapide pour les gabarits ;
# la vitesse vient de BLAS, de -O2 et de -march.
PREFIX   ?= /usr/local
LIBDIR   ?= $(PREFIX)/lib
INCDIR   ?= $(PREFIX)/include/tensorf
VERSION  ?= 0.1.0
LIB_SRC  := $(wildcard src/*.cpp)
LIB_OBJ  := $(patsubst src/%.cpp,$(BIN)/obj/%.o,$(LIB_SRC))
LIB      := $(BIN)/libtensorf.a
INC_DIRS := . core nn data net profiler parallel tools
DESTDIR  ?=

lib: $(LIB)
$(BIN)/obj/%.o: src/%.cpp $(HEADERS) $(BLAS_STAMP)
	@mkdir -p $(dir $@)
	@echo "[CXX] $< → $@"
	$(CXX) $(CXXFLAGS) -fPIC -DTENSORF_VERSION=\"$(VERSION)\" -DTENSORF_BLAS_NAME=\"$(BLAS)\" -c $< -o $@
$(LIB): $(LIB_OBJ)
	@echo "[AR]  $@"
	ar rcs $@ $^
$(BIN)/tensorf.pc: $(BLAS_STAMP) Makefile FORCE   # rebuilt every time: PREFIX may have changed
	@echo "prefix=$(PREFIX)"                                                  >  $@
	@echo "libdir=$(LIBDIR)"                                                  >> $@
	@echo "includedir=$(INCDIR)"                                              >> $@
	@echo ""                                                                  >> $@
	@echo "Name: tensorf"                                                     >> $@
	@echo "Description: TensorF tensor / autograd / GNN framework (BLAS=$(BLAS))" >> $@
	@echo "Version: $(VERSION)"                                               >> $@
	@echo "Cflags: $(STD) $(OPT) $(BLAS_INC) $(BLAS_DEFS) $(foreach d,$(INC_DIRS),-I\$${includedir}/$(d))" >> $@
	@echo "Libs: -L\$${libdir} -ltensorf $(LIBS)"                              >> $@

install: $(LIB) $(BIN)/tensorf.pc
	install -d $(DESTDIR)$(LIBDIR) $(DESTDIR)$(LIBDIR)/pkgconfig $(DESTDIR)$(INCDIR)
	install -m 644 $(LIB) $(DESTDIR)$(LIBDIR)/libtensorf.a
	install -m 644 $(BIN)/tensorf.pc $(DESTDIR)$(LIBDIR)/pkgconfig/tensorf.pc
	cd include && find . \( -name '*.hpp' -o -name '*.h' \) -exec install -D -m 644 {} $(DESTDIR)$(INCDIR)/{} \;
	@echo "[INSTALL] $(DESTDIR)$(PREFIX)  (BLAS=$(BLAS))"
	@echo "  use:  g++ -std=c++20 prog.cpp \$$(pkg-config --cflags --libs tensorf) -o prog"
	@test "$(PREFIX)" != /usr/local -o -z "$(DESTDIR)" || true
uninstall:
	rm -rf $(DESTDIR)$(INCDIR) $(DESTDIR)$(LIBDIR)/libtensorf.a $(DESTDIR)$(LIBDIR)/pkgconfig/tensorf.pc

# ── Nettoyage ─────────────────────────────────────────────────────────────────
clean:
	@echo "[CLEAN] $(BIN)/"
	rm -rf $(BIN)

# ══════════════════════════════════════════════════════════════════════════════
#  Installation des dépendances (Ubuntu / Debian)
# ══════════════════════════════════════════════════════════════════════════════
install-deps:
	sudo apt-get update -qq
	sudo apt-get install -y --no-install-recommends \
	    build-essential g++ cmake pkg-config \
	    libopenblas-dev nlohmann-json3-dev libxxhash-dev \
	    wget curl

check-deps:
	@echo "── Compilateur"
	@$(CXX) --version | head -1
	@echo "── nlohmann/json"
	@(pkg-config --modversion nlohmann_json 2>/dev/null && echo "  OK pkg-config") \
	 || (test -f /usr/include/nlohmann/json.hpp && echo "  OK header") \
	 || echo "  MANQUANT — sudo apt install nlohmann-json3-dev"
	@echo "── OpenBLAS (BLAS=$(BLAS))"
	@pkg-config --modversion openblas 2>/dev/null && echo "  OK" \
	 || echo "  MANQUANT — sudo apt install libopenblas-dev (sinon : shim lent)"
	@echo "── pthreads"
	
	@echo "int main(){}" | $(CXX) -x c++ - -pthread -o /dev/null && echo OK || echo MANQUANT
# ══════════════════════════════════════════════════════════════════════════════
help:
	@echo ""
	@echo "  make [all]          gpt2 + llama + smollm + transformer + benchmark"
	@echo "  make gpt2           GPT-2 inference"
	@echo "  make llama          Llama (SmolLM2) inference"
	@echo "  make smollm         SmolLM2 complet (avec dataset)"
	@echo "  make transformer    Entraînement character-level"
	@echo "  make benchmark      Profiler matériel"
	@echo "  make tests          Tests unitaires"
	@echo "  make elementwise-check   Opérations élément par élément : équivalence bit à bit + exp rapide"
	@echo "  make elementwise-bench   ns/élément des opérations Matrix/Tensor"
	@echo "  make gcntest        Test du gcn"
	@echo "  make datasets       Télécharge cora, citeseer, pubmed (DATASETS=\"cora pubmed\" pour choisir)"
	@echo "  make gcn-bench      coratrain sur cora/citeseer/pubmed, 5 graines (BENCH_ARGS=\"-p 0\" : sans arrêt anticipé)"
	@echo "  make blas-check     Quel BLAS est lié ? résultats + GFLOP/s"
	@echo "  make gateway        Web dashboard gateway (REST + WebSocket, gateway/src/main.cpp)"
	@echo "  make run-gateway    Build + lance le gateway (PORT=8080 par défaut)"
	@echo "  make clean          Supprime bin/"
	@echo "  make install-deps   Installe les libs système"
	@echo "  make check-deps     Vérifie les libs"
	@echo ""
	@echo "  DEBUG=1 make <cible>   ASan + UBSan + pas d'optimisation"
	@echo "  BLAS=auto|openblas|shim|none make <cible>   (défaut auto ; OPENBLAS_ROOT=... si hors système)"
	@echo ""