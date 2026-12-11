# histo — exact deterministic histogram engine (C++17, zero dependencies)
CXX      ?= g++
CXXSTD   ?= -std=c++17
# No -ffast-math: IEEE comparisons and Kahan order must be exact/stable.
# -ffp-contract=off keeps the compensated arithmetic from being contracted.
OPT      ?= -O3
WARN     ?= -Wall -Wextra -Wpedantic -Wno-unused-parameter
ARCH     ?=
CXXFLAGS := $(CXXSTD) $(OPT) $(WARN) -ffp-contract=off $(ARCH) -Iinclude -pthread
LDFLAGS  := -pthread

BUILD    := build
CORE     := src/histogram.cpp
HDR      := include/histo/histogram.h

BIN_CLI  := $(BUILD)/histo
BIN_TEST := $(BUILD)/test_histo
BIN_BENCH:= $(BUILD)/bench_histo
LIB_SO   := $(BUILD)/libhisto.so

.PHONY: all lib cli test bench verify mem clean

# Default goal: build everything (no test/bench execution).
all: $(BIN_CLI) $(BIN_TEST) $(BIN_BENCH) $(LIB_SO)

$(BUILD):
	mkdir -p $(BUILD)

$(BIN_CLI): src/cli.cpp $(CORE) $(HDR) src/json_min.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) src/cli.cpp $(CORE) -o $@ $(LDFLAGS)

$(BIN_TEST): tests/test_histogram.cpp $(CORE) $(HDR) | $(BUILD)
	$(CXX) $(CXXFLAGS) tests/test_histogram.cpp $(CORE) -o $@ $(LDFLAGS)

$(BIN_BENCH): bench/bench.cpp $(CORE) $(HDR) | $(BUILD)
	$(CXX) $(CXXFLAGS) bench/bench.cpp $(CORE) -o $@ $(LDFLAGS)

$(LIB_SO): $(CORE) $(HDR) | $(BUILD)
	$(CXX) $(CXXSTD) $(OPT) $(WARN) -ffp-contract=off $(ARCH) -Iinclude -fPIC -shared $(CORE) -o $@

lib: $(LIB_SO)

cli: $(BIN_CLI)

test: $(BIN_TEST)
	./$(BIN_TEST)

bench: $(BIN_BENCH)
	./$(BIN_BENCH) $(BENCH_ARGS)

# Independent Python oracle + end-to-end differential checks (stdlib only).
verify: $(BIN_CLI) $(BIN_TEST) $(LIB_SO)
	./$(BIN_TEST)
	python3 -I tools/refcheck.py

mem: $(BIN_BENCH)
	./$(BIN_BENCH) --mem

clean:
	rm -rf $(BUILD)
