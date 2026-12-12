# Native AArch64 Linux or binutils cross tools on an x86-64 host.
ifneq ($(shell uname -m),aarch64)
CROSS_COMPILE ?= aarch64-linux-gnu-
RUNNER ?= qemu-aarch64 -cpu cortex-a72
endif
SHARED := ../../shared/arm64
OBJECTS := main transformer attention syscalls math matmul
.PHONY: all test smoke
all: build/asm-llm

build:
	mkdir -p $@

vpath %.S $(SHARED)
build/%.o: %.S constants.inc | build
	$(CROSS_COMPILE)as -march=armv8-a --fatal-warnings -o $@ $<

build/asm-llm: $(OBJECTS:%=build/%.o)
	$(CROSS_COMPILE)ld -static -z noexecstack -o $@ $^

test: build/asm-llm
	cd ../.. && python3 01-qwen3-inference/arm64/test_parity.py $(RUNNER) 01-qwen3-inference/arm64/$<

smoke: build/asm-llm
	cd ../.. && python3 01-qwen3-inference/arm64/test_parity.py --smoke $(RUNNER) 01-qwen3-inference/arm64/$<
