# Linux AArch64 natively, or Cortex-A72 via qemu-user on an x86 host.
ifneq ($(shell uname -m),aarch64)
CROSS_COMPILE ?= aarch64-linux-gnu-
RUNNER ?= qemu-aarch64 -cpu cortex-a72
endif

.PHONY: all test
all: build/test_math

build:
	mkdir -p $@

build/%.o: %.S | build
	$(CROSS_COMPILE)as -march=armv8-a --fatal-warnings -o $@ $<

build/test_math: build/test_math.o build/math.o build/matmul.o
	$(CROSS_COMPILE)ld -static -z noexecstack -o $@ $^

test: build/test_math
	python3 ../../scripts/test_math.py $(RUNNER) $<
	python3 test_edges.py $(RUNNER) $<
