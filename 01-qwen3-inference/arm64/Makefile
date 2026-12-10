# Phase 1 arm64 port — Linux userland engine. Sources: shared/arm64/ (core)
# + main.S, test_math.S here. Toolchain + ISA variants: shared/arm64/Makefile.defs.

include ../../shared/arm64/Makefile.defs

CORE := syscalls math matmul threads tokenizer transformer cpucheck
OBJS := $(addsuffix .o,$(CORE))

.PHONY: all test clean
all: asm-llm-a64 test_math-a64

%.o: $(ARM64_SHARED)%.S $(ARM64_SHARED)constants.inc
	$(AS) $(ASFLAGS) $< -o $@

main.o: main.S $(ARM64_SHARED)constants.inc
	$(AS) $(ASFLAGS) $< -o $@

test_math.o: test_math.S $(ARM64_SHARED)constants.inc
	$(AS) $(ASFLAGS) $< -o $@

asm-llm-a64: main.o $(OBJS)
	$(LD) -o $@ $^

test_math-a64: test_math.o $(OBJS)
	$(LD) -o $@ $^

test: test_math-a64
	QEMU_CPU=$(QEMU_CPU) python3 ../../scripts/test_math.py tests/run-a64.sh

clean:
	rm -f *.o asm-llm-a64 test_math-a64
