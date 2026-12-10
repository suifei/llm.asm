#!/bin/sh
# QEMU CPU: selectable via QEMU_CPU env (default cortex-a72 =Pi 4 / ARMv8.0 baseline).
#   ISA=v82/v86/v88 (DotProd/I8MM/SVE): set QEMU_CPU=cortex-a76 (v82) or cortex-a710/neoverse-n2 (v86+).
QEMU_CPU=${QEMU_CPU:-cortex-a72}
exec qemu-aarch64 -cpu "$QEMU_CPU" "$(dirname "$0")/../test_math-a64"
