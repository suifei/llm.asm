/* cpucheck.S — runtime ISA-gate helpers (wave 3i).
 *
 * v82+ builds (ISA_DOTPROD=1 → shared/arm64/matmul.S compiles the SDOT
 * path) must not SIGILL on A72-class CPUs (RPi4 = Cortex-A72, ARMv8.0).
 * Linux exposes feature bits in the auxiliary vector at process entry:
 *   AT_HWCAP  (type 16) bit 20 = HWCAP_ASIMDDP  (FEAT_DotProd)
 *   AT_HWCAP2 (type 26) bit 13 = HWCAP2_I8MM    (FEAT_I8MM, NEON)
 * Bit positions: /usr/include/aarch64-linux-gnu/asm/hwcap.h (kernel
 * uapi), cross-checked empirically against qemu-aarch64 -cpu
 * cortex-a72/a76/a710/max auxv dumps and the native A72 (wave 3i):
 * a76=0x119ffb (bit20 Y), a72=0x8fb (N), native A72=0x887 (N),
 * a710 HWCAP2=0x673ff (bit13 Y), a76 HWCAP2=0 (N).
 *
 * cpu_check_dotprod / cpu_check_i8mm:
 *   in:  x0 = entry stack pointer (the sp value at _start, unmodified)
 *   out: w0 = 1 feature present, 0 absent (or auxv malformed)
 * Freestanding: no libc, no globals; clobbers x1-x7 only.
 *
 * msg_nodp / msg_nodp_len: the shared "CPU lacks DotProd" diagnostic
 * (exit status 4, mirroring x86's scripts/test_cpu_check.py convention).
 */
    .text
    .globl cpu_check_dotprod
    .globl cpu_check_i8mm
    .globl cpu_check_sve
cpu_check_dotprod:
    mov     x1, #(1 << 20)            /* HWCAP_ASIMDDP */
    mov     x2, #0                    /* test AT_HWCAP */
    b       cpu_check_hwcap
cpu_check_i8mm:
    mov     x1, #(1 << 13)            /* HWCAP2_I8MM */
    mov     x2, #1                    /* test AT_HWCAP2 */
    b       cpu_check_hwcap
cpu_check_sve:
    mov     x1, #(1 << 22)            /* HWCAP_SVE (asm/hwcap.h: 1<<22) */
    mov     x2, #0                    /* test AT_HWCAP */
    b       cpu_check_hwcap

cpu_check_hwcap:
    add     x3, x0, #8                /* argv[] */
1:  ldr     x4, [x3], #8
    cbnz    x4, 1b                    /* skip to argv NULL */
2:  ldr     x4, [x3], #8
    cbnz    x4, 2b                    /* skip to envp NULL -> auxv */
    mov     x5, #0                    /* AT_HWCAP value */
    mov     x6, #0                    /* AT_HWCAP2 value */
3:  ldr     x7, [x3], #8              /* a_type */
    ldr     x4, [x3], #8              /* a_val  */
    cbz     x7, 4f                    /* AT_NULL */
    cmp     x7, #16
    b.ne    5f
    mov     x5, x4
    b       3b
5:  cmp     x7, #26
    b.ne    3b
    mov     x6, x4
    b       3b
4:  cbnz    x2, 6f
    tst     x5, x1
    cset    w0, ne
    ret
6:  tst     x6, x1
    cset    w0, ne
    ret

    .section .rodata
    .globl msg_nodp
msg_nodp:
    .asciz "error: CPU lacks FEAT_DotProd — this build (ISA=v82+) requires ARMv8.2 DotProd; rebuild with ISA=v80 on this machine\n"
    .globl msg_nodp_len
    .balign 4
msg_nodp_len:
    .long . - msg_nodp - 1              /* length excl. NUL, as a data word
                                         * (cross-TU: consumers adrp+ldr it) */
    .globl msg_nosve
msg_nosve:
    .asciz "error: CPU lacks FEAT_SVE — this build (ISA=v88) requires ARMv8.2 SVE; rebuild with ISA=v82 on this machine\n"
    .globl msg_nosve_len
    .balign 4
msg_nosve_len:
    .long . - msg_nosve - 1
