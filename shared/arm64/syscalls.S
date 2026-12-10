/*
 * syscalls.S — arm64 port of shared/syscalls.asm
 * Raw Linux aarch64 syscall wrappers + tiny formatting helpers. Zero libc.
 * Args per SysV aarch64: x0..; floats in d0/s0.
 */
    .include "constants.inc"

    .text

    .globl sys_openat_ro
    .globl sys_openat_wr
    .globl sys_close
    .globl sys_fstat
    .globl sys_mmap_file
    .globl sys_mmap_anon
    .globl sys_munmap
    .globl sys_write_all
    .globl sys_clock_ns
    .globl sys_exit_group
    .globl sys_detect_cpus
    .globl str_len
    .globl str_eq
    .globl parse_u64
    .globl parse_f32
    .globl write_cstr
    .globl write_u64
    .globl write_f64_2dp

/* int64 sys_openat_ro(const char *path) */
sys_openat_ro:
    mov     x1, x0
    mov     x0, #-100
    mov     w2, wzr
    mov     w3, wzr
    mov     x8, #SYS_openat
    svc     #0
    ret

/* int64 sys_openat_wr(const char *path) */
sys_openat_wr:
    mov     x1, x0
    mov     x0, #-100
    mov     w2, #O_WRONLY_CREAT_TR
    mov     w3, #MODE_0644
    mov     x8, #SYS_openat
    svc     #0
    ret

sys_close:
    mov     x8, #SYS_close
    svc     #0
    ret

sys_fstat:
    mov     x8, #SYS_fstat
    svc     #0
    ret

/* void *sys_mmap_file(uint64 size, int fd) */
sys_mmap_file:
    mov     x4, x1
    mov     x1, x0
    mov     x0, xzr
    mov     w2, #PROT_READ
    mov     w3, #MAP_PRIVATE
    mov     x5, xzr
    mov     x8, #SYS_mmap
    svc     #0
    ret

/* void *sys_mmap_anon(uint64 size) */
sys_mmap_anon:
    mov     x1, x0
    mov     x0, xzr
    mov     w2, #PROT_RW
    mov     w3, #MAP_PRIV_ANON
    mov     x4, #-1
    mov     x5, xzr
    mov     x8, #SYS_mmap
    svc     #0
    ret

sys_munmap:
    mov     x8, #SYS_munmap
    svc     #0
    ret

/* int64 sys_write_all(int fd, const void *buf, uint64 len)
 * returns 0 ok, negative errno. Preserves x19,x20. */
sys_write_all:
    stp     x19, x20, [sp, #-32]!
    stp     x29, x30, [sp, #16]
.Lwa_go:
    mov     x19, x0
    mov     x20, x1
.Lwa_loop:
    cbz     x2, .Lwa_done
    mov     x0, x19
    mov     x1, x20
    mov     x8, #SYS_write
    svc     #0
    cmp     x0, #-4                     /* EINTR */
    b.eq    .Lwa_loop
    cmp     x0, #0
    b.le    .Lwa_ret                    /* error or 0: return as-is */
    add     x20, x20, x0
    sub     x2, x2, x0
    b       .Lwa_loop
.Lwa_done:
    mov     x0, xzr
.Lwa_ret:
    ldp     x29, x30, [sp, #16]
    ldp     x19, x20, [sp], #32
    ret

/* uint64 sys_clock_ns(void) */
sys_clock_ns:
    sub     sp, sp, #32
    mov     x0, #CLOCK_MONOTONIC
    mov     x1, sp
    mov     x8, #SYS_clock_gettime
    svc     #0
    ldr     x0, [sp]
    ldr     x1, [sp, #8]
    ldr     x2, =1000000000
    mul     x0, x0, x2
    add     x0, x0, x1
    add     sp, sp, #32
    ret

/* void sys_exit_group(int code) */
sys_exit_group:
    mov     x8, #SYS_exit_group
    svc     #0
1:  b       1b

/* uint64 sys_detect_cpus(void) — rc = mask bytes written; popcount them */
sys_detect_cpus:
    stp     x19, x20, [sp, #-48]!
    stp     x21, x29, [sp, #16]
    stp     x30, xzr, [sp, #32]
    sub     sp, sp, #144
    mov     x9, sp                      /* zero buffer: qemu-user returns
                                           bufsize but only writes the real
                                           mask prefix; stale bytes must not
                                           be popcounted */
    mov     x10, #9
1:  stp     xzr, xzr, [x9], #16
    subs    x10, x10, #1
    b.ne    1b
    mov     x0, xzr
    mov     x1, #128
    mov     x2, sp
    mov     x8, #SYS_sched_getaffinity
    svc     #0
    cmp     x0, #0
    ble     .Ldc_fb
    cmp     x0, #128
    ble     1f
    mov     x0, #128
1:  add     x0, x0, #7
    lsr     x21, x0, #3                 /* words to scan */
    mov     x19, xzr                    /* count */
    mov     x20, sp
.Ldc_w:
    ldr     x3, [x20], #8
    mov     x4, xzr
.Ldc_k:
    subs    x5, x3, #1
    ands    x3, x3, x5
    b.eq    2f                          /* bits exhausted */
    add     x4, x4, #1
    b       .Ldc_k
2:  add     x19, x19, x4
    subs    x21, x21, #1
    b.ne    .Ldc_w
    cbz     x19, .Ldc_fb
    mov     x0, x19
    b       .Ldc_out
.Ldc_fb:
    mov     x0, #1
.Ldc_out:
    add     sp, sp, #144
    ldp     x30, xzr, [sp, #32]
    ldp     x21, x29, [sp, #16]
    ldp     x19, x20, [sp], #48
    ret

/* uint64 str_len(const char *s) */
str_len:
    mov     x1, xzr
1:  ldrb    w2, [x0, x1]
    cbz     w2, 2f
    add     x1, x1, #1
    b       1b
2:  mov     x0, x1
    ret

/* int str_eq(a, b) */
str_eq:
1:  ldrb    w2, [x0], #1
    ldrb    w3, [x1], #1
    cmp     w2, w3
    b.ne    2f
    cbnz    w2, 1b
    mov     w0, #1
    ret
2:  mov     w0, wzr
    ret

/* uint64 parse_u64(const char *s) */
parse_u64:
    mov     x1, xzr
    mov     x2, #10
1:  ldrb    w3, [x0], #1
    sub     w3, w3, #'0'
    cmp     w3, #9
    b.hi    2f
    madd    x1, x1, x2, x3
    b       1b
2:  mov     x0, x1
    ret

/* float parse_f32(const char *s) */
parse_f32:
    stp     x19, x20, [sp, #-32]!
    stp     x29, x30, [sp, #16]
    mov     x19, x0
    mov     w20, wzr                    /* sign */
    fmov    d0, xzr                     /* acc */
    adrp    x1, .Lf_cd
    add     x1, x1, :lo12:.Lf_cd
    ldr     d1, [x1]                    /* 10.0 */
    ldr     d4, [x1, #8]                /* 0.1 */
    ldrb    w2, [x19]
    cmp     w2, #'-'
    b.ne    .Lpf_int
    mov     w20, #1
    add     x19, x19, #1
.Lpf_int:
    ldrb    w2, [x19]
    sub     w3, w2, #'0'
    cmp     w3, #9
    b.hi    .Lpf_dot
    fmul    d0, d0, d1
    scvtf   d5, w3
    fadd    d0, d0, d5
    add     x19, x19, #1
    b       .Lpf_int
.Lpf_dot:
    cmp     w2, #'.'
    b.ne    .Lpf_fin
    add     x19, x19, #1
    fmov    d6, xzr
    ldr     d6, [x1, #8]                /* weight 0.1 */
.Lpf_frac:
    ldrb    w2, [x19]
    sub     w3, w2, #'0'
    cmp     w3, #9
    b.hi    .Lpf_fin
    scvtf   d5, w3
    fmul    d5, d5, d6
    fadd    d0, d0, d5
    fmul    d6, d6, d4
    add     x19, x19, #1
    b       .Lpf_frac
.Lpf_fin:
    cbz     w20, 1f
    fneg    d0, d0
1:  fcvt    s0, d0
    ldp     x29, x30, [sp, #16]
    ldp     x19, x20, [sp], #32
    ret

/* void write_cstr(int fd, const char *s) */
write_cstr:
    stp     x19, x20, [sp, #-32]!
    stp     x29, x30, [sp, #16]
    mov     x19, x0
    mov     x20, x1
    mov     x0, x1
    bl      str_len
    mov     x2, x0
    mov     x0, x19
    mov     x1, x20
    ldp     x29, x30, [sp, #16]
    ldp     x19, x20, [sp], #32
    b       sys_write_all

/* void write_u64(int fd, uint64 val) */
write_u64:
    stp     x19, x20, [sp, #-48]!
    stp     x21, x29, [sp, #16]
    stp     x30, xzr, [sp, #32]
    mov     x19, x0                     /* fd */
    mov     x0, x1                      /* val */
    adrp    x21, .Lwu_buf
    add     x21, x21, :lo12:.Lwu_buf
    add     x21, x21, #20               /* end (exclusive) */
    mov     x20, x21                    /* cursor */
    mov     x2, #10
    cbz     x0, .Lwu_zero
.Lwu_lp:
    udiv    x1, x0, x2
    msub    x3, x1, x2, x0
    add     w3, w3, #'0'
    strb    w3, [x20, #-1]!
    mov     x0, x1
    cbnz    x0, .Lwu_lp
    b       .Lwu_emit
.Lwu_zero:
    mov     w3, #'0'
    strb    w3, [x20, #-1]!
.Lwu_emit:
    mov     x0, x19
    mov     x1, x20
    sub     x2, x21, x20
    bl      sys_write_all
    ldp     x30, xzr, [sp, #32]
    ldp     x21, x29, [sp, #16]
    ldp     x19, x20, [sp], #48
    ret

/* void write_f64_2dp(int fd, double val) — 2-decimal fixed, clamps <0 to 0 */
write_f64_2dp:
    stp     x19, x20, [sp, #-112]!
    stp     x21, x29, [sp, #16]
    stp     x30, xzr, [sp, #32]        /* saved regs 0..47; frac @ sp+48 */
    mov     x19, x0                     /* fd */
    adrp    x1, .Lf_cd
    add     x1, x1, :lo12:.Lf_cd
    ldr     d1, [x1, #16]               /* 100.0 */
    ldr     d2, [x1, #24]               /* 0.5 */
    fmul    d0, d0, d1
    fadd    d0, d0, d2
    fcvtzs  x4, d0
    cmp     x4, #0
    b.lt    .Lw3_zero
    cbz     x4, .Lw3_zero
    mov     x0, x4
    mov     x21, #100
    udiv    x0, x0, x21
    msub    x1, x0, x21, x4             /* frac */
    str     x1, [sp, #48]               /* stash frac */
    bl      .Lw3_emit                   /* write int part */
    b       .Lw3_tail
.Lw3_zero:
    mov     x0, xzr
    str     x0, [sp, #48]
    bl      .Lw3_emit
.Lw3_tail:
    adrp    x1, .Lf_dotXX
    add     x1, x1, :lo12:.Lf_dotXX
    ldr     w2, [sp, #48]               /* frac 0..99 */
    mov     x4, #10
    udiv    x3, x2, x4
    msub    x5, x3, x4, x2
    add     w3, w3, #'0'
    add     w5, w5, #'0'
    strb    w3, [x1, #1]
    strb    w5, [x1, #2]
    mov     x0, x19
    mov     x2, #3
    bl      sys_write_all
    ldp     x30, xzr, [sp, #32]
    ldp     x21, x29, [sp, #16]
    ldp     x19, x20, [sp], #112
    ret
.Lw3_emit:                              /* write_u64(x19=fd, x0=val), saves x21 */
    stp     x29, x30, [sp, #-16]!
    mov     x1, x0
    mov     x0, x19
    bl      write_u64
    ldp     x29, x30, [sp], #16
    ret

    .section .data                      /* written at runtime (format scratch) */
    .align 2
.Lf_dotXX:
    .ascii ".00"
    .byte 0
    .align 3
.Lwu_buf:
    .space 24
    .section .rodata
    .align 3
.Lf_cd:
    .double 10.0
    .double 0.1
    .double 100.0
    .double 0.5
