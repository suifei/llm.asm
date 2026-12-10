/*
 * test_math.S — arm64 port of 01-qwen3-inference/test_math.asm
 * Same stdin/stdout raw-float protocol -> reuse scripts/test_math.py driver.
 * Extra: a 1-byte progress tag to stderr (fd2) between sections (harmless to
 * the stdout protocol, aids hang bisection).
 * Input (5488B): exp64 sc64 rmsx128 rmsw128 gate64 up64 mmx160 | w-v1 1440 | w-v2 1360
 * Output: exp256 sin256 cos256 rope512(f64) rms512 silu256 mm32 mm16-32
 */
    .include "constants.inc"

    .set IN_EXP,    0
    .set IN_SC,     256
    .set IN_RX,     512
    .set IN_RW,     1024
    .set IN_GATE,   1536
    .set IN_UP,     1792
    .set IN_MMX,    2048
    .set IN_MMW,    2688
    .set IN_MMW16,  4128
    .set OUT_SIN,   256
    .set OUT_COS,   512
    .set OUT_ROPE,  768
    .set OUT_RMS,   1280
    .set OUT_MM,    1792
    .set OUT_MM16,  1824
    .set IN_ROPEX,  5488
    .set IN_TOTAL,  13680
    .set OUT_CS1,   1856
    .set OUT_SN1,   2368
    .set OUT_ROPEX, 2880
    .set OUT_MMI8MM, 11072                /* 2880+8192: i8mm parity result */

    .extern sys_write_all, sys_exit_group
    .extern fast_expf_avx2, fast_sincosf, init_rope_freqs
    .extern rmsnorm_avx2, silu_mul_avx2
    .extern quantize_x_q8_0, matmul_q8_0_range, matmul_set_fp16
    .extern matmul_q8_0_prep, matmul_set_i8mm_prep
    .extern compute_rope_cs, rope_apply_avx2

    .text
    .globl _start

_start:
.if ISA_DOTPROD
    /* wave 3i: runtime ISA gate (see main.S) — v82+ test binaries also
     * link matmul.o's SDOT path, so gate them identically. */
    mov     x0, sp
    bl      cpu_check_dotprod
    cbnz    w0, 1f
    mov     x0, #2                          /* fd = stderr */
    adrp    x1, msg_nodp
    add     x1, x1, :lo12:msg_nodp
    adrp    x2, msg_nodp_len
    ldr     w2, [x2, :lo12:msg_nodp_len]
    mov     x8, #64
    svc     #0
    mov     x0, #4
    mov     x8, #94
    svc     #0
1:
.endif
    adrp    x19, in_block
    add     x19, x19, :lo12:in_block
    adrp    x22, out_block
    add     x22, x22, :lo12:out_block
    /* read_all(0, in_block, IN_TOTAL) */
    mov     x20, x19
    mov     x2, #IN_TOTAL
    add     x21, x19, x2
.Lrd:
    cmp     x20, x21
    b.hs    .Lrd_done
    mov     x0, xzr
    mov     x1, x20
    sub     x2, x21, x20
    mov     x8, #SYS_read
    svc     #0
    cbz     x0, .Lrd_done
    cmp     x0, #0
    b.lt    .Lrd_done
    add     x20, x20, x0
    b       .Lrd
.Lrd_done:
    /* tag 'r' */
    mov     x0, #2
    adrp    x1, tags
    add     x1, x1, :lo12:tags
    add     x1, x1, #0
    mov     x2, #1
    bl      sys_write_all

    /* 1. exp: 64 floats, 4 at a time (fast_expf preserves x19-x22) */
    mov     x2, xzr
.Lexp:
    cmp     x2, #256
    b.hs    .Lexp_done
    add     x0, x19, x2
    ldr     q0, [x0]
    bl      fast_expf_avx2
    add     x0, x22, x2
    str     q0, [x0]
    add     x2, x2, #16
    b       .Lexp
.Lexp_done:
    mov     x0, #2
    adrp    x1, tags
    add     x1, x1, :lo12:tags
    add     x1, x1, #1
    mov     x2, #1
    bl      sys_write_all

    /* 2. sincos: 64 scalar */
    mov     x20, xzr
.Lsc_lp:
    cmp     x20, #64
    b.hs    .Lsc_done
    add     x0, x19, #IN_SC
    ldr     s0, [x0, x20, lsl #2]
    bl      fast_sincosf
    add     x0, x22, #OUT_SIN
    str     s0, [x0, x20, lsl #2]
    add     x0, x22, #OUT_COS
    str     s1, [x0, x20, lsl #2]
    add     x20, x20, #1
    b       .Lsc_lp
.Lsc_done:
    mov     x0, #2
    adrp    x1, tags
    add     x1, x1, :lo12:tags
    add     x1, x1, #2
    mov     x2, #1
    bl      sys_write_all

    /* 3. init_rope_freqs(out_rope, 128, 1e6f) */
    add     x0, x22, #OUT_ROPE
    mov     x1, #128
    adrp    x4, f_theta
    ldr     s0, [x4, :lo12:f_theta]
    bl      init_rope_freqs
    /* 4. rmsnorm */
    add     x0, x22, #OUT_RMS
    add     x1, x19, #IN_RX
    add     x2, x19, #IN_RW
    mov     x3, #128
    adrp    x4, f_eps
    ldr     s0, [x4, :lo12:f_eps]
    bl      rmsnorm_avx2
    /* 5. silu_mul */
    add     x0, x19, #IN_GATE
    add     x1, x19, #IN_UP
    mov     x2, #64
    bl      silu_mul_avx2
    mov     x0, #2
    adrp    x1, tags
    add     x1, x1, :lo12:tags
    add     x1, x1, #3
    mov     x2, #1
    bl      sys_write_all

    /* 6. quantize + matmul v1 (K=160: one 4-block body + one 32B tail block) */
    add     x0, x19, #IN_MMX
    mov     x1, #160
    bl      quantize_x_q8_0
    mov     x0, xzr
    bl      matmul_set_fp16
    add     x0, x19, #IN_MMW
    mov     x1, #IN_MMX
    add     x1, x19, x1
    add     x2, x22, #OUT_MM
    mov     x3, #160
    mov     x4, xzr
    mov     x5, #8
    bl      matmul_q8_0_range
    mov     x0, #2
    adrp    x1, tags
    add     x1, x1, :lo12:tags
    add     x1, x1, #4
    mov     x2, #1
    bl      sys_write_all
    /* 8. rope@pos1: table contract + head-major apply (ARM-only section; the
       x86 engine builds tables on the host). Guards the two stage-8 killers:
       missing back-half replication and head-stride errors — both O(1) wrong,
       both invisible to pos-0 identity (stage 4). */
    add     x0, x22, #OUT_CS1
    add     x1, x22, #OUT_SN1
    add     x2, x22, #OUT_ROPE                  /* f64 inv_freq from section 3 */
    mov     x3, #64
    mov     x4, #1                              /* pos = 1 */
    bl      compute_rope_cs
    mov     x8, #IN_ROPEX
    add     x0, x19, x8
    add     x1, x22, #OUT_CS1
    add     x2, x22, #OUT_SN1
    mov     x3, #16
    mov     x4, #128
    bl      rope_apply_avx2
    mov     x0, #2
    adrp    x1, tags
    add     x1, x1, :lo12:tags
    add     x1, x1, #6
    mov     x2, #1
    bl      sys_write_all
    /* 7. matmul v2 */
    mov     x0, #1
    bl      matmul_set_fp16
    mov     x0, #IN_MMW16
    add     x0, x19, x0
    mov     x1, #IN_MMX
    add     x1, x19, x1
    add     x2, x22, #OUT_MM16
    mov     x3, #160
    mov     x4, xzr
    mov     x5, #8
    bl      matmul_q8_0_range
    mov     x0, #2
    adrp    x1, tags
    add     x1, x1, :lo12:tags
    add     x1, x1, #5
    mov     x2, #1
    bl      sys_write_all

    /* ---- stdout results ---- */
    mov     x0, #1
    mov     x1, x22
    mov     x2, #256
    bl      sys_write_all
    mov     x0, #1
    add     x1, x22, #OUT_SIN
    mov     x2, #256
    bl      sys_write_all
    mov     x0, #1
    add     x1, x22, #OUT_COS
    mov     x2, #256
    bl      sys_write_all
    mov     x0, #1
    add     x1, x22, #OUT_ROPE
    mov     x2, #512
    bl      sys_write_all
    mov     x0, #1
    add     x1, x22, #OUT_RMS
    mov     x2, #512
    bl      sys_write_all
    mov     x0, #1
    add     x1, x19, #IN_GATE
    mov     x2, #256
    bl      sys_write_all
    mov     x0, #1
    add     x1, x22, #OUT_MM
    mov     x2, #32
    bl      sys_write_all
    mov     x0, #1
    add     x1, x22, #OUT_MM16
    mov     x2, #32
    bl      sys_write_all
    mov     x0, #1
    add     x1, x22, #OUT_CS1
    mov     x2, #512
    bl      sys_write_all
    mov     x0, #1
    add     x1, x22, #OUT_SN1
    mov     x2, #512
    bl      sys_write_all
    mov     x0, #1
    mov     x8, #IN_ROPEX
    add     x1, x19, x8
    mov     x2, #8192
    bl      sys_write_all
    /* ---- section 9: i8mm SMMLA matmul parity (arm-only; ALL ISA builds
     * emit it).  Prep IN_MMW (fp32 scales — restore the flag section 7 left
     * at fp16), install the prep layout, re-run the section-6 matmul into
     * OUT_MMI8MM.  v86 takes the SMMLA path; v80/v82 ignore the flag and
     * take the existing path — OUT_MMI8MM must equal OUT_MM bit-exact
     * either way (integer-exact int8 dots).  Driver compares the two. ---- */
    mov     x0, xzr
    bl      matmul_set_fp16
    add     x0, x19, #IN_MMW
    mov     x1, #160
    mov     x2, #8
    adrp    x3, mm_prep_buf
    add     x3, x3, :lo12:mm_prep_buf
    bl      matmul_q8_0_prep
    adrp    x0, mm_prep_buf
    add     x0, x0, :lo12:mm_prep_buf
    bl      matmul_set_i8mm_prep
    add     x0, x19, #IN_MMW
    add     x1, x19, #IN_MMX
    mov     w9, #OUT_MMI8MM               /* 11072 > imm12 */
    add     x2, x22, x9
    mov     x3, #160
    mov     x4, xzr
    mov     x5, #8
    bl      matmul_q8_0_range
    mov     x0, xzr
    bl      matmul_set_i8mm_prep
    mov     x0, #1
    mov     w9, #OUT_MMI8MM
    add     x1, x22, x9
    mov     x2, #32
    bl      sys_write_all
    mov     x0, xzr
    bl      sys_exit_group

    .section .rodata
    .align 2
f_theta: .float 1000000.0
f_eps:   .float 1.0e-6
tags:    .ascii "rscqmvx"

    .section .bss
    .align 6
in_block:  .space 13680
    .align 6
out_block: .space 11104                   /* +32: OUT_MMI8MM @ 11072 */
    .align 6
mm_prep_buf: .space 1280                  /* 4 pairs x 2K(320) SMMLA layout */
