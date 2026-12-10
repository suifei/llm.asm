/*
 * matmul.S — arm64 port of shared/matmul.asm, FAST_Q8=1 path, ARMv8.0
 * baseline NEON only (Cortex-A72 / RPi4).  v80/v82/v88 use the sshll+smlal
 * int8 dot path (v82+ compiles the real SDOT variant); v86+ ADDITIONALLY
 * compiles a FEAT_I8MM SMMLA matmul path (matmul_q8_0_range), installed per
 * model via matmul_set_i8mm_prep + matmul_q8_0_prep (2-row pair layout,
 * TRN1-duplicated x hoisted per block; flag unset -> existing path, so a
 * v86 binary stays safe on non-i8mm silicon).
 *   int8 dot per 32B block: sshll(2) -> smlal(2) accumulate -> addv -> s32
 *   v1 fp32 / v2 fp16 weight scales (integer half-expander, no FEAT_FP16)
 * ABI: x0..x5 args (rdi..r9), s0 float args, x0/s0 returns.
 */
    .include "constants.inc"

    .text
    .globl matmul_set_fp16
    .globl matmul_set_i8mm_prep
    .globl matmul_q8_0_prep
    .globl quantize_x_q8_0
    .globl dequant_row_q8_0
    .globl matmul_q8_0_range
    .globl dot_f32_avx2
    .globl saxpy_f32_avx2

/* void matmul_set_fp16(uint64 is_fp16) */
matmul_set_fp16:
    adrp    x1, g_fp16_scales
    add     x1, x1, :lo12:g_fp16_scales
    cmp     x0, #0
    cset    w0, ne
    str     w0, [x1]
    ret

/* void matmul_set_i8mm_prep(uint64 ptr) — install/clear the SMMLA pair-prep
 * layout pointer (0 = clear).  Only read under ISA_I8MM; v80/v82 ignore it. */
matmul_set_i8mm_prep:
    adrp    x1, g_i8mm_prep
    add     x1, x1, :lo12:g_i8mm_prep
    str     x0, [x1]
    ret

/* --------------------------------------------------------------------
 * h2f — IEEE half (w0) -> float (s0). Clobbers ONLY x1, x2, s0, s1.
 * -------------------------------------------------------------------- */
    .globl h2f
h2f:
    lsr     x15, x0, #15
    lsl     x15, x15, #31                 /* sign<<31 */
    and     x14, x0, #0x7FFF              /* magnitude */
    and     x0, x0, #0x7C00               /* exp field */
    bic     x14, x14, x0                  /* x14 = mantissa, x0 = exp */
    cbz     x0, .Lh2f_e0
    mov     x1, #0x7C00
    cmp     x0, x1
    b.eq    .Lh2f_inf
    lsl     x0, x0, #13
    lsl     x14, x14, #13
    orr     x0, x0, x14
    mov     x1, #(112 << 23)
    add     x0, x0, x1
    orr     x0, x0, x15
    fmov    s0, w0
    ret
.Lh2f_inf:
    lsl     x0, x14, #13                  /* mantissa << 13 */
    orr     x0, x0, #0x7F800000           /* binary32 inf/NaN exponent (all ones),
                                             NOT the half 0x7C00<<13=0x0f800000 -- Capy #16 */
    orr     x0, x0, x15                   /* sign */
    fmov    s0, w0
    ret
.Lh2f_e0:
    cbnz    x14, .Lh2f_sub
    fmov    s0, w15                       /* +-0 */
    ret
.Lh2f_sub:
    ucvtf   s0, w14
    adrp    x0, mm_c
    add     x0, x0, :lo12:mm_c
    ldr     s1, [x0, #C_2PN24]
    fmul    s0, s0, s1
    cbnz    x15, .Lh2f_negsub
    ret
.Lh2f_negsub:
    fneg    s0, s0
    ret

/* --------------------------------------------------------------------
 * void quantize_x_q8_0(const float *x x0, uint64 K x1)
 * Writes q8_xq[K] int8 + q8_xs[K/32] f32. Exact RNE + [-127,127] clamp.
 * -------------------------------------------------------------------- */
quantize_x_q8_0:
    stp     x19, x20, [sp, #-64]!
    stp     x21, x22, [sp, #16]
    stp     x29, x30, [sp, #32]
    mov     x19, x0                       /* x ptr */
    lsr     x20, x1, #5                   /* nb */
    adrp    x21, q8_xq
    add     x21, x21, :lo12:q8_xq
    adrp    x22, q8_xs
    add     x22, x22, :lo12:q8_xs
    adrp    x6, mm_c
    add     x6, x6, :lo12:mm_c
    mov     x2, xzr                       /* b */
.Lq_blk:
    cmp     x2, x20
    b.hs    .Lq_done
    movi    v16.2d, #0
    mov     x4, xzr
    mov     x5, x19
.Lq_mx:
    ldr     q0, [x5], #16
    fabs    v0.4s, v0.4s
    fmax    v16.4s, v16.4s, v0.4s
    add     x4, x4, #1
    cmp     x4, #8
    b.lt    .Lq_mx
    fmaxv   s4, v16.4s                    /* max_abs */
    ldr     s1, [x6, #C_1PN127]
    fmul    s5, s4, s1
    str     s5, [x22, x2, lsl #2]         /* scale = max/127 */
    ldr     s2, [x6, #C_127]
    fmov    s3, wzr
    fcmp    s4, s3
    b.ls    .Lq_inv0
    fdiv    s2, s2, s4                    /* inv = 127/max */
    b       .Lq_invok
.Lq_inv0:
    fmov    s2, s3
.Lq_invok:
    mov     x4, xzr
.Lq_st:
    ldr     s0, [x19, x4, lsl #2]
    fmul    s0, s0, s2
    frintn  s0, s0
    fcvtzs  w0, s0
    cmp     w0, #127
    b.gt    .Lq_cpos
    cmp     w0, #-127
    b.ge    .Lq_cok
    mov     w0, #-127
    b       .Lq_cok
.Lq_cpos:
    mov     w0, #127
.Lq_cok:
    strb    w0, [x21, x4]
    add     x4, x4, #1
    cmp     x4, #32
    b.lt    .Lq_st
    add     x21, x21, #32
    add     x19, x19, #128
    add     x2, x2, #1
    b       .Lq_blk
.Lq_done:
    ldp     x29, x30, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #64
    ret


/* --------------------------------------------------------------------
 * void quantize_row_q8_0(const float *x x0, ActQ8_0 *y x1, int cols w2)
 * - m4z.  ActQ8_0 producer for the forward-pass GEMV (x86 zapp_llm.asm
 * L897).  Per 32-elem block: amax=max|x|, scale=amax/127 at y[32],
 * q=clamp(round(x*127/amax),-127,127) int8 at y[0..32]; block stride 64B
 * (dot_q8_0_q8_0 reads q@[0], scale@[32]).  Lifts quantize_x_q8_0 logic
 * (mm_c constants); output = ActQ8_0 64B blocks, not the globals. */
    .globl quantize_row_q8_0
quantize_row_q8_0:
    stp     x19, x20, [sp, #-64]!
    stp     x21, x22, [sp, #16]
    stp     x29, x30, [sp, #32]
    mov     x19, x0
    mov     x20, x1
    lsr     x21, x2, #5
    adrp    x6, mm_c
    add     x6, x6, :lo12:mm_c
    mov     x22, xzr
.Lqr_blk:
    cmp     x22, x21
    b.hs    .Lqr_done
    movi    v16.2d, #0
    mov     x4, xzr
    mov     x5, x19
.Lqr_mx:
    ldr     q0, [x5], #16
    fabs    v0.4s, v0.4s
    fmax    v16.4s, v16.4s, v0.4s
    add     x4, x4, #1
    cmp     x4, #8
    b.lt    .Lqr_mx
    fmaxv   s4, v16.4s
    ldr     s1, [x6, #C_1PN127]
    fmul    s5, s4, s1
    str     s5, [x20, #32]
    ldr     s2, [x6, #C_127]
    fmov    s3, wzr
    fcmp    s4, s3
    b.ls    .Lqr_inv0
    fdiv    s2, s2, s4
    b       .Lqr_invok
.Lqr_inv0:
    fmov    s2, s3
.Lqr_invok:
    mov     x4, xzr
.Lqr_st:
    ldr     s0, [x19, x4, lsl #2]
    fmul    s0, s0, s2
    frintn  s0, s0
    fcvtzs  w0, s0
    cmp     w0, #127
    b.gt    .Lqr_cpos
    cmp     w0, #-127
    b.ge    .Lqr_cok
    mov     w0, #-127
    b       .Lqr_cok
.Lqr_cpos:
    mov     w0, #127
.Lqr_cok:
    strb    w0, [x20, x4]
    add     x4, x4, #1
    cmp     x4, #32
    b.lt    .Lqr_st
    add     x19, x19, #128
    add     x20, x20, #64
    add     x22, x22, #1
    b       .Lqr_blk
.Lqr_done:
    ldp     x29, x30, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #64
    ret

/* --------------------------------------------------------------------
 * void dequant_row_q8_0(row x0, out x1, K x2)
 * -------------------------------------------------------------------- */
dequant_row_q8_0:
    stp     x19, x20, [sp, #-160]!
    stp     x21, x22, [sp, #16]
    stp     x29, x30, [sp, #32]
    stp     q8, q9, [sp, #48]
    stp     q10, q11, [sp, #80]
    stp     q12, q13, [sp, #112]
    str     q14, [sp, #144]
    mov     x19, x0
    mov     x20, x1
    add     x21, x0, x2                   /* scales ptr */
    lsr     x22, x2, #5                   /* nb */
    adrp    x9, g_fp16_scales
    add     x9, x9, :lo12:g_fp16_scales
    ldr     w9, [x9]
    mov     x2, xzr                       /* b */
.Ldr_blk:
    cmp     x2, x22
    b.hs    .Ldr_done
    cbz     w9, .Ldr_s32
    ldrh    w0, [x21, x2, lsl #1]
    bl      h2f
    b       .Ldr_sok
.Ldr_s32:
    ldr     s0, [x21, x2, lsl #2]
.Ldr_sok:
    dup     v0.4s, v0.s[0]
    mov     x3, x2, lsl #7                /* out byte offset = b*128 */
    add     x4, x19, x2, lsl #5           /* row + b*32 */
    add     x5, x20, x3
    ldr     q1, [x4]
    ldr     q2, [x4, #16]
    sshll   v3.8h, v1.8b, #0
    sshll2  v4.8h, v1.16b, #0
    sshll   v5.8h, v2.8b, #0
    sshll2  v6.8h, v2.16b, #0
    sxtl    v7.4s, v3.4h
    sxtl2   v8.4s, v3.8h
    sxtl    v9.4s, v4.4h
    sxtl2   v10.4s, v4.8h
    sxtl    v11.4s, v5.4h
    sxtl2   v12.4s, v5.8h
    sxtl    v13.4s, v6.4h
    sxtl2   v14.4s, v6.8h
    scvtf   v7.4s, v7.4s
    scvtf   v8.4s, v8.4s
    scvtf   v9.4s, v9.4s
    scvtf   v10.4s, v10.4s
    scvtf   v11.4s, v11.4s
    scvtf   v12.4s, v12.4s
    scvtf   v13.4s, v13.4s
    scvtf   v14.4s, v14.4s
    fmul    v7.4s, v7.4s, v0.4s
    fmul    v8.4s, v8.4s, v0.4s
    fmul    v9.4s, v9.4s, v0.4s
    fmul    v10.4s, v10.4s, v0.4s
    fmul    v11.4s, v11.4s, v0.4s
    fmul    v12.4s, v12.4s, v0.4s
    fmul    v13.4s, v13.4s, v0.4s
    fmul    v14.4s, v14.4s, v0.4s
    stp     q7, q8, [x5]
    stp     q9, q10, [x5, #32]
    stp     q11, q12, [x5, #64]
    stp     q13, q14, [x5, #96]
    add     x2, x2, #1
    b       .Ldr_blk
.Ldr_done:
    ldr     q14, [sp, #144]
    ldp     q12, q13, [sp, #112]
    ldp     q10, q11, [sp, #80]
    ldp     q8, q9, [sp, #48]
    ldp     x29, x30, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #160
    ret

/* --------------------------------------------------------------------
 * void matmul_q8_0_range(W x0, x x1, out x2, K x3, r0 x4, r1 x5)
 *   x-scales always f32; w-scales v1 f32 / v2 f16 per flag.
 *   accum per row: f32 scalar in s8; blocks in ascending order.
 * -------------------------------------------------------------------- */
matmul_q8_0_range:
    stp     x19, x20, [sp, #-240]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x26, [sp, #48]
    stp     x27, x28, [sp, #64]
    stp     x29, x30, [sp, #80]
    stp     q8, q9, [sp, #96]             /* q8 = f32 accumulator */
    stp     q10, q11, [sp, #128]          /* v10-v15: NEON dot paths clobber */
    stp     q12, q13, [sp, #160]          /* v10-v13 (sshll), v14 (sdot/smlal), */
    stp     q14, q15, [sp, #192]          /* v15 via `addv s15` (round 111 gap) */

    mov     x19, x0                       /* W */
    mov     x21, x2                       /* out */
    mov     x22, x3                       /* K */
    subs    x20, x5, x4                   /* rows */
    ble     .Lmm_exit
    lsl     x7, x4, #2
    add     x21, x21, x7
    adrp    x9, g_fp16_scales
    add     x9, x9, :lo12:g_fp16_scales
    ldr     w9, [x9]
    mov     x28, x9                       /* keep = scales-flag addr unused after */
    cmp     w9, #0
    cset    w10, ne
    str     w10, [sp, #224]               /* is_fp16 (own slot: #120 sat inside */
                                          /* the q9 save range #112-127) */
    mov     x11, #4                       /* K>>4 = fp16 scale bytes */
    mov     x12, #2                       /* scale elem bytes (fallback) */
    cbnz    w10, .Lmm_st
    mov     x11, #3                       /* K>>3 = fp32 scale bytes */
    mov     x12, #4
.Lmm_st:
    lsr     x10, x22, x11
    add     x23, x22, x10                 /* row_stride */
    mov     x27, x12                      /* scale stride per block */
    mul     x7, x4, x23
    add     x24, x19, x7                  /* wcur */
    adrp    x9, q8_xq
    add     x25, x9, :lo12:q8_xq
    adrp    x9, q8_xs
    add     x26, x9, :lo12:q8_xs
    lsr     x29, x22, #5                  /* nb (frame: careful x29 saved below; it's inside stp #80 — reuse) */
    mov     x4, x29                       /* (x29 now nb; saved copy harmless) */

.if ISA_I8MM
    /* ---- FEAT_I8MM (v86+) SMMLA path — active only when a prep layout was
     * installed via matmul_set_i8mm_prep (flag unset -> .Lmm_row below).
     * prep layout (matmul_q8_0_prep): per row pair p, per 32-col block b,
     * per 8-col slice s: 16B = W[2p][b*32+8s..+8) || W[2p+1][b*32+8s..+8).
     * SMMLA hardware semantics (microtest-verified on qemu a710 — the
     * "8x2 matrix" doc wording misleads): Vd[2e+f] += sum_g Vn[8e+g] *
     * Vm[8f+g] — a ROW dot product, both operands read as 2x8 row-major
     * SIGNED int8 (SMMLA = signed x signed; UMMLA reads the same bytes as
     * UNSIGNED uint8 — round 89: negative weights/activations were
     * misread as 128..255 until the switch to SMMLA).
     * So Vn = prep slice [W[2p] 8B || W[2p+1] 8B] and Vm = [xs || xs] (the
     * x slice in BOTH rows) -> lanes [0,1] = dot(W[2p] slice, xs), [2,3] =
     * dot(W[2p+1] slice, xs); accumulating the 4 slices gives each row's
     * full 32-way int32 block dot — exact, bit-identical to SDOT/sshll.
     * The [xs||xs] build is a 32B-table TBL (v8/v9) + 4 hoisted index
     * vectors v4-v7 (smmla_idx .rodata), once per block for all pairs.
     * Scales/accumulation mirror v1 exactly: sw*sx pre-multiplied, then
     * FMADD (fused) per block — bit-exact parity, no fmul+fadd ulp drift.  BLOCKS OUTER: the 4 dup vectors + s_x[b] are built once
     * per block and reused across all row pairs (x traffic O(K) instead of
     * O(rows*K)); f32 accumulation goes through out (zeroed first) because
     * every block carries its own scale pair.  Odd tail row -> .Lmm_row.
     * h2f (fp16 scales) clobbers x1/x2/x14/x15/s0/s1 — the Vn pair acc
     * lives in x17, srow0 is recomputed per pair, w5/w6/s9/v20-v23 safe. */
    adrp    x9, g_i8mm_prep
    add     x9, x9, :lo12:g_i8mm_prep
    ldr     x9, [x9]
    cbz     x9, .Lmm_row
    lsr     x12, x20, #1                  /* pairs */
    mov     x7, xzr                       /* 2p*row_stride acc */
    mov     x28, xzr                      /* p*8 out-offset acc */
    /* TBL index vectors for the [xs||xs] Vm build — once per call */
    adrp    x14, smmla_idx
    add     x14, x14, :lo12:smmla_idx
    ld1     {v4.16b}, [x14]
    add     x14, x14, #16
    ld1     {v5.16b}, [x14]
    add     x14, x14, #16
    ld1     {v6.16b}, [x14]
    add     x14, x14, #16
    ld1     {v7.16b}, [x14]
    cbz     x12, .Lmm_um_tail
    /* zero out[0..rows*4): RMW accumulation needs a clean base */
    mov     x14, x21
    lsl     x15, x20, #2
    add     x15, x15, x14
    movi    v0.4s, #0
.Lmm_um_zero:
    cmp     x14, x15
    b.ge    .Lmm_um_zero_done
    str     s0, [x14], #4
    b       .Lmm_um_zero
.Lmm_um_zero_done:
    mov     x17, x9                       /* Vn pair acc = prep + p*2K */
    mov     x10, xzr                      /* b */
.Lmm_um_blk:
    cmp     x10, x4
    b.ge    .Lmm_um_blk_done
    /* BLOCKS ARE OUTER: the per-pair accumulators must be re-based every
     * block — they advanced to "end" values during the previous block's
     * pair loop (x17=prep+p*2K, x7=2p*row_stride, x28=p*8). */
    mov     x17, x9
    mov     x7, xzr
    mov     x28, xzr
    add     x13, x25, x10, lsl #5         /* xq + b*32 */
    ldp     q8, q9, [x13]                 /* raw x block = TBL table (v8/v9 frame-saved) */
    tbl     v20.16b, {v8.16b, v9.16b}, v4.16b   /* [x0..8,   x0..8)   */
    tbl     v21.16b, {v8.16b, v9.16b}, v5.16b   /* [x8..16,  x8..16)  */
    tbl     v22.16b, {v8.16b, v9.16b}, v6.16b   /* [x16..24, x16..24) */
    tbl     v23.16b, {v8.16b, v9.16b}, v7.16b   /* [x24..32, x24..32) */
    ldr     s9, [x26, x10, lsl #2]        /* s_x[b] — hoisted across pairs */
    mul     x29, x10, x27                 /* b*scale_stride (hoisted) */
    mov     x11, xzr                      /* p */
.Lmm_um_pair:
    add     x8, x24, x22                  /* wcur + K */
    add     x8, x8, x7                    /* srow0(p) scale base */
    add     x8, x8, x29                   /* + b*ss */
    add     x16, x17, x10, lsl #6         /* Vn block base = prep+p*2K+b*64 */
    ldp     q0, q1, [x16]                 /* LD1 .16b has no imm-offset form */
    ldp     q2, q3, [x16, #32]
    movi    v16.4s, #0
    smmla   v16.4s, v0.16b, v20.16b       /* slice s=0 x [xs||xs] */
    smmla   v16.4s, v1.16b, v21.16b       /* s=1 */
    smmla   v16.4s, v2.16b, v22.16b       /* s=2 */
    smmla   v16.4s, v3.16b, v23.16b       /* s=3 */
    umov    w5, v16.s[0]                  /* row 2p int32 block dot */
    umov    w6, v16.s[2]                  /* row 2p+1 */
    ldr     w1, [sp, #224]
    cbnz    w1, .Lmm_um_sc16
    ldr     s1, [x8]
    ldr     s2, [x8, x23]
    b       .Lmm_um_sco
.Lmm_um_sc16:
    ldrh    w0, [x8]
    bl      h2f
    fmov    s1, s0
    ldrh    w0, [x8, x23]
    bl      h2f
    fmov    s2, s0
.Lmm_um_sco:
    fmul    s1, s1, s9                   /* s1 = sw*sx — same rounding v1 does */
    fmul    s2, s2, s9
    scvtf   s3, w5
    scvtf   s0, w6
    /* fmadd, NOT fmul+fadd: the v1 path accumulates out += dot*(sw*sx) with
     * ONE rounding (fmla v8.4s, v2, v1); fmul-then-fadd rounds twice and
     * drifts 1 ulp — bit-exact parity needs the same fusion.
     * s10 (NOT s4): s4 aliases v4, a TBL index vector that must survive to
     * the next block's dup build (round-89: RMW clobbered it). */
    ldr     s10, [x21, x28]
    fmadd   s10, s3, s1, s10             /* out[2p] += dot*(sw*sx), fused:
                                          * FMADD Sd,Sn,Sm,Sa = Sn*Sm+Sa —
                                          * scalar twin of v1's fmla lane0,
                                          * one rounding, bit-exact parity */
    str     s10, [x21, x28]
    add     x16, x28, #4                  /* reg-offset form takes no imm */
    ldr     s10, [x21, x16]
    fmadd   s10, s0, s2, s10
    str     s10, [x21, x16]
    add     x17, x17, x22, lsl #1         /* prep pair stride = 2K */
    add     x7, x7, x23, lsl #1           /* 2p*row_stride += 2*row_stride */
    add     x28, x28, #8
    add     x11, x11, #1
    cmp     x11, x12
    b.lt    .Lmm_um_pair
    add     x10, x10, #1
    b       .Lmm_um_blk
.Lmm_um_blk_done:
.Lmm_um_tail:
    mov     x14, x20
    ands    x14, x14, #1
    b.eq    .Lmm_um_exit
    /* odd tail row: existing per-row path for row r0+2*pairs */
    add     x21, x21, x28
    add     x24, x24, x7
    mov     x20, #1
    b       .Lmm_row
.Lmm_um_exit:
    b       .Lmm_exit
.endif

.Lmm_row:
    add     x13, x24, x22                 /* s_cur */
    movi    v8.2d, #0
    ldr     w8, [sp, #224]                /* m155: hoist is_fp16 flag to a
                                             register per ROW (was a load per
                                             block); x8 is free in the
                                             single-row path (scale uses
                                             x13/x26/x6, not x8) */
    mov     x2, xzr                       /* b */
    mov     x3, xzr                       /* byte off */
.if ISA_SVE
    /* wave-10: hoist the per-row SVE block-dot setup (loop-invariant across
     * all blocks): p0 = all-true (masks scvtf/faddv), chunk x16 = min(VL,32),
     * p1 = first `chunk` bytes.  x16/x17/p0/p1 survive the row loop — h2f only
     * clobbers x0/x1/x14/x15/s0 and the row path never touches x16/x17. */
    ptrue    p0.b
    cntb     x16                          /* x16 = VL bytes */
    mov      x17, #32
    cmp      x16, #32
    csel     x16, x16, x17, lt            /* x16 = min(VL,32) = chunk */
    mov      x17, xzr
    whilelo  p1.b, x17, x16               /* p1[i] = i < chunk */
.endif
.Lmm_blk:
    cmp     x2, x4
    b.ge    .Lmm_red
    /* ---- int8 dot of block ---- */
    add     x10, x25, x3
    add     x11, x24, x3
    prfm    pldl1strm, [x10, #32]         /* xq rows are only K bytes: 1 block ahead */
    prfm    pldl1strm, [x11, #128]        /* w streams across rows: 4 blocks ahead.
                                             Measured on Pi4 (A72): prefill +4%, decode
                                             neutral; scale-hoisting variant REGRESSED
                                             decode -32% (kills h2f-under-load-latency
                                             overlap) — see 05-perf-tuning §5. */
.if ISA_SVE
    /* wave-10: FEAT_SVE block dot — VL-agnostic chunk loop (chunk = min(VL,32)
     * and predicate p1 hoisted at .Lmm_row).  SDOT accumulates the 4-way int8
     * products into z0.s lanes; scvtf+faddv yields the EXACT float sum (block
     * dot <= 32*127*127 < 2^24 so every partial is an exact integer), fcvtas
     * returns the int32 w0 the portable scale/fmla path below consumes —
     * bit-identical to the SDOT/sshll paths.  Verified vs a scalar reference
     * across qemu VL=256/128/512 (neoverse-v1/n2/max). */
    mov      z0.d, #0
    mov      x14, xzr
.Lsve_blk:
    ld1b     { z1.b }, p1/z, [x10, x14]
    ld1b     { z2.b }, p1/z, [x11, x14]
    sdot     z0.s, z1.b, z2.b
    add      x14, x14, x16
    cmp      x14, #32
    b.lt     .Lsve_blk
    scvtf    z3.s, p0/m, z0.s
    faddv    s0, p0, z3.s
    fcvtas   w0, s0                       /* exact int32 block dot */
.else
    ld1     {v0.16b, v1.16b}, [x10]       /* xq 32B */
    ld1     {v2.16b, v3.16b}, [x11]       /* w  32B */
    /* m160: RUNTIME dotprod dispatch -- one binary, best path per CPU.
     * g_has_dotprod is set once at model_init from cpu_check_dotprod();
     * 0 (default / v80 baseline / tests) takes the portable sshll path,
     * 1 (A76+) takes the SDOT path.  The SDOT path is assembled under
     * .arch_extension dotprod so a v80 build still contains it. */
    adrp    x9, g_has_dotprod
    add     x9, x9, :lo12:g_has_dotprod
    ldr     w9, [x9]
    cbnz    w9, .Lmm_blk_sdot
    sshll   v4.8h, v0.8b, #0
    sshll2  v5.8h, v0.16b, #0
    sshll   v6.8h, v2.8b, #0
    sshll2  v7.8h, v2.16b, #0
    sshll   v10.8h, v1.8b, #0
    sshll2  v11.8h, v1.16b, #0
    sshll   v12.8h, v3.8b, #0
    sshll2  v13.8h, v3.16b, #0
    movi    v14.2d, #0
    movi    v16.2d, #0                /* m151: 2nd accumulator (v16 temp, dead
                                         by the bl h2f below) -- splits the
                                         8-deep smlal dependency chain into two
                                         4-deep chains for A72 ILP (jpr5 il16
                                         interleave idea, 2-way) */
    smlal   v14.4s, v4.4h, v6.4h
    smlal2  v14.4s, v4.8h, v6.8h
    smlal   v14.4s, v5.4h, v7.4h
    smlal2  v14.4s, v5.8h, v7.8h
    smlal   v16.4s, v10.4h, v12.4h
    smlal2  v16.4s, v10.8h, v12.8h
    smlal   v16.4s, v11.4h, v13.4h
    smlal2  v16.4s, v11.8h, v13.8h
    addv    s15, v14.4s
    addv    s16, v16.4s
    fmov    w0, s15
    fmov    w1, s16
    add     w0, w0, w1                /* exact int32 block dot */
    b       .Lmm_blk_dotdone
.Lmm_blk_sdot:
    .arch_extension dotprod
    /* FEAT_DotProd: two SDOTs replace the eight SSHLL + eight SMLAL of the
       portable path for the 32-byte int8 block dot.  Runtime-selected via
       g_has_dotprod so one v80-built binary uses SDOT on A76+ and sshll on
       A72 (same code, one branch). */
    movi    v14.2d, #0
    sdot    v14.4s, v0.16b, v2.16b
    sdot    v14.4s, v1.16b, v3.16b
    addv    s15, v14.4s
    fmov    w0, s15                       /* exact int32 block dot */
.Lmm_blk_dotdone:
.endif
    /* ---- combined scale f = s_w[b] * s_x[b] ---- */
    cbnz    w8, .Lmm_sc16                 /* m155: hoisted flag (x8) */
    ldr     s1, [x13, x2, lsl #2]         /* fp32 w scale */
    b       .Lmm_scok
.Lmm_sc16:
    mov     x6, x0                        /* park int dot */
    ldrh    w0, [x13, x2, lsl #1]
    bl      h2f
    fmov    s1, s0                        /* w-scale (fp16) -> s1 */
    mov     x0, x6
    b       .Lmm_scok
.Lmm_scok:
    ldr     s2, [x26, x2, lsl #2]         /* x scale f32 */
    fmul    s1, s1, s2
    scvtf   s2, w0                        /* dot -> float */
    fmla    v8.4s, v2.4s, v1.4s           /* lane0 += dot*f ; others 0*0 */
    add     x3, x3, #32
    add     x2, x2, #1
    b       .Lmm_blk
.Lmm_red:
    mov     s0, v8.s[0]
    str     s0, [x21], #4
    add     x24, x24, x23
    subs    x20, x20, #1
    b.ne    .Lmm_row
.Lmm_exit:
    ldp     q14, q15, [sp, #192]
    ldp     q12, q13, [sp, #160]
    ldp     q10, q11, [sp, #128]
    ldp     q8, q9, [sp, #96]
    ldp     x29, x30, [sp, #80]
    ldp     x27, x28, [sp, #64]
    ldp     x25, x26, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #240
    ret

/* --------------------------------------------------------------------
 * void matmul_q8_0_prep(W x0, K x1, rows x2, dst x3) — reorder q8_0 weight
 * rows into the SMMLA 2-row-pair layout (matmul.S ISA_I8MM path):
 *   dst[pair*2K + b*64 + s*16 + 0..8)   = W[2p][b*32+8s .. +8)
 *   dst[pair*2K + b*64 + s*16 + 8..16)  = W[2p+1][b*32+8s .. +8)
 * floor(rows/2) pairs (odd tail row stays in the original layout — the
 * kernel's tail path reads it there).  Scales are NOT moved (the kernel
 * indexes them in the original W via row_stride, fp16/fp32 per flag).
 * Caller-saved registers only; no bl inside. */
matmul_q8_0_prep:
    adrp    x9, g_fp16_scales
    add     x9, x9, :lo12:g_fp16_scales
    ldr     w9, [x9]
    mov     x12, #4                       /* K>>4 = fp16 scale bytes/row */
    cbnz    w9, .Lmp_st
    mov     x12, #3                       /* K>>3 = fp32 */
.Lmp_st:
    lsr     x9, x1, x12
    add     x9, x1, x9                    /* row_stride */
    mov     x10, x2
    lsr     x11, x10, #1                  /* pairs */
    cbz     x11, .Lmp_ret
    lsl     x13, x1, #1                   /* dst pair_stride = 2K */
    mov     x14, xzr                      /* p */
.Lmp_pair:
    mov     x15, x14
    lsl     x15, x15, #1                  /* 2p */
    madd    x15, x15, x9, x0              /* src0 = W + 2p*row_stride */
    add     x16, x15, x9                  /* src1 = src0 + row_stride */
    madd    x17, x14, x13, x3             /* dst pair base */
    lsr     x18, x1, #5                   /* nb */
    mov     x8, xzr                       /* b */
.Lmp_blk:
    cmp     x8, x18
    b.ge    .Lmp_blk_done
    lsl     x10, x8, #5                   /* b*32 */
    /* REGISTER-OFFSET loads [x15/x16, x10]: different addressing mode than
     * the accumulator form, which qemu miscompiles for the src1 side
     * (round-89 microtest — ldr [x23] returned stale data 2-3 slices back) */
    ldr     x6, [x16, x10]                /* W1 slice 0 */
    ldr     x7, [x15, x10]                /* W0 slice 0 */
    str     x7, [x17]
    str     x6, [x17, #8]
    add     x10, x10, #8
    ldr     x6, [x16, x10]
    ldr     x7, [x15, x10]
    str     x7, [x17, #16]
    str     x6, [x17, #24]
    add     x10, x10, #8
    ldr     x6, [x16, x10]
    ldr     x7, [x15, x10]
    str     x7, [x17, #32]
    str     x6, [x17, #40]
    add     x10, x10, #8
    ldr     x6, [x16, x10]
    ldr     x7, [x15, x10]
    str     x7, [x17, #48]
    str     x6, [x17, #56]
    add     x8, x8, #1
    add     x17, x17, #64
    b       .Lmp_blk
.Lmp_blk_done:
    add     x14, x14, #1
    add     x15, x15, x9, lsl #1          /* src0 += 2*row_stride */
    add     x16, x16, x9, lsl #1
    add     x17, x17, x13                 /* dst += 2K */
    cmp     x14, x11
    b.lt    .Lmp_pair
.Lmp_ret:
    ret

/* float dot_f32_avx2(a x0, b x1, n x2) -> s0 */
dot_f32_avx2:
.if ISA_SVE
    /* m146: FEAT_SVE f32 dot -- VL-agnostic mirror of the NEON path below;
     * whilelt tail predicate + predicated fmla accumulate + faddv reduce.
     * This is the QK/VO dot inner of gqa_attn_range (attention hot path). */
    lsl     x2, x2, #2                   /* bytes */
    lsr     x6, x2, #2                   /* n elements */
    cntw    x8                           /* x8 = VL lanes */
    mov     x5, xzr
    mov     z0.s, #0
.Ldtv_lp:
    cmp     x5, x6
    b.hs    .Ldtv_red
    whilelt p1.s, x5, x6
    ld1w    z2.s, p1/z, [x0, x5, lsl #2]
    ld1w    z3.s, p1/z, [x1, x5, lsl #2]
    fmla    z0.s, p1/m, z2.s, z3.s
    add     x5, x5, x8
    b       .Ldtv_lp
.Ldtv_red:
    ptrue   p0.s
    faddv   s0, p0, z0.s
    ret
.else
    lsl     x2, x2, #2
    add     x4, x0, x2                      /* end pointer */
    movi    v0.2d, #0
    movi    v1.2d, #0
.Ldt_lp:
    cmp     x0, x4
    b.hs    .Ldt_red
    prfm    pldl1strm, [x0, #64]
    prfm    pldl1strm, [x1, #64]
    ld1     {v2.4s, v3.4s}, [x0], #32
    ld1     {v4.4s, v5.4s}, [x1], #32
    fmla    v0.4s, v2.4s, v4.4s
    fmla    v1.4s, v3.4s, v5.4s
    b       .Ldt_lp
.Ldt_red:
    fadd    v0.4s, v0.4s, v1.4s
    faddp   v0.4s, v0.4s, v0.4s
    mov     s1, v0.s[1]                   /* NOT s1==v1.lane0! fold halves */
    fadd    s0, s0, s1
    ret
.endif

/* void saxpy_f32_avx2(dst x0, src x1, n x2, alpha s0) */
saxpy_f32_avx2:
    lsl     x2, x2, #2
    dup     v0.4s, v0.s[0]
    add     x4, x0, x2
.Lsx_lp:
    cmp     x0, x4
    b.hs    .Lsx_done
    ld1     {v1.4s, v2.4s}, [x0], #32
    ld1     {v3.4s, v4.4s}, [x1], #32
    fmla    v1.4s, v0.4s, v3.4s
    fmla    v2.4s, v0.4s, v4.4s
    stp     q1, q2, [x0, #-32]
    b       .Lsx_lp
.Lsx_done:
    ret

    .section .rodata
    .align 4
/* SMMLA [xs||xs] TBL indices: slice s -> bytes [8s..8s+8) repeated */
smmla_idx:
    .byte 0,1,2,3,4,5,6,7,     0,1,2,3,4,5,6,7
    .byte 8,9,10,11,12,13,14,15, 8,9,10,11,12,13,14,15
    .byte 16,17,18,19,20,21,22,23, 16,17,18,19,20,21,22,23
    .byte 24,25,26,27,28,29,30,31, 24,25,26,27,28,29,30,31
    .set C_127,    0
    .set C_1PN127, 4
    .set C_2PN24,  8
mm_c:
    .float 127.0
    .float 0.007874015748031496
    .float 5.9604644775390625e-8

    .section .bss
    .globl  g_has_dotprod              /* m160: runtime dotprod dispatch flag,
                                           set once at model_init from
                                           cpu_check_dotprod(); 0 = sshll path */
g_has_dotprod:
    .space  4
    .align 6
g_fp16_scales: .space 8
    .align 6
.globl g_prep_dbg
g_prep_dbg: .space 512                    /* scratch dump buffer (microtests) */
    .align 3
g_i8mm_prep: .space 8
    .align 6
.globl q8_xq                     /* quantize_x_q8_0 output int8[K] — exported for m4h test / zapp_llm */
q8_xq:  .space 16384
    .align 6
.globl q8_xs                     /* q8_0 x-scales f32[K/32] — exported for m4h test / zapp_llm */
q8_xs:  .space 2048


    .text
/* ---- m159: Q8B-style row tiling for PREFILL (B prompt vectors), arm64.
 * matmul_q8_tiled(W a0, X a1, xs a2, ws a3, out a4, K a5, rows a6, B a7):
 *   out[b*rows+row] = sum_blk dot32(W[row][blk], X[b][blk]) * ws[blk] * xs[b*nb+blk].
 * Row-OUTER / B-inner keeps each W row hot in L1 across all B tokens (W streamed
 * ~once for the whole prefill instead of B times).  Inline sshll/smlal 32B int8
 * dot (baseline v80, no dotprod).  Mirrors shared/riscv64 matmul_q8_tiled. ---- */
    .globl  matmul_q8_tiled
    .type   matmul_q8_tiled, @function
matmul_q8_tiled:
    stp     x19, x20, [sp, #-160]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x26, [sp, #48]
    stp     x27, x28, [sp, #64]
    stp     x29, x30, [sp, #80]
    stp     q8, q9,  [sp, #96]           /* m160: the inline dot clobbers
                                             v8-v13 (callee-saved); save them */
    stp     q10, q11, [sp, #112]
    stp     q12, q13, [sp, #128]
    mov     x19, x0                         /* W */
    mov     x20, x1                         /* X (B*K) */
    mov     x21, x2                         /* xs (B*nb) */
    mov     x22, x3                         /* ws (nb) */
    mov     x23, x4                         /* out (B*rows) */
    mov     x24, x5                         /* K */
    mov     x25, x6                         /* rows */
    mov     x26, x7                         /* B */
    lsr     x27, x24, #5                    /* nb */
    cbz     x26, .Lqt_done
    mov     x28, xzr                        /* row */
.Lqt_row:
    mov     x11, xzr                        /* b */
.Lqt_b:
    mov     x12, xzr                        /* blk */
    movi    v16.2d, #0                      /* sum accumulator (v16 lane0 = s16) */
.Lqt_blk:
    mov     x9, x28
    mul     x9, x9, x24
    add     x10, x19, x9                    /* Wrow (recomputed: no call clobbers here) */
    mov     x9, x11
    mul     x9, x9, x24
    add     x14, x20, x9
    lsl     x15, x12, #5
    add     x14, x14, x15                   /* X[b][blk] */
    lsl     x15, x12, #5
    add     x16, x10, x15                   /* Wrow[blk] */
    ld1     {v0.16b, v1.16b}, [x16]
    ld1     {v2.16b, v3.16b}, [x14]
    sshll   v4.8h, v0.8b, #0
    sshll2  v5.8h, v0.16b, #0
    sshll   v6.8h, v2.8b, #0
    sshll2  v7.8h, v2.16b, #0
    sshll   v8.8h, v1.8b, #0
    sshll2  v9.8h, v1.16b, #0
    sshll   v10.8h, v3.8b, #0
    sshll2  v11.8h, v3.16b, #0
    movi    v12.2d, #0
    smlal   v12.4s, v4.4h, v6.4h
    smlal2  v12.4s, v4.8h, v6.8h
    smlal   v12.4s, v5.4h, v7.4h
    smlal2  v12.4s, v5.8h, v7.8h
    smlal   v12.4s, v8.4h, v10.4h
    smlal2  v12.4s, v8.8h, v10.8h
    smlal   v12.4s, v9.4h, v11.4h
    smlal2  v12.4s, v9.8h, v11.8h
    addv    s13, v12.4s
    fmov    w0, s13                         /* int32 block dot */
    lsl     x15, x12, #2
    add     x16, x22, x15
    ldr     s1, [x16]                       /* ws[blk] */
    madd    x15, x11, x27, x12              /* b*nb+blk */
    lsl     x15, x15, #2
    add     x16, x21, x15
    ldr     s2, [x16]                       /* xs[b*nb+blk] */
    fmul    s1, s1, s2
    scvtf   s3, w0
    fmul    s3, s3, s1
    fadd    v16.4s, v16.4s, v3.4s           /* sum += dot*ws*xs (lane0) */
    add     x12, x12, #1
    cmp     x12, x27
    blt     .Lqt_blk
    madd    x15, x11, x25, x28              /* b*rows+row */
    lsl     x15, x15, #2
    add     x16, x23, x15
    str     s16, [x16]
    add     x11, x11, #1
    cmp     x11, x26
    blt     .Lqt_b
    add     x28, x28, #1
    cmp     x28, x25
    blt     .Lqt_row
.Lqt_done:
    ldp     x29, x30, [sp, #80]
    ldp     q12, q13, [sp, #128]
    ldp     q10, q11, [sp, #112]
    ldp     q8, q9,  [sp, #96]
    ldp     x27, x28, [sp, #64]
    ldp     x25, x26, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp]
    add     sp, sp, #160
    ret
    .size   matmul_q8_tiled, .-matmul_q8_tiled
