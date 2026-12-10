/*
 * math.S — arm64 port of shared/math.asm (AVX2/FMA -> NEON/scalar FP).
 * Names + arg order identical to the x86 original (rdi->x0 .. xmm0->s0/d0).
 * fast_expf clobbers v0..v5 only (softmax/silu keep accumulators in v8..v10).
 */
    .include "constants.inc"

    .text

    .globl fast_expf_avx2
    .globl fast_expf_scalar
    .globl fast_sincos_f64
    .globl fast_sincosf
    .globl log_f64
    .globl exp_f64
    .globl init_rope_freqs
    .globl compute_rope_cs
    .globl rope_apply_avx2
    .globl rmsnorm_avx2
    .globl softmax_avx2
    .globl silu_mul_avx2
    .globl vec_add_avx2
    .globl argmax_f32
    .globl sample_top_p

/* float32 table offsets (mc_f) */
    .set F_ONE,     0
    .set F_EXP_HI,  4
    .set F_EXP_LO,  8
    .set F_LOG2E,   12
    .set F_LN2_HI,  16
    .set F_LN2_LO,  20
    .set F_C2,      24
    .set F_C3,      28
    .set F_C4,      32
    .set F_C5,      36
    .set F_C6,      40
    .set F_INV2P24, 44
    .set F_TINY,    48
    .set F_MINP,    52
    .set I_127,     56
    .set I_ABS,     60
    .set I_SIGN,    64
/* float64 table offsets (mc_d) */
    .set D_ONE,      0
    .set D_HALF,     8
    .set D_SQRT2,    16
    .set D_LN2,      24
    .set D_LOG2E,    32
    .set D_ELN2_HI,  40
    .set D_ELN2_LO,  48
    .set D_INV_PIO2, 56
    .set D_PIO2_HI,  64
    .set D_PIO2_LO,  72
    .set D_SIN_S1,   80
    .set D_SIN_S2,   88
    .set D_SIN_S3,   96
    .set D_SIN_S4,   104
    .set D_SIN_S5,   112
    .set D_COS_C1,   120
    .set D_COS_C2,   128
    .set D_COS_C3,   136
    .set D_COS_C4,   144
    .set D_COS_C5,   152
    .set D_INV3,     160
    .set D_INV5,     168
    .set D_INV7,     176
    .set D_INV9,     184
    .set D_INV11,    192
    .set D_INV13,    200
    .set D_E3,       208
    .set D_E4,       216
    .set D_E5,       224
    .set D_E6,       232
    .set D_E7,       240
    .set D_E8,       248
    .set D_E9,       256
    .set D_E10,      264
    .set D_LOWMASK,  272
    .set D_EXP1023,  280

/* helper macro: broadcast float const mc_f+off into v\d.4s via x9 */
.macro BC vd, off
    ldr     s15, [x9, #\off]
    dup     v\vd\().4s, v15.s[0]
.endm

/* ===================================================================
 * v0.4s = fast_expf_avx2(v0)
 * =================================================================== */
fast_expf_avx2:
    adrp    x9, mc_f
    add     x9, x9, :lo12:mc_f
    BC      4, F_EXP_LO
    fcmge   v5.4s, v0.4s, v4.4s
    fmax    v0.4s, v0.4s, v4.4s
    BC      4, F_EXP_HI
    fmin    v0.4s, v0.4s, v4.4s
    BC      4, F_LOG2E
    fmul    v1.4s, v0.4s, v4.4s
    frintn  v1.4s, v1.4s
    fcvtzs  v2.4s, v1.4s
    BC      4, F_LN2_HI
    fmls    v0.4s, v1.4s, v4.4s
    BC      4, F_LN2_LO
    fmls    v0.4s, v1.4s, v4.4s
    BC      3, F_C6
    BC      4, F_C5
    fmul    v3.4s, v3.4s, v0.4s
    fadd    v3.4s, v3.4s, v4.4s
    BC      4, F_C4
    fmul    v3.4s, v3.4s, v0.4s
    fadd    v3.4s, v3.4s, v4.4s
    BC      4, F_C3
    fmul    v3.4s, v3.4s, v0.4s
    fadd    v3.4s, v3.4s, v4.4s
    BC      4, F_C2
    fmul    v3.4s, v3.4s, v0.4s
    fadd    v3.4s, v3.4s, v4.4s
    BC      4, F_ONE
    fmul    v3.4s, v3.4s, v0.4s
    fadd    v3.4s, v3.4s, v4.4s
    fmul    v3.4s, v3.4s, v0.4s
    fadd    v3.4s, v3.4s, v4.4s
    BC      4, I_127
    add     v2.4s, v2.4s, v4.4s
    shl     v2.4s, v2.4s, #23
    fmul    v0.4s, v3.4s, v2.4s
    and     v0.16b, v0.16b, v5.16b
    ret

fast_expf_scalar:
    str     x30, [sp, #-16]!
    dup     v0.4s, v0.s[0]
    bl      fast_expf_avx2
    mov s0, v0.s[0]
    ldr     x30, [sp], #16
    ret

/* ===================================================================
 * (d0=sin, d1=cos) = fast_sincos_f64(d0) — clobbers x0, d0-d5, x9
 * =================================================================== */
fast_sincos_f64:
    adrp    x9, mc_d
    add     x9, x9, :lo12:mc_d
    ldr     d1, [x9, #D_INV_PIO2]
    fmul    d1, d0, d1
    frintn  d1, d1
    fcvtzs  x0, d1
    ldr     d2, [x9, #D_PIO2_HI]
    fnmsub d0, d1, d2, d0
    ldr     d2, [x9, #D_PIO2_LO]
    fnmsub d0, d1, d2, d0
    fmul    d2, d0, d0                      /* r^2 */
    ldr     d3, [x9, #D_SIN_S5]             /* x86 vfmadd213: acc = acc*r2 + c, high->low */
    ldr     d4, [x9, #D_SIN_S4]
    fmadd   d3, d3, d2, d4
    ldr     d4, [x9, #D_SIN_S3]
    fmadd   d3, d3, d2, d4
    ldr     d4, [x9, #D_SIN_S2]
    fmadd   d3, d3, d2, d4
    ldr     d4, [x9, #D_SIN_S1]
    fmadd   d3, d3, d2, d4
    ldr     d4, [x9, #D_ONE]
    fmadd   d3, d3, d2, d4
    fmul    d3, d3, d0                      /* sin(r) = r*poly */
    ldr     d4, [x9, #D_COS_C5]
    ldr     d5, [x9, #D_COS_C4]
    fmadd   d4, d4, d2, d5
    ldr     d5, [x9, #D_COS_C3]
    fmadd   d4, d4, d2, d5
    ldr     d5, [x9, #D_COS_C2]
    fmadd   d4, d4, d2, d5
    ldr     d5, [x9, #D_COS_C1]
    fmadd   d4, d4, d2, d5
    ldr     d5, [x9, #D_ONE]
    fmadd   d4, d4, d2, d5                  /* cos(r) */
    ands    x0, x0, #3
    b.eq    .Lsc_q0
    cmp     x0, #1
    b.eq    .Lsc_q1
    cmp     x0, #2
    b.eq    .Lsc_q2
    fneg    d0, d4                          /* q3: sin=-cos_r */
    fmov    d1, d3
    ret
.Lsc_q0:
    fmov    d0, d3
    fmov    d1, d4
    ret
.Lsc_q1:
    fmov    d0, d4
    fneg    d1, d3
    ret
.Lsc_q2:
    fneg    d0, d3
    fneg    d1, d4
    ret

fast_sincosf:
    str     x30, [sp, #-16]!
    fcvt    d0, s0
    bl      fast_sincos_f64
    fcvt    s0, d0
    fcvt    s1, d1
    ldr     x30, [sp], #16
    ret

/* ===================================================================
 * d0 = log_f64(d0)
 * =================================================================== */
log_f64:
    adrp    x9, mc_d
    add     x9, x9, :lo12:mc_d
    fmov    x1, d0
    lsr     x2, x1, #52
    sub     x2, x2, #1023
    ldr     x3, [x9, #D_LOWMASK]
    and     x1, x1, x3
    ldr     x3, [x9, #D_EXP1023]
    orr     x1, x1, x3
    fmov    d0, x1
    ldr     d1, [x9, #D_SQRT2]
    fcmp    d0, d1
    b.lo    .Llg_red
    ldr     d1, [x9, #D_HALF]
    fmul    d0, d0, d1
    add     x2, x2, #1
.Llg_red:
    ldr     d1, [x9, #D_ONE]
    fsub    d2, d0, d1
    fadd    d3, d0, d1
    fdiv    d0, d2, d3
    fmul    d2, d0, d0
    ldr     d3, [x9, #D_INV13]
    ldr     d4, [x9, #D_INV11]
    fmadd d3, d3, d2, d4
    ldr     d4, [x9, #D_INV9]
    fmadd d3, d3, d2, d4
    ldr     d4, [x9, #D_INV7]
    fmadd d3, d3, d2, d4
    ldr     d4, [x9, #D_INV5]
    fmadd d3, d3, d2, d4
    ldr     d4, [x9, #D_INV3]
    fmadd d3, d3, d2, d4
    ldr     d4, [x9, #D_ONE]
    fmadd d3, d3, d2, d4
    fmul    d3, d3, d0
    fadd    d3, d3, d3
    scvtf   d4, x2
    ldr     d5, [x9, #D_LN2]
    fmadd d3, d4, d5, d3                      /* acc + e*ln2 */
    fmov    d0, d3
    ret

/* ===================================================================
 * d0 = exp_f64(d0)
 * =================================================================== */
exp_f64:
    adrp    x9, mc_d
    add     x9, x9, :lo12:mc_d
    ldr     d1, [x9, #D_LOG2E]
    fmul    d1, d0, d1
    frintn  d1, d1
    fcvtzs  x0, d1
    ldr     d2, [x9, #D_ELN2_HI]
    fnmsub d0, d1, d2, d0
    ldr     d2, [x9, #D_ELN2_LO]
    fnmsub d0, d1, d2, d0
    ldr     d3, [x9, #D_E10]
    ldr     d4, [x9, #D_E9]
    fmadd d3, d3, d0, d4
    ldr     d4, [x9, #D_E8]
    fmadd d3, d3, d0, d4
    ldr     d4, [x9, #D_E7]
    fmadd d3, d3, d0, d4
    ldr     d4, [x9, #D_E6]
    fmadd d3, d3, d0, d4
    ldr     d4, [x9, #D_E5]
    fmadd d3, d3, d0, d4
    ldr     d4, [x9, #D_E4]
    fmadd d3, d3, d0, d4
    ldr     d4, [x9, #D_E3]
    fmadd d3, d3, d0, d4
    ldr     d4, [x9, #D_HALF]
    fmadd d3, d3, d0, d4
    ldr     d4, [x9, #D_ONE]
    fmadd d3, d3, d0, d4
    fmadd d3, d3, d0, d4
    add     x0, x0, #1023
    lsl     x0, x0, #52
    fmov    d2, x0
    fmul    d0, d3, d2
    ret

/* ===================================================================
 * void init_rope_freqs(double *out x0, uint64 head_dim x1, float theta s0)
 * =================================================================== */
init_rope_freqs:
    stp     x19, x20, [sp, #-64]!
    stp     x21, x29, [sp, #16]
    str     x30, [sp, #32]
    mov     x19, x0                         /* out */
    mov     x20, x1                         /* head_dim */
    fcvt    d0, s0
    bl      log_f64
    ucvtf   d1, x20
    fdiv    d0, d0, d1
    fneg    d0, d0
    str     d0, [sp, #40]                   /* step */
    lsr     x21, x20, #1
    mov     x20, xzr                        /* i */
.Lir_lp:
    cmp     x20, x21
    b.hs    .Lir_done
    add     x2, x20, x20
    ucvtf   d0, x2
    ldr     d1, [sp, #40]
    fmul    d0, d0, d1
    bl      exp_f64
    str     d0, [x19, x20, lsl #3]
    add     x20, x20, #1
    b       .Lir_lp
.Lir_done:
    ldr     x30, [sp, #32]
    ldp     x21, x29, [sp, #16]
    ldp     x19, x20, [sp], #64
    ret

/* ===================================================================
 * void compute_rope_cs(cos_out x0, sin_out x1, inv_freq x2, half x3, pos x4)
 * =================================================================== */
compute_rope_cs:
    stp     x19, x20, [sp, #-64]!
    stp     x21, x22, [sp, #16]
    stp     x23, x29, [sp, #32]
    str     x30, [sp, #48]
    /* d10 holds (double)pos for the loop and is read back at `fmov d0, d10`.
     * d10 IS the low 64 bits of v10, which AAPCS64 makes callee-saved, and the
     * comment a few lines down already says "callee-saved d8..d15 survive" -- the
     * function knew the rule and did not follow it.  8 bytes at [sp, #56] are the
     * last bytes of the existing 64-byte frame (56 + 8 = 64), so nothing moves. */
    str     d10, [sp, #56]
    mov     x19, x0                         /* cos_out */
    mov     x20, x1                         /* sin_out */
    mov     x21, x2                         /* inv_freq */
    mov     x22, x3                         /* half_dim */
    scvtf   d0, x4
    fmov    d10, d0                         /* (double)pos — callee-saved d8..d15 survive */
    mov     x23, xzr
.Lcr_lp:
    cmp     x23, x22
    b.hs    .Lcr_done
    fmov    d0, d10
    ldr     d1, [x21, x23, lsl #3]
    fmul    d0, d0, d1
    bl      fast_sincos_f64                 /* d0=sin, d1=cos ON RETURN ONLY */
    fcvt    s0, d0
    fcvt    s1, d1
    str     s0, [x20, x23, lsl #2]          /* sin_out[i] */
    str     s1, [x19, x23, lsl #2]          /* cos_out[i] */
    add     x5, x23, x22
    str     s0, [x20, x5, lsl #2]           /* sin[i + half] — rope_apply reads a full
                                             hd-float block per head; the replication
                                             is part of the table contract (see the
                                             stage-4 comment). The x86 host-side table
                                             came pre-replicated from the .bin; the ARM
                                             bare-metal builder must replicate too. */
    str     s1, [x19, x5, lsl #2]           /* cos[i + half] */
    add     x23, x23, #1
    b       .Lcr_lp
.Lcr_done:
    ldr     d10, [sp, #56]
    ldr     x30, [sp, #48]
    ldp     x23, x29, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #64
    ret

/* ===================================================================
 * void rope_apply_avx2(vec x0, cos_b x1, sin_b x2, n_heads x3, head_dim x4)
 * =================================================================== */
rope_apply_avx2:
    lsr     x9, x4, #1
    lsl     x9, x9, #2                      /* half bytes */
    add     x10, x9, x9                     /* head bytes */
.if ISA_SVE
    cntw     x8                           /* m143: x8 = VL lanes */
.endif
.Lra_head:
    cbz     x3, .Lra_done
    add     x11, x0, x9                     /* x2 half */
    mov     x16, xzr
    mov     x17, xzr                      /* m143: SVE elem offset */
    lsr     x18, x9, #2                   /* m143: half in elements */
    prfm    pldl1strm, [x0, #64]          /* m149: per-head prefetch (x lo/hi,
                                             cos, sin) -- Pi4/A72 accel */
    prfm    pldl1strm, [x11, #64]
    prfm    pldl1strm, [x1, #64]
    prfm    pldl1strm, [x2, #64]
.Lra_dim:
.if ISA_SVE
    /* m143: FEAT_SVE rope -- VL-agnostic; lo'=lo*cos-hi*sin, hi'=hi*cos+lo*sin */
    cmp      x17, x18
    b.hs     .Lra_next
    whilelt  p1.s, x17, x18
    ld1w     z0.s, p1/z, [x0, x17, lsl #2]   /* orig lo */
    ld1w     z1.s, p1/z, [x11, x17, lsl #2]  /* orig hi */
    ld1w     z2.s, p1/z, [x1, x17, lsl #2]
    ld1w     z3.s, p1/z, [x2, x17, lsl #2]
    fmul     z4.s, z0.s, z2.s              /* unpredicated: ld1w p1/z zeroed
                                              the inactive lanes, so tail lanes
                                              compute 0 and predicated st1w drops */
    fmls     z4.s, p1/m, z1.s, z3.s        /* gas: pred fmla/fmls OK; pred fmul
                                              needs op1==op3; unpred fmla wants
                                              an indexed operand -- see retro */
    fmul     z5.s, z1.s, z2.s
    fmla     z5.s, p1/m, z0.s, z3.s
    st1w     z4.s, p1, [x0, x17, lsl #2]
    st1w     z5.s, p1, [x11, x17, lsl #2]
    add      x17, x17, x8
    b        .Lra_dim
.else
    cmp     x16, x9
    b.hs    .Lra_next
    ldr     q0, [x0, x16]                   /* orig lo */
    ldr     q1, [x11, x16]                  /* orig hi */
    ldr     q2, [x1, x16]
    ldr     q3, [x2, x16]
    fmul    v4.4s, v0.4s, v2.4s
    fmls    v4.4s, v1.4s, v3.4s
    fmul    v5.4s, v1.4s, v2.4s
    fmla    v5.4s, v0.4s, v3.4s
    str     q4, [x0, x16]
    str     q5, [x11, x16]
    add     x16, x16, #16
    b       .Lra_dim
.endif
.Lra_next:
    add     x0, x0, x10
    sub     x3, x3, #1
    b       .Lra_head
.Lra_done:
    ret

/* ===================================================================
 * void rmsnorm_avx2(out x0, x x1, w x2, n x3, eps s0)
 * =================================================================== */
rmsnorm_avx2:
    stp     x19, x20, [sp, #-64]!
    stp     x21, x29, [sp, #16]
    str     x30, [sp, #32]
    /* v8 carries eps for the whole function (`fmov s8, s0` below, read back at
     * `fmov s0, s8`), and s8 IS the low half of v8 -- so the callee-saved v8 is
     * written before anything preserves it.  check_abi has flagged this since
     * round 59 and it is real: the caller's v8 arrives destroyed.  16 bytes at
     * [sp, #48] fit inside the existing 64-byte frame (48 + 16 = 64 exactly), so
     * the frame does not grow.  A `str`/`ldr` pair rather than `stp`/`ldp` because
     * only one register needs saving. */
    str     q8, [sp, #48]
    mov     x19, x0                         /* out */
    mov     x20, x1                         /* x */
    mov     x21, x2                         /* w */
    fmov    s8, s0                          /* eps in s8 (never reused) */
    lsl     x2, x3, #2                      /* n_bytes */
    mov     x10, xzr
    mov     x4, x20                         /* walk ptr */
    add     x3, x20, x2                     /* end */
.if ISA_SVE
    /* m144: FEAT_SVE rmsnorm -- VL-agnostic two-pass mirror of the NEON path
     * below (.else).  cntw/whilelt is the wave-10 pattern (matmul.S): whilelt
     * builds the tail predicate so n need not be a multiple of VL; faddv
     * reduces the squares; inv = 1/sqrt(mean+eps); pass 2 writes out = w*x*inv.
     * Only caller-saved z0-z3/x16 are touched (v8 still saved by the prologue). */
    cntw     x16
    lsr      x16, x16, #2                /* x16 = VL ELEMENTS (Capy #6: whilelt
                                           p1.s increments 1/lane, so walk by
                                           element index, not bytes) */
    lsr      x3, x2, #2                  /* x3 = n element count (was byte end) */
    mov      x4, xzr                     /* element index */
    mov      z1.s, #0
.Lrnv_ss:
    cmp      x4, x3
    b.hs     .Lrnv_red
    whilelt  p1.s, x4, x3
    ld1w     z0.s, p1/z, [x20, x4, lsl #2]
    fmla     z1.s, p1/m, z0.s, z0.s
    add      x4, x4, x16
    b        .Lrnv_ss
.Lrnv_red:
    ptrue    p0.s
    faddv    s1, p0, z1.s                /* sum(x^2), all-true predicate */
    lsr      x4, x2, #2                  /* n */
    ucvtf    d2, x4
    fcvt     s2, d2
    fdiv     s1, s1, s2                  /* mean(x^2) */
    fmov     s0, s8                      /* eps */
    fadd     s1, s1, s0
    fsqrt    s1, s1
    fmov     s0, #1.0
    fdiv     s1, s0, s1                  /* inv_rms */
    fmov     w8, s1                       /* inv bits -> w8 */
    dup      z2.s, w8                     /* SVE broadcast: inv to ALL z2.s lanes
                                             (NEON v2.4s only fills 128 bits, zeroing
                                             the upper z2 at VL>128 -- Capy #5) */
    mov      x4, xzr                     /* element index for pass 2 */
.Lrnv_sc:
    cmp      x4, x3
    b.hs     .Lrn_done
    whilelt  p1.s, x4, x3
    ld1w     z0.s, p1/z, [x20, x4, lsl #2]
    ld1w     z3.s, p1/z, [x21, x4, lsl #2]
    fmul     z0.s, z0.s, z2.s
    fmul     z0.s, z0.s, z3.s
    st1w     z0.s, p1, [x19, x4, lsl #2]
    add      x4, x4, x16
    b        .Lrnv_sc
.else
    movi    v1.2d, #0
    movi    v2.2d, #0
    movi    v3.2d, #0
    movi    v4.2d, #0
.Lrn_ss:
    cmp     x4, x3
    b.hs    .Lrn_red
    prfm    pldl1strm, [x4, #64]         /* m149: Pi4/A72 prefetch (matmul/dot
                                            already had it; rmsnorm/rope did not) */
    ldr     q5, [x4], #16
    fmla    v1.4s, v5.4s, v5.4s
    ldr     q5, [x4], #16
    fmla    v2.4s, v5.4s, v5.4s
    ldr     q5, [x4], #16
    fmla    v3.4s, v5.4s, v5.4s
    ldr     q5, [x4], #16
    fmla    v4.4s, v5.4s, v5.4s
    b       .Lrn_ss
.Lrn_red:
    fadd    v1.4s, v1.4s, v2.4s
    fadd    v3.4s, v3.4s, v4.4s
    fadd    v1.4s, v1.4s, v3.4s
    faddp   v1.4s, v1.4s, v1.4s
    mov     s2, v1.s[1]
    fadd    s1, s1, s2
    lsr     x4, x2, #2                      /* n */
    ucvtf   d2, x4
    fcvt    s2, d2
    fdiv    s1, s1, s2                      /* mean(x^2) */
    fmov    s0, s8                        /* eps, not caller's d8 */
    fadd    s1, s1, s0
    fsqrt   s1, s1
    fmov    s0, #1.0
    fdiv    s1, s0, s1                      /* inv_rms */
    dup     v1.4s, v1.s[0]
    mov     x4, x20
    mov     x5, x19
    mov     x6, x21
    add     x3, x20, x2
.Lrn_sc:
    cmp     x4, x3
    b.hs    .Lrn_done
    prfm    pldl1strm, [x4, #64]         /* m149: prefetch x + weights */
    prfm    pldl1strm, [x6, #64]
    ldr     q2, [x4], #16
    ldr     q3, [x4], #16
    fmul    v2.4s, v2.4s, v1.4s
    fmul    v3.4s, v3.4s, v1.4s
    ldr     q4, [x6], #16
    ldr     q5, [x6], #16
    fmul    v2.4s, v2.4s, v4.4s
    fmul    v3.4s, v3.4s, v5.4s
    str     q2, [x5], #16
    str     q3, [x5], #16
    b       .Lrn_sc
.endif
.Lrn_done:
    ldr     q8, [sp, #48]
    ldr     x30, [sp, #32]
    ldp     x21, x29, [sp, #16]
    ldp     x19, x20, [sp], #64
    ret

/* ===================================================================
 * void softmax_avx2(float *x x0, uint64 n x1)
 * =================================================================== */
softmax_avx2:
    stp     x19, x20, [sp, #-96]!
    stp     x21, x22, [sp, #16]
    stp     x29, x30, [sp, #32]
    stp     q8, q9, [sp, #48]               /* max bcast / accum (full 128b) */
    /* s10 is written by `mov s10, v9.s[1]` in the horizontal-add step and read
     * back there too, so v10's low half is live across the whole function.  The
     * frame was full at 80 bytes with q8/q9 at 48..79, so it grows to 96 and the
     * new slot goes ABOVE everything existing -- every [sp, #N] below keeps its
     * meaning, which is the only way to widen a frame without touching the body. */
    str     q10, [sp, #80]
    mov     x19, x0                         /* x */
    mov     x20, x1                         /* n */
    /* pass 1: max (scalar) */
    ldr     s8, [x19]
    mov     x2, #1
.Lsm_max:
    cmp     x2, x20
    b.hs    .Lsm_max_done
    ldr     s9, [x19, x2, lsl #2]
    fmax    s8, s8, s9
    add     x2, x2, #1
    b       .Lsm_max
.Lsm_max_done:
    dup     v8.4s, v8.s[0]                  /* broadcast max */
    movi    v9.2d, #0                       /* sum accumulator */
    mov     x2, xzr                         /* i */
.Lsm_exp4:
    add     x3, x2, #4
    cmp     x3, x20
    b.gt    .Lsm_tail
    mov     x4, x2, lsl #2
    ldr     q0, [x19, x4]
    fsub    v0.4s, v0.4s, v8.4s
    bl      fast_expf_avx2
    str     q0, [x19, x4]
    fadd    v9.4s, v9.4s, v0.4s
    mov     x2, x3
    b       .Lsm_exp4
.Lsm_tail:
    faddp   v9.4s, v9.4s, v9.4s
    mov     s10, v9.s[1]
    fadd    s9, s9, s10
.Lsm_1:
    cmp     x2, x20
    b.hs    .Lsm_norm
    ldr     s0, [x19, x2, lsl #2]
    fsub    s0, s0, s8                      /* s8 low lane = max (broadcast view) */
    bl      fast_expf_scalar
    str     s0, [x19, x2, lsl #2]
    fadd    s9, s9, s0
    add     x2, x2, #1
    b       .Lsm_1
.Lsm_norm:
    fmov    s0, #1.0
    fdiv    s9, s0, s9                      /* inv_sum */
    dup     v9.4s, v9.s[0]
    mov     x2, xzr
.Lsm_n4:
    add     x3, x2, #4
    cmp     x3, x20
    b.gt    .Lsm_n1
    mov     x4, x2, lsl #2
    ldr     q0, [x19, x4]
    fmul    v0.4s, v0.4s, v9.4s
    str     q0, [x19, x4]
    mov     x2, x3
    b       .Lsm_n4
.Lsm_n1:
    cmp     x2, x20
    b.hs    .Lsm_done
    ldr     s0, [x19, x2, lsl #2]
    fmul    s0, s0, s9
    str     s0, [x19, x2, lsl #2]
    add     x2, x2, #1
    b       .Lsm_n1
.Lsm_done:
    ldr     q10, [sp, #80]
    ldp     q8, q9, [sp, #48]
    ldp     x29, x30, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #96
    ret

/* ===================================================================
 * void silu_mul_avx2(gate x0, up x1, n x2) — n multiple of 4
 * =================================================================== */
silu_mul_avx2:
    stp     x19, x20, [sp, #-112]!
    stp     x21, x29, [sp, #16]
    stp     x30, xzr, [sp, #32]
    stp     q8, q9, [sp, #48]
    stp     q10, q11, [sp, #80]
    mov     x19, x0                         /* gate (in/out) */
    adrp    x9, mc_f
    add     x9, x9, :lo12:mc_f
    BC      8, I_ABS
    BC      9, I_SIGN
    BC      10, F_ONE
    lsl     x2, x2, #2                      /* n_bytes */
    add     x21, x0, x2                     /* gate end */
    mov     x20, x1                         /* up */
.Lsu_lp:
    cmp     x0, x21
    b.hs    .Lsu_done
    ldr     q6, [x0], #16
    ldr     q7, [x20], #16
    and     v0.16b, v6.16b, v8.16b          /* |x| */
    eor     v0.16b, v0.16b, v9.16b          /* -|x| */
    bl      fast_expf_avx2                  /* v0 = e in [0,1] */
    movi    v11.2d, #0
    fcmgt   v11.4s, v11.4s, v6.4s           /* lanes x<0 -> all-1s */
    bsl     v11.16b, v0.16b, v10.16b        /* num = x<0 ? e : 1.0 */
    fadd    v0.4s, v0.4s, v10.4s            /* 1+e */
    fmul    v1.4s, v11.4s, v6.4s            /* x*num */
    fdiv    v1.4s, v1.4s, v0.4s             /* silu */
    fmul    v1.4s, v1.4s, v7.4s             /* silu*up */
    str     q1, [x0, #-16]
    b       .Lsu_lp
.Lsu_done:
    ldp     q10, q11, [sp, #80]
    ldp     q8, q9, [sp, #48]
    ldp     x30, xzr, [sp, #32]
    ldp     x21, x29, [sp, #16]
    ldp     x19, x20, [sp], #112
    ret

/* ===================================================================
 * void vec_add_avx2(dst x0, src x1, n x2)
 * =================================================================== */
vec_add_avx2:
    lsl     x2, x2, #2
    add     x4, x0, x2
.Lva_lp:
    cmp     x0, x4
    b.hs    .Lva_done
    ldr     q0, [x0], #16
    ldr     q1, [x1], #16
    fadd    v0.4s, v0.4s, v1.4s
    str     q0, [x0, #-16]
    b       .Lva_lp
.Lva_done:
    ret

/* ===================================================================
 * uint64 argmax_f32(const float *x x0, uint64 n x1)
 * =================================================================== */
argmax_f32:
    mov     x2, xzr
    ldr     s1, [x0]
    mov     x3, #1
.Lam_lp:
    cmp     x3, x1
    b.hs    .Lam_done
    ldr     s0, [x0, x3, lsl #2]
    fcmp    s0, s1
    b.ls    .Lam_next
    fmov    s1, s0
    mov     x2, x3
.Lam_next:
    add     x3, x3, #1
    b       .Lam_lp
.Lam_done:
    mov     x0, x2
    ret

/* ===================================================================
 * uint64 sample_top_p(logits x0, probs x1, vocab x2, temp s0, topp s1, rng x3)
 * =================================================================== */
sample_top_p:
    stp     x19, x20, [sp, #-112]!
    stp     x21, x22, [sp, #16]
    stp     x29, x30, [sp, #32]
    str     s1, [sp, #48]                   /* topp */
    /* s8 is reloaded twice in the top-p cutoff loop (`mov s8, v6.s[0]`, then
     * `fcmp s8, s0`), and s8 is the low half of callee-saved v8.  16 bytes at
     * [sp, #56] sit inside the existing 112-byte frame with room to spare. */
    str     q8, [sp, #56]
    mov     x19, x0                         /* logits */
    mov     x20, x1                         /* probs */
    mov     x21, x2                         /* vocab */
    mov     x22, x3                         /* &rng */
    adrp    x9, mc_f
    add     x9, x9, :lo12:mc_f
    fmov    s2, #1.0
    fdiv    s2, s2, s0                      /* inv_temp */
    mov     x4, xzr
.Lsp_sc:
    cmp     x4, x21
    b.hs    .Lsp_sm
    ldr     s3, [x19, x4, lsl #2]
    fmul    s3, s3, s2
    str     s3, [x20, x4, lsl #2]
    add     x4, x4, #1
    b       .Lsp_sc
.Lsp_sm:
    mov     x0, x20
    mov     x1, x21
    bl      softmax_avx2
    adrp    x9, mc_f                       /* softmax may clobber x9 */
    add     x9, x9, :lo12:mc_f
    ldr     x5, [x22]
    lsr     x6, x5, #12
    eor     x5, x5, x6
    lsl     x6, x5, #25
    eor     x5, x5, x6
    lsr     x6, x5, #27
    eor     x5, x5, x6
    str     x5, [x22]
    ldr     x7, =0x2545F4914F6CDD1D
    mul     x5, x5, x7
    lsr     x5, x5, #40
    ucvtf   s0, x5
    ldr     s3, [x9, #F_INV2P24]
    fmul    s0, s0, s3                      /* u in [0,1) */
    ldr     s4, [sp, #48]
    fmov    s5, #1.0
    fsub    s5, s5, s4                      /* 1-topp */
    ldr     s6, [x9, #F_TINY]
    fcmp    s5, s6
    b.ls    .Lsp_full
    ldr     s3, [x20]
    mov     x4, #1
.Lsp_mp:
    cmp     x4, x21
    b.hs    .Lsp_mpd
    ldr     s7, [x20, x4, lsl #2]
    fmax    s3, s3, s7
    add     x4, x4, #1
    b       .Lsp_mp
.Lsp_mpd:
    ldr     s8, [x9, #F_MINP]
    fmul    s3, s3, s8
    fmul    s3, s3, s5                      /* threshold */
    movi    v6.2d, #0
    mov     x4, xzr
.Lsp_ks:
    cmp     x4, x21
    b.hs    .Lsp_ksd
    ldr     s7, [x20, x4, lsl #2]
    fcmp    s7, s3
    b.lo    .Lsp_kss
    fadd    v6.4s, v6.4s, v7.4s
.Lsp_kss:
    add     x4, x4, #1
    b       .Lsp_ks
.Lsp_ksd:
    mov s6, v6.s[0]
    fmul    s0, s0, s6                      /* target */
    movi    v6.2d, #0
    mov     x4, xzr
    mov     x10, xzr
.Lsp_cdf:
    cmp     x4, x21
    b.hs    .Lsp_retlast
    ldr     s7, [x20, x4, lsl #2]
    fcmp    s7, s3
    b.lo    .Lsp_next
    mov     x10, x4
    fadd    v6.4s, v6.4s, v7.4s
    mov s8, v6.s[0]
    fcmp    s8, s0
    b.ge    .Lsp_retx
.Lsp_next:
    add     x4, x4, #1
    b       .Lsp_cdf
.Lsp_retlast:
    mov     x4, x10
    b       .Lsp_retx
.Lsp_full:
    movi    v6.2d, #0
    mov     x4, xzr
.Lsp_fl:
    cmp     x4, x21
    b.hs    .Lsp_rend
    ldr     s7, [x20, x4, lsl #2]
    fadd    v6.4s, v6.4s, v7.4s
    mov s8, v6.s[0]
    fcmp    s8, s0
    b.ge    .Lsp_retx
    add     x4, x4, #1
    b       .Lsp_fl
.Lsp_rend:
    sub     x4, x21, #1
.Lsp_retx:
    mov     x0, x4
    ldr     q8, [sp, #56]
    ldp     x29, x30, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #112
    ret

    .section .rodata
    .align 4
mc_f:
    .float 1.0                  /* F_ONE */
    .float 88.3762626647949      /* F_EXP_HI */
    .float -87.3365447504000     /* F_EXP_LO */
    .float 1.4426950408889634    /* F_LOG2E */
    .float 0.693359375           /* F_LN2_HI */
    .float -0.000212194440       /* F_LN2_LO */
    .float 0.5                   /* F_C2 */
    .float 0.1666666716337204    /* F_C3 */
    .float 0.0416666679084301    /* F_C4 */
    .float 0.008333333767950535  /* F_C5 */
    .float 0.0013888889225199819 /* F_C6 */
    .float 5.960464477539063e-8  /* F_INV2P24 */
    .float 1.0e-5               /* F_TINY */
    .float 1.0                  /* F_MINP */
    .word 127                   /* I_127 */
    .word 0x7FFFFFFF            /* I_ABS */
    .word 0x80000000            /* I_SIGN */
    .align 4
mc_d:
    .double 1.0                          /* D_ONE */
    .double 0.5                          /* D_HALF */
    .double 1.4142135623730951           /* D_SQRT2 */
    .double 0.69314718055994530942       /* D_LN2 */
    .double 1.44269504088896340736       /* D_LOG2E */
    .double 0.69314718055994530942       /* D_ELN2_HI */
    .double 0.0                          /* D_ELN2_LO */
    .double 0.63661977236758134308       /* D_INV_PIO2 */
    .quad 0x3FF921FB54400000           /* D_PIO2_HI */
    .quad 0x3DD0B4611A626331           /* D_PIO2_LO */
    .double -0.16666666666666666667      /* D_SIN_S1 */
    .double  0.00833333333333333333      /* D_SIN_S2 */
    .double -0.00019841269841269841      /* D_SIN_S3 */
    .double  0.00000275573192239859      /* D_SIN_S4 */
    .double -0.00000002505210838544      /* D_SIN_S5 */
    .double -0.5                         /* D_COS_C1 */
    .double  0.04166666666666666667      /* D_COS_C2 */
    .double -0.00138888888888888889      /* D_COS_C3 */
    .double  0.00002480158730158730      /* D_COS_C4 */
    .double -0.00000027557319223986      /* D_COS_C5 */
    .double 0.33333333333333333333       /* D_INV3 */
    .double 0.2                          /* D_INV5 */
    .double 0.14285714285714285714       /* D_INV7 */
    .double 0.11111111111111111111       /* D_INV9 */
    .double 0.09090909090909090909       /* D_INV11 */
    .double 0.07692307692307692308       /* D_INV13 */
    .double 0.16666666666666666667       /* D_E3 */
    .double 0.04166666666666666667       /* D_E4 */
    .double 0.00833333333333333333       /* D_E5 */
    .double 0.00138888888888888889       /* D_E6 */
    .double 0.00019841269841269841       /* D_E7 */
    .double 0.00002480158730158730       /* D_E8 */
    .double 0.00000275573192239859       /* D_E9 */
    .double 0.00000027557319223986       /* D_E10 */
    .quad 0x000FFFFFFFFFFFFF             /* D_LOWMASK */
    .quad 0x3FF0000000000000             /* D_EXP1023 */
