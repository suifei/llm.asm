/* Freestanding greedy decode with explicit token IDs. Linux AArch64.
 * The model context and prompt live for the lifetime of the process.
 */
    .include "constants.inc"
    .text
    .globl _start

.macro address reg, sym
    adrp    \reg, \sym
    add     \reg, \reg, :lo12:\sym
.endm

.macro match name, target
    ldr     x0, [x19]
    address x1, \name
1:  ldrb    w2, [x0], #1
    ldrb    w3, [x1], #1
    cmp     w2, w3
    b.ne    2f
    cbnz    w2, 1b
    b       \target
2:
.endm

_start:
    add     x19, sp, #16                /* argv + 1 */
    mov     x20, xzr                    /* model path */
    mov     x21, xzr                    /* prompt CSV */
    mov     x22, xzr                    /* generation limit */
    mov     x23, xzr                    /* --print-tokens */
.Largs:
    ldr     x0, [x19]
    cbz     x0, .Lparsed
    match   print_opt, .Lprint
    ldr     x1, [x19, #8]
    cbz     x1, .Lusage
    match   model_opt, .Lmodel
    match   token_opt, .Ltokens
    match   count_opt, .Lcount
    b       .Lusage
.Lprint:
    cbnz    x23, .Lusage
    mov     x23, #1
    add     x19, x19, #8
    b       .Largs
.Lmodel:
    cbnz    x20, .Lusage
    ldr     x20, [x19, #8]
    b       .Lnext
.Ltokens:
    cbnz    x21, .Lusage
    ldr     x21, [x19, #8]
    b       .Lnext
.Lcount:
    cbnz    x22, .Lusage
    ldr     x0, [x19, #8]
    bl      decimal
    cbnz    w2, .Lusage
    cbz     x1, .Lusage
    cmp     x1, #MAX_GEN_TOKENS
    b.hi    .Lusage
    mov     x22, x1
.Lnext:
    add     x19, x19, #16
    b       .Largs

.Lparsed:
    cbz     x20, .Lusage
    cbz     x21, .Lusage
    cbz     x22, .Lusage
    cbz     x23, .Lusage
    address x19, prompt
    mov     x23, xzr                    /* prompt length */
    mov     x0, x21
.Lcsv:
    cmp     x23, #MAX_PROMPT_TOKENS
    b.hs    .Lusage
    bl      decimal
    str     w1, [x19, x23, lsl #2]
    add     x23, x23, #1
    cmp     w2, #','
    b.eq    .Lcsv
    cbnz    w2, .Lusage

    mov     x0, x20
    add     x1, x22, x23
    sub     x21, x1, #1                 /* last prediction needs no KV slot */
    mov     x1, x21
    bl      model_init
    cbnz    x0, .Lload_error
    address x20, g_ctx
    ldr     x8, [x20, #CTX_MAX_SEQ]
    cmp     x21, x8
    b.hi    .Lbounds
    ldr     x24, [x20, #CTX_VOCAB_SIZE]
    mov     x25, xzr
.Lvalidate:
    ldr     w0, [x19, x25, lsl #2]
    cmp     x0, x24
    b.hs    .Lbounds
    add     x25, x25, #1
    cmp     x25, x23
    b.lo    .Lvalidate

    mov     x25, xzr                    /* position */
.Lprefill:
    ldr     w0, [x19, x25, lsl #2]
    mov     x1, x25
    add     x25, x25, #1
    cmp     x25, x23
    cset    x2, eq
    bl      transformer_forward
    cmp     x25, x23
    b.lo    .Lprefill
    mov     x0, #2
    address x1, prefix
    bl      write_cstr
    cbnz    x0, .Lio
    mov     x26, xzr
.Lpredict:
    ldr     x0, [x20, #CTX_BUF_LOGITS]
    mov     x1, x24
    bl      argmax_f32
    mov     x27, x0
    ldr     x8, [x20, #CTX_EOS_1]
    cmp     x27, x8
    b.eq    .Ldone
    ldr     x8, [x20, #CTX_EOS_2]
    cmp     x27, x8
    b.eq    .Ldone
    cbz     x26, .Lemit
    mov     x0, #2
    address x1, comma
    bl      write_cstr
    cbnz    x0, .Lio
.Lemit:
    mov     x0, #2
    mov     x1, x27
    bl      write_u64
    cbnz    x0, .Lio
    add     x26, x26, #1
    cmp     x26, x22
    b.hs    .Ldone
    mov     x0, x27
    mov     x1, x25
    mov     x2, #1
    bl      transformer_forward
    add     x25, x25, #1
    b       .Lpredict
.Ldone:
    mov     x0, #2
    address x1, newline
    bl      write_cstr
    cbnz    x0, .Lio
    bl      model_free
    mov     x0, xzr
    b       .Lexit

/* Read one unsigned decimal. On return x1 is a uint32, w2 is the
 * delimiter and x0 points one byte beyond it. Reject empty fields. */
decimal:
    mov     x1, xzr
    mov     x4, #10
    ldrb    w2, [x0], #1
    sub     w3, w2, #'0'
    cmp     w3, #9
    b.hi    .Lusage
.Ldigit:
    madd    x1, x1, x4, x3
    lsr     x5, x1, #32
    cbnz    x5, .Lusage
    ldrb    w2, [x0], #1
    sub     w3, w2, #'0'
    cmp     w3, #9
    b.ls    .Ldigit
    ret

.Lload_error:
    address x1, g_model_err
    ldr     x1, [x1]
    cbnz    x1, .Lreport
    address x1, load_error
    b       .Lreport
.Lbounds:
    address x1, bounds
    b       .Lreport
.Lusage:
    address x1, usage
.Lreport:
    mov     x0, #2
    bl      write_cstr
.Lio:
    mov     x0, #2
.Lexit:
    mov     x8, #SYS_exit
    svc     #0

    .section .rodata
model_opt:  .asciz "-m"
token_opt:  .asciz "--tokens"
count_opt:  .asciz "-n"
print_opt:  .asciz "--print-tokens"
prefix:     .asciz "GEN_TOKENS:"
comma:      .asciz ","
newline:    .asciz "\n"
usage:      .asciz "usage: asm-llm -m MODEL --tokens ID[,ID...] -n COUNT --print-tokens\n"
bounds:     .asciz "error: token or context outside model bounds\n"
load_error: .asciz "error: failed to load .asmbin model\n"

    .bss
    .balign 16
prompt:
    .space MAX_PROMPT_TOKENS * 4
