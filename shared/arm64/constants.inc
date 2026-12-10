/*
 * constants.inc — arm64 port of llm.asm Phase 1
 * Linux aarch64 syscall numbers (asm-generic table), .asmbin header layout,
 * Runtime struct offsets.  GAS .equ edition of the x86 original.
 */
/* --- Linux aarch64 syscall numbers (asm-generic) --- */
.equ SYS_read,              63
.equ SYS_write,             64
.equ SYS_close,             57
.equ SYS_fstat,             80
.equ SYS_mmap,              222
.equ SYS_munmap,            215
.equ SYS_sched_yield,       124
.equ SYS_clone,             220
.equ SYS_exit,              93
.equ SYS_futex,             98
.equ SYS_sched_getaffinity, 123
.equ SYS_clock_gettime,     113
.equ SYS_exit_group,        94
.equ SYS_openat,            56

/* --- file / mmap / clone / futex constants (arch-independent) --- */
.equ AT_FDCWD,              -100
.equ O_RDONLY,              0
.equ O_WRONLY_CREAT_TR,     0x241
.equ MODE_0644,             0x1a4       /* 0o644 — GAS has no leading-zero octal */
.equ PROT_READ,             1
.equ PROT_RW,               3
.equ MAP_PRIVATE,           2
.equ MAP_PRIV_ANON,         0x22
.equ CLOCK_MONOTONIC,       1

.equ CLONE_THREAD_FLAGS,    0x000D0F00   /* VM|FS|FILES|SIGHAND|THREAD|SYSVSEM|SETTLS.
                                              qemu-user rejects thread clones lacking
                                              FILES(0x400)|SYSVSEM(0x40000); harmless
                                              on the real kernel, and SETTLS gives each
                                              worker a unique tls (qemu CPU env). */
.equ FUTEX_WAIT_PRIVATE,    128
.equ FUTEX_WAKE_PRIVATE,    129
.equ FUTEX_WAKE_ALL,        0x7FFFFFFF

/* struct stat (aarch64 asm-generic): verified by probe — st_size at 48 */
.equ STAT_SIZE,             144
.equ STAT_ST_SIZE,          48

/* --- .asmbin header (arch-independent) --- */
.equ ASMBIN_MAGIC,          0x4C4D5341
.equ ASMBIN_VERSION,        1
.equ ASMBIN_VERSION_V2,     2
.equ HDR_FLAG_TIED_EMB,     1
.equ HDR_FLAG_QK_NORM,      2
.equ HDR_FLAG_FP16_SCALES,  4

.equ HDR_MAGIC,             0
.equ HDR_VERSION,           4
.equ HDR_DIM,               8
.equ HDR_HIDDEN_DIM,        12
.equ HDR_N_LAYERS,          16
.equ HDR_N_HEADS,           20
.equ HDR_N_KV_HEADS,        24
.equ HDR_HEAD_DIM,          28
.equ HDR_VOCAB_SIZE,        32
.equ HDR_MAX_SEQ_LEN,       36
.equ HDR_RMS_EPS,           40
.equ HDR_ROPE_THETA,        44
.equ HDR_EOS_1,             48
.equ HDR_EOS_2,             52
.equ HDR_HT_MASK,           56
.equ HDR_FLAGS,             60
.equ HDR_OFF_TOKENIZER,     64
.equ HDR_OFF_EMBED,         72
.equ HDR_OFF_LAYERS,        80
.equ HDR_LAYER_STRIDE,      88
.equ HDR_OFF_FINAL_NORM,    96
.equ HDR_FILE_SIZE,         104

.equ TOKH_OFF_B2T,          0
.equ TOKH_OFF_OFFSETS,      8
.equ TOKH_OFF_BYTES,        16
.equ TOKH_OFF_HT,           24

.equ HT_KEY,                0
.equ HT_MERGED,             8
.equ HT_RANK,               12
.equ HT_EMPTY_RANK,         0xFFFFFFFF
.equ HT_SHIFT,              45
.equ FIB_MULT_64,           0x9E3779B97F4A7C15
.equ FIB_MULT_LO,           0x7C15
.equ FIB_MULT_HI,           0x9E37

.equ TOK_ENDOFTEXT,         151643
.equ TOK_IM_START,          151644
.equ TOK_IM_END,            151645
.equ TOK_THINK_START,       151667
.equ TOK_THINK_END,         151668
.equ TOK_USER,              872
.equ TOK_ASSISTANT,         77091
.equ TOK_NL,                198
.equ TOK_NL2,               271

.equ MODEL_MAX_K,         16384      /* = q8_xq size in matmul.S */
.equ MODEL_MAX_LAYERS,    255         /* sanity bound; Qwen3-32B has 64 */
.equ MODEL_HT_MASK,       0x7FFFF     /* = HT_SHIFT/8, table 2^19 */
.equ TOK_HEADER_BYTES,    64          /* tokenizer section fixed header */
.equ TOK_B2T_BYTES,       1024        /* uint32 byte_to_tok[256] */
.equ TOK_HT_BYTES,        8388608     /* (0x7FFFF+1) * 16 */
.equ HDR_OFF_LM_HEAD,     112
.equ HDR_CHECK,           120   /* position-weighted u64-word sum of the whole
                                   file (this slot counts as 0); 0 = legacy */

.equ MAX_THREADS,           64
.equ WORKER_STACK_SIZE,     65536
.equ MAX_PROMPT_TOKENS,     8192
.equ MAX_GEN_TOKENS,        8192

.equ CTX_MMAP_BASE,         0
.equ CTX_MMAP_SIZE,         8
.equ CTX_ARENA_BASE,        16
.equ CTX_ARENA_SIZE,        24
.equ CTX_B2T_PTR,           32
.equ CTX_TOK_OFFS_PTR,      40
.equ CTX_TOK_BYTES_PTR,     48
.equ CTX_HT_PTR,            56
.equ CTX_EMB_PTR,           64
.equ CTX_LAYERS_PTR,        72
.equ CTX_FINAL_NORM_PTR,    80
.equ CTX_DIM,               88
.equ CTX_HIDDEN_DIM,        96
.equ CTX_N_LAYERS,          104
.equ CTX_N_HEADS,           112
.equ CTX_N_KV_HEADS,        120
.equ CTX_HEAD_DIM,          128
.equ CTX_Q_DIM,             136
.equ CTX_KV_DIM,            144
.equ CTX_VOCAB_SIZE,        152
.equ CTX_MAX_SEQ,           160
.equ CTX_LAYER_STRIDE,      168
.equ CTX_HT_MASK,           176
.equ CTX_EOS_1,             184
.equ CTX_EOS_2,             192
.equ CTX_RMS_EPS,           200
.equ CTX_ROPE_THETA,        204
.equ CTX_BUF_X,             208
.equ CTX_BUF_XB,            216
.equ CTX_BUF_Q,             224
.equ CTX_BUF_K,             232
.equ CTX_BUF_V,             240
.equ CTX_BUF_ATT_OUT,       248
.equ CTX_BUF_ATT_SCR,       256
.equ CTX_BUF_GATE,          264
.equ CTX_BUF_UP,            272
.equ CTX_BUF_LOGITS,        280
.equ CTX_BUF_XQ,            288
.equ CTX_BUF_XS,            296
.equ CTX_BUF_INV_FREQ,      304
.equ CTX_BUF_COS,           312
.equ CTX_BUF_SIN,           320
.equ CTX_BUF_K_CACHE,       328
.equ CTX_BUF_V_CACHE,       336
.equ CTX_BUF_PROMPT,        344
.equ CTX_BUF_GEN,           352
.equ CTX_BUF_PROBS,         360
.equ CTX_FP16_SCALES,       368
.equ CTX_SCALE_SHIFT,       372
.equ CTX_SIZE,              384
