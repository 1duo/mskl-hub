/* Dense-LLM CDSP runtime: opcode table and bounds checking around the shared plumbing in
 * device/rt_common.h (QuRT worker team, VTCM grant, phase barrier, qshim services).
 *
 * All model-specific numbers and state sizes come from the generated model_gen.h.
 * Every host-supplied offset the mega-kernel will dereference is range-checked here against
 * the region it indexes, with the minimum extent the kernel touches, before any worker starts.
 */
#include "hexmo.h"
#include "model_gen.h"
#include "refusals.h"
#include "dma.h"
#include "kernel_config.h"

/* The same runtime can be built under a second FastRPC interface name; this
 * lets an experimental skel load a fresh DSP process while the default
 * `hexmo` process is still alive. The Mojo entry points and the runtime's
 * own helpers keep their names. */
#ifndef HEXMO_IFACE
#define HEXMO_IFACE hexmo
#endif
#define HEXMO_CAT2(a, b) a##b
#define HEXMO_CAT(a, b) HEXMO_CAT2(a, b)
#define HEXMO_IFACE_FN(name) HEXMO_CAT(HEXMO_IFACE, name)
#define hexmo_open HEXMO_IFACE_FN(_open)
#define hexmo_close HEXMO_IFACE_FN(_close)
#define hexmo_execute HEXMO_IFACE_FN(_execute)
#define hexmo_stats HEXMO_IFACE_FN(_stats)
#define hexmo_execute_split HEXMO_IFACE_FN(_execute_split)
#define hexmo_execute_window HEXMO_IFACE_FN(_execute_window)

/* Fallback only. vtcm_ensure() queries HAP_compute_res_query_VTCM and requests the
 * platform total (8 MiB on v73); this 2 MiB value is used only if that query fails.
 * The grant is session-scoped and backs weight DMA slots and recurrent scratch. */
#define VTCM_FALLBACK_BYTES (2u * 1024u * 1024u)
#define STACK_BYTES (64u * 1024u)
#define MAX_BUFS 32
#define MAX_SCALARS 16

/* The op surface is per product: the LLM runtime names LLM objects, the Sana
 * runtime names Sana objects. A skel root only ever carries one of them, so the
 * other set is not declared and no link-time placeholder is needed. */
#if !HEXMO_SANA_SKEL
/* MSKL token entry (abi/mskl_kernel_abi.h). The logits and next-token outputs are words
 * in the state arena, located through the offset table; the old 12-argument entry derived
 * the same two pointers inside its bridge. */
extern void mskl_decode_step(const void *weights, const void *weights1, const void *weights2,
                             const void *table, void *state, void *kv, void *gdn, void *conv,
                             const void *rope, int token, int position, int layer_lo,
                             int n_layers, int run_head, float *logits_out, int32_t *next_out);
extern void maxmo_gemv_i8_probe(void *y, const void *act, const void *w, int k, int n, int kind, int reps);
/* Ternary (PrismML t2) GEMV: separate symbol so the six shared formats are untouched. */
extern void maxmo_gemv_t2(void *y, const void *act, const void *w, int k, int n, int primed);
extern void maxmo_gemv_nvfp4(void *y, const void *act, const void *w, int k, int n, int primed);
extern void maxmo_hmx_gemm_f16(void *c, const void *a, const void *b, void *vtcm,
                               int m, int n, int k, int reps, uint64_t *times);
extern void maxmo_hmx_proj(void *y, const void *x, const void *w, void *vtcm, int vtcm_bytes,
                           int m, int n, int k, int ldx, int ldy, int accumulate, int kind, uint64_t *times, int wkt, int w0);
extern void maxmo_quant_act(void *act, const void *x, int k, int two, int perm);
extern void maxmo_embed_f32(void *x, const void *emb, int token);
extern void maxmo_fwht_sign_rows_f32(void *x, int ldx, const void *signs, int m, int width, int sign_first, float inv);
extern void maxmo_rmsnorm_f32(void *y, const void *x, const void *g, int rows, int length, int stride, float eps);
extern void maxmo_rope_f32(void *x, const void *cos, const void *sin, int n_heads, int stride);
extern void maxmo_attn_f32(void *aout, const void *qbuf, const void *kc, const void *vc, void *scratch,
                          const void *gate, int kv_len, int window);
extern void maxmo_attn_f32_fast(void *aout, const void *qbuf, const void *kc, const void *vc, void *scratch,
                          const void *gate, int kv_len, int window);
extern void maxmo_gdn_conv_f32(void *dst, const void *inp, void *state, const void *convw);
extern void maxmo_gdn_step_f32(void *S, void *qkv, const void *bb, const void *aa, const void *ssm_a,
                             const void *dt_bias, void *dst);
extern void maxmo_gdn_gatenorm_f32(void *y, const void *o, const void *z, const void *w);
extern void maxmo_silu_mul_f32(void *y, const void *gate, const void *up, int n);
extern void maxmo_silu_mul_tanh_f32(void *y, const void *gate, const void *up, int n);
extern void maxmo_stream_u8(void *dst, const void *src, int nvec);
extern void maxmo_kv8_probe(const void *table, void *kv, void *scratch, int pos_end);
extern void mskl_prefill(const void *weights, const void *table, void *state, void *kv, void *gdn, void *conv,
                         const void *rope, const void *tokens, void *pf, void *vtcm, int vtcm_bytes, int m,
                         int pos0, int layer_lo, int layer_n, int ffn_parts, uint64_t *times);
extern void maxmo_hmx_int4_probe(void *out, const void *act, const void *wgt, void *vtcm, int reps, int mode,
                                       void *times);
/* One 2x int4 GEMM: A[64,32] uint8 @ W[64,32] int4^T -> C[64,64] int32. */
extern void maxmo_hmx_int4_gemm(void *dst, const void *act, const void *wgt, const void *bias, void *vtcm,
                                      int mode, void *times);
/* Int4 projection: xq[m,k] uint8 @ w[n/64][k/32][1024] int4^T -> raw[n/64][16384] int32 planes. */
extern void maxmo_hmx_int4_proj(void *raw, const void *xq, const void *w, const void *sw, const void *sx,
                                      const void *bias, void *vtcm, int m, int n, int k, int packed, int wkind,
                                      int out_f32, const void *colsum, void *times);
/* FFN producer: silu(gate)*up -> :cm activation tiles + per-row scale. */
extern void maxmo_hmx_pack_swiglu_cm(void *dst, void *sx, const void *gate, const void *up, void *vtcm,
                                           int m, int k, void *times);
/* A16W4 N1X full-shape projection: int16 activation tiles x 1x int4 weight tiles. */
extern void maxmo_hmx_a16w4_proj(const void *xq, const void *w, const void *bias, void *dump,
                                       void *vtcm, int m, int n, int k, int copy_out, void *times);
/* Resident fp16 activation tiles -> 2x :cm activation tiles + one scale per row. */
extern void maxmo_hmx_quant_rows_cm(void *dst, void *sx, const void *src, int m, int k, void *times);
/* Resident fp16 activation tiles -> A16 int16 offset-binary tiles + one scale per 32-row block. */
extern void maxmo_hmx_quant_rows_a16(void *dst, void *sa, const void *src, int m, int k, int dyn, void *times);
/* A16W8 projection: int16 activation tiles x int8 weight tiles -> y[m][n] fp32. */
extern void maxmo_hmx_a16w8_proj(void *dst, const void *xq, const void *w, const void *cw, const void *bias,
                                       const void *sa, void *vtcm, int m, int n, int k, int raw_out, int wkind, void *times);
#endif /* !HEXMO_SANA_SKEL */

#if HEXMO_SANA_SKEL
/* Fused Sana block stack: out, arena, x, cap, mod, depth, table, work. */
extern void hexmo_sana_block_probe(void *out, const void *arena, const void *x, const void *cap, const void *mod,
                                   const void *depth, const void *table, void *work, int rows, int wd, int mode,
                                   int blocks, void *vtcm, int vtcm_bytes);
/* VAE test entries: y, w, x, work; m, n, k, ldx, ldy, w_off. */
extern void hexmo_sana_vae_proj_probe(void *y, const void *w, const void *x, void *work, int m, int n, int k,
                                      int ldx, int ldy, int w_off, void *vtcm, int vtcm_bytes);
extern void hexmo_sana_vae_conv3_probe(void *y, const void *w, const void *x, void *work, int m, int n, int k,
                                       int ldx, int ldy, int w_off, void *vtcm, int vtcm_bytes);
#endif /* HEXMO_SANA_SKEL */

/* The decode module imports the ternary GEMV unconditionally, but the t2 module is
 * only emitted for models that call it: Mojo drops a module nothing references, so
 * an unreferenced kernel becomes a PLT relocation to nothing.  That relocation used
 * to land on a silent no-op stub, which made "the kernel is missing" indistinguishable
 * from "the kernel is wrong" (zeros out of a GEMV that should return 128).  The stub
 * now poisons the output so a missing kernel fails loudly in the first test. */
__attribute__((weak)) void maxmo_gemv_t2(void *y, const void *act, const void *w, int k, int n, int primed) {
  (void)act; (void)w; (void)k; (void)primed;
  float *out = (float *)y;
  for (int i = 0; i < n; ++i) out[i] = __builtin_nanf("");
}

/* Same guard for NVFP4: only an NVFP4-weight model emits gemv_nvfp4.mojo, and a missing kernel must fail loudly. */
__attribute__((weak)) void maxmo_gemv_nvfp4(void *y, const void *act, const void *w, int k, int n, int primed) {
  (void)act; (void)w; (void)k; (void)primed;
  float *out = (float *)y;
  for (int i = 0; i < n; ++i) out[i] = __builtin_nanf("");
}

/* OP_TEST: run one individual kernel (test-only; the production path is OP_DECODE). scalars[0] picks it. */
/* OP_PREFILL (HMX skel only): M prompt tokens through every layer in one call, then decode's head. */
enum { OP_DECODE = 1, OP_GEMV = 2, OP_TEST = 3, OP_PREFILL = 4, OP_KV8 = 5 };
enum { T_RMSNORM = 1, T_ROPE, T_ATTN, T_CONV, T_GDN, T_GATENORM, T_SILU, T_STREAM, T_GEMV_REP, T_BARRIER, T_Q4I8, T_QUANT, T_EMBED, T_ATTN_FAST,
       T_HMX_GEMM, T_HMX_PROJ, T_FWHT_ROWS, T_SILU_T, T_ADALN, T_GATE_ADD, T_GLUMB_DW, T_LINATTN_KV, T_LINATTN, T_XATTN,
       T_SANA_BLOCK, T_SANA_VAE_PROJ, T_SANA_VAE_CONV3, T_GEMV_NVFP4,
       T_HMX_INT4, T_HMX_INT4_GEMM, T_HMX_INT4_PROJ, T_PACK_SWIGLU_CM, T_HMX_A16W8_PROJ, T_QUANT_CM,
       T_HMX_A16W4_PROJ, T_QUANT_A16 };
/* The HMX worker runs only for these; decode keeps its 5-thread team. */
#define OP_USES_HMX(op) ((op) == OP_PREFILL || \
                         ((op) == OP_TEST && (runtime.scalars[0] == T_HMX_GEMM || runtime.scalars[0] == T_HMX_PROJ || \
                          runtime.scalars[0] == T_SANA_BLOCK || runtime.scalars[0] == T_SANA_VAE_PROJ || \
                          runtime.scalars[0] == T_SANA_VAE_CONV3 || runtime.scalars[0] == T_HMX_INT4 || \
                          runtime.scalars[0] == T_HMX_INT4_GEMM || runtime.scalars[0] == T_HMX_INT4_PROJ || \
                          runtime.scalars[0] == T_HMX_A16W8_PROJ || runtime.scalars[0] == T_HMX_A16W4_PROJ)))
/* The prefill work area is PF_ROW_FLOATS fp32 per prompt row; gen.py emits the value into model_gen.h so the
 * runtime and the host size the buffer identically. PF_MAX_M, the largest chunk the device's VTCM holds, comes
 * from the same place (build.py), so the skel never reports a chunk the budget check below would refuse. */
/* OP_PREFILL owns the whole VTCM grant: no prefill kernel uses decode's DMA slots or GDN scratch (they run
 * between decode calls, never during a prefill call), so the HMX region starts at 0 for it; the test ops keep
 * the decode layout. llama.cpp's HMX matmul likewise takes ~7.7 MB of the 8 MiB for a 512-row chunk. */
#define PF_VTCM_OFFSET 0u
/* The HMX test ops use no DMA slot or GDN scratch either (the projection stages through its own VTCM region),
 * so they also take the whole grant: a 240 KiB-slot model's slots alone would fill it. */
#define HMX_VTCM_OFFSET 0u

#include "rt_common.h"

void *hexmo_vtcm_base(void) { return runtime.vtcm; }
unsigned hexmo_vtcm_bytes(void) { return runtime.vtcm_size; }

uint64_t maxmo_qtimer(void) { return HAP_perf_get_qtimer_count(); }

/* Bytes of the VTCM grant OP_PREFILL needs for an m-row chunk with the FFN split into `parts` equal row groups:
 * the largest projection's activation tiles (fp16 [m][wide]) plus one double-buffered weight/output group and its
 * scales.  Attention/qkv keep full m; the FFN's largest activation is [m/parts][INTER], so wide is
 * max(ceil(INTER/parts), HIDDEN, N_Q*HD).  parts=1 reproduces the unsplit budget. */
static uint64_t prefill_need(unsigned m, unsigned parts) {
  if (parts < 1) parts = 1;
  uint64_t wide = ((uint64_t)INTER + parts - 1) / parts;
  if (wide < HIDDEN) wide = HIDDEN;
  if (wide < (uint64_t)N_Q * HD) wide = (uint64_t)N_Q * HD;
  const uint64_t group = 2ull * (2ull * 32 * wide + 2ull * m * 32);
  const uint64_t raw = 2ull * (wide / 32) * 2048;
  return 2ull * m * wide + 2048 + group + raw;
}

/* The FFN row groups for an m-row chunk: the smallest divisor of m/32 whose down-projection activation fits the
 * grant (each group's row count must stay a 32-row multiple), or 1 when the chunk is unsplit. */
static unsigned prefill_parts(unsigned m) {
#if PF_MIXED_FFN
  if (m >= PF_MIXED_MIN && vtcm_request_bytes() > PF_VTCM_OFFSET) {
    const unsigned units = m / 32;
    for (unsigned p = 1; p <= units; ++p)
      if (units % p == 0 && prefill_need(m, p) <= vtcm_request_bytes() - PF_VTCM_OFFSET) return p;
  }
#endif
  return 1;
}

/* The largest 32-row chunk this device's VTCM grant allows, up to PF_MAX_M; 0 means prefill cannot run at all.
 * The host chunks the prompt by the value in stats[30] instead of assuming PF_MAX_M: Bonsai 27B's INTER=17408
 * needs 4 FFN groups at 512 rows (128-row groups), so the whole prompt runs in one chunk. */
static unsigned prefill_max_m(void) {
  if (vtcm_request_bytes() <= PF_VTCM_OFFSET) return 0;
  for (unsigned m = PF_MAX_M; m >= 32; m -= 32)
    if (prefill_need(m, prefill_parts(m)) <= vtcm_request_bytes() - PF_VTCM_OFFSET) return m;
  return 0;
}

static void run_op(void) {
#if HEXMO_SANA_SKEL
  /* Sana product op surface: only the objects the Sana root exports. */
  if (runtime.op != OP_TEST) return;
  void **b = runtime.bufs;
  const int *a = runtime.scalars;
  switch (a[0]) {
  case T_SANA_BLOCK: hexmo_sana_block_probe(b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7], a[1], a[2], a[3], a[4],
                                           (char *)runtime.vtcm, (int)runtime.vtcm_size);
    break;
  case T_SANA_VAE_PROJ: hexmo_sana_vae_proj_probe(b[0], b[1], b[2], b[3], a[1], a[2], a[3], a[4], a[5], a[6],
                                                 (char *)runtime.vtcm, (int)runtime.vtcm_size);
    break;
  case T_SANA_VAE_CONV3: hexmo_sana_vae_conv3_probe(b[0], b[1], b[2], b[3], a[1], a[2], a[3], a[4], a[5], a[6],
                                                   (char *)runtime.vtcm, (int)runtime.vtcm_size);
    break;
  case T_BARRIER:
    for (int r = 0; r < a[1]; ++r) npu_barrier();
    break;
  }
#else
  switch (runtime.op) {
#if HMX_THREADS
  case OP_PREFILL:
    mskl_prefill(runtime.bufs[0], runtime.bufs[1], runtime.bufs[2], runtime.bufs[3], runtime.bufs[4],
                 runtime.bufs[5], runtime.bufs[6], runtime.bufs[7], runtime.bufs[8],
                 (char *)runtime.vtcm + PF_VTCM_OFFSET, (int)(runtime.vtcm_size - PF_VTCM_OFFSET),
                 runtime.scalars[0], runtime.scalars[1], runtime.scalars[3], runtime.scalars[4],
                 runtime.scalars[5], (uint64_t *)runtime.bufs[9]);
    break;
#endif
  case OP_KV8:
    maxmo_kv8_probe(runtime.bufs[1], runtime.bufs[2], runtime.bufs[3], runtime.scalars[0]);
    break;
  case OP_DECODE: {
    const uint32_t *table = (const uint32_t *)runtime.bufs[1];
    uint8_t *state = (uint8_t *)runtime.bufs[2];
    mskl_decode_step(runtime.bufs[0], runtime.bufs[0], runtime.bufs[0], table, state,
                     runtime.bufs[3], runtime.bufs[4], runtime.bufs[5], runtime.bufs[6],
                     runtime.scalars[0], runtime.scalars[1], runtime.scalars[5], runtime.scalars[2],
                     runtime.scalars[3], (float *)(state + table[T_LOGITS]),
                     (int32_t *)(state + table[T_CTRL] + 8u * sizeof(uint32_t)));
    break;
  }
  case OP_GEMV:
    if ((runtime.scalars[2] & 7) == 6) {
      maxmo_gemv_t2(runtime.bufs[0], runtime.bufs[1], runtime.bufs[2], runtime.scalars[0], runtime.scalars[1], 0);
    } else {
      maxmo_gemv_i8_probe(runtime.bufs[0], runtime.bufs[1], runtime.bufs[2], runtime.scalars[0], runtime.scalars[1],
                  runtime.scalars[2], runtime.scalars[3]);
    }
    break;
  case OP_TEST: {
    void **b = runtime.bufs;
    const int *a = runtime.scalars;
    union { int i; float f; } eps = {.i = a[4]};
    switch (a[0]) {
    case T_RMSNORM: maxmo_rmsnorm_f32(b[0], b[1], b[2], a[1], a[2], a[3], eps.f); break;
    case T_ROPE:    maxmo_rope_f32(b[0], b[1], b[2], a[1], a[2]); break;
    case T_ATTN:    maxmo_attn_f32(b[0], b[1], b[2], b[3], b[4], b[5], a[1], a[2]); break;
    case T_ATTN_FAST: maxmo_attn_f32_fast(b[0], b[1], b[2], b[3], b[4], b[5], a[1], a[2]); break;
    case T_CONV:    maxmo_gdn_conv_f32(b[0], b[1], b[2], b[3]); break;
    case T_GDN:     maxmo_gdn_step_f32(b[0], b[1], b[2], b[3], b[4], b[5], b[6]); break;
    case T_GATENORM: maxmo_gdn_gatenorm_f32(b[0], b[1], b[2], b[3]); break;
    case T_SILU:    maxmo_silu_mul_f32(b[0], b[1], b[2], a[1]); break;
    case T_SILU_T:  maxmo_silu_mul_tanh_f32(b[0], b[1], b[2], a[1]); break;
    case T_STREAM:  maxmo_stream_u8(b[0], b[1], a[1]); break;
    case T_QUANT: maxmo_quant_act(b[0], b[1], a[1], a[2], a[3]); break;
    case T_EMBED: maxmo_embed_f32(b[0], b[1], a[1]); break;
#if REQUIRES_HADAMARD
    case T_FWHT_ROWS: {
      union { unsigned u; float f; } cv;
      cv.u = (unsigned)a[5];
      maxmo_fwht_sign_rows_f32(b[0], a[2], b[1], a[1], a[3], a[4], cv.f);
      break;
    }
#endif
    case T_GEMV_NVFP4: maxmo_gemv_nvfp4(b[0], b[1], b[2], a[1], a[2], a[3]); break;
#if HMX_THREADS
    case T_HMX_GEMM: maxmo_hmx_gemm_f16(b[0], b[1], b[2], (char *)runtime.vtcm + HMX_VTCM_OFFSET, a[1], a[2], a[3], a[4],
                                          b[3]); break;
    case T_HMX_PROJ: maxmo_hmx_proj(b[0], b[1], b[2], (char *)runtime.vtcm + HMX_VTCM_OFFSET,
                                          (int)(runtime.vtcm_size - HMX_VTCM_OFFSET), a[1], a[2], a[3], a[3], a[2], a[4],
                                          a[5], b[3], 0, 0);
      break;
    case T_HMX_INT4: maxmo_hmx_int4_probe(b[0], b[1], b[2], (char *)runtime.vtcm + HMX_VTCM_OFFSET, a[1], a[2],
                                                b[3]);
      break;
    case T_HMX_INT4_GEMM: maxmo_hmx_int4_gemm(b[0], b[1], b[2], b[3],
                                                    (char *)runtime.vtcm + HMX_VTCM_OFFSET, a[1], b[4]);
      break;
    case T_HMX_INT4_PROJ: maxmo_hmx_int4_proj(b[0], b[1], b[2], b[3], b[4], b[5],
                                                    (char *)runtime.vtcm + HMX_VTCM_OFFSET, a[1], a[2], a[3], a[4],
                                                    a[5], a[6], b[7], b[6]);
      break;
    case T_HMX_A16W8_PROJ: maxmo_hmx_a16w8_proj(b[0], b[1], b[2], b[3], b[4], b[5],
                                                      (char *)runtime.vtcm + HMX_VTCM_OFFSET, a[1], a[2], a[3], a[4], a[5], b[6]);
      break;
#endif
    case T_HMX_A16W4_PROJ: maxmo_hmx_a16w4_proj(b[0], b[1], b[2], b[3],
                                                      (char *)runtime.vtcm + HMX_VTCM_OFFSET, a[1], a[2], a[3], a[4],
                                                      b[4]);
      break;
    case T_QUANT_CM: maxmo_hmx_quant_rows_cm(b[0], b[1], b[2], a[1], a[2], b[3]);
      break;
    case T_QUANT_A16: maxmo_hmx_quant_rows_a16(b[0], b[1], b[2], a[1], a[2], a[3], b[3]);
      break;
    case T_PACK_SWIGLU_CM: maxmo_hmx_pack_swiglu_cm(
        b[0], b[1], b[2], b[3], (char *)runtime.vtcm + HMX_VTCM_OFFSET, a[1], a[2], b[4]);
      break;
    case T_BARRIER: /* a[1] consecutive phase barriers across the worker team (measurement probe) */
      for (int r = 0; r < a[1]; ++r) npu_barrier();
      break;
    }
    break;
  }
  }
#endif /* HEXMO_SANA_SKEL */
}

int hexmo_open(const char *uri, remote_handle64 *handle) {
  (void)uri;
  *handle = 1;
  return 0;
}

int hexmo_close(remote_handle64 handle) { (void)handle; stop_threads(); vtcm_release(); return 0; }

/* bytes of one tiled matrix [n rows, k cols] for a weight kind (KIND_*, tables generated from hexmo/formats) */
static uint64_t tiled_bytes(int kind, uint64_t n, uint64_t k) {
  if (kind < 0 || kind >= HEXMO_FMT_COUNT || kind == KIND_F32 || HEXMO_FMT_ELEMS[kind] == 0 || k % HEXMO_FMT_ELEMS[kind] || (kind == KIND_Q6C && k % 256)) return 0;
  return ((n + 31) / 32) * (k / HEXMO_FMT_ELEMS[kind]) * HEXMO_FMT_BYTES[kind];
}

static int in_region(unsigned off, uint64_t extent, uint64_t region) {
  return off % 128 == 0 && extent > 0 && (uint64_t)off + extent <= region;
}

/* Weight extents must also stay inside one segment when the weights arrive as three pieces
 * (hexmo_execute_split).  g_s0/g_s1 are the first bytes of segments 1 and 2; ~0 for a single arena. */
static uint64_t g_s0 = ~0ull, g_s1 = ~0ull;
static int in_w(unsigned off, uint64_t extent, uint64_t wbytes) {
  if (!in_region(off, extent, wbytes)) return 0;
  const uint64_t end = (uint64_t)off + extent;
  return end <= g_s0 || (off >= g_s0 && end <= g_s1) || off >= g_s1;
}

static int slots_complete(uint64_t seen, unsigned n) {
  if (n >= 64) return n == 64 && seen == ~0ull;
  return seen == ((1ull << n) - 1ull);
}

/* Projection weight kind: t2 for a ternary (PrismML) model, nvfp4 for the NVFP4 family, q4_0 for the int8
 * family.  This is the weight family, not the Hadamard rotation: Bonsai 27B is ternary in the standard basis. */
#if TERNARY_WEIGHTS
#define PROJ_KIND KIND_T2
#elif NVFP4_WEIGHTS
#define PROJ_KIND KIND_NVFP4
#else
#define PROJ_KIND KIND_Q4_0
#endif

static int check_layer_common(const unsigned *w, uint64_t wbytes) {
  unsigned dk = w[5];
#if TERNARY_WEIGHTS
  if (dk != KIND_T2) return 0; /* every projection is t2 */
#elif NVFP4_WEIGHTS
  if (dk != KIND_NVFP4) return 0; /* every projection, including ffn_down, is nvfp4 */
#else
  if (dk > 1) return 0; /* ffn_down is q4_0 or q4_1 */
#endif
  return in_w(w[0], HIDDEN * 4, wbytes) && in_w(w[1], HIDDEN * 4, wbytes) &&
         in_w(w[2], tiled_bytes(PROJ_KIND, INTER, HIDDEN), wbytes) &&
         in_w(w[3], tiled_bytes(PROJ_KIND, INTER, HIDDEN), wbytes) &&
         in_w(w[4], tiled_bytes((int)dk, HIDDEN, INTER), wbytes);
}

static int check_inkling_layer(const unsigned *w, uint64_t wbytes) {
  if (w[5] != 0) return 0;   /* no down-projection kind in the looped-MoE family */
  return in_w(w[0], tiled_bytes(KIND_NVFP4, N_Q * HD, HIDDEN), wbytes) &&
         in_w(w[1], tiled_bytes(KIND_NVFP4, N_KV * HD, HIDDEN), wbytes) &&
         in_w(w[2], tiled_bytes(KIND_NVFP4, N_KV * HD, HIDDEN), wbytes) &&
         in_w(w[3], tiled_bytes(KIND_NVFP4, N_Q * REL_D, HIDDEN), wbytes) &&
         in_w(w[4], tiled_bytes(KIND_NVFP4, HIDDEN, N_Q * HD), wbytes) &&
         in_w(w[6], tiled_bytes(KIND_NVFP4, N_Q * HD, HIDDEN), wbytes) &&
         in_w(w[7], (uint64_t)MOE_EXPERTS * HIDDEN * 4, wbytes) &&
         in_w(w[8], INK_AUX_BYTES, wbytes) &&
         in_w(w[9], W13_EXPERT_BYTES, wbytes) &&
         in_w(w[10], W2_EXPERT_BYTES, wbytes) &&
         in_w(w[11], INK_CTRL_BYTES, wbytes);
}

static int check_attention_layer(const unsigned *w, uint64_t wbytes) {
#if NVFP4_WEIGHTS && ATTN_GATE_MODE == 2
  /* The fused q/k/v/gate stream is a q4_0 reader; decode_contract already refuses this build. */
  return 0;
#endif
#if HEXMO_ATTN_PACK && ATTN_GATE_MODE == 2
  /* The fused kernel walks past Q into K/V/gate in the appended stream.
     Validating just the original Q tensor's extent is insufficient. */
  uint64_t packed = tiled_bytes(KIND_Q4_0, N_Q * ATTN_QSTRIDE, HIDDEN) +
                    2 * tiled_bytes(KIND_Q4_0, N_KV * HD, HIDDEN) + tiled_bytes(KIND_Q4_0, N_Q, HIDDEN);
  if (!in_w(w[6], packed, wbytes)) return 0;
#endif
  if (ATTN_GATE_MODE == 2 &&
      !in_w(w[ATTN_GATE_SLOT], tiled_bytes(KIND_Q4_0, N_Q, HIDDEN), wbytes))
    return 0;
  if (!in_w(w[6], tiled_bytes(PROJ_KIND, N_Q * ATTN_QSTRIDE, HIDDEN), wbytes) ||
      !in_w(w[7], tiled_bytes(PROJ_KIND, N_KV * HD, HIDDEN), wbytes) ||
      !in_w(w[8], tiled_bytes(PROJ_KIND, N_KV * HD, HIDDEN), wbytes) ||
      !in_w(w[9], tiled_bytes(PROJ_KIND, HIDDEN, N_Q * HD), wbytes))
    return 0;
  if (ATTN_QK_NORM && (!in_w(w[Q_NORM_SLOT], HD * 4, wbytes) ||
                       !in_w(w[K_NORM_SLOT], HD * 4, wbytes)))
    return 0;
  if (SANDWICH_NORM && (!in_w(w[POST_OP_ATTN_SLOT], HIDDEN * 4, wbytes) ||
                        !in_w(w[POST_FFN_ATTN_SLOT], HIDDEN * 4, wbytes)))
    return 0;
  return 1;
}

static int check_conv_layer(const unsigned *w, uint64_t wbytes) {
  if (!in_w(w[6], tiled_bytes(PROJ_KIND, 3 * HIDDEN, HIDDEN), wbytes) ||
      !in_w(w[7], tiled_bytes(PROJ_KIND, HIDDEN, HIDDEN), wbytes) ||
      !in_w(w[8], LFM_CONV_TAPS * HIDDEN * 4u, wbytes))
    return 0;
  if (SANDWICH_NORM && (!in_w(w[POST_OP_CONV_SLOT], HIDDEN * 4, wbytes) ||
                        !in_w(w[POST_FFN_CONV_SLOT], HIDDEN * 4, wbytes)))
    return 0;
  return 1;
}

static int check_gdn_layer(const unsigned *w, uint64_t wbytes) {
#if TERNARY_WEIGHTS
  /* the projections are t2; alpha/beta are f32 rows on the 2B/9B and t2 tiles on the 27B (GDN_AB_T2) */
  return in_w(w[6], tiled_bytes(KIND_T2, GDN_CH, HIDDEN), wbytes) &&
         in_w(w[7], tiled_bytes(KIND_T2, GDN_H * GDN_D, HIDDEN), wbytes) &&
#if GDN_AB_T2
         in_w(w[8], tiled_bytes(KIND_T2, GDN_H, HIDDEN), wbytes) &&
         in_w(w[9], tiled_bytes(KIND_T2, GDN_H, HIDDEN), wbytes) &&
#else
         in_w(w[8], (uint64_t)GDN_H * HIDDEN * 4, wbytes) &&
         in_w(w[9], (uint64_t)GDN_H * HIDDEN * 4, wbytes) &&
#endif
         in_w(w[10], tiled_bytes(KIND_T2, HIDDEN, GDN_H * GDN_D), wbytes) &&
#elif NVFP4_WEIGHTS
  /* every GDN projection, including the alpha/beta folds, is nvfp4 (the family predicate forbids a mix) */
  return in_w(w[6], tiled_bytes(KIND_NVFP4, GDN_CH, HIDDEN), wbytes) &&
         in_w(w[7], tiled_bytes(KIND_NVFP4, GDN_H * GDN_D, HIDDEN), wbytes) &&
         in_w(w[8], tiled_bytes(KIND_NVFP4, GDN_H, HIDDEN), wbytes) &&
         in_w(w[9], tiled_bytes(KIND_NVFP4, GDN_H, HIDDEN), wbytes) &&
         in_w(w[10], tiled_bytes(KIND_NVFP4, HIDDEN, GDN_H * GDN_D), wbytes) &&
#else
  return in_w(w[6], tiled_bytes(KIND_Q4_0, GDN_CH, HIDDEN), wbytes) &&
         in_w(w[7], tiled_bytes(KIND_Q4_0, GDN_H * GDN_D, HIDDEN), wbytes) &&
         in_w(w[8], tiled_bytes(KIND_Q8_0, GDN_H, HIDDEN), wbytes) &&
         in_w(w[9], tiled_bytes(KIND_Q8_0, GDN_H, HIDDEN), wbytes) &&
         in_w(w[10], tiled_bytes(KIND_Q5_K, HIDDEN, GDN_H * GDN_D), wbytes) &&
#endif
         in_w(w[11], (GDN_CONV_ELEMS + GDN_CH) * 4u, wbytes) &&
         in_w(w[12], GDN_H * 4u, wbytes) && in_w(w[13], GDN_H * 4u, wbytes) &&
         in_w(w[14], GDN_D * 4u, wbytes);
}

/* Validate a decode table for the layer window [lo, lo + n).
 *
 * A resident model runs the whole table (lo = 0, n = LAYERS).  A windowed model (weights larger than the DSP can
 * map at once) sends one table per window: every non-offset word (state offsets, layer schedule, plan, kinds)
 * stays valid for all layers, while weight offsets are relative to the mapped window and are zero outside it.
 * So the schedule and plan are checked for every layer, and extents only for the layers the window carries.  The
 * embedding rides in the first window, the final norm and the LM head in the last. */
static unsigned g_check_line;
#define TFAIL (g_check_line = __LINE__, 0)

static int check_decode_table(const unsigned *t, uint64_t wbytes, uint64_t sbytes, unsigned lo, unsigned n) {
  if (sbytes < HEXMO_STATE_TOTAL || lo + n > LAYERS) return TFAIL;
  for (unsigned i = 0; i < HEXMO_STATE_COUNT; ++i) {
    /* StateView uses this compiled extent; reject aliasing/shifted state slots
       instead of just checking each one against the caller's larger region. */
    if (t[HEXMO_STATE_INDEX[i]] != HEXMO_STATE_OFFSET[i]) return TFAIL;
    if (HEXMO_STATE_BYTES[i] && !in_region(t[HEXMO_STATE_INDEX[i]], HEXMO_STATE_BYTES[i], sbytes)) return TFAIL;
  }
  if (t[0] != LAYERS) return TFAIL;
#if REQUIRES_HADAMARD
  if (!in_w(t[TABLE_SIGN_HIDDEN], HIDDEN * 4, wbytes) || !in_w(t[TABLE_SIGN_INTER], INTER * 4, wbytes)) return TFAIL;
#endif
  if (lo == 0 && !in_w(t[TABLE_EMBED], tiled_bytes(EMBED_KIND, VOCAB, HIDDEN), wbytes)) return TFAIL;
  if (lo + n == LAYERS &&
      (!in_w(t[TABLE_HEAD], tiled_bytes(HEAD_KIND, VOCAB, HIDDEN), wbytes) ||
       !in_w(t[TABLE_FNORM], HIDDEN * 4, wbytes)))
    return TFAIL;
  uint64_t attn_seen = 0, gdn_seen = 0, conv_seen = 0, ink_seen = 0;
  for (unsigned l = 0; l < LAYERS; ++l) {
    const unsigned *w = t + T_LAYER0 + l * TABLE_PER_LAYER;
    unsigned kind = w[15] & 0xFF, slot = w[15] >> 8;
    unsigned plan = t[T_PLAN0 + l], window = plan & 0xFFFFu, rope = (plan >> 16) & 0xFFu;
    if (window > CTX || (N_ROPES == 0 ? rope != 0 : rope >= N_ROPES)) return TFAIL;
    /* The looped-MoE family carries a window but no RoPE; the other non-attention families carry neither. */
    if (kind == SCHED_INKLING) {
      if (rope) return TFAIL;
    } else if (kind != SCHED_ATTN && (window || rope)) {
      return TFAIL;
    }
    if (kind == SCHED_ATTN) {
      if (slot >= N_ATTN || (attn_seen & (1ull << slot))) return TFAIL;
      attn_seen |= 1ull << slot;
    } else if (kind == SCHED_GDN) {
      if (slot >= N_GDN || (gdn_seen & (1ull << slot))) return TFAIL;
      gdn_seen |= 1ull << slot;
    } else if (kind == SCHED_CONV) {
      if (slot >= N_CONV || (conv_seen & (1ull << slot))) return TFAIL;
      conv_seen |= 1ull << slot;
    } else if (kind == SCHED_INKLING) {
      if (slot >= N_INKLING || (ink_seen & (1ull << slot))) return TFAIL;
      ink_seen |= 1ull << slot;
    } else {
      return TFAIL;
    }
    if (l < lo || l >= lo + n) continue;   /* the window does not carry this layer's weights */
    if (kind == SCHED_INKLING) {
      if (!check_inkling_layer(w, wbytes)) return TFAIL;
      continue;
    }
    if (!check_layer_common(w, wbytes)) return TFAIL;
    if (kind == SCHED_ATTN && !check_attention_layer(w, wbytes)) return TFAIL;
    if (kind == SCHED_GDN && !check_gdn_layer(w, wbytes)) return TFAIL;
    if (kind == SCHED_CONV && !check_conv_layer(w, wbytes)) return TFAIL;
  }
  /* The schedule must use every state slot exactly once: a duplicated or
     missing slot would silently alias two layers' caches. */
  return slots_complete(attn_seen, N_ATTN) && slots_complete(gdn_seen, N_GDN) &&
         slots_complete(conv_seen, N_CONV) && slots_complete(ink_seen, N_INKLING);
}

/* Command: [version=1, opcode, nbuf, nscalar, nbuf x (offset,size), nscalar x value]. */
/* Every rejection records the source line that fired (read back via hexmo_stats word 13) so a bad command is diagnosable. */
static unsigned last_bad, last_bad_line, last_cmd_len, last_nbuf, last_nscalar, last_sc[4];
#define BAD(code) (last_bad = (unsigned)(code), last_bad_line = __LINE__, last_cmd_len = (unsigned)command_len, last_nbuf = command_len >= 4 ? command[2] : 0xFFFF, last_nscalar = command_len >= 4 ? command[3] : 0xFFFF, AEE_EBADPARM)

/* Split-weights mode (hexmo_execute_split): DSP-private copy of the offset table whose segment-1 and
 * segment-2 weight offsets are rewritten relative to segment 0.  Hexagon pointers are 32-bit, so
 * w0 + (off - s + (seg - w0)) wraps to seg + (off - s) and the kernels keep one base pointer. */
static unsigned g_split_table[TABLE_WORDS] __attribute__((aligned(128)));

static unsigned rebase(unsigned off, unsigned d1, unsigned d2) {
  return off >= g_s1 ? off + d2 : off >= g_s0 ? off + d1 : off;
}

static void rebase_table(const unsigned *src, uintptr_t w0, uintptr_t w1, uintptr_t w2) {
  memcpy(g_split_table, src, sizeof(g_split_table));
  const unsigned d1 = (unsigned)(w1 - w0) - (unsigned)g_s0, d2 = (unsigned)(w2 - w0) - (unsigned)g_s1;
  /* the sign-vector words are zero (rebase leaves 0 below g_s0 unchanged) for models without a Hadamard */
  const unsigned fixed[5] = {TABLE_EMBED, TABLE_HEAD, TABLE_FNORM, TABLE_SIGN_HIDDEN, TABLE_SIGN_INTER};
  for (unsigned i = 0; i < 5; ++i) g_split_table[fixed[i]] = rebase(g_split_table[fixed[i]], d1, d2);
  for (unsigned l = 0; l < LAYERS; ++l) {
    unsigned *w = g_split_table + T_LAYER0 + l * TABLE_PER_LAYER;
    for (unsigned j = 0; j < 15; ++j)   /* 5 = down_kind and 15 = schedule are not offsets */
      if (j != 5) w[j] = rebase(w[j], d1, d2);
  }
}

struct split_args { const unsigned char *w0, *w1; unsigned s0, s1, wbytes; };
/* Window mode: the weights of the command's layer window are one invoke buffer of their own, and the arena
 * carries only the state (KV, recurrent state, conv history, RoPE, table, scratch).  The host rebases the table
 * per window, so the device sees one base pointer exactly like a resident model. */
struct window_args { const unsigned char *w; unsigned wbytes; };
static AEEResult execute_impl(unsigned char *arena, int arena_len, const unsigned *command, int command_len,
                              const struct split_args *sp, const struct window_args *wp);

AEEResult hexmo_execute(remote_handle64 handle, unsigned char *arena, int arena_len, const unsigned *command,
                      int command_len) {
  (void)handle;
  return execute_impl(arena, arena_len, command, command_len, 0, 0);
}

/* Layout weight bytes [0, s0) are w0, [s0, s1) are w1, [s1, wbytes) are arena [0, wbytes - s1); every
 * other view in the command is relative to the arena and must start after those weights.  Invoke buffers
 * may be padded (2 MiB grain on X Elite), so their lengths only bound the segments. */
AEEResult hexmo_execute_split(remote_handle64 handle, const unsigned char *w0, int w0_len, const unsigned char *w1,
                              int w1_len, unsigned char *arena, int arena_len, const unsigned *command,
                              int command_len, unsigned s0, unsigned s1, unsigned wbytes) {
  (void)handle;
  if (!w0 || !w1 || w0_len <= 0 || w1_len <= 0 || arena_len <= 0 || (uintptr_t)w0 % 128 || (uintptr_t)w1 % 128)
    return AEE_EBADPARM;
  if (!s0 || s0 % 128 || s1 % 128 || s0 > (unsigned)w0_len || s1 <= s0 || s1 - s0 > (unsigned)w1_len ||
      wbytes < s1 || wbytes - s1 > (unsigned)arena_len)
    return AEE_EBADPARM;
  const struct split_args sp = {w0, w1, s0, s1, wbytes};
  return execute_impl(arena, arena_len, command, command_len, &sp, 0);
}

/* Windowed decode: `w` is the packed weights of the command's layer window, `arena` the state arena.  The
 * command has the same shape as execute/OP_DECODE; the table in the arena carries offsets relative to `w`
 * (hexmo/scripts/layout.py builds one table per window). */
AEEResult hexmo_execute_window(remote_handle64 handle, const unsigned char *w, int w_len, unsigned char *arena,
                               int arena_len, const unsigned *command, int command_len) {
  (void)handle;
  if (!w || w_len <= 0 || (uintptr_t)w % 128) return AEE_EBADPARM;
  const struct window_args wp = {w, (unsigned)w_len};
  return execute_impl(arena, arena_len, command, command_len, 0, &wp);
}

static AEEResult execute_impl(unsigned char *arena, int arena_len, const unsigned *command, int command_len,
                              const struct split_args *sp, const struct window_args *wp) {
  const int split = sp != 0;
  const int windowed = wp != 0;
  g_s0 = split ? sp->s0 : ~0ull;
  g_s1 = split ? sp->s1 : ~0ull;
  const unsigned tail_w = split ? sp->wbytes - sp->s1 : 0;   /* arena bytes holding segment-2 weights */
  /* FastRPC fills the command buffer from the host side; the DSP's cache may still hold lines from an EARLIER call's command
   * at this address (observed: valid commands read with a previous command's header/scalars). Clean+invalidate every line
   * of the command before reading it. dccleaninva is a user-mode Hexagon instruction; clean first so nothing is lost. */
  if (command_len > 0 && command_len < 4096) {
    uintptr_t a = (uintptr_t)command & ~(uintptr_t)31, e = (uintptr_t)command + (uintptr_t)command_len * 4;
    for (; a < e; a += 32) __asm__ volatile("dccleaninva(%0)" ::"r"(a) : "memory");
    __asm__ volatile("syncht" ::: "memory");
  }
  /* The IDL length is generated as a signed int; arenas between 2 and 4 GiB arrive as negative values.
   * Offsets are 32-bit throughout, so the length is read as unsigned. */
  const unsigned alen = (unsigned)arena_len;
  if (!arena || !command || command_len < 4 || command[0] != 1 || arena_len <= 0 || (uintptr_t)arena % 128)
    return BAD(REFUSE_INVALID_COMMAND);
  unsigned op = command[1], nbuf = command[2], nscalar = command[3];
  if (nbuf > MAX_BUFS || nscalar > MAX_SCALARS || (unsigned)command_len != 4 + 2 * nbuf + nscalar) return BAD(REFUSE_INVALID_COMMAND);
  void *bufs[MAX_BUFS];
  unsigned sizes[MAX_BUFS];
  int scalars[MAX_SCALARS];
  for (unsigned i = 0; i < nbuf; ++i) {
    unsigned off = command[4 + 2 * i], size = command[5 + 2 * i];
    if ((split || windowed) && i == 0) continue;   /* weights: the segments or the window buffer */
    if (off > alen || size > alen - off) return BAD(REFUSE_BUFFER_EXTENT_OUT_OF_RANGE);
    if (off % 128) return BAD(REFUSE_BUFFER_NOT_128B_ALIGNED);
    if (split && size && off < tail_w) return BAD(REFUSE_BUFFER_ALIAS_IN_SPLIT_MODE);   /* must not alias the segment-2 weights */
    bufs[i] = arena + off;
    sizes[i] = size;
  }
  for (unsigned i = 0; i < nscalar; ++i) scalars[i] = (int)command[4 + 2 * nbuf + i];
  for (unsigned i = nscalar; i < MAX_SCALARS; ++i) scalars[i] = 0;   /* optional scalars default to 0 */
  if (windowed) {
    /* A window carries weights only; decode and prefill take a layer window. */
    if ((op != OP_DECODE && op != OP_PREFILL) || nbuf < 1) return BAD(REFUSE_COMMAND_OPCODE_INVALID);
    bufs[0] = (void *)wp->w;
    sizes[0] = wp->wbytes;
  }
  if (split) {
    /* Only decode and prefill read weights from the segments; the weights view in the command is a placeholder. */
    if ((op != OP_DECODE && op != OP_PREFILL && op != OP_KV8) || nbuf < 1) return BAD(REFUSE_COMMAND_OPCODE_INVALID);
    const uint64_t a0 = (uintptr_t)arena, a1 = a0 + alen;
    const uint64_t p0 = (uintptr_t)sp->w0, p1 = (uintptr_t)sp->w1;
    if ((p0 < a1 && a0 < p0 + sp->s0) || (p1 < a1 && a0 < p1 + (sp->s1 - sp->s0)) ||
        (p0 < p1 + (sp->s1 - sp->s0) && p1 < p0 + sp->s0))
      return BAD(REFUSE_SPLIT_SEGMENT_INVALID);
    bufs[0] = (void *)sp->w0;
    sizes[0] = sp->wbytes;
  }
  last_bad = 0;
  for (unsigned i = 0; i < 4; ++i) last_sc[i] = i < nscalar ? (unsigned)scalars[i] : 0xFFFFFFFFu;
  switch (op) {
  case OP_GEMV: {
    /* bufs: y (padded to 32 rows, f32), act (int8 codes + scales + sums), w (tiles). scalars: k, n, kind, reps. */
    if (nbuf != 3 || nscalar != 4) return BAD(REFUSE_SCALAR_COUNT_INVALID);
    int k = scalars[0], n = scalars[1], kind = scalars[2], reps = scalars[3];
    int two = (kind & 8) != 0;  /* kind bit 3: two-stage activation (second block ACT_STRIDE=5120 bytes after the first) */
    /* The format field is three bits, so NVFP4 (id 9) is not addressable here; kind value 9 is q4_1 with the
     * two-stage flag.  NVFP4 runs only through T_GEMV_NVFP4, and prefill has no NVFP4 reader yet. */
    if (kind < 0 || (kind & ~31) || (kind & 7) >= HEXMO_FMT_COUNT) return BAD(REFUSE_UNSUPPORTED_WEIGHT_KIND);
    const int dma = (kind & 16) != 0;
    kind &= 7;
    uint64_t wb = tiled_bytes(kind, (unsigned)n, (unsigned)k);
    if (k <= 0 || k % 128 || n <= 0 || wb == 0) return BAD(REFUSE_SHAPE_NOT_DIVISIBLE);
    if ((reps & 0xFFFF) < 1 || ((reps >> 16) & 0xFF) > HVX_WORKERS) return BAD(REFUSE_WORKERS_EXCEED_HVX_UNITS);
    if (sizes[2] < wb) return BAD(REFUSE_WEIGHT_EXTENT_INVALID);
    if (sizes[1] < (two ? ACT_STRIDE : 0ull) + (uint64_t)k + 4ull * ((unsigned)k / 32) + 4ull * ((unsigned)k / 16) ||
        sizes[0] < 4ull * (((uint64_t)n + 31) / 32 * 32))
      return BAD(REFUSE_BUFFER_EXTENT_OUT_OF_RANGE);
    if (dma && tiled_bytes(kind, 32, (unsigned)k) > HEXMO_DMA_TILE_MAX)
      return BAD(REFUSE_DMA_TILE_EXCEEDS_THE_SLOT);
    break;
  }
#if HMX_THREADS
  case OP_PREFILL: {
    /* bufs: the seven decode views, tokens i32[m], work area f32[m][PF_ROW_FLOATS], times u64[128].
     * scalars: m (a multiple of 32, <= the device's pf_max_m), pos0, spec_hash, [layer_lo, layer_n].  The optional
     * layer pair selects the range this call runs out of its weight base: a windowed host passes one window per
     * call; a resident caller keeps passing three and gets the whole model.  Both are normalised to five here so
     * the dispatch and run_op see a complete command (dispatch copies only nscalar words), and the runtime appends
     * the FFN row-group count it derived from the VTCM budget as a sixth. */
    if (nbuf != 10 || (nscalar != 3 && nscalar != 5)) return BAD(REFUSE_SCALAR_COUNT_INVALID);
    for (unsigned i = (split || windowed) ? 1 : 0; i < nbuf; ++i)   /* segment/window weights are checked elsewhere */
      for (unsigned j = (split || windowed) ? 1 : 0; j < i; ++j) {
        uintptr_t a = (uintptr_t)bufs[i], b = (uintptr_t)bufs[j];
        if (sizes[i] && sizes[j] && (uint64_t)a < (uint64_t)b + sizes[j] && (uint64_t)b < (uint64_t)a + sizes[i])
          return BAD(REFUSE_BUFFERS_OVERLAP);
      }
    const int m = scalars[0], pos0 = scalars[1];
    const int lo = nscalar == 5 ? scalars[3] : 0;
    const int nl = nscalar == 5 ? scalars[4] : LAYERS;
    if ((unsigned)scalars[2] != HEXMO_SPEC_HASH32) return BAD(REFUSE_SPEC_HASH_MISMATCH);
    if (m < 32 || m > (int)PF_MAX_M || m % 32 || pos0 < 0 || pos0 + m > CTX) return BAD(REFUSE_PREFILL_CHUNK_INVALID);
    if (lo < 0 || nl < 1 || lo + nl > LAYERS) return BAD(REFUSE_INVALID_COMMAND);
#if PF_ATTN_HMX
    /* The HMX attention packs every visible K/V block in VTCM (attn_gqa_prefill.mojo).  Above a prompt frontier
     * whose pack no longer fits the grant the kernel returns without computing, so refuse the chunk here: the
     * 27B's 8 MiB grant holds the pack up to 1664 keys (docs/BONSAI.md). */
    {
      const unsigned kend = (unsigned)(pos0 + m);
      const unsigned nkb = (kend + PF_ATTN_KB - 1) / PF_ATTN_KB;
      if ((uint64_t)PF_ATTN_KV_BASE + 2ull * N_KV * nkb * PF_ATTN_KBLK >
          (uint64_t)(vtcm_request_bytes() - PF_VTCM_OFFSET))
        return BAD(REFUSE_VTCM_BUDGET_EXCEEDED);
    }
#endif
    if (sizes[1] < 4u * TABLE_WORDS || sizes[3] < KV_BYTES || sizes[4] < GDN_BYTES || sizes[5] < CONV_BYTES ||
        sizes[6] < ROPE_BYTES || sizes[7] < 4u * (unsigned)m || sizes[8] < 4ull * m * PF_ROW_FLOATS || sizes[9] < 1024)
      return BAD(REFUSE_BUFFER_EXTENT_OUT_OF_RANGE);
    if (!check_decode_table((const unsigned *)bufs[1], sizes[0], sizes[2], (unsigned)lo, (unsigned)nl))
      return BAD(REFUSE_CONTROL_TABLE_INVALID);
    if (split) {
      rebase_table((const unsigned *)bufs[1], (uintptr_t)sp->w0, (uintptr_t)sp->w1, (uintptr_t)arena);
      bufs[1] = g_split_table;
    }
    for (int i = 0; i < m; ++i) {
      const int tok = ((const int *)bufs[7])[i];
      if (tok < 0 || tok >= VOCAB) return BAD(REFUSE_TOKEN_ID_OUTSIDE_THE_VOCABULARY);
    }
    {
      const unsigned parts = prefill_parts((unsigned)m);
      if (m > (int)prefill_max_m() || prefill_need((unsigned)m, parts) > vtcm_request_bytes() - PF_VTCM_OFFSET)
        return BAD(REFUSE_VTCM_BUDGET_EXCEEDED);
      scalars[5] = (int)parts;
    }
    scalars[3] = lo;
    scalars[4] = nl;
    nscalar = 6;
    break;
  }
#endif
  case OP_KV8: {
    /* bufs: table, kv, scratch. scalars: pos_end, spec_hash. */
    if (nbuf != 4 || nscalar != 2) return BAD(REFUSE_SCALAR_COUNT_INVALID);
    if ((unsigned)scalars[1] != HEXMO_SPEC_HASH32) return BAD(REFUSE_SPEC_HASH_MISMATCH);
    if (scalars[0] < 1 || scalars[0] > CTX) return BAD(REFUSE_CONTEXT_EXCEEDED);
    if (sizes[2] < KV_BYTES || sizes[3] < 2ull * KV_LAYER_HALF * 4ull) return BAD(REFUSE_BUFFER_EXTENT_OUT_OF_RANGE);
    if (sizes[1] < 4u * TABLE_WORDS) return BAD(REFUSE_CONTROL_TABLE_INVALID);
    if (split) {
      rebase_table((const unsigned *)bufs[1], (uintptr_t)sp->w0, (uintptr_t)sp->w1, (uintptr_t)arena);
      bufs[1] = g_split_table;
    }
    break;
  }
  case OP_DECODE: {
    /* bufs: weights, table, state, kv, gdn, conv, rope. scalars: token, position, n_layers, run_head, spec_hash,
       [layer_lo].  The optional sixth scalar selects the first layer, so a windowed host runs [layer_lo,
       layer_lo + n_layers) out of one weight mapping; resident callers keep passing five. */
    if (nbuf != 7 || (nscalar != 5 && nscalar != 6)) return BAD(REFUSE_SCALAR_COUNT_INVALID);
    /* Read-only weights/table/rope must not alias writable state regions.
       Zero-length regions (e.g. LFM has no GDN) are legitimate empty views. */
    for (unsigned i = (split || windowed) ? 1 : 0; i < nbuf; ++i)   /* segment/window weights are checked elsewhere */
      for (unsigned j = (split || windowed) ? 1 : 0; j < i; ++j) {
        uintptr_t a = (uintptr_t)bufs[i], b = (uintptr_t)bufs[j];
        if (sizes[i] && sizes[j] && (uint64_t)a < (uint64_t)b + sizes[j] &&
            (uint64_t)b < (uint64_t)a + sizes[i]) return BAD(REFUSE_BUFFERS_OVERLAP);
      }
    if ((unsigned)scalars[4] != HEXMO_SPEC_HASH32) return BAD(REFUSE_SPEC_HASH_MISMATCH);
    if (scalars[0] < 0 || scalars[0] >= VOCAB) return BAD(REFUSE_TOKEN_ID_OUTSIDE_THE_VOCABULARY);
    if (scalars[1] < 0 || scalars[1] >= CTX) return BAD(REFUSE_CONTEXT_EXCEEDED);
    if (scalars[2] < 1 || scalars[2] > LAYERS || scalars[3] < 0 || scalars[3] > 7 ||  /* bit0 head, bit1 profile, bit2 head only */
        scalars[5] < 0 || scalars[5] + scalars[2] > LAYERS)
      return BAD(REFUSE_INVALID_COMMAND);
    if (sizes[1] < 4u * TABLE_WORDS || sizes[3] < KV_BYTES || sizes[4] < GDN_BYTES || sizes[5] < CONV_BYTES ||
        sizes[6] < ROPE_BYTES)
      return BAD(REFUSE_BUFFER_EXTENT_OUT_OF_RANGE);
    if (!check_decode_table((const unsigned *)bufs[1], sizes[0], sizes[2], (unsigned)scalars[5], (unsigned)scalars[2]))
      return BAD(REFUSE_CONTROL_TABLE_INVALID);
    if (split) {
      rebase_table((const unsigned *)bufs[1], (uintptr_t)sp->w0, (uintptr_t)sp->w1, (uintptr_t)arena);
      bufs[1] = g_split_table;
    }
    break;
  }
  case OP_TEST: {
    /* Test-only. Shape contracts per kernel; every view must hold what the kernel touches. */
    if (nscalar < 1) return BAD(REFUSE_INVALID_COMMAND);
    int k = scalars[0];
    #define NEED(i, bytes) do { if ((i) >= (int)nbuf || sizes[(i)] < (unsigned)(bytes)) return BAD(REFUSE_BUFFER_EXTENT_OUT_OF_RANGE); } while (0)
    switch (k) {
    case T_RMSNORM: {
      if (nbuf != 3 || nscalar != 5) return BAD(REFUSE_INVALID_COMMAND);
      int rows = scalars[1], len = scalars[2], stride = scalars[3];
      if (rows < 1 || rows > 16 || len < 64 || len % 64 || stride < len || stride > 1024) return BAD(REFUSE_INVALID_COMMAND);
      NEED(0, 4u * ((rows - 1) * stride + len)); NEED(1, 4u * ((rows - 1) * stride + len)); NEED(2, 4u * len);
      break;
    }
    case T_ROPE: {
      if (nbuf != 3 || nscalar != 3) return BAD(REFUSE_INVALID_COMMAND);
      int h = scalars[1], stride = scalars[2];
      if (h < 1 || h > 16 || stride < ROPE_DIM || stride > 1024) return BAD(REFUSE_INVALID_COMMAND);
      NEED(0, 4u * ((h - 1) * stride + ROPE_DIM)); NEED(1, ROPE_HALF * 4); NEED(2, ROPE_HALF * 4);
      break;
    }
    case T_ADALN:
    case T_GATE_ADD: { /* bufs: y/x [rows][n], x/y [rows][n], shift|gate [n], (adaLN only) scale [n]. scalars: rows, n, (adaLN) eps */
      const int ada = k == T_ADALN;
      if (nbuf != (ada ? 4 : 3) || nscalar != (ada ? 5 : 3)) return BAD(REFUSE_INVALID_COMMAND);
      int rows = scalars[1], n = scalars[2];
      if (rows < 1 || rows > 2048 || n < 64 || n % 64 || n > 8192) return BAD(REFUSE_INVALID_COMMAND);
      NEED(0, 4ull * rows * n); NEED(1, 4ull * rows * n); NEED(2, 4ull * n);
      if (ada) NEED(3, 4ull * n);
      break;
    }
    case T_GLUMB_DW: { /* bufs: o [h*w][f], y [h*w][2f], taps [9][2f], bias [2f]. scalars: h, w, f */
      if (nbuf != 4 || nscalar != 4) return BAD(REFUSE_INVALID_COMMAND);
      int h = scalars[1], wd = scalars[2], f = scalars[3];
      if (h < 1 || wd < 1 || h * wd > 4096 || f < 64 || f % 64 || f > 4096) return BAD(REFUSE_INVALID_COMMAND);
      NEED(0, 4ull * h * wd * f); NEED(1, 8ull * h * wd * f); NEED(2, 72ull * f); NEED(3, 8ull * f);
      break;
    }
    case T_LINATTN_KV:
    case T_LINATTN: { /* head_dim 32. KV bufs: kv [heads][33][32], k [n][ld], v [n][ld]; apply bufs: out, q, kv.
                         scalars: n, heads, ld */
      if (nbuf != 3 || nscalar != 4) return BAD(REFUSE_INVALID_COMMAND);
      int n = scalars[1], heads = scalars[2], ld = scalars[3];
      if (n < 1 || n > 4096 || heads < 1 || heads > 64 || ld < heads * 32 || ld > 4096) return BAD(REFUSE_INVALID_COMMAND);
      const int kvfirst = k == T_LINATTN_KV;
      NEED(0, kvfirst ? 4ull * heads * 33 * 32 : 4ull * n * ld);
      NEED(1, 4ull * n * ld);
      NEED(2, kvfirst ? 4ull * n * ld : 4ull * heads * 33 * 32);
      break;
    }
    case T_XATTN: { /* head_dim 72. bufs: dst [n][ld], q [n][ld], kt [heads][72][ceil64(nk)] (K transposed per head), v [nk][ld]. scalars: n, nk, heads, ld */
      if (nbuf != 4 || nscalar != 5) return BAD(REFUSE_INVALID_COMMAND);
      int n = scalars[1], nk = scalars[2], heads = scalars[3], ld = scalars[4];
      if (n < 1 || n > 4096 || nk < 1 || nk > 1024 || heads < 1 || heads > 64 || ld < heads * 72 || ld > 8192)
        return BAD(REFUSE_INVALID_COMMAND);
      NEED(0, 4ull * n * ld); NEED(1, 4ull * n * ld); NEED(2, 4ull * heads * 72 * ((nk + 63) / 64 * 64)); NEED(3, 4ull * nk * ld);
      break;
    }
    case T_ATTN:
    case T_ATTN_FAST: {
      if (nbuf != 6 || nscalar != 3) return BAD(REFUSE_INVALID_COMMAND);
      int len = scalars[1], window = scalars[2];
      if (len < 1 || len > CTX || window < 0 || window > CTX) return BAD(REFUSE_INVALID_COMMAND);
      NEED(0, N_Q * HD * 4); NEED(1, N_Q * ATTN_QSTRIDE * 4); NEED(2, KV_LAYER_HALF * 4u);
      NEED(3, KV_LAYER_HALF * 4u); NEED(4, N_Q * CTX * 4); NEED(5, N_Q * 4);
      break;
    }
    case T_CONV:
      if (nbuf != 4 || nscalar != 1) return BAD(REFUSE_INVALID_COMMAND);
      NEED(0, GDN_CH * 4); NEED(1, GDN_CH * 4); NEED(2, GDN_CONV_ELEMS * 4);
      NEED(3, (GDN_CONV_ELEMS + GDN_CH) * 4);
      break;
    case T_GDN:
      if (nbuf != 7 || nscalar != 1) return BAD(REFUSE_INVALID_COMMAND);
      NEED(0, GDN_H * GDN_D * GDN_D * 4); NEED(1, GDN_CH * 4); NEED(2, GDN_H * 4); NEED(3, GDN_H * 4);
      NEED(4, GDN_H * 4); NEED(5, GDN_H * 4); NEED(6, GDN_H * GDN_D * 4);
      break;
    case T_GATENORM:
      if (nbuf != 4 || nscalar != 1) return BAD(REFUSE_INVALID_COMMAND);
      NEED(0, GDN_H * GDN_D * 4); NEED(1, GDN_H * GDN_D * 4); NEED(2, GDN_H * GDN_D * 4);
      NEED(3, GDN_D * 4);
      break;
    case T_SILU: {
      if (nbuf != 3 || nscalar != 2) return BAD(REFUSE_INVALID_COMMAND);
      int n = scalars[1];
      if (n < 64 || n % 64 || n > INTER) return BAD(REFUSE_INVALID_COMMAND);
      NEED(0, 4u * n); NEED(1, 4u * n); NEED(2, 4u * n);
      break;
    }
    case T_SILU_T: { /* y = tanh-form silu(gate) * up, n floats */
      if (nbuf != 3 || nscalar != 2 || scalars[1] < 64 || scalars[1] % 64) return BAD(REFUSE_INVALID_COMMAND);
      NEED(0, 4ull * scalars[1]); NEED(1, 4ull * scalars[1]); NEED(2, 4ull * scalars[1]);
      break;
    }
    case T_QUANT: { /* int8 activation quantizer. bufs: act, x. scalars: k */
      if (nbuf != 2 || nscalar != 4 || (scalars[2] != 0 && scalars[2] != 1) || (scalars[3] != 0 && scalars[3] != 1)) return BAD(REFUSE_INVALID_COMMAND);
      int k = scalars[1];
      if (k < 128 || k % 128 || k > 4096) return BAD(REFUSE_INVALID_COMMAND);
      NEED(0, (scalars[2] ? ACT_STRIDE : 0u) + (unsigned)k + 4u * ((unsigned)k / 32) + 4u * ((unsigned)k / 16)); NEED(1, 4u * (unsigned)k);
      break;
    }
    case T_EMBED: { /* embedding row gather. bufs: x, tiles. scalars: token */
      if (nbuf != 2 || nscalar != 2) return BAD(REFUSE_INVALID_COMMAND);
      int token = scalars[1];
      if (token < 0 || token >= VOCAB) return BAD(REFUSE_INVALID_COMMAND);
      NEED(0, 4 * HIDDEN); NEED(1, ((uint64_t)token / 32 + 1) * EMBED_TILE_BYTES);
      break;
    }
    case T_FWHT_ROWS: { /* batched blockwise Hadamard. bufs: x f32 [m][ldx], signs f32 [width].
                           scalars: m, ldx, width, sign_first, inv_sqrt_block (float bits) */
      if (nbuf != 2 || nscalar != 6) return BAD(REFUSE_INVALID_COMMAND);
      int m = scalars[1], ldx = scalars[2], width = scalars[3];
      if (m < 1 || m > 2048 || ldx < width || width < 32 || width % 32 || (scalars[4] != 0 && scalars[4] != 1))
        return BAD(REFUSE_INVALID_COMMAND);
      NEED(0, 4ull * m * ldx); NEED(1, 4ull * width);
      break;
    }
    case T_GEMV_NVFP4: { /* bufs: y f32 [ceil(n/32)*32], act packet, nvfp4 tiles. scalars: k, n, primed.
                          * The tile may exceed a slot (the 9B ffn_down), so this is the direct kernel entry, not
                          * the kind-masked OP_GEMV path.  OP_TEST never primes, so primed must be 0. */
      if (nbuf != 3 || nscalar != 4) return BAD(REFUSE_INVALID_COMMAND);
      const int k = scalars[1], n = scalars[2], primed = scalars[3];
      if (k < 64 || k % 64 || n < 1 || primed != 0) return BAD(REFUSE_INVALID_COMMAND);
      const uint64_t wb = tiled_bytes(KIND_NVFP4, (unsigned)n, (unsigned)k);
      const uint64_t yb = 4ull * (((uint64_t)n + 31) / 32 * 32);
      const uint64_t ab = (uint64_t)k + 4ull * ((uint64_t)k / 32) + 4ull * ((uint64_t)k / 16);
      if (wb == 0) return BAD(REFUSE_SHAPE_NOT_DIVISIBLE);
      if (sizes[0] < yb || sizes[1] < ab || sizes[2] < wb) return BAD(REFUSE_BUFFER_EXTENT_OUT_OF_RANGE);
      break;
    }
#if HMX_THREADS
    case T_HMX_GEMM: { /* C = A B^T, fp16. bufs: c [m][n], a [m][k], b [n][k], times u64[3] (pack, fire, unpack
                        * ticks). scalars: m, n, k (multiples of 32), reps (fires over the same tiles) */
      if (nbuf != 4 || nscalar != 5 || scalars[4] < 1 || scalars[4] > 100000) return BAD(REFUSE_INVALID_COMMAND);
      unsigned m = (unsigned)scalars[1], n = (unsigned)scalars[2], kk = (unsigned)scalars[3];
      if (!m || !n || !kk || m % 32 || n % 32 || kk % 32 || m > 1024 || n > 1024 || kk > 4096) return BAD(REFUSE_INVALID_COMMAND);
      /* A, B and C tiles plus the 256-byte scale table must fit the VTCM after the reserved head. */
      const uint64_t tiles = 2ull * ((uint64_t)m * kk + (uint64_t)n * kk + (uint64_t)m * n) + 256;
      if (vtcm_request_bytes() < HMX_VTCM_OFFSET || tiles > vtcm_request_bytes() - HMX_VTCM_OFFSET) return BAD(REFUSE_VTCM_BUDGET_EXCEEDED);
      NEED(0, 2ull * m * n); NEED(1, 2ull * m * kk); NEED(2, 2ull * n * kk); NEED(3, 24);
      break;
    }
    case T_HMX_PROJ: { /* y = x W^T (+ y). bufs: y f32 [m][n], x f32 [m][k], w tiles [n/32], times u64[6]
                        * (pack, pipeline, HVX busy, HMX busy, DMA wait, dequant ticks). scalars: m, n, k, accumulate (0/1), kind */
      if (nbuf != 4 || nscalar != 6 || (scalars[4] != 0 && scalars[4] != 1)) return BAD(REFUSE_INVALID_COMMAND);
      const int pkind = scalars[5];
      if (pkind != KIND_Q4_0 && pkind != KIND_Q4_1 && pkind != KIND_Q8_0 && pkind != KIND_Q5_K &&
          pkind != KIND_T2 && pkind != KIND_NVFP4 && pkind != KIND_F16 && pkind != KIND_F32) return BAD(REFUSE_UNSUPPORTED_WEIGHT_KIND);
      unsigned m = (unsigned)scalars[1], n = (unsigned)scalars[2], kk = (unsigned)scalars[3];
      if (!m || !n || !kk || m % 32 || n % 32 || kk % 32 || m > 512 || n > 16384 || kk > 16384) return BAD(REFUSE_INVALID_COMMAND);
      if (pkind == KIND_NVFP4 && kk % HEXMO_FMT_ELEMS[KIND_NVFP4]) return BAD(REFUSE_INVALID_COMMAND);
      /* fp16 activation tiles, the scale table (padded to one 2048-byte tile), and at least one output-row tile
       * (32 x k weights and m x 32 outputs, fp16) double-buffered: group size g >= 1 (gemm_hmx_proj.mojo). */
      const uint64_t need = 2ull * m * kk + 2048 + 2ull * (2ull * 32 * kk + 2ull * m * 32);
      if (vtcm_request_bytes() < HMX_VTCM_OFFSET || need > vtcm_request_bytes() - HMX_VTCM_OFFSET) return BAD(REFUSE_VTCM_BUDGET_EXCEEDED);
      /* t2 keeps a 128-value group's slots and scales in two planes of a 32-row tile; f32 is plain rows; f16 is
       * already in HMX tile order, so its tile is 32 rows x 32 columns of two bytes. */
      const uint64_t wbytes = pkind == KIND_F32 ? 4ull * n * kk
                            : pkind == KIND_F16 ? 2ull * n * kk
                            : pkind == KIND_T2 ? (uint64_t)(n / 32) * (kk / 128) * HEXMO_FMT_BYTES[KIND_T2]
                            : tiled_bytes(pkind, n, kk);
      NEED(0, 4ull * m * n); NEED(1, 4ull * m * kk); NEED(2, wbytes);
      NEED(3, 48);
      break;
    }
    case T_HMX_INT4: { /* 2x int4 rate probe. bufs: out u8[2048], act u8[2048], wgt u8[1024], times u64[3].
                        * scalars: reps */
      if (nbuf != 4 || nscalar != 3 || scalars[1] < 1 || scalars[1] > 100000 || scalars[2] < 0 || scalars[2] > 8)
        return BAD(REFUSE_INVALID_COMMAND);
      if (vtcm_request_bytes() < HMX_VTCM_OFFSET + 128ull * 1024) return BAD(REFUSE_VTCM_BUDGET_EXCEEDED);
      NEED(0, 2048); NEED(1, 2048); NEED(2, 1024); NEED(3, 24);
      if (scalars[2] >= 5) { NEED(1, 65536); NEED(2, 65536); }
      break;
    }
    case T_HMX_INT4_GEMM: { /* one 2x int4 GEMM. bufs: dst u8[16384], act u8[2048], wgt u8[1024],
                             * bias u8[1024], times u64[3]. No extra scalars. */
      if (nbuf != 5 || nscalar != 2 || scalars[1] < 0 || scalars[1] > 7) return BAD(REFUSE_INVALID_COMMAND);
      if (vtcm_request_bytes() < HMX_VTCM_OFFSET + 20ull * 1024) return BAD(REFUSE_VTCM_BUDGET_EXCEEDED);
      NEED(0, 16384); NEED(1, 2048); NEED(2, 1024); NEED(3, 1024); NEED(4, 24);
      break;
    }
    case T_HMX_INT4_PROJ: { /* int4 projection. bufs: raw [(n/64)*16384], xq [m*k] or packed
                             * [(m/64)*(k/32)*2048], w 2x [(n/64)*(k/32)*1024] or Q4_0
                             * [(n/32)*(k/32)*576], sw [n] f32, sx [m] f32, bias [1024],
                             * times u64[3]. scalars: m, n, k, packed, wkind. */
      if (nbuf != 8 || nscalar != 7) return BAD(REFUSE_INVALID_COMMAND);
      unsigned m = (unsigned)scalars[1], n = (unsigned)scalars[2], kk = (unsigned)scalars[3];
      if (!m || !n || !kk || m % 64 || n % 64 || kk % 32 || m > 512 || n > 16384 || kk > 16384)
        return BAD(REFUSE_INVALID_COMMAND);
      if (scalars[4] < 0 || scalars[4] > 3) return BAD(REFUSE_INVALID_COMMAND);   /* bit 0 packed xq, bit 1 DMA weights */
      if (scalars[5] != 0 && scalars[5] != 1) return BAD(REFUSE_INVALID_COMMAND);
      if ((scalars[4] & 2) && scalars[5] != 0) return BAD(REFUSE_INVALID_COMMAND);   /* DMA needs the pre-packed blob */
      if (scalars[6] < 0 || scalars[6] > 2) return BAD(REFUSE_INVALID_COMMAND);
      {
        uint64_t kt = kk / 32, mt = m / 64;
        uint64_t act_bytes = (scalars[4] & 1) ? mt * kt * 2048ull : (uint64_t)m * kk;
        uint64_t w_bytes = scalars[5] ? (uint64_t)(n / 32) * (kk / 32) * 576
                                      : (uint64_t)(n / 64) * (kk / 32) * 1024;
        uint64_t wbuf = ((4 * kt * 1024 + 2047) / 2048) * 2048;
        uint64_t need = act_bytes + ((scalars[4] & 2) ? 2 * wbuf : wbuf) + mt * 4 * 16384 + 1024;
        if (vtcm_request_bytes() < HMX_VTCM_OFFSET + need) return BAD(REFUSE_VTCM_BUDGET_EXCEEDED);
        NEED(0, mt * (n / 64) * 16384); NEED(1, act_bytes); NEED(2, w_bytes);
      }
      NEED(3, 4ull * n); NEED(4, 4ull * m); NEED(5, 1024); NEED(6, 64); NEED(7, 4ull * n);
      break;
    }
    case T_HMX_A16W8_PROJ: { /* bufs: y [m*n] f32, xq [m/32*k/32*2048], w [n/32*k/32*1024],
                              * cw [n] f32, bias [n/32*256], sa [m/32] f32, times u64[6].
                              * scalars: m, n, k. */
      if (nbuf != 7 || nscalar != 6) return BAD(REFUSE_INVALID_COMMAND);
      unsigned m = (unsigned)scalars[1], n = (unsigned)scalars[2], kk = (unsigned)scalars[3];
      if (!m || !n || !kk || m % 32 || n % 32 || kk % 32 || m > 512 || n > 16384 || kk > 16384)
        return BAD(REFUSE_INVALID_COMMAND);
      if (scalars[4] > 2 || scalars[5] > 1) return BAD(REFUSE_INVALID_COMMAND);
      if (scalars[4] == 2) {
        uint64_t mt = m / 32, kt = kk / 32;
        uint64_t nb = n / 32, nblk = nb < 4 ? nb : 4;
        uint64_t need = mt * kt * 2048 + nblk * kt * 1024 + nblk * 256;
        if (4ull * m * n < need) return BAD(REFUSE_INVALID_COMMAND);
      }
      {
        uint64_t mt = m / 32, kt = kk / 32;
        /* Double-buffered weight/bias slots and output tiles; the output area is rounded up to
         * a 2048-byte boundary after the two 512-byte bias slots. */
        uint64_t need = mt * kt * 2048 + 2 * 4 * kt * 1024 + 2048 + 2 * mt * 4 * 2048;
        if (vtcm_request_bytes() < HMX_VTCM_OFFSET + need) return BAD(REFUSE_VTCM_BUDGET_EXCEEDED);
        NEED(0, 4ull * m * n); NEED(1, mt * kt * 2048); NEED(2, (uint64_t)(n / 32) * (kk / 32) * (scalars[5] ? 576 : 1024));
      }
      NEED(3, 4ull * n); NEED(4, (uint64_t)(n / 32) * 256); NEED(5, 4ull * (m / 32)); NEED(6, 64);
      break;
    }
#endif
    case T_HMX_A16W4_PROJ: { /* bufs: xq [m/32*k/32*2048], w [n/32*k/32*512], bias [n/32*256],
                              * dump u8[2048], times u64[3]. scalars: m, n, k, copy_out. */
      if (nbuf != 5 || nscalar != 5) return BAD(REFUSE_INVALID_COMMAND);
      unsigned m = (unsigned)scalars[1], n = (unsigned)scalars[2], kk = (unsigned)scalars[3];
      if (!m || !n || !kk || m % 32 || n % 32 || kk % 32 || m > 512 || n > 16384 || kk > 16384)
        return BAD(REFUSE_INVALID_COMMAND);
      if (scalars[4] < 0 || scalars[4] > 255) return BAD(REFUSE_INVALID_COMMAND);
      {
        uint64_t need = (uint64_t)(m / 32) * (kk / 32) * 2048 + 4ull * (kk / 32) * 512
                        + (((uint64_t)(n / 32) * 256 + 2047) / 2048) * 2048 + 4096;
        if (vtcm_request_bytes() < HMX_VTCM_OFFSET || need > vtcm_request_bytes() - HMX_VTCM_OFFSET)
          return BAD(REFUSE_VTCM_BUDGET_EXCEEDED);
      }
      NEED(0, (uint64_t)(m / 32) * (kk / 32) * 2048);
      NEED(1, (uint64_t)(n / 32) * (kk / 32) * ((scalars[4] & 128) ? 576 : 512));   /* bit 7: the Q4_0 arena layout */
      NEED(2, (uint64_t)(n / 32) * 256);
      NEED(3, 2048);
      NEED(4, 24);
      break;
    }
    case T_QUANT_CM: { /* bufs: dst [m/64*k/32*2048], sx [m] f32, src [m/32*k/32*2048], times u64.
                        * scalars: m, k. */
      if (nbuf != 4 || nscalar != 3) return BAD(REFUSE_INVALID_COMMAND);
      unsigned m = (unsigned)scalars[1], kk = (unsigned)scalars[2];
      if (!m || !kk || m % 2 || m > 512 || kk % 32 || kk > 16384) return BAD(REFUSE_INVALID_COMMAND);
      NEED(0, (uint64_t)(m / 64) * (kk / 32) * 2048);
      NEED(1, 4ull * m);
      NEED(2, (uint64_t)(m / 32) * (kk / 32) * 2048);
      NEED(3, 8);
      break;
    }
    case T_QUANT_A16: { /* bufs: dst [m/32*k/32*2048], sa [m/32] f32, src [m/32*k/32*2048], times u64.
                         * scalars: m, k, dyn. */
      if (nbuf != 4 || nscalar != 4) return BAD(REFUSE_INVALID_COMMAND);
      unsigned m = (unsigned)scalars[1], kk = (unsigned)scalars[2];
      if (!m || !kk || m % 32 || m > 512 || kk % 32 || kk > 16384 || scalars[3] < 0 || scalars[3] > 1)
        return BAD(REFUSE_INVALID_COMMAND);
      NEED(0, (uint64_t)(m / 32) * (kk / 32) * 2048);
      NEED(1, 4ull * (m / 32));
      NEED(2, (uint64_t)(m / 32) * (kk / 32) * 2048);
      NEED(3, 8);
      break;
    }
    case T_PACK_SWIGLU_CM: { /* bufs: dst [m/64*k/32*2048], sx [m] f32, gate [m*k] f32,
                              * up [m*k] f32, times u64. scalars: m, k. */
      if (nbuf != 5 || nscalar != 3) return BAD(REFUSE_INVALID_COMMAND);
      unsigned m = (unsigned)scalars[1], kk = (unsigned)scalars[2];
      if (!m || !kk || m % 2 || m > 512 || kk % 32 || kk > 16384) return BAD(REFUSE_INVALID_COMMAND);
      if (vtcm_request_bytes() < HMX_VTCM_OFFSET + 8ull * kk * HVX_WORKERS)
        return BAD(REFUSE_VTCM_BUDGET_EXCEEDED);
      NEED(0, (uint64_t)(m / 64) * (kk / 32) * 2048); NEED(1, 4ull * m);
      NEED(2, 4ull * m * kk); NEED(3, 4ull * m * kk); NEED(4, 64);
      break;
    }
    case T_BARRIER:
      if (nbuf != 0 || nscalar != 2 || scalars[1] < 0 || scalars[1] > 1000000) return BAD(REFUSE_INVALID_COMMAND);
      break;
    case T_STREAM: { /* measurement probe: read nvec 128-byte vectors */
      if (nbuf != 2 || nscalar != 2) return BAD(REFUSE_INVALID_COMMAND);
      int nvec = scalars[1];
      if (nvec < 64 || nvec % 64 || nvec > (1 << 22)) return BAD(REFUSE_INVALID_COMMAND);
      NEED(0, 4 * 128); NEED(1, (uint64_t)nvec * 128);
      break;
    }
    case T_SANA_BLOCK: { /* out, arena, x, cap, mod, depth, table, work; scalars rows, wd, mode, blocks */
      if (nbuf != 8 || nscalar != 5) return BAD(REFUSE_INVALID_COMMAND);
      int rows = scalars[1], wd = scalars[2], mode = scalars[3], blocks = scalars[4];
      if (rows < 1 || rows > 4096 || wd < 1 || wd > 64 || rows % wd || mode < 0 || blocks < 1 || blocks > 64)
        return BAD(REFUSE_INVALID_COMMAND);
      NEED(0, 4ull * rows * 1152);
      NEED(1, 1);
      NEED(2, 4ull * rows * 1152);
      NEED(3, 4ull * 320 * 1152);
      NEED(4, 4ull * blocks * 6 * 1152);
      NEED(5, 4ull * blocks * 9 * 5760);
      NEED(6, 4ull * blocks * 22);
      NEED(7, 4ull * 16444800);
      break;
    }
    case T_SANA_VAE_PROJ:
    case T_SANA_VAE_CONV3: { /* y, w, x, work; m, n, k, ldx, ldy, w_off. ldx < 0 is the depthwise path. */
      if (nbuf != 4 || nscalar != 7) return BAD(REFUSE_INVALID_COMMAND);
      if (scalars[1] < 1 || scalars[2] < 1 || scalars[3] < 1) return BAD(REFUSE_INVALID_COMMAND);
      NEED(0, 4); NEED(1, 1); NEED(2, 4); NEED(3, 4ull * 24);
      break;
    }
    default:
      return BAD(REFUSE_INVALID_COMMAND);
    }
    #undef NEED
    break;
  }
  default:
    return BAD(REFUSE_INVALID_COMMAND);
  }
  uint64_t t0 = HAP_perf_get_qtimer_count();
  AEEResult rc = dispatch(op, bufs, nbuf, scalars, nscalar);
  if (rc != AEE_SUCCESS) last_bad = REFUSE_DISPATCH_FAILED;
  if (rc == AEE_SUCCESS && (op == OP_DECODE || op == OP_PREFILL)) {
    /* Device-only time (19.2 MHz qtimer ticks), written after the kernel zeroed its counters.
       The looped-MoE family keeps its block-stack count in word 10 across windowed calls, so
       its timing goes to the two words after the kernel's control block. */
    unsigned *ctrl = (unsigned *)((unsigned char *)bufs[2] + ((const unsigned *)bufs[1])[T_CTRL]);
    uint64_t dt = HAP_perf_get_qtimer_count() - t0;
#if defined(INKLING) && INKLING
    ctrl[12] = (unsigned)dt;
    ctrl[13] = (unsigned)(dt >> 32);
#else
    ctrl[10] = (unsigned)dt;
    ctrl[11] = (unsigned)(dt >> 32);
#endif
  }
  return rc;
}

AEEResult hexmo_stats(remote_handle64 handle, unsigned *values, int len) {
  (void)handle;
  if (len < 16) return AEE_EBADPARM;
  values[0] = 1;
  values[1] = runtime.calls;
  values[2] = runtime.completed_workers;
  values[3] = runtime.vtcm_size;
  values[4] = runtime.join_rc;
  values[5] = runtime.exit_status;
  values[6] = runtime.release_rc;
  values[7] = runtime.hvx_rc;
  values[8] = last_sc[0];
  values[9] = last_sc[1];
  values[10] = last_sc[2];
  values[11] = last_sc[3];
  values[12] = 0;
  for (unsigned i = 0; i < THREADS; ++i) values[12] |= (runtime.lock_rc[i] ? 1u : 0u) << i;
  values[13] = last_bad;
  values[31] = last_bad_line;
  values[30] = g_check_line;
  values[14] = last_cmd_len;
  values[15] = (last_nbuf << 16) | (last_nscalar & 0xFFFF);
  if (len >= 32) {
    const uint64_t d[5] = {runtime.dt_vtcm, runtime.dt_threads, runtime.dt_join,
                           runtime.dt_release, runtime.dt_total};
    for (unsigned i = 0; i < 5; ++i) {
      values[16 + 2 * i] = (unsigned)d[i];
      values[17 + 2 * i] = (unsigned)(d[i] >> 32);
    }
    values[26] = (unsigned)qurt_hvx_get_units();  /* HVX hardware configuration (units of 128B in bits 8..15) */
    values[27] = ((unsigned)g_power_voted << 31) | ((unsigned)g_power_rc & 0x7FFFFFFFu);  /* HEXMO_POWER_BURST vote */
    values[28] = HVX_WORKERS;
    values[29] = HMX_THREADS;  /* 1: the build has an HMX worker */
#if HEXMO_SANA_SKEL
    values[30] = 0;            /* the Sana product has no prefill chunk */
#else
    values[30] = HMX_THREADS ? prefill_max_m() : 0;
#endif
  }
  return AEE_SUCCESS;
}

/* No C++ unwinding or registered finalizers cross the RPC boundary. */
void __register_frame_info_bases(const void *a, void *b, void *c, void *d) { (void)a; (void)b; (void)c; (void)d; }
void *__deregister_frame_info_bases(const void *a) { (void)a; return 0; }
void __cxa_finalize(void *a) { (void)a; }
