#pragma once

/* MSKL kernel ABI — the canonical C prototypes for the exported entries.
 *
 * This header is the source of truth for every consumer's C/C++ adapter. It is
 * *not* included by the kernels; `decode.mojo` and `decode_prefill.mojo` are the
 * definitions, and they must keep these argument orders and types.
 *
 * One exported entry per object. The DSP loader rejects an image that carries
 * two exported HVX functions where one calls the other, so MSKL never ships a
 * link-time alias in Mojo. Consumers that need a different C name write a C
 * wrapper (C calling Mojo is fine) or update the call site.
 *
 * Buffer rules (KERNEL_ABI.md):
 *   - Scalar arguments are passed by value in the declared order.
 *   - Arena views are 128-byte aligned; HMX tile operands are 2048-byte aligned.
 *   - `weights1`/`weights2` are the split-arena segments; an unsplit consumer
 *     passes `weights` for all three.
 *   - `logits_out` receives VOCAB floats, `next_out` the argmax token id.
 */

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* decode.mojo: mskl_decode_step */
void mskl_decode_step(const void *weights, const void *weights1, const void *weights2,
                      const uint32_t *table, void *state, void *kv, void *gdn, void *conv,
                      const float *rope_tab, int token, int position, int layer_lo,
                      int n_layers, int run_head, float *logits_out, int32_t *next_out);

/* decode.mojo: mskl_decode_steps — `batch` greedy steps in one launch (max 32). */
void mskl_decode_steps(const void *weights, const void *weights1, const void *weights2,
                       const uint32_t *table, void *state, void *kv, void *gdn, void *conv,
                       const float *rope_tab, int token, int position, int batch,
                       int layer_lo, int n_layers, int run_head, float *logits_out,
                       int32_t *tokens_out, int32_t *next_out);

/* decode_prefill.mojo: mskl_prefill — M prompt rows through layers [layer_lo, +layer_n). */
void mskl_prefill(const void *weights, const uint32_t *table, void *state, void *kv, void *gdn,
                  void *conv, const float *rope_tab, const int32_t *tokens, float *pf,
                  void *vtcm, int vtcm_bytes, int m, int pos0, int layer_lo, int layer_n,
                  int ffn_parts, uint64_t *times);

#ifdef __cplusplus
}
#endif
