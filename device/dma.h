#ifndef HEXMO_DMA_H
#define HEXMO_DMA_H
#include <stdint.h>

/* The per-worker slot size comes from the model spec (Target.dma_slot_kib) through the generated model_gen.h
 * (HEXMO_DMA_SLOT_KIB) and, for the Mojo kernels, model_gen.mojo (DMA_SLOT_KIB): there is no second copy to keep
 * in step. 160 KiB is the default; a model whose down-projection tile is larger (Qwen3-4B, K=9728 q4_1 = 228 KiB)
 * needs 240 KiB, which leaves no VTCM for the GDN scratch and is only valid for GDN-free models. */
#include "model_gen.h"
#define HEXMO_DMA_TILE_MAX (HEXMO_DMA_SLOT_KIB * 1024u)

#ifdef __cplusplus
extern "C" {
#endif

/* One 1-D user-DMA descriptor per (worker, buffer slot). */
void maxmo_dma_start(int tid, int buf, uint32_t src, int nbytes);
void maxmo_dma_start2(int tid, int b0, int b1, uint32_t src0, uint32_t src1, int nbytes);
void maxmo_dma_start_pairs(int tid, int base, uint32_t g0, uint32_t u0, uint32_t g1, uint32_t u1, int pairs, int nbytes);
unsigned maxmo_dma_wait(void);
void maxmo_dma_to(int tid, int buf, uint32_t src, uint32_t dst, int nbytes);
void maxmo_dma_to2(int tid, int b0, int b1, uint32_t src0, uint32_t dst0, uint32_t src1, uint32_t dst1,
                   int n0, int n1);
/* Whole-tile staging split (one DMA per worker) and the per-worker K-quarter t2 data+scales chain: the pointer
 * arithmetic lives here so the kernel side stays at the reviewed pointer-op baseline. */
void maxmo_stage_tiles(int tid, uint32_t w, uint32_t dst, int t0, int nt, int tbytes, int nworkers);
void maxmo_stage_t2_k(int tid, uint32_t w, uint32_t raw, int tile, int slot, int rstride, int tb, int nb,
                      int per);
void maxmo_dma_rows3(int tid, uint32_t s0, uint32_t s1, uint32_t s2, uint32_t dst, int dst_block, int row_bytes,
                     int nrows, int src_stride);
void maxmo_dma_rows3_more(int tid, uint32_t s3, uint32_t dst, int row_bytes, int nrows, int src_stride);
void maxmo_dma_rows_out(int tid, uint32_t src, uint32_t dst, int row_bytes, int nrows, int dst_stride);
void maxmo_dc_clean(uint32_t p, int n);
unsigned maxmo_dma_poll(void);
uint32_t maxmo_dma_buf_addr(int tid, int buf);
uint32_t maxmo_vtcm_scratch_addr(int tid);

#ifdef __cplusplus
}
#endif
#endif
