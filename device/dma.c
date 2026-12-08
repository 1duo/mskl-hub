/* HTP user-DMA double buffer for the GEMV weight stream.
 *
 * The user DMA engine (v68+) reads a descriptor from L2 and copies DDR -> VTCM
 * asynchronously. Each worker has two slots, so the next 32-row weight tile can
 * be in flight while the current tile is consumed from VTCM.
 *
 * The descriptor layout and the dmstart/dmwait sequences are the same ones used
 * by llama.cpp's ggml-hexagon dma-queue: the v73 (<75) 1-D descriptor has a
 * 24-bit size and 32-bit src/dst addresses.
 */
#include "dma.h"
#include <stdint.h>

extern void *hexmo_vtcm_base(void);

/* One descriptor row per team thread: THREADS is generated per (model, device), so a new worker count cannot
 * leave a thread without a descriptor (or reserve arrays for workers the device does not have). */
#define HEXMO_DMA_THREADS THREADS
#define HEXMO_DMA_BUFS 4
_Static_assert(THREADS <= HEXMO_DMA_THREADS, "every team thread needs its own DMA descriptors");
/* Per-worker DMA slot (HEXMO_DMA_SLOT_KIB, generated from the spec; the Mojo side reads the same value).
 * 256 KiB slots with 5 threads measured neutral on the q6c head for both
 * models, so the shipped 160 KiB x 8 layout stays. */

typedef struct hexmo_dma_desc_1d_s {
    void *next;
    uint32_t size:24;
    uint32_t desc_size:2;
    uint32_t dst_comp:1;
    uint32_t src_comp:1;
    uint32_t dst_bypass:1;
    uint32_t src_bypass:1;
    uint32_t order:1;
    uint32_t done:1;
    uint32_t src;
    uint32_t dst;
} hexmo_dma_desc_1d;

static hexmo_dma_desc_1d g_desc[HEXMO_DMA_THREADS][HEXMO_DMA_BUFS]
    __attribute__((aligned(128)));
static hexmo_dma_desc_1d g_dummy[HEXMO_DMA_THREADS]
    __attribute__((aligned(128)));
static uint8_t g_fallback[HEXMO_DMA_THREADS * HEXMO_DMA_BUFS * HEXMO_DMA_TILE_MAX]
    __attribute__((aligned(128)));

/* Per-worker fp32 scratch for the GDN step's decayed state rows (128x128
 * floats = 64 KiB).  It lives after the DMA slots, or in a DDR fallback when
 * the platform grant is too small to hold both. */
#define HEXMO_SCRATCH_HEAD (HEXMO_DMA_THREADS * HEXMO_DMA_BUFS * HEXMO_DMA_TILE_MAX)
#define HEXMO_SCRATCH_BYTES (64u * 1024u)
static uint8_t g_scratch_fallback[HEXMO_DMA_THREADS * HEXMO_SCRATCH_BYTES]
    __attribute__((aligned(128)));
extern unsigned hexmo_vtcm_bytes(void);

uint32_t maxmo_vtcm_scratch_addr(int tid) {
    uint8_t *base = (uint8_t *)hexmo_vtcm_base();
    if (base && hexmo_vtcm_bytes() >= HEXMO_SCRATCH_HEAD + HVX_WORKERS * HEXMO_SCRATCH_BYTES) {
        return (uint32_t)(uintptr_t)(base + HEXMO_SCRATCH_HEAD +
            (uintptr_t)tid * HEXMO_SCRATCH_BYTES);
    }
    return (uint32_t)(uintptr_t)(g_scratch_fallback +
        (uintptr_t)tid * HEXMO_SCRATCH_BYTES);
}

static inline void dmstart(void *next) {
    asm volatile(" release(%0):at" : : "r"(next));
    asm volatile(" dmstart(%0)" : : "r"(next));
}

static inline void dmlink(void *cur, void *next) {
    asm volatile(" release(%0):at" : : "r"(next));
    asm volatile(" dmlink(%0, %1)" : : "r"(cur), "r"(next));
}

static inline unsigned dmwait(void) {
    unsigned ret = 0;
    asm volatile(" %0 = dmwait" : "=r"(ret) : : "memory");
    return ret;
}

uint32_t maxmo_dma_buf_addr(int tid, int buf) {
    uint8_t *base = (uint8_t *)hexmo_vtcm_base();
    if (!base) {
        base = g_fallback;
    }
    return (uint32_t)(uintptr_t)(base +
        (uintptr_t)((tid * HEXMO_DMA_BUFS + buf) * HEXMO_DMA_TILE_MAX));
}

static void dma_fill(hexmo_dma_desc_1d *d, uint32_t src, uint32_t dst, int nbytes) {
    d->next = 0;
    d->size = (uint32_t)nbytes;
    d->desc_size = 0;   /* 1-D mode */
    d->dst_comp = 0;
    d->src_comp = 0;
    d->dst_bypass = 1;  /* VTCM must not be cached */
    d->src_bypass = 1;  /* stream weights straight from DDR */
    d->order = 0;
    d->done = 0;
    d->src = src;
    d->dst = dst;
}

void maxmo_dma_start(int tid, int buf, uint32_t src, int nbytes) {
    hexmo_dma_desc_1d *d = &g_desc[tid][buf];
    dma_fill(d, src, maxmo_dma_buf_addr(tid, buf), nbytes);
    dmstart(d);
}

void maxmo_dma_start2(int tid, int b0, int b1, uint32_t src0, uint32_t src1, int nbytes) {
    hexmo_dma_desc_1d *d0 = &g_desc[tid][b0];
    hexmo_dma_desc_1d *d1 = &g_desc[tid][b1];
    hexmo_dma_desc_1d *dummy = &g_dummy[tid];
    dma_fill(d0, src0, maxmo_dma_buf_addr(tid, b0), nbytes);
    dma_fill(d1, src1, maxmo_dma_buf_addr(tid, b1), nbytes);
    dummy->next = 0;
    dummy->size = 0;
    dummy->desc_size = 0;
    dummy->dst_comp = 0;
    dummy->src_comp = 0;
    dummy->dst_bypass = 1;
    dummy->src_bypass = 1;
    dummy->order = 0;
    dummy->done = 0;
    dummy->src = 0;
    dummy->dst = 0;
    /* ggml-hexagon's ring starts from a zero-length tail and only calls dmlink;
     * dmstart on the first real descriptor is not the ring-head contract. */
    dmlink(dummy, d0);
    dmlink(d0, d1);
}

void maxmo_dma_start_pairs(int tid, int base, uint32_t g0, uint32_t u0,
                           uint32_t g1, uint32_t u1, int pairs, int nbytes) {
    if (base + 3 >= HEXMO_DMA_BUFS) {
        return;
    }
    hexmo_dma_desc_1d *dummy = &g_dummy[tid];
    hexmo_dma_desc_1d *d0 = &g_desc[tid][base + 0];
    hexmo_dma_desc_1d *d1 = &g_desc[tid][base + 1];
    dma_fill(d0, g0, maxmo_dma_buf_addr(tid, base + 0), nbytes);
    dma_fill(d1, u0, maxmo_dma_buf_addr(tid, base + 1), nbytes);
    dummy->next = 0;
    dummy->size = 0;
    dummy->desc_size = 0;
    dummy->dst_comp = 0;
    dummy->src_comp = 0;
    dummy->dst_bypass = 1;
    dummy->src_bypass = 1;
    dummy->order = 0;
    dummy->done = 0;
    dummy->src = 0;
    dummy->dst = 0;
    dmlink(dummy, d0);
    dmlink(d0, d1);
    if (pairs > 1) {
        hexmo_dma_desc_1d *d2 = &g_desc[tid][base + 2];
        hexmo_dma_desc_1d *d3 = &g_desc[tid][base + 3];
        dma_fill(d2, g1, maxmo_dma_buf_addr(tid, base + 2), nbytes);
        dma_fill(d3, u1, maxmo_dma_buf_addr(tid, base + 3), nbytes);
        dmlink(d1, d2);
        dmlink(d2, d3);
    }
}

/* v73 (< v75) 2-D descriptor, as ggml-hexagon's dma-queue.h. */
typedef struct hexmo_dma_desc_2d_s {
    void *next;
    uint32_t reserved0:24;
    uint32_t desc_size:2;
    uint32_t dst_comp:1;
    uint32_t src_comp:1;
    uint32_t dst_bypass:1;
    uint32_t src_bypass:1;
    uint32_t order:1;
    uint32_t done:1;
    uint32_t src;
    uint32_t dst;
    uint32_t desc_type:8;
    uint32_t reserved1:24;
    uint32_t row_size:16;
    uint32_t nrows:16;
    uint32_t src_stride:16;
    uint32_t dst_stride:16;
    uint32_t src_offset:16;
    uint32_t dst_offset:16;
} __attribute__((aligned(32))) hexmo_dma_desc_2d;

static hexmo_dma_desc_2d g_desc2[HEXMO_DMA_THREADS][4] __attribute__((aligned(128)));
static hexmo_dma_desc_2d g_desc2_out[HEXMO_DMA_THREADS] __attribute__((aligned(128)));

static void dma_fill_2d(hexmo_dma_desc_2d *d, uint32_t src, uint32_t dst, int row_bytes, int nrows, int src_stride,
                        int dst_stride) {
    d->next = 0;
    d->reserved0 = 0;
    d->desc_size = 1;   /* 2-D mode */
    d->dst_comp = 0;
    d->src_comp = 0;
    d->dst_bypass = 1;
    d->src_bypass = 0;  /* through the cache: the source rows were just written by HVX stores */
    d->order = 0;
    d->done = 0;
    d->src = src;
    d->dst = dst;
    d->desc_type = 0;   /* 2-D, 16-bit fields */
    d->reserved1 = 0;
    d->row_size = (uint32_t)row_bytes;
    d->nrows = (uint32_t)nrows;
    d->src_stride = (uint32_t)src_stride;
    d->dst_stride = (uint32_t)dst_stride;
    d->src_offset = 0;
    d->dst_offset = 0;
}

/* Three strided row blocks DDR -> VTCM in one chain (prefill GDN chunk inputs): block i is `nrows` rows of
 * `row_bytes` at src_i (rows `src_stride` apart), landing contiguously at dst + i * dst_block. Strides and the
 * row size must fit 16 bits. Wait with maxmo_dma_wait. */
void maxmo_dma_rows3(int tid, uint32_t s0, uint32_t s1, uint32_t s2, uint32_t dst, int dst_block, int row_bytes,
                     int nrows, int src_stride) {
    hexmo_dma_desc_2d *d = g_desc2[tid];
    dma_fill_2d(&d[0], s0, dst, row_bytes, nrows, src_stride, row_bytes);
    dma_fill_2d(&d[1], s1, dst + (uint32_t)dst_block, row_bytes, nrows, src_stride, row_bytes);
    dma_fill_2d(&d[2], s2, dst + 2u * (uint32_t)dst_block, row_bytes, nrows, src_stride, row_bytes);
    dmstart(&d[0]);
    dmlink(&d[0], &d[1]);
    dmlink(&d[1], &d[2]);
}

/* Block 4 of the chain above (z rows for the GDN chunk), appended after the three. Call right after
 * maxmo_dma_rows3. */
void maxmo_dma_rows3_more(int tid, uint32_t s3, uint32_t dst, int row_bytes, int nrows, int src_stride) {
    hexmo_dma_desc_2d *d = g_desc2[tid];
    dma_fill_2d(&d[3], s3, dst, row_bytes, nrows, src_stride, row_bytes);
    dmlink(&d[2], &d[3]);
}

/* VTCM -> DDR: `nrows` contiguous rows of `row_bytes` at src to rows `dst_stride` apart at dst (prefill GDN
 * outputs). The destination is written around the cache, so it must not be dirty in it (the rows are only
 * read after the barrier, by HVX loads that then miss to DDR). Wait with maxmo_dma_wait. */
void maxmo_dma_rows_out(int tid, uint32_t src, uint32_t dst, int row_bytes, int nrows, int dst_stride) {
    hexmo_dma_desc_2d *d = &g_desc2_out[tid];
    dma_fill_2d(d, src, dst, row_bytes, nrows, row_bytes, dst_stride);
    d->src_bypass = 1;
    d->dst_bypass = 0;   /* through the cache, so later cached reads see it */
    dmstart(d);
}

/* DDR -> any VTCM address (prefill weight staging), descriptor slot `buf` of worker `tid`. Sizes above the 24-bit
 * field are split over consecutive slots by the caller. */
void maxmo_dma_to(int tid, int buf, uint32_t src, uint32_t dst, int nbytes) {
    hexmo_dma_desc_1d *d = &g_desc[tid][buf];
    dma_fill(d, src, dst, nbytes);
    dmstart(d);
}

/* Two DDR -> VTCM ranges to arbitrary addresses in one descriptor chain: the zero-length dummy tail is the ring
 * head (as in maxmo_dma_start2), so one maxmo_dma_wait covers both copies.  Used by the per-worker K-quarter
 * staging of a t2 tile's data and scales planes. */
void maxmo_dma_to2(int tid, int b0, int b1, uint32_t src0, uint32_t dst0, uint32_t src1, uint32_t dst1,
                   int n0, int n1) {
    hexmo_dma_desc_1d *d0 = &g_desc[tid][b0];
    hexmo_dma_desc_1d *d1 = &g_desc[tid][b1];
    hexmo_dma_desc_1d *dummy = &g_dummy[tid];
    dma_fill(d0, src0, dst0, n0);
    dma_fill(d1, src1, dst1, n1);
    dummy->next = 0;
    dummy->size = 0;
    dummy->desc_size = 0;
    dummy->dst_comp = 0;
    dummy->src_comp = 0;
    dummy->dst_bypass = 1;
    dummy->src_bypass = 1;
    dummy->order = 0;
    dummy->done = 0;
    dummy->src = 0;
    dummy->dst = 0;
    dmlink(dummy, d0);
    dmlink(d0, d1);
}

/* The whole-tile staging split: worker `tid` copies its contiguous share of output-row tiles [t0, t0 + nt). */
void maxmo_stage_tiles(int tid, uint32_t w, uint32_t dst, int t0, int nt, int tbytes, int nworkers) {
    int lo = (nt * tid) / nworkers;
    int hi = (nt * (tid + 1)) / nworkers;
    if (hi > lo) maxmo_dma_to(tid, 0, w + (uint32_t)(t0 + lo) * (uint32_t)tbytes,
                              dst + (uint32_t)lo * (uint32_t)tbytes, (hi - lo) * tbytes);
}

/* Worker `tid`'s contiguous K quarter of one t2 output-row tile: its data and scales planes as one linked chain.
 * `slot` selects the raw buffer half, `nb` is the tile's 128-element group count, `per` = nb / nworkers. */
void maxmo_stage_t2_k(int tid, uint32_t w, uint32_t raw, int tile, int slot, int rstride, int tb, int nb,
                      int per) {
    uint32_t src = w + (uint32_t)tile * (uint32_t)tb;
    uint32_t dst = raw + (uint32_t)(slot & 1) * (uint32_t)rstride + (uint32_t)tid * (uint32_t)per * 1088u;
    maxmo_dma_to2(tid, 0, 1, src + (uint32_t)tid * (uint32_t)per * 1024u, dst,
                  src + (uint32_t)nb * 1024u + (uint32_t)tid * (uint32_t)per * 64u, dst + (uint32_t)per * 1024u,
                  per * 1024, per * 64);
}

unsigned maxmo_dma_wait(void) {
    return dmwait();
}

/* Write back [p, p+n) from the data cache to DDR so a later DMA (which reads DDR, bypassing the cache)
 * sees it. Needed for KV rows written by HVX/scalar stores and read back through the K8 DMA path. */
void maxmo_dc_clean(uint32_t p, int n) {
    uintptr_t a = (uintptr_t)p & ~(uintptr_t)31, e = (uintptr_t)p + (uintptr_t)n;
    for (; a < e; a += 32) __asm__ volatile("dccleana(%0)" ::"r"(a) : "memory");
    __asm__ volatile("syncht" ::: "memory");
}

unsigned maxmo_dma_poll(void) {
    unsigned ret = 0;
    asm volatile(" %0 = dmpoll" : "=r"(ret) : : "memory");
    return ret;
}
