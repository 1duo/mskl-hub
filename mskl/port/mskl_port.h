#pragma once

/* MSKL device port — what a consumer must implement for the kernels to run.
 *
 * The kernels are arithmetic only. Everything a host runtime owns stays in the
 * consumer: threads, barriers, VTCM/TCM, DMA, cache maintenance and the cycle
 * counter. This header is the complete list of symbols the kernel objects
 * import, plus `qshimQuery`, which `qaic_std.target.npu_thread_idx()` lowers to.
 *
 * Contract:
 *   - Every symbol is resolved when the DSP image loads. A missing symbol is a
 *     load failure, not a runtime default.
 *   - `npu_barrier()` must span exactly the workers the runtime dispatched for
 *     this invocation; its width is the runtime's, not the kernel's.
 *   - `qshimQuery(0, &v)` returns the calling worker index in `[0, width)`;
 *     query 1 returns the active team width; query 4 the VTCM/TCM byte size.
 *   - DMA addresses are DSP virtual addresses. The consumer owns slot sizes and
 *     the VTCM scratch layout; `maxmo_vtcm_scratch_addr` is the per-worker base.
 *   - `maxmo_dc_clean(p, n)` publishes `n` bytes at `p` before a DMA read.
 *
 * The names keep the historical `maxmo_` prefix; the port is shared by every
 * consumer and the prefix is not a consumer branch. `tests/test_port.py`
 * enforces that every `external_call` in the kernel sources appears here and
 * that this list has no unused entry.
 */

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* X(ret, name, args, kind) — kind is "extern" for a symbol the kernel objects
 * import directly and "indirect" for one the toolchain lowers to. */
#define MSKL_PORT_SYMBOLS(X)                                                     \
  X(void, npu_barrier, (void), extern)                                           \
  X(uint32_t, qshimQuery, (uint32_t attr, int64_t *value), indirect)             \
  X(uint64_t, maxmo_qtimer, (void), extern)                                      \
  X(void, maxmo_dc_clean, (uint32_t addr, int nbytes), extern)                   \
  X(void, maxmo_dma_start, (int tid, int buf, uint32_t src, int nbytes), extern) \
  X(void, maxmo_dma_start2,                                                      \
    (int tid, int b0, int b1, uint32_t src0, uint32_t src1, int nbytes), extern)  \
  X(void, maxmo_dma_start_pairs,                                                 \
    (int tid, int base, uint32_t g0, uint32_t u0, uint32_t g1, uint32_t u1,      \
     int pairs, int nbytes), extern)                                             \
  X(void, maxmo_dma_to,                                                          \
    (int tid, int buf, uint32_t src, uint32_t dst, int nbytes), extern)          \
  X(void, maxmo_dma_rows3,                                                       \
    (int tid, uint32_t s0, uint32_t s1, uint32_t s2, uint32_t dst, int dst_block, \
     int row_bytes, int nrows, int src_stride), extern)                           \
  X(void, maxmo_dma_rows3_more,                                                  \
    (int tid, uint32_t s3, uint32_t dst, int row_bytes, int nrows, int src_stride), \
    extern)                                                                      \
  X(void, maxmo_dma_rows_out,                                                    \
    (int tid, uint32_t src, uint32_t dst, int row_bytes, int nrows, int dst_stride), \
    extern)                                                                      \
  X(unsigned, maxmo_dma_wait, (void), extern)                                    \
  X(uint32_t, maxmo_dma_buf_addr, (int tid, int buf), extern)                    \
  X(uint32_t, maxmo_vtcm_scratch_addr, (int tid), extern)                        \
  X(void, maxmo_stage_tiles,                                                     \
    (int tid, uint32_t w, uint32_t dst, int t0, int nt, int tbytes, int nworkers), \
    extern)                                                                      \
  X(void, maxmo_stage_t2_k,                                                      \
    (int tid, uint32_t w, uint32_t raw, int tile, int slot, int rstride, int tb,  \
     int nb, int per), extern)

#define MSKL_PORT_DECLARE(ret, name, args, kind) ret name args;
MSKL_PORT_SYMBOLS(MSKL_PORT_DECLARE)
#undef MSKL_PORT_DECLARE

#ifdef __cplusplus
}
#endif
