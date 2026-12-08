/* Shared DSP runtime plumbing for the Hexmo skel: QuRT worker team, VTCM grant, phase barrier,
 * qshim services for Mojo-compiled kernels. Included (not compiled separately) by each model's runtime .c,
 * which must, before including this file, define THREADS/HVX_WORKERS/VTCM_BYTES/STACK_BYTES/MAX_BUFS/
 * MAX_SCALARS and, after it, `static void run_op(void)` (declared here).
 *
 * Derived from modular-mirror plugins/internal-skye/examples/hexagon-ondevice/cdsp_runtime.c.
 */
#ifndef RT_COMMON_H
#define RT_COMMON_H
#include "HAP_compute_res.h"
#include "HAP_perf.h"
#include "HAP_power.h"
#include "qurt.h"
#include "qurt_futex.h"
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static void run_op(void); /* defined by the including model runtime */

/* HMX_THREADS (0 or 1, from model_gen.h) appends one worker to the team that holds the HMX lock instead of an
 * HVX context: a hardware thread may not hold both. It runs run_op() and joins the phase barriers like every
 * other worker, so a kernel splits work between HVX and HMX by thread id (id == THREADS - 1 is the HMX thread,
 * so THREADS counts it: HVX_WORKERS + HMX_THREADS plus any spare control thread the spec asks for; the prefill specs use 4 + 2).
 * Power, the VTCM+HMX grant and the lock follow ggml-hexagon's lifecycle (htp/main.c, htp/hmx-queue.c): an HMX
 * power vote, hmx_param on the cached VTCM grant, acquire_cached once per session, and the lock taken once by
 * the HMX worker on its own thread. Without the power vote the first fire of a session stores stale data. */
#ifndef HMX_THREADS
#define HMX_THREADS 0
#endif
#define HMX_WORKER (HMX_THREADS ? THREADS - 1 : THREADS)
/* Only ops that use HMX wake the HMX worker; every other op (decode) runs the THREADS - HMX_THREADS team it
 * always had, with the same barrier width. The including runtime defines OP_USES_HMX(op). */
#ifndef OP_USES_HMX
#define OP_USES_HMX(op) 0
#endif

static struct {
  volatile unsigned busy;
  unsigned calls, completed_workers, vtcm_size;
  unsigned worker_count, op;
  unsigned active;   /* workers woken for the current op: worker_count, or one fewer without HMX */
  void *bufs[MAX_BUFS];
  int scalars[MAX_SCALARS];
  unsigned join_rc, exit_status, release_rc, hvx_rc;
  void *vtcm;
  /* Dispatch phase timings in 19.2 MHz qtimer ticks, from the last call. */
  uint64_t dt_vtcm, dt_threads, dt_join, dt_release, dt_total;
  qurt_thread_t tids[THREADS];
  int lock_rc[THREADS];
  void *stacks[THREADS];
  qurt_mutex_t gate;
  qurt_cond_t ready;
  qurt_sem_t wake[THREADS];
  qurt_sem_t done_sem;
  unsigned started, arrived;
  unsigned threads_up, shutdown;
  int cancel;
} runtime;

/* Phase barrier for the mega-kernel, built only from the mutex/cond calls this skel already imports
 * (the DSP loader rejects other qurt symbols, e.g. qurt_thread_sched_yield -> EUNABLETOLOAD).
 * Blocking, not spinning: QuRT does not time-slice equal-priority threads, so a spinner can starve
 * the thread that is still doing the phase's work (observed: hang whenever one thread works while the
 * rest wait). State is re-initialised on every dispatch so a failed call cannot poison the next. */
static unsigned bar_count, bar_gen;
static unsigned worker_id(void);

/* VTCM is a session resource, not a per-call one. Acquire it on the first dispatch and hold it
 * until close; the per-call acquire/release pair measured ~170 us of the ~250 us fixed overhead.
 * The request size comes from the platform query, not a hardcoded SoC assumption: the Modular
 * example's 2 MiB constant is only a fallback if the query fails. */
static unsigned g_vtcm_ctx;
static void *g_vtcm_ptr;
static unsigned g_vtcm_bytes;

static unsigned vtcm_request_bytes(void) {
  unsigned total = 0;
  if (HAP_compute_res_query_VTCM(0, &total, NULL, NULL, NULL) == 0 && total > 0)
    return total;
  return VTCM_FALLBACK_BYTES;
}

static int vtcm_ensure(void) {
  if (g_vtcm_ctx) {
    runtime.vtcm = g_vtcm_ptr;
    runtime.vtcm_size = g_vtcm_bytes;
    return 0;
  }
  const unsigned want = vtcm_request_bytes();
  compute_res_attr_t attr;
  if (HAP_compute_res_attr_init(&attr) ||
      HAP_compute_res_attr_set_vtcm_param(&attr, want, 1))
    return -1;
#if HMX_THREADS
  /* The HMX unit is reserved with the VTCM, on a cached grant: acquire reserves, acquire_cached holds. */
  if (HAP_compute_res_attr_set_serialize(&attr, 0) || HAP_compute_res_attr_set_cache_mode(&attr, 1) ||
      HAP_compute_res_attr_set_hmx_param(&attr, 1))
    return -1;
#endif
  unsigned ctx = HAP_compute_res_acquire(&attr, 1000000);
  if (!ctx)
    return -1;
  void *p = HAP_compute_res_attr_get_vtcm_ptr(&attr);
  if (!p || (uintptr_t)p % 128) {
    HAP_compute_res_release(ctx);
    return -1;
  }
#if HMX_THREADS
  if (HAP_compute_res_acquire_cached(ctx, 1000000)) {
    HAP_compute_res_release(ctx);
    return -1;
  }
#endif
  g_vtcm_ctx = ctx;
  g_vtcm_ptr = p;
  g_vtcm_bytes = want;
  runtime.vtcm = p;
  runtime.vtcm_size = want;
  return 0;
}

static void vtcm_release(void) {
  if (g_vtcm_ctx) {
#if HMX_THREADS
    HAP_compute_res_release_cached(g_vtcm_ctx);
#endif
    HAP_compute_res_release(g_vtcm_ctx);
    g_vtcm_ctx = 0;
    g_vtcm_ptr = 0;
    g_vtcm_bytes = 0;
  }
}

static void barrier_init(void) {
  bar_count = bar_gen = 0;
}

static void barrier_destroy(void) {}

/* Sense-reversing barrier with one semaphore per thread. The previous cond/mutex version cost
 * ~2.5 us per 5-thread barrier; the semaphore wake-up is the part that can be cheaper. Each
 * participant consumes exactly one post per barrier, so a late arrival cannot inherit a post
 * from a later generation. */
void npu_barrier(void) {
  __asm__ volatile("syncht" ::: "memory"); /* publish this thread's vector stores */
  unsigned gen = __atomic_load_n(&bar_gen, __ATOMIC_ACQUIRE);
  if (__sync_add_and_fetch(&bar_count, 1) == runtime.active) {
    bar_count = 0;
    __sync_synchronize();
    __atomic_store_n(&bar_gen, gen + 1, __ATOMIC_RELEASE);
    qurt_futex_wake(&bar_gen, (int)runtime.active);
  } else {
    while (__atomic_load_n(&bar_gen, __ATOMIC_ACQUIRE) == gen)
      qurt_futex_wait(&bar_gen, (int)gen);
  }
  __asm__ volatile("syncht" ::: "memory");
}

static unsigned worker_id(void) {
  qurt_thread_t current = qurt_thread_get_id();
  for (unsigned i = 0; i < THREADS; ++i)
    if (runtime.tids[i] == current)
      return i;
  return THREADS;
}

unsigned qshimQuery(unsigned attr, int64_t *value) {
  if (!value)
    return 1;
  switch (attr) {
  case 0: *value = worker_id(); return 0;
  case 1: *value = runtime.active; return 0;
  case 2: *value = 0; return 0;
  case 3: *value = 1; return 0;
  case 4: *value = runtime.vtcm_size; return 0;
  default: *value = 0; return 1;
  }
}

/* The SDK libm has no expf; offloaded kernels import it for scalar tails.
 * exp(x) = 2^n * exp(r), |r| <= ln2/2, degree-6 polynomial (rel. error ~1e-7). */
float expf(float x) {
  if (x != x) return x;
  if (x > 88.0f) return __builtin_inff();  /* keeps n+127 <= 254 */
  if (x < -87.3f) return 0.0f;
  float t = x * 1.44269504f;
  int n = (int)(t + (t >= 0.0f ? 0.5f : -0.5f));
  float r = (x - (float)n * 0.693359375f) + (float)n * 2.12194440e-4f;
  float p = 1.0f + r * (1.0f + r * (0.5f + r * (1.0f / 6 + r * (1.0f / 24 +
            r * (1.0f / 120 + r * (1.0f / 720))))));
  union { float f; unsigned u; } scale = {.u = (unsigned)(n + 127) << 23};
  return p * scale.f;
}

/* Device logging, VTCM getter and the old memcpy UDMA shims were removed: hexmo does
 * not use them. If a kernel needs DMA, implement it in Mojo with dmstart/dmlink/
 * dmpoll; the C memcpy fallback was a silent ~0.8 GB/s trap. */

/* Persistent worker team: the five QuRT threads, their stacks and HVX locks are
 * created once per session and parked on one semaphore each. The old path
 * created/joined five threads and rebuilt the barrier on every token (~87 us on
 * the dispatch clock); condition-variable wake was measured at ~280 us, so the
 * park/wake edge uses the same 1.6 us semaphore primitive as the phase barrier.
 * run_op() and the schedule are unchanged. A failed call still completes the
 * generation so the next one cannot inherit a half-finished team. */
static void worker(void *arg) {
  unsigned id = (unsigned)(uintptr_t)arg;
  runtime.tids[id] = qurt_thread_get_id();
  const int hmx = id == HMX_WORKER;
  runtime.lock_rc[id] = hmx ? HAP_compute_res_hmx_lock(g_vtcm_ctx) : qurt_hvx_lock(QURT_HVX_MODE_128B);
  qurt_mutex_lock(&runtime.gate);
  ++runtime.arrived;
  qurt_cond_broadcast(&runtime.ready);
  qurt_mutex_unlock(&runtime.gate);
  for (;;) {
    qurt_sem_down(&runtime.wake[id]);
    if (runtime.shutdown)
      break;
    if (!runtime.cancel)
      run_op();
    if (__sync_add_and_fetch(&runtime.completed_workers, 1) == runtime.active)
      qurt_sem_up(&runtime.done_sem);
  }
  if (runtime.lock_rc[id] == 0)
    runtime.lock_rc[id] = hmx ? HAP_compute_res_hmx_unlock(g_vtcm_ctx) : qurt_hvx_unlock();
  qurt_thread_exit(runtime.lock_rc[id]);
}

static void stop_threads(void);

static int start_threads(void) {
  if (runtime.threads_up)
    return 0;
  runtime.started = runtime.arrived = 0;
  runtime.cancel = 0;
  runtime.shutdown = 0;
  runtime.completed_workers = 0;
  /* A skel built for more HVX workers than this DSP has (an 8-worker v81 build on a 4-unit v73) would block in
   * qurt_hvx_lock; refuse it instead. Bits 8..15 hold the 128-byte unit count; 0 means the query is unsupported. */
  const unsigned units = ((unsigned)qurt_hvx_get_units() >> 8) & 0xFFu;
  if (units && HVX_WORKERS > units)
    return -1;
  runtime.worker_count = THREADS;
  qurt_mutex_init(&runtime.gate);
  qurt_cond_init(&runtime.ready);
  qurt_sem_init_val(&runtime.done_sem, 0);
  for (unsigned i = 0; i < THREADS; ++i)
    qurt_sem_init_val(&runtime.wake[i], 0);
  barrier_init();
  unsigned created = 0;
  for (unsigned i = 0; i < runtime.worker_count; ++i) {
    runtime.stacks[i] = memalign(128, STACK_BYTES);
    if (!runtime.stacks[i])
      break;
    qurt_thread_attr_t ta;
    qurt_thread_attr_init(&ta);
    qurt_thread_attr_set_detachstate(&ta, QURT_THREAD_ATTR_CREATE_JOINABLE);
    qurt_thread_attr_set_stack_addr(&ta, runtime.stacks[i]);
    qurt_thread_attr_set_stack_size(&ta, STACK_BYTES);
    qurt_thread_attr_set_priority(&ta, 100);
    qurt_thread_attr_set_name(&ta, "mojo_cdsp");
    qurt_thread_t tid;
    if (qurt_thread_create(&tid, &ta, worker, (void *)(uintptr_t)i)) {
      free(runtime.stacks[i]);
      runtime.stacks[i] = 0;
      break;
    }
    ++created;
  }
  qurt_mutex_lock(&runtime.gate);
  while (runtime.arrived < created)
    qurt_cond_wait(&runtime.ready, &runtime.gate);
  for (unsigned i = 0; i < created; ++i)
    runtime.cancel |= runtime.lock_rc[i] != 0;
  qurt_mutex_unlock(&runtime.gate);
  if (created != runtime.worker_count || runtime.cancel) {
    runtime.worker_count = created;
    runtime.threads_up = 1;
    stop_threads();
    return -1;
  }
  runtime.threads_up = 1;
  return 0;
}

static void stop_threads(void) {
  if (!runtime.threads_up)
    return;
  runtime.shutdown = 1;
  for (unsigned i = 0; i < runtime.worker_count; ++i)
    qurt_sem_up(&runtime.wake[i]);
  for (unsigned i = 0; i < runtime.worker_count; ++i) {
    int status = 0;
    runtime.join_rc |= qurt_thread_join(runtime.tids[i], &status);
    runtime.exit_status |= status;
    runtime.hvx_rc |= runtime.lock_rc[i];
    free(runtime.stacks[i]);
    runtime.stacks[i] = 0;
  }
  barrier_destroy();
  for (unsigned i = 0; i < THREADS; ++i)
    qurt_sem_destroy(&runtime.wake[i]);
  qurt_sem_destroy(&runtime.done_sem);
  qurt_cond_destroy(&runtime.ready);
  qurt_mutex_destroy(&runtime.gate);
  runtime.threads_up = 0;
}

/* HEXMO_POWER_BURST: vote compute client class, DCVS off and every core/bus corner at MAX, sleep
 * disabled, HVX powered (the same profile llama.cpp's ggml-hexagon uses by default, HTP_POWER_MODE_BURST).
 * Without a vote the DSP and its bus run under default DCVS, which on IQ-9075 left cold q4_0 streams
 * at 23-40 GB/s run to run. Once per session; the vote is released with the DSP process. */
#ifndef HEXMO_POWER_BURST
#define HEXMO_POWER_BURST 1   /* IQ-9075 Qwen3-4B: 76.7 -> 56.1 ms at ctx 32; X Elite neutral (docs/PERF.md) */
#endif
static int g_power_voted, g_power_rc;
static int g_power_ctx;
static void power_vote(void) {
  if (!HEXMO_POWER_BURST || g_power_voted) return;
  g_power_voted = 1;
  HAP_power_request_t r;
  memset(&r, 0, sizeof(r));
  r.type = HAP_power_set_apptype;
  r.apptype = HAP_POWER_COMPUTE_CLIENT_CLASS;
  g_power_rc = HAP_power_set(&g_power_ctx, &r);
  memset(&r, 0, sizeof(r));
  r.type = HAP_power_set_DCVS_v3;
  r.dcvs_v3.set_dcvs_enable = TRUE;
  r.dcvs_v3.dcvs_enable = FALSE;
  r.dcvs_v3.set_bus_params = TRUE;
  r.dcvs_v3.bus_params.min_corner = HAP_DCVS_VCORNER_MAX;
  r.dcvs_v3.bus_params.max_corner = HAP_DCVS_VCORNER_MAX;
  r.dcvs_v3.bus_params.target_corner = HAP_DCVS_VCORNER_MAX;
  r.dcvs_v3.set_core_params = TRUE;
  r.dcvs_v3.core_params.min_corner = HAP_DCVS_VCORNER_MAX;
  r.dcvs_v3.core_params.max_corner = HAP_DCVS_VCORNER_MAX;
  r.dcvs_v3.core_params.target_corner = HAP_DCVS_VCORNER_MAX;
  r.dcvs_v3.set_sleep_disable = TRUE;
  r.dcvs_v3.sleep_disable = TRUE;
  g_power_rc |= HAP_power_set(&g_power_ctx, &r) << 8;
  memset(&r, 0, sizeof(r));
  r.type = HAP_power_set_HVX;
  r.hvx.power_up = TRUE;
  g_power_rc |= HAP_power_set(&g_power_ctx, &r) << 16;
#if HMX_THREADS
  /* v73 has one HMX power vote; its clock follows the core corner voted above. */
  memset(&r, 0, sizeof(r));
  r.type = HAP_power_set_HMX;
  r.hmx.power_up = TRUE;
  g_power_rc |= HAP_power_set(&g_power_ctx, &r) << 24;
#endif
}

static int dispatch(unsigned op, void **bufs, unsigned nbuf, const int *scalars, unsigned nscalar) {
  if (__sync_lock_test_and_set(&runtime.busy, 1))
    return AEE_EBADSTATE;
  power_vote();

  const uint64_t t0 = HAP_perf_get_qtimer_count();
  uint64_t t_vtcm = t0, t_threads = t0, t_join = t0;
  int rc = AEE_EFAILED;
  runtime.join_rc = runtime.exit_status = runtime.release_rc = runtime.hvx_rc = 0;
  runtime.vtcm = 0;
  runtime.vtcm_size = 0;
  if (vtcm_ensure())
    goto done;
  t_vtcm = HAP_perf_get_qtimer_count();
  if (start_threads())
    goto done;
  t_threads = HAP_perf_get_qtimer_count();
  runtime.op = op;
  memcpy(runtime.bufs, bufs, nbuf * sizeof(void *));
  memcpy(runtime.scalars, scalars, nscalar * sizeof(int));
  runtime.completed_workers = 0;
  runtime.cancel = 0;
  runtime.active = runtime.worker_count - (HMX_THREADS && !OP_USES_HMX(op) ? 1u : 0u);
  bar_count = bar_gen = 0;
  for (unsigned i = 0; i < runtime.active; ++i)
    qurt_sem_up(&runtime.wake[i]);
  qurt_sem_down(&runtime.done_sem);
  t_join = HAP_perf_get_qtimer_count();
  for (unsigned i = 0; i < runtime.worker_count; ++i)
    runtime.hvx_rc |= runtime.lock_rc[i];
  rc = runtime.hvx_rc ? AEE_EFAILED : AEE_SUCCESS;
  if (!rc && runtime.completed_workers != runtime.active)
    rc = AEE_EFAILED;
  if (!rc)
    ++runtime.calls;
done:
  runtime.release_rc = 0;
  runtime.vtcm = 0;
  const uint64_t t_end = HAP_perf_get_qtimer_count();
  runtime.dt_vtcm = t_vtcm - t0;
  runtime.dt_threads = t_threads - t_vtcm;
  runtime.dt_join = t_join - t_threads;
  runtime.dt_release = t_end - t_join;
  runtime.dt_total = t_end - t0;
  __sync_lock_release(&runtime.busy);
  return rc;
}


#endif /* RT_COMMON_H */
