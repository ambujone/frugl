/* frugl runtime for generated C99 training steps.
 *
 * Build options:
 *   FRUGL_GEMM_PORTABLE  use the portable blocked GEMM even on macOS, where
 *                        Accelerate's cblas_sgemm is the default (link with
 *                        -framework Accelerate).
 *   FRUGL_NO_THREADS     run every kernel on the calling thread. Otherwise,
 *                        with GCC or Clang on a POSIX system, large
 *                        parallel kernels split their outer loop over a
 *                        thread pool (link with -pthread where needed).
 *   -fopenmp             parallelize the portable GEMM (optional).
 *
 * The pool has FRUGL_THREADS threads, the caller included, if that
 * environment variable is a positive number. Otherwise it has one thread
 * per performance core on macOS and one per online CPU elsewhere. The
 * outer iterations are split into contiguous blocks, each block runs on
 * one thread, and each iteration runs exactly as on one thread, so results
 * do not depend on the thread count.
 */
#ifndef FRUGL_RT_H
#define FRUGL_RT_H

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#if !defined(FRUGL_NO_THREADS) && defined(__GNUC__) && (defined(__unix__) || defined(__APPLE__))
#define FRUGL_POOL_THREADS 1
#include <pthread.h>
#include <stdlib.h>
#include <unistd.h>
#if defined(__APPLE__)
#include <sys/sysctl.h>
#endif
#endif

/* Results must not depend on how ops were grouped into expressions. */
#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif

/* Kernels stay separate functions. Inlining hundreds of them into the step
 * function makes compilers very slow and does not make the step faster. */
#if defined(__GNUC__)
#define FRUGL_KERNEL static __attribute__((noinline))
#else
#define FRUGL_KERNEL static
#endif

#if defined(__APPLE__) && !defined(FRUGL_GEMM_PORTABLE)
#define FRUGL_GEMM_ACCELERATE 1
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#endif

/* Storage dtypes, in the order of the Graph IR. */
enum { FRUGL_F32, FRUGL_BF16, FRUGL_F16, FRUGL_I32, FRUGL_I8, FRUGL_BOOL };

/* Step errors reported by <model>_error(). */
enum { FRUGL_OK = 0, FRUGL_ERR_INDEX = 1 };

typedef struct {
    const char *name;
    int dtype;
    size_t elems;
    size_t bytes;
} frugl_tensor_info;

/* Float to i32 with Rust `as` semantics: truncate, saturate, NaN to 0. */
static inline int32_t frugl_f2i(float x)
{
    if (x != x)
        return 0;
    if (x >= 2147483648.0f)
        return INT32_MAX;
    if (x <= -2147483648.0f)
        return INT32_MIN;
    return (int32_t)x;
}

/* Checks a runtime index. Out-of-range values set the step error and read
 * element 0 instead. */
static inline long frugl_index(int *status, int32_t i, long bound)
{
    if (i < 0 || (long)i >= bound) {
        *status = FRUGL_ERR_INDEX;
        return 0;
    }
    return (long)i;
}

/* Runs outer iterations [lo, hi) of a parallel kernel and reports index
 * errors in *status. */
typedef void (*frugl_rows_fn)(uint8_t *A_, long lo, long hi, int *status);

#if defined(FRUGL_POOL_THREADS)

#define FRUGL_MAX_THREADS 64

/* Blocks of rows per thread. More blocks than threads keep every thread
 * busy when some run slower, such as on efficiency cores or when other
 * programs take a core. */
#define FRUGL_BLOCKS_PER_THREAD 4

/* Polls before a thread sleeps: a worker waiting for the next job, or the
 * caller waiting for the last block. Kernels often run back to back, and
 * waking a sleeping thread takes longer than many of them. */
#define FRUGL_SPIN 20000

/* Worker threads, started by the first job. `busy` is held for a whole
 * job, so a step running at the same time on another arena runs its
 * kernels on its own thread instead of waiting. A job splits the rows into
 * `blocks` blocks. `next` holds the job number in its high 32 bits and the
 * number of blocks not yet taken in its low 32 bits, so a thread can only
 * take a block of the job it has seen. The caller takes blocks too. */
typedef struct {
    pthread_mutex_t busy, mu;
    pthread_cond_t wake, done;
    int threads; /* the caller included, 0 before the first job */
    int stop;
    int sleeping; /* workers waiting on `wake` */
    int err;      /* the first index error of the job */
    unsigned long long next;
    long finished; /* blocks finished */
    frugl_rows_fn fn;
    uint8_t *A;
    long count, blocks;
    pthread_t tid[FRUGL_MAX_THREADS];
} frugl_pool;

static inline int frugl_default_threads(void)
{
    const char *s = getenv("FRUGL_THREADS");
    long n = s ? strtol(s, NULL, 10) : 0;
#if defined(__APPLE__)
    if (n <= 0) {
        int v = 0;
        size_t len = sizeof v;
        if (sysctlbyname("hw.perflevel0.physicalcpu", &v, &len, NULL, 0) == 0)
            n = v;
    }
#endif
    if (n <= 0)
        n = sysconf(_SC_NPROCESSORS_ONLN);
    return n < 1 ? 1 : n > FRUGL_MAX_THREADS ? FRUGL_MAX_THREADS : (int)n;
}

/* Runs blocks of job `job` until none are left. A block always runs its
 * rows in order on one thread. */
static inline void frugl_work(frugl_pool *p, unsigned long long job)
{
    for (;;) {
        unsigned long long v = __atomic_load_n(&p->next, __ATOMIC_ACQUIRE);
        long i, blocks;
        int status = FRUGL_OK;
        do {
            if ((v >> 32) != job || (v & 0xffffffffu) == 0)
                return;
        } while (!__atomic_compare_exchange_n(&p->next, &v, v - 1, 1, __ATOMIC_ACQUIRE,
                                              __ATOMIC_ACQUIRE));
        /* The job cannot end before this block does, so its fields stay. */
        i = (long)(v & 0xffffffffu) - 1;
        blocks = p->blocks;
        p->fn(p->A, p->count * i / blocks, p->count * (i + 1) / blocks, &status);
        if (status != FRUGL_OK)
            __atomic_store_n(&p->err, status, __ATOMIC_RELAXED);
        if (__atomic_add_fetch(&p->finished, 1, __ATOMIC_RELEASE) == blocks) {
            pthread_mutex_lock(&p->mu);
            pthread_cond_signal(&p->done);
            pthread_mutex_unlock(&p->mu);
        }
    }
}

static inline void *frugl_worker_main(void *arg)
{
    frugl_pool *p = (frugl_pool *)arg;
    unsigned long long seen = 0, job = 0;
    for (;;) {
        int spin;
        for (spin = 0; spin < FRUGL_SPIN; spin++) {
            job = __atomic_load_n(&p->next, __ATOMIC_ACQUIRE) >> 32;
            if (job != seen)
                break;
        }
        if (job == seen) {
            pthread_mutex_lock(&p->mu);
            p->sleeping++;
            while ((job = __atomic_load_n(&p->next, __ATOMIC_ACQUIRE) >> 32) == seen)
                pthread_cond_wait(&p->wake, &p->mu);
            p->sleeping--;
            pthread_mutex_unlock(&p->mu);
        }
        if (__atomic_load_n(&p->stop, __ATOMIC_ACQUIRE))
            return NULL;
        seen = job;
        frugl_work(p, job);
    }
}

/* Starts the next job, with `blocks` blocks. Called with `mu` held. */
static inline unsigned long long frugl_publish(frugl_pool *p, unsigned long long blocks)
{
    unsigned long long job = ((__atomic_load_n(&p->next, __ATOMIC_RELAXED) >> 32) + 1) & 0xffffffffu;
    __atomic_store_n(&p->next, (job << 32) | blocks, __ATOMIC_RELEASE);
    if (p->sleeping > 0)
        pthread_cond_broadcast(&p->wake);
    return job;
}

static inline void frugl_parallel(frugl_pool *p, frugl_rows_fn fn, uint8_t *A, long count)
{
    unsigned long long job;
    int spin;
    if (pthread_mutex_trylock(&p->busy) != 0) {
        fn(A, 0, count, (int *)A);
        return;
    }
    pthread_mutex_lock(&p->mu);
    if (p->threads == 0) {
        int i, want = frugl_default_threads();
        p->threads = 1;
        for (i = 1; i < want; i++) {
            if (pthread_create(&p->tid[i], NULL, frugl_worker_main, p) != 0)
                break;
            p->threads = i + 1;
        }
    }
    if (p->threads == 1) {
        pthread_mutex_unlock(&p->mu);
        pthread_mutex_unlock(&p->busy);
        fn(A, 0, count, (int *)A);
        return;
    }
    p->fn = fn;
    p->A = A;
    p->count = count;
    p->blocks = count < (long)p->threads * FRUGL_BLOCKS_PER_THREAD
                    ? count
                    : (long)p->threads * FRUGL_BLOCKS_PER_THREAD;
    p->err = FRUGL_OK;
    __atomic_store_n(&p->finished, 0, __ATOMIC_RELAXED);
    job = frugl_publish(p, (unsigned long long)p->blocks);
    pthread_mutex_unlock(&p->mu);
    frugl_work(p, job);
    for (spin = 0; spin < FRUGL_SPIN; spin++)
        if (__atomic_load_n(&p->finished, __ATOMIC_ACQUIRE) == p->blocks)
            break;
    if (spin == FRUGL_SPIN) {
        pthread_mutex_lock(&p->mu);
        while (__atomic_load_n(&p->finished, __ATOMIC_ACQUIRE) < p->blocks)
            pthread_cond_wait(&p->done, &p->mu);
        pthread_mutex_unlock(&p->mu);
    }
    if (p->err != FRUGL_OK)
        *(int *)A = p->err;
    pthread_mutex_unlock(&p->busy);
}

/* Joins the workers, when the program exits or the library is unloaded.
 * Later jobs run on the calling thread. */
static inline void frugl_pool_stop(frugl_pool *p)
{
    int i, n;
    pthread_mutex_lock(&p->mu);
    __atomic_store_n(&p->stop, 1, __ATOMIC_RELEASE);
    n = p->threads;
    p->threads = 1;
    frugl_publish(p, 0);
    pthread_cond_broadcast(&p->wake);
    pthread_mutex_unlock(&p->mu);
    for (i = 1; i < n; i++)
        pthread_join(p->tid[i], NULL);
}

#define FRUGL_POOL(name)                                                                     \
    static frugl_pool name = {.busy = PTHREAD_MUTEX_INITIALIZER,                             \
                              .mu = PTHREAD_MUTEX_INITIALIZER,                               \
                              .wake = PTHREAD_COND_INITIALIZER,                              \
                              .done = PTHREAD_COND_INITIALIZER};                             \
    __attribute__((destructor)) static void name##stop(void)                                 \
    {                                                                                        \
        frugl_pool_stop(&name);                                                              \
    }

#else

typedef int frugl_pool;

#define FRUGL_POOL(name) static frugl_pool name;

static inline void frugl_parallel(frugl_pool *p, frugl_rows_fn fn, uint8_t *A, long count)
{
    (void)p;
    fn(A, 0, count, (int *)A);
}

#endif

/* SplitMix64 with Box-Muller, the generator of normal() initializers. */
typedef struct {
    uint64_t s;
} frugl_rng;

static inline frugl_rng frugl_rng_seed(uint64_t seed)
{
    frugl_rng r;
    r.s = (seed * 0x9E3779B97F4A7C15ull) | 1u;
    return r;
}

static inline double frugl_rng_f64(frugl_rng *r)
{
    uint64_t z;
    r->s += 0x9E3779B97F4A7C15ull;
    z = r->s;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    z ^= z >> 31;
    return ((double)(z >> 11) + 0.5) / 9007199254740992.0;
}

static inline double frugl_rng_normal(frugl_rng *r)
{
    double u = frugl_rng_f64(r);
    double v = frugl_rng_f64(r);
    return sqrt(-2.0 * log(u)) * cos(2.0 * 3.141592653589793 * v);
}

/* Portable GEMM: C = alpha * op(A) * op(B) + beta * C, row-major. B is
 * packed in panels of FRUGL_KC x FRUGL_NR and the micro-kernel keeps a
 * FRUGL_MR x FRUGL_NR tile of C in registers. Each element of C is
 * accumulated in increasing k from 0 (or from beta * C), so with alpha = 1
 * and beta = 0 the result equals a naive sequential dot product. */
#define FRUGL_MR 4
#define FRUGL_NR 8
#define FRUGL_KC 256

static inline void frugl_sgemm_portable(int ta, int tb, int m, int n, int k, float alpha,
                                        const float *a, int lda, const float *b, int ldb,
                                        float beta, float *c, int ldc)
{
    int j0;
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if ((long)m * n * k > 65536L)
#endif
    for (j0 = 0; j0 < n; j0 += FRUGL_NR) {
        float bp[FRUGL_KC * FRUGL_NR];
        int nr = n - j0 < FRUGL_NR ? n - j0 : FRUGL_NR;
        int k0;
        for (k0 = 0; k0 < k; k0 += FRUGL_KC) {
            int kc = k - k0 < FRUGL_KC ? k - k0 : FRUGL_KC;
            int l, jj, i0;
            for (l = 0; l < kc; l++)
                for (jj = 0; jj < FRUGL_NR; jj++) {
                    float v = 0.0f;
                    if (jj < nr)
                        v = tb ? b[(long)(j0 + jj) * ldb + k0 + l]
                               : b[(long)(k0 + l) * ldb + j0 + jj];
                    bp[l * FRUGL_NR + jj] = v;
                }
            for (i0 = 0; i0 < m; i0 += FRUGL_MR) {
                int mr = m - i0 < FRUGL_MR ? m - i0 : FRUGL_MR;
                float acc[FRUGL_MR][FRUGL_NR];
                int r;
                for (r = 0; r < FRUGL_MR; r++)
                    for (jj = 0; jj < FRUGL_NR; jj++) {
                        float v = 0.0f;
                        if (r < mr && jj < nr && (k0 > 0 || beta != 0.0f)) {
                            float cv = c[(long)(i0 + r) * ldc + j0 + jj];
                            v = k0 > 0 ? cv : beta * cv;
                        }
                        acc[r][jj] = v;
                    }
                for (l = 0; l < kc; l++) {
                    const float *bl = &bp[l * FRUGL_NR];
                    float av[FRUGL_MR];
                    for (r = 0; r < FRUGL_MR; r++) {
                        int i = i0 + (r < mr ? r : 0);
                        float v = ta ? a[(long)(k0 + l) * lda + i] : a[(long)i * lda + k0 + l];
                        av[r] = alpha == 1.0f ? v : alpha * v;
                    }
                    for (r = 0; r < FRUGL_MR; r++)
                        for (jj = 0; jj < FRUGL_NR; jj++)
                            acc[r][jj] = acc[r][jj] + av[r] * bl[jj];
                }
                for (r = 0; r < mr; r++)
                    for (jj = 0; jj < nr; jj++)
                        c[(long)(i0 + r) * ldc + j0 + jj] = acc[r][jj];
            }
        }
    }
}

static inline void frugl_sgemm(int ta, int tb, int m, int n, int k, float alpha,
                               const float *a, int lda, const float *b, int ldb, float beta,
                               float *c, int ldc)
{
#if defined(FRUGL_GEMM_ACCELERATE)
    cblas_sgemm(CblasRowMajor, ta ? CblasTrans : CblasNoTrans, tb ? CblasTrans : CblasNoTrans,
                m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
#else
    frugl_sgemm_portable(ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
#endif
}

/* Saves or loads tensors as raw native-endian bytes after an 8-byte magic
 * and the total byte count. Returns 0 on success. */
static inline int frugl_save(const char *path, const frugl_tensor_info *t, int count,
                             const uint8_t *const *data)
{
    uint64_t total = 0;
    int i, ok;
    FILE *f = fopen(path, "wb");
    if (!f)
        return -1;
    for (i = 0; i < count; i++)
        total += t[i].bytes;
    ok = fwrite("FRUGLP01", 1, 8, f) == 8 && fwrite(&total, sizeof total, 1, f) == 1;
    for (i = 0; ok && i < count; i++)
        ok = fwrite(data[i], 1, t[i].bytes, f) == t[i].bytes;
    return fclose(f) == 0 && ok ? 0 : -1;
}

static inline int frugl_load(const char *path, const frugl_tensor_info *t, int count,
                             uint8_t *const *data)
{
    char magic[8];
    uint64_t total = 0, want = 0;
    int i, ok;
    FILE *f = fopen(path, "rb");
    if (!f)
        return -1;
    for (i = 0; i < count; i++)
        want += t[i].bytes;
    ok = fread(magic, 1, 8, f) == 8 && memcmp(magic, "FRUGLP01", 8) == 0 &&
         fread(&total, sizeof total, 1, f) == 1 && total == want;
    for (i = 0; ok && i < count; i++)
        ok = fread(data[i], 1, t[i].bytes, f) == t[i].bytes;
    fclose(f);
    return ok ? 0 : -1;
}

#endif
