/* frugl runtime for generated C99 training steps.
 *
 * Build options:
 *   FRUGL_GEMM_PORTABLE  use the portable blocked GEMM even on macOS, where
 *                        Accelerate's cblas_sgemm is the default (link with
 *                        -framework Accelerate).
 *   FRUGL_GEMM_CBLAS     call the cblas_sgemm of a CBLAS library such as
 *                        OpenBLAS (link with -lopenblas). The library must
 *                        take 32-bit ints. FRUGL_GEMM_PORTABLE wins over it.
 *                        Large GEMMs split their rows of C over the thread
 *                        pool, one call per block, so the library must not
 *                        start threads of its own. With FRUGL_CBLAS_OPENBLAS
 *                        or FRUGL_CBLAS_BLIS the pool sets that library to
 *                        one thread when it starts.
 *   FRUGL_NO_THREADS     run every kernel on the calling thread. Otherwise,
 *                        with GCC or Clang on a POSIX system or on Windows
 *                        with MinGW-w64, large parallel kernels split their
 *                        outer loop, and large portable GEMMs their tiles
 *                        of C, over a thread pool (link with -pthread where
 *                        needed).
 *   FRUGL_GEMM_EXTERN    only declare the GEMMs, which another file of the
 *                        program defines: one that defines
 *                        FRUGL_GEMM_DEFINE before it includes this header
 *                        and is compiled with the same options. The files
 *                        of a model then do not each compile the GEMMs.
 *   FRUGL_CHUNK          how many values a loop computes before it adds them
 *                        to a sum, 1 unless set. The sum adds them in the
 *                        same order for every value, so the results do not
 *                        change. With more than 1 the loop of the values can
 *                        use SIMD where the compiler has the functions it
 *                        calls, such as exp, as code and not as a call. A
 *                        loop that takes a maximum keeps this many of them,
 *                        which does not change the maximum.
 *
 * The pool has FRUGL_THREADS threads, the caller included, if that
 * environment variable is a positive number. Otherwise it has one thread
 * per performance core on macOS and one per online CPU elsewhere. The
 * outer iterations are split into contiguous blocks, each block runs on
 * one thread and each iteration runs exactly as on one thread, so results
 * do not depend on the thread count.
 *
 * Indices and counts are ptrdiff_t, which has 64 bits on every 64-bit system.
 * long has only 32 on Windows.
 */
#ifndef FRUGL_RT_H
#define FRUGL_RT_H

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if !defined(FRUGL_CHUNK)
#define FRUGL_CHUNK 1
#endif

#if !defined(FRUGL_NO_THREADS) && defined(__GNUC__) &&                                             \
    (defined(__unix__) || defined(__APPLE__) || defined(__MINGW32__))
#define FRUGL_POOL_THREADS 1
#include <pthread.h>
#if defined(_WIN32)
__declspec(dllimport) unsigned long __stdcall GetEnvironmentVariableA(const char *name, char *value,
                                                                      unsigned long size);
#else
#include <unistd.h>
#endif
#if defined(__APPLE__)
#include <sys/sysctl.h>
#endif
#endif

/* Results must not depend on how ops were grouped into expressions. */
#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif

/* Kernels stay separate functions. Inlining hundreds of them into the step
 * function makes compilers very slow and does not make the step faster.
 * With noipa, GCC also makes no assumptions about a kernel at its calls.
 * GCC 12.2, 13.1 to 13.3 and 14.1 wrongly found that a kernel which
 * widens bf16 values writes no memory, and dropped its call. */
#if defined(__GNUC__) && defined(__has_attribute)
#if __has_attribute(noipa)
#define FRUGL_APART __attribute__((noipa))
#else
#define FRUGL_APART __attribute__((noinline))
#endif
#elif defined(__GNUC__)
#define FRUGL_APART __attribute__((noinline))
#else
#define FRUGL_APART
#endif
#define FRUGL_KERNEL static FRUGL_APART

/* The kernels of a large model are split over several files, which
 * compile at the same time. What the files share is hidden, so the
 * library does not export it. */
#if defined(__GNUC__)
#define FRUGL_HIDDEN __attribute__((visibility("hidden")))
#else
#define FRUGL_HIDDEN
#endif

/* A kernel of such a model, which any of its files may run. */
#define FRUGL_SHARED_KERNEL FRUGL_HIDDEN FRUGL_APART

/* FRUGL_GEMM_BLAS: frugl_sgemm calls a library's cblas_sgemm. */
#if defined(FRUGL_GEMM_PORTABLE)
#elif defined(FRUGL_GEMM_CBLAS)
#define FRUGL_GEMM_BLAS 1
/* Declared here because where cblas.h lives differs between systems. The
 * enums of CBLAS are passed as ints and their values are part of its
 * interface. */
enum { CblasRowMajor = 101, CblasNoTrans = 111, CblasTrans = 112 };
void cblas_sgemm(int order, int ta, int tb, int m, int n, int k, float alpha, const float *a,
                 int lda, const float *b, int ldb, float beta, float *c, int ldc);
#if defined(FRUGL_CBLAS_OPENBLAS)
void openblas_set_num_threads(int n);
#define FRUGL_CBLAS_ONE_THREAD() openblas_set_num_threads(1)
#elif defined(FRUGL_CBLAS_BLIS)
void bli_thread_set_num_threads(ptrdiff_t n);
#define FRUGL_CBLAS_ONE_THREAD() bli_thread_set_num_threads(1)
#endif
#elif defined(__APPLE__)
#define FRUGL_GEMM_BLAS 1
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#endif

/* The helpers that kernels call. A backend whose kernels run on another
 * device, such as CUDA, defines FRUGL_FN before it includes this header. */
#if !defined(FRUGL_FN)
#define FRUGL_FN static inline
#endif

/* Storage dtypes, in the order of the Graph IR. */
enum { FRUGL_F32, FRUGL_BF16, FRUGL_F16, FRUGL_I32, FRUGL_I8, FRUGL_BOOL, FRUGL_Q8, FRUGL_Q4 };

/* Step errors reported by <model>_error(). */
enum { FRUGL_OK = 0, FRUGL_ERR_INDEX = 1 };

typedef struct {
    const char *name;
    int dtype;
    size_t elems;
    size_t bytes;
} frugl_tensor_info;

/* Float to i32 with Rust `as` semantics: truncate, saturate, NaN to 0. */
FRUGL_FN int32_t frugl_f2i(float x)
{
    if (x != x)
        return 0;
    if (x >= 2147483648.0f)
        return INT32_MAX;
    if (x <= -2147483648.0f)
        return INT32_MIN;
    return (int32_t)x;
}

/* The iterations that a limit of a GEMM leaves of n: one more than the
 * position x read at run time, clamped to 0..n. */
FRUGL_FN int frugl_limit(int32_t x, int n)
{
    return x < 0 ? 0 : x >= n ? n : x + 1;
}

/* The IR's max and min: a NaN operand gives the other one and -0 is below
 * +0, as in IEEE 754-2019 maximumNumber and minimumNumber. On arm64 fmaxf
 * and fminf already order the zeros so, and loops of them vectorize.
 * Elsewhere they may return either zero, as x86-64 and CUDA do. */
#if defined(__aarch64__) && !defined(__CUDACC__)
#define frugl_maxf fmaxf
#define frugl_minf fminf
#else
FRUGL_FN float frugl_maxf(float x, float y)
{
    if (x == y)
        return signbit(x) ? y : x;
    return fmaxf(x, y);
}

FRUGL_FN float frugl_minf(float x, float y)
{
    if (x == y)
        return signbit(x) ? x : y;
    return fminf(x, y);
}
#endif

/* 24 random bits for one element of a dropout, as frugl_ir::dropout::bits:
 * the top bits of Philox2x32 with 10 rounds, the counter (index, step) and
 * the key made of seed and the run's seed. */
FRUGL_FN int32_t frugl_random(uint32_t seed, int32_t run, int32_t step, uint32_t index)
{
    uint32_t x0 = index, x1 = (uint32_t)step, k = seed ^ (uint32_t)run * 0x85EBCA6Bu;
    int r;
    for (r = 0; r < 10; r++) {
        uint64_t m = (uint64_t)x0 * 0xD256D193u;
        x0 = (uint32_t)(m >> 32) ^ k ^ x1;
        x1 = (uint32_t)m;
        k += 0x9E3779B9u;
    }
    return (int32_t)(x0 >> 8);
}

/* Float to i8 with Rust `as` semantics, for values stored as i8. */
FRUGL_FN int8_t frugl_i8_store(float x)
{
    if (x != x)
        return 0;
    if (x >= 127.0f)
        return 127;
    if (x <= -128.0f)
        return -128;
    return (int8_t)x;
}

/* bf16 and f16 are storage formats. A load widens to f32 exactly and a
 * store rounds to nearest, ties to even, with portable bit operations. */
FRUGL_FN uint32_t frugl_bits(float x)
{
    uint32_t u;
    memcpy(&u, &x, 4);
    return u;
}

FRUGL_FN float frugl_float(uint32_t u)
{
    float x;
    memcpy(&x, &u, 4);
    return x;
}

FRUGL_FN float frugl_bf16_load(uint16_t h)
{
    return frugl_float((uint32_t)h << 16);
}

/* NaN stays NaN with its sign and top payload bits, and made quiet. */
FRUGL_FN uint16_t frugl_bf16_store(float x)
{
    uint32_t u = frugl_bits(x);
    if (x != x)
        return (uint16_t)((u >> 16) | 0x40);
    return (uint16_t)((u + 0x7FFF + ((u >> 16) & 1)) >> 16);
}

FRUGL_FN float frugl_f16_load(uint16_t h)
{
    uint32_t s = (uint32_t)(h & 0x8000) << 16, e = (h >> 10) & 0x1F, m = h & 0x3FF;
    if (e == 0x1F)
        return frugl_float(s | 0x7F800000 | (m << 13));
    if (e == 0) {
        /* Zero or subnormal: m * 2^-24, which is exact in f32. */
        float v = (float)m * 5.9604644775390625e-8f;
        return s ? -v : v;
    }
    return frugl_float(s | ((e + 112) << 23) | (m << 13));
}

/* Values from 65520 up become infinity, as in IEEE 754. */
FRUGL_FN uint16_t frugl_f16_store(float x)
{
    uint32_t u = frugl_bits(x), s = (u >> 16) & 0x8000, a = u & 0x7FFFFFFF;
    if (a > 0x7F800000)
        return (uint16_t)(s | 0x7E00 | ((a >> 13) & 0x3FF));
    if (a >= 0x477FF000)
        return (uint16_t)(s | 0x7C00);
    if (a >= 0x38800000) {
        /* Normal: rebias the exponent from 127 to 15 and round away the
         * low 13 fraction bits. A carry moves into the exponent. */
        a -= 112u << 23;
        return (uint16_t)(s | (a + 0xFFF + ((a >> 13) & 1)) >> 13);
    }
    if (a <= 0x33000000)
        return (uint16_t)s;
    {
        /* Subnormal: the significand shifted right to units of 2^-24. */
        uint32_t m = (a & 0x7FFFFF) | 0x800000, sh = 126 - (a >> 23);
        uint32_t q = m >> sh, rem = m & ((1u << sh) - 1), half = 1u << (sh - 1);
        if (rem > half || (rem == half && (q & 1)))
            q++;
        return (uint16_t)(s | q);
    }
}

/* The IR's tanh in f32, with the bits of frugl_interp::tanh_f32. It is a
 * few multiplies, adds and one divide without a branch, so the loop of a
 * GELU around it becomes vector code, which a call of the C library's
 * tanhf per element does not. Its bits do not depend on the C library. It
 * is odd and monotonic and at most 1.4 ulp from tanh.
 *
 * Below 0.625 it is x + x^3 q(x^2), with q fitted to tanh. From there on it
 * is 1 - 2 / (e^2x + 1), with e^2x = 2^k e^r, k the nearest integer to
 * 2x / ln 2 and e^r = 1 + r + r^2 p(r). r is 2x - k ln 2 with ln 2 in two
 * parts, so that the first product is exact. From 10 on the result is 1. */
FRUGL_FN float frugl_tanhf(float x)
{
    uint32_t sign = frugl_bits(x) & 0x80000000u;
    float a = frugl_float(frugl_bits(x) & 0x7FFFFFFFu);
    /* Also turns a NaN into 10, so that k is always a small integer. */
    float c = a < 10.0f ? a : 10.0f;
    float z = c * c;
    float q = -0.3333333f +
              z * (0.1333325f +
                   z * (-0.05394772f + z * (0.021682266f + z * (-0.008081051f + z * 0.002015633f))));
    float low = c + c * (z * q);
    float t = c + c;
    /* Adding and subtracting 1.5 * 2^23 rounds to the nearest integer. */
    float k = (t * 1.442695f + 12582912.0f) - 12582912.0f;
    float r = (t - k * 0.6933594f) + k * 0.00021219444f;
    float p = 0.5f +
              r * (0.16666667f +
                   r * (0.041666467f + r * (0.008333286f + r * (0.001393365f + r * 0.00019907583f))));
    float e = (1.0f + (r + r * r * p)) * frugl_float((uint32_t)((int32_t)k + 127) << 23);
    float high = 1.0f - 2.0f / (e + 1.0f);
    float y = frugl_float(frugl_bits(c < 0.625f ? low : high) | sign);
    return x != x ? x : y;
}

/* q8 and q4 store weights in blocks of FRUGL_QBLOCK values with one bf16
 * scale each, as frugl_ir::DType describes: a tensor's codes, then its
 * scales. Element i is its code times its block's scale, in f32. A q8 code
 * is a byte. In each block of q4, byte j holds code j plus 8 in its low 4
 * bits and code j + 16 plus 8 in its high 4 bits. */
#define FRUGL_QBLOCK 32

/* Element i of a tensor whose codes start at c and scales at s. */
FRUGL_FN float frugl_q8_at(const uint8_t *c, const uint16_t *s, ptrdiff_t i)
{
    return (float)(int8_t)c[i] * frugl_bf16_load(s[i / FRUGL_QBLOCK]);
}

FRUGL_FN float frugl_q4_at(const uint8_t *c, const uint16_t *s, ptrdiff_t i)
{
    uint8_t b = c[i / FRUGL_QBLOCK * (FRUGL_QBLOCK / 2) + i % (FRUGL_QBLOCK / 2)];
    int q = (i % FRUGL_QBLOCK < FRUGL_QBLOCK / 2 ? b & 15 : b >> 4) - 8;
    return (float)q * frugl_bf16_load(s[i / FRUGL_QBLOCK]);
}

/* Element i of the tensor at p, whose scales start `scales` bytes after
 * it. */
FRUGL_FN float frugl_q8_load(const uint8_t *p, ptrdiff_t scales, ptrdiff_t i)
{
    return frugl_q8_at(p, (const uint16_t *)(p + scales), i);
}

FRUGL_FN float frugl_q4_load(const uint8_t *p, ptrdiff_t scales, ptrdiff_t i)
{
    return frugl_q4_at(p, (const uint16_t *)(p + scales), i);
}

/* Stores the FRUGL_QBLOCK values x as the block of element i, a multiple
 * of FRUGL_QBLOCK, of the q8 (q4 = 0) or q4 tensor at p, whose scales start
 * `scales` bytes after it. The bits are those of frugl_interp::quantize. */
static inline void frugl_q_store(int q4, const float *x, uint8_t *p, ptrdiff_t scales, ptrdiff_t i)
{
    float top = 0.0f, lo = q4 ? -8.0f : -127.0f, hi = q4 ? 7.0f : 127.0f, s;
    int8_t q[FRUGL_QBLOCK];
    uint16_t h;
    int j;
    /* q8 scales the largest magnitude to 127 and q4 the first value of
     * largest magnitude to -8. */
    for (j = 0; j < FRUGL_QBLOCK; j++)
        if (q4)
            top = fabsf(x[j]) > fabsf(top) ? x[j] : top;
        else
            top = fmaxf(top, fabsf(x[j]));
    h = frugl_bf16_store(q4 ? top / -8.0f : top / 127.0f);
    h = h == 0x8000 ? 0 : h;
    s = frugl_bf16_load(h);
    for (j = 0; j < FRUGL_QBLOCK; j++) {
        float v = s != 0.0f ? roundf(x[j] / s) : 0.0f;
        v = v < lo ? lo : v > hi ? hi : v;
        q[j] = v == v ? (int8_t)v : 0;
    }
    memcpy(p + scales + i / FRUGL_QBLOCK * 2, &h, 2);
    if (q4)
        for (j = 0; j < FRUGL_QBLOCK / 2; j++)
            p[i / 2 + j] = (uint8_t)((q[j] + 8) | (q[j + FRUGL_QBLOCK / 2] + 8) << 4);
    else
        memcpy(p + i, q, FRUGL_QBLOCK);
}

/* Checks a runtime index. Out-of-range values set the step error and read
 * element 0 instead. */
FRUGL_FN ptrdiff_t frugl_index(int *status, int32_t i, ptrdiff_t bound)
{
    if (i < 0 || (ptrdiff_t)i >= bound) {
        *status = FRUGL_ERR_INDEX;
        return 0;
    }
    return (ptrdiff_t)i;
}

/* Runs outer iterations [lo, hi) of a parallel kernel and reports index
 * errors in *status. */
typedef void (*frugl_rows_fn)(uint8_t *A_, ptrdiff_t lo, ptrdiff_t hi, int *status);

/* What frugl_parallel passes to the rows of a kernel in place of the arena:
 * the arena and where the kernel's buffers are in it. */
typedef struct {
    int status; /* first, where frugl_parallel reports errors */
    uint8_t *A_;
    const ptrdiff_t *o_;
} frugl_rows_job;

#if defined(FRUGL_POOL_THREADS)

#define FRUGL_MAX_THREADS 64

/* Blocks of rows per thread. More blocks than threads keep every thread
 * busy when some run slower, such as on efficiency cores or when other
 * programs take a core. */
#define FRUGL_BLOCKS_PER_THREAD 4

/* Polls before a thread sleeps: a worker waiting for the next job, or the
 * caller waiting for the last block. Kernels often run back to back and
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
    ptrdiff_t finished; /* blocks finished */
    frugl_rows_fn fn;
    uint8_t *A;
    ptrdiff_t count, blocks;
    pthread_t tid[FRUGL_MAX_THREADS];
} frugl_pool;

static inline int frugl_default_threads(void)
{
#if defined(_WIN32)
    /* getenv reads the C library's copy of the environment, which misses
     * what `frugl --threads` set after the program started. */
    char var[16];
    unsigned long len = GetEnvironmentVariableA("FRUGL_THREADS", var, sizeof var);
    const char *s = len > 0 && len < sizeof var ? var : NULL;
#else
    const char *s = getenv("FRUGL_THREADS");
#endif
    long n = s ? strtol(s, NULL, 10) : 0;
#if defined(__APPLE__)
    if (n <= 0) {
        int v = 0;
        size_t len = sizeof v;
        if (sysctlbyname("hw.perflevel0.physicalcpu", &v, &len, NULL, 0) == 0)
            n = v;
    }
#endif
#if defined(_WIN32)
    if (n <= 0)
        n = pthread_num_processors_np();
#else
    if (n <= 0)
        n = sysconf(_SC_NPROCESSORS_ONLN);
#endif
    return n < 1 ? 1 : n > FRUGL_MAX_THREADS ? FRUGL_MAX_THREADS : (int)n;
}

/* Runs blocks of job `job` until none are left. A block always runs its
 * rows in order on one thread. */
static inline void frugl_work(frugl_pool *p, unsigned long long job)
{
    for (;;) {
        unsigned long long v = __atomic_load_n(&p->next, __ATOMIC_ACQUIRE);
        ptrdiff_t i, blocks;
        int status = FRUGL_OK;
        do {
            if ((v >> 32) != job || (v & 0xffffffffu) == 0)
                return;
        } while (!__atomic_compare_exchange_n(&p->next, &v, v - 1, 1, __ATOMIC_ACQUIRE,
                                              __ATOMIC_ACQUIRE));
        /* The job cannot end before this block does, so its fields stay. */
        i = (ptrdiff_t)(v & 0xffffffffu) - 1;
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

static inline void frugl_parallel(frugl_pool *p, frugl_rows_fn fn, uint8_t *A, ptrdiff_t count)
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
#if defined(FRUGL_CBLAS_ONE_THREAD)
        /* The pool's threads each call the library, which must not start
         * more threads under them. */
        FRUGL_CBLAS_ONE_THREAD();
#endif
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
    p->blocks = count < (ptrdiff_t)p->threads * FRUGL_BLOCKS_PER_THREAD
                    ? count
                    : (ptrdiff_t)p->threads * FRUGL_BLOCKS_PER_THREAD;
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

/* The pool's threads, or before its first job those it will start. */
static inline int frugl_pool_threads(frugl_pool *p)
{
    int n = __atomic_load_n(&p->threads, __ATOMIC_RELAXED);
    return n > 0 ? n : frugl_default_threads();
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

/* Who stops the pool. Windows holds a lock while it runs the destructors
 * of a library and a thread needs that lock to end, so a destructor that
 * joins the workers would wait forever. There the library exports
 * <pool>_stop, which its user calls before unloading it. A program that
 * exits needs no call because Windows ends the workers first. */
#if defined(_WIN32)
#define FRUGL_POOL_STOP void
#else
#define FRUGL_POOL_STOP __attribute__((destructor)) static void
#endif

/* Defines the pool of a model's kernels, which all files of the model use. */
#define FRUGL_POOL(name)                                                                     \
    FRUGL_HIDDEN frugl_pool name = {.busy = PTHREAD_MUTEX_INITIALIZER,                       \
                                    .mu = PTHREAD_MUTEX_INITIALIZER,                         \
                                    .wake = PTHREAD_COND_INITIALIZER,                        \
                                    .done = PTHREAD_COND_INITIALIZER};                       \
    FRUGL_POOL_STOP name##_stop(void)                                                        \
    {                                                                                        \
        frugl_pool_stop(&name);                                                              \
    }

#else

typedef int frugl_pool;

#define FRUGL_POOL(name) FRUGL_HIDDEN frugl_pool name;

static inline int frugl_pool_threads(frugl_pool *p)
{
    (void)p;
    return 1;
}

static inline void frugl_parallel(frugl_pool *p, frugl_rows_fn fn, uint8_t *A, ptrdiff_t count)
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

#if defined(FRUGL_GEMM_EXTERN) && !defined(FRUGL_GEMM_DEFINE)
FRUGL_HIDDEN void frugl_sgemm(int ta, int tb, int m, int n, int k, float alpha, const float *a,
                              int lda, const float *b, int ldb, float beta, float *c, int ldc);
FRUGL_HIDDEN void frugl_sgemm_split(frugl_pool *pool, int ta, int tb, int m, int n, int k,
                                    float alpha, const float *a, int lda, const float *b,
                                    int ldb, float beta, float *c, int ldc);
FRUGL_HIDDEN void frugl_sgemm_bf16(int ta, int tb, int m, int n, int k, float alpha,
                                   const float *a, int lda, const uint16_t *b, int ldb,
                                   float beta, float *c, int ldc);
FRUGL_HIDDEN void frugl_sgemm_bf16_split(frugl_pool *pool, int ta, int tb, int m, int n, int k,
                                         float alpha, const float *a, int lda,
                                         const uint16_t *b, int ldb, float beta, float *c,
                                         int ldc);
FRUGL_HIDDEN void frugl_sgemm_q(int q4, int ta, int tb, int m, int n, int k, float alpha,
                                const float *a, int lda, const uint8_t *b, const uint16_t *s,
                                int ldb, float beta, float *c, int ldc);
FRUGL_HIDDEN void frugl_sgemm_q_split(frugl_pool *pool, int q4, int ta, int tb, int m, int n,
                                      int k, float alpha, const float *a, int lda,
                                      const uint8_t *b, const uint16_t *s, int ldb, float beta,
                                      float *c, int ldc);
#else
/* The GEMMs that kernels call are functions of each file that includes
 * this header, or with FRUGL_GEMM_DEFINE those of the whole program, which
 * a library of it does not export. */
#if defined(FRUGL_GEMM_DEFINE)
#define FRUGL_GEMM_FN FRUGL_HIDDEN
#else
#define FRUGL_GEMM_FN static inline
#endif

/* Portable GEMM: C = alpha * op(A) * op(B) + beta * C, row-major.
 *
 * C is split into tiles of up to FRUGL_MC x FRUGL_NC and a pool splits
 * the tiles over its threads. For every FRUGL_KC values of k, a tile packs
 * its rows of alpha * op(A) in panels of FRUGL_MR rows and its columns of
 * op(B) in panels of FRUGL_NR columns, so the micro-kernel reads both
 * contiguously and keeps a FRUGL_MR x FRUGL_NR block of C in registers:
 * 12 vector registers of 4 floats, which fits SSE2 and NEON, or 6 with AVX.
 *
 * Each element of C is accumulated in increasing k from 0 (or from
 * beta * C), one multiply and one add per k, so with alpha = 1 and beta = 0
 * the result equals a naive sequential dot product. It does not depend on
 * the tiles or the thread count. FRUGL_MC must be a multiple of FRUGL_MR.
 *
 * A build for another processor may define FRUGL_MR to keep fewer rows of C
 * in registers, and FRUGL_GEMM_KERNEL as a function that adds the products
 * itself, such as with an instruction that C has no name for. */
#if !defined(FRUGL_MR)
#define FRUGL_MR 6
#endif
#define FRUGL_NR 8
#define FRUGL_KC 256
#define FRUGL_MC 60
#define FRUGL_NC 256

/* Fully unrolled, the micro-kernel keeps its block of C in registers. */
#if defined(__GNUC__)
#define FRUGL_UNROLL _Pragma("GCC unroll 16")
#else
#define FRUGL_UNROLL
#endif

typedef struct {
    int status; /* first, where frugl_parallel reports errors: never set */
    int ta, tb, m, n, k, lda, ldb, ldc;
    float alpha, beta;
    const float *a, *b;
    const uint16_t *bh; /* B in bf16, read instead of b if set */
    const uint8_t *bq;  /* the codes of B in q8 or q4, read instead of b if set */
    const uint16_t *bs; /* the scales of bq */
    int q4;             /* whether bq is q4 */
    float *c;
    ptrdiff_t tiles_m; /* tiles in a column of tiles, or row blocks for a library */
} frugl_gemm;

/* Element i of B, which widens from bf16, q8 or q4 if B is stored so. */
static inline float frugl_gemm_b(const frugl_gemm *g, ptrdiff_t i)
{
    if (g->bq)
        return g->q4 ? frugl_q4_at(g->bq, g->bs, i) : frugl_q8_at(g->bq, g->bs, i);
    return g->bh ? frugl_bf16_load(g->bh[i]) : g->b[i];
}

/* Packs rows [i0, i0 + mc) and k values [k0, k0 + kc) of alpha * op(A) in
 * panels of FRUGL_MR rows, padded with zeros. */
static inline void frugl_pack_a(const frugl_gemm *g, int i0, int mc, int k0, int kc, float *ap)
{
    int ir, r, l;
    for (ir = 0; ir < mc; ir += FRUGL_MR, ap += (ptrdiff_t)FRUGL_MR * kc) {
        int mr = mc - ir < FRUGL_MR ? mc - ir : FRUGL_MR;
        const float *s[FRUGL_MR];
        ptrdiff_t step = g->ta ? g->lda : 1;
        for (r = 0; r < FRUGL_MR; r++)
            s[r] = g->ta ? g->a + (ptrdiff_t)k0 * g->lda + i0 + ir + (r < mr ? r : 0)
                         : g->a + (ptrdiff_t)(i0 + ir + (r < mr ? r : 0)) * g->lda + k0;
        if (g->ta && mr == FRUGL_MR)
            /* A panel of a transposed A is already in the order of its rows. */
            for (l = 0; l < kc; l++)
                memcpy(ap + l * FRUGL_MR, s[0] + l * step, sizeof(float) * FRUGL_MR);
        else
            for (l = 0; l < kc; l++)
                for (r = 0; r < FRUGL_MR; r++)
                    ap[l * FRUGL_MR + r] = s[r][l * step];
        for (r = mr; r < FRUGL_MR; r++)
            for (l = 0; l < kc; l++)
                ap[l * FRUGL_MR + r] = 0.0f;
        if (g->alpha != 1.0f)
            for (l = 0; l < FRUGL_MR * kc; l++)
                ap[l] = g->alpha * ap[l];
    }
}

/* Packs columns [j0, j0 + nc) and k values [k0, k0 + kc) of op(B) in
 * panels of FRUGL_NR columns, padded with zeros. */
static inline void frugl_pack_b(const frugl_gemm *g, int j0, int nc, int k0, int kc, float *bp)
{
    int jr, jj, l;
    for (jr = 0; jr < nc; jr += FRUGL_NR, bp += (ptrdiff_t)FRUGL_NR * kc) {
        int nr = nc - jr < FRUGL_NR ? nc - jr : FRUGL_NR;
        ptrdiff_t s[FRUGL_NR];
        ptrdiff_t step = g->tb ? 1 : g->ldb;
        if (!g->tb && nr == FRUGL_NR && g->b) {
            for (l = 0; l < kc; l++)
                memcpy(bp + l * FRUGL_NR, g->b + (ptrdiff_t)(k0 + l) * g->ldb + j0 + jr,
                       sizeof(float) * FRUGL_NR);
            continue;
        }
        for (jj = 0; jj < FRUGL_NR; jj++)
            s[jj] = g->tb ? (ptrdiff_t)(j0 + jr + jj) * g->ldb + k0
                          : (ptrdiff_t)k0 * g->ldb + j0 + jr + jj;
        if (g->b && nr == FRUGL_NR) {
            /* Floats of a whole panel need no test for each element. */
            for (l = 0; l < kc; l++)
                for (jj = 0; jj < FRUGL_NR; jj++)
                    bp[l * FRUGL_NR + jj] = g->b[s[jj] + l * step];
            continue;
        }
        for (l = 0; l < kc; l++)
            for (jj = 0; jj < FRUGL_NR; jj++)
                bp[l * FRUGL_NR + jj] = jj < nr ? frugl_gemm_b(g, s[jj] + l * step) : 0.0f;
    }
}

/* Adds packed panels ap and bp over kc values of k to the mr x nr block of
 * C at c. The first pass starts from 0, or from beta * C. Most blocks are
 * whole and start from 0 or from C, so those copy rows and test nothing for
 * each element. */
static inline void frugl_gemm_block(const frugl_gemm *g, int first, int kc, const float *ap,
                                    const float *bp, float *c, int mr, int nr)
{
    float acc[FRUGL_MR][FRUGL_NR];
    int r, jj, l, whole = mr == FRUGL_MR && nr == FRUGL_NR;
    if (first && g->beta == 0.0f)
        memset(acc, 0, sizeof acc);
    else if (whole && !first)
        for (r = 0; r < FRUGL_MR; r++)
            memcpy(acc[r], c + (ptrdiff_t)r * g->ldc, sizeof acc[r]);
    else
        for (r = 0; r < FRUGL_MR; r++)
            for (jj = 0; jj < FRUGL_NR; jj++) {
                float v = 0.0f;
                if (r < mr && jj < nr) {
                    v = c[(ptrdiff_t)r * g->ldc + jj];
                    v = first ? g->beta * v : v;
                }
                acc[r][jj] = v;
            }
#if defined(FRUGL_GEMM_KERNEL)
    FRUGL_GEMM_KERNEL(kc, ap, bp, acc);
#elif defined(__GNUC__) && defined(__x86_64__) && defined(__linux__) && !defined(__CUDACC__)
    {
        /* GCC makes vectors of the loops below only from -O3 on. Other
           targets keep those loops until this one is timed there. */
        typedef float row __attribute__((vector_size(FRUGL_NR * sizeof(float))));
        row sum[FRUGL_MR], b;
        memcpy(sum, acc, sizeof sum);
        for (l = 0; l < kc; l++, ap += FRUGL_MR, bp += FRUGL_NR) {
            memcpy(&b, bp, sizeof b);
            FRUGL_UNROLL for (r = 0; r < FRUGL_MR; r++)
                sum[r] = sum[r] + ap[r] * b;
        }
        memcpy(acc, sum, sizeof sum);
    }
#else
    for (l = 0; l < kc; l++, ap += FRUGL_MR, bp += FRUGL_NR)
        FRUGL_UNROLL for (r = 0; r < FRUGL_MR; r++)
            FRUGL_UNROLL for (jj = 0; jj < FRUGL_NR; jj++)
                acc[r][jj] = acc[r][jj] + ap[r] * bp[jj];
#endif
    if (whole)
        for (r = 0; r < FRUGL_MR; r++)
            memcpy(c + (ptrdiff_t)r * g->ldc, acc[r], sizeof acc[r]);
    else
        for (r = 0; r < mr; r++)
            for (jj = 0; jj < nr; jj++)
                c[(ptrdiff_t)r * g->ldc + jj] = acc[r][jj];
}

/* Computes tiles [lo, hi) one element at a time, with the same sums. */
static inline void frugl_gemm_naive(const frugl_gemm *g, ptrdiff_t lo, ptrdiff_t hi)
{
    ptrdiff_t t;
    for (t = lo; t < hi; t++) {
        int i0 = (int)(t % g->tiles_m) * FRUGL_MC, j0 = (int)(t / g->tiles_m) * FRUGL_NC;
        int i, j, l;
        for (i = i0; i < i0 + FRUGL_MC && i < g->m; i++)
            for (j = j0; j < j0 + FRUGL_NC && j < g->n; j++) {
                float acc = g->beta != 0.0f ? g->beta * g->c[(ptrdiff_t)i * g->ldc + j] : 0.0f;
                for (l = 0; l < g->k; l++) {
                    float x = g->ta ? g->a[(ptrdiff_t)l * g->lda + i]
                                    : g->a[(ptrdiff_t)i * g->lda + l];
                    float y = frugl_gemm_b(g, g->tb ? (ptrdiff_t)j * g->ldb + l
                                                    : (ptrdiff_t)l * g->ldb + j);
                    acc = acc + (g->alpha == 1.0f ? x : g->alpha * x) * y;
                }
                g->c[(ptrdiff_t)i * g->ldc + j] = acc;
            }
    }
}

/* Computes tiles [lo, hi), numbered down each column of tiles. Tiles in
 * the same column share each packed block of op(B). */
static inline void frugl_gemm_tiles(uint8_t *args, ptrdiff_t lo, ptrdiff_t hi, int *status)
{
    const frugl_gemm *g = (const frugl_gemm *)args;
    /* Room for one packed block of op(A) and one of op(B). */
    ptrdiff_t kp = g->k < FRUGL_KC ? g->k : FRUGL_KC;
    ptrdiff_t ma = ((g->m < FRUGL_MC ? g->m : FRUGL_MC) + FRUGL_MR - 1) / FRUGL_MR * FRUGL_MR * kp;
    ptrdiff_t nb = ((g->n < FRUGL_NC ? g->n : FRUGL_NC) + FRUGL_NR - 1) / FRUGL_NR * FRUGL_NR * kp;
    float *ap = (float *)malloc(sizeof(float) * (ma + nb + 1));
    float *bp;
    ptrdiff_t t, end;
    (void)status;
    if (!ap) {
        frugl_gemm_naive(g, lo, hi);
        return;
    }
    bp = ap + ma;
    for (t = lo; t < hi; t = end) {
        ptrdiff_t col = t / g->tiles_m, u;
        int j0 = (int)col * FRUGL_NC;
        int nc = g->n - j0 < FRUGL_NC ? g->n - j0 : FRUGL_NC;
        int k0 = 0;
        end = (col + 1) * g->tiles_m < hi ? (col + 1) * g->tiles_m : hi;
        do {
            int kc = g->k - k0 < FRUGL_KC ? g->k - k0 : FRUGL_KC;
            frugl_pack_b(g, j0, nc, k0, kc, bp);
            for (u = t; u < end; u++) {
                int i0 = (int)(u % g->tiles_m) * FRUGL_MC;
                int mc = g->m - i0 < FRUGL_MC ? g->m - i0 : FRUGL_MC;
                int ir, jr;
                frugl_pack_a(g, i0, mc, k0, kc, ap);
                for (jr = 0; jr < nc; jr += FRUGL_NR)
                    for (ir = 0; ir < mc; ir += FRUGL_MR)
                        frugl_gemm_block(g, k0 == 0, kc, ap + (ptrdiff_t)ir * kc,
                                         bp + (ptrdiff_t)jr * kc,
                                         g->c + (ptrdiff_t)(i0 + ir) * g->ldc + j0 + jr,
                                         mc - ir < FRUGL_MR ? mc - ir : FRUGL_MR,
                                         nc - jr < FRUGL_NR ? nc - jr : FRUGL_NR);
            }
        } while ((k0 += FRUGL_KC) < g->k);
    }
    free(ap);
}

/* Sets up C = alpha * op(A) * op(B) + beta * C and returns its number of
 * tiles. */
static inline ptrdiff_t frugl_gemm_init(frugl_gemm *g, int ta, int tb, int m, int n, int k,
                                        float alpha, const float *a, int lda, const float *b,
                                        int ldb, float beta, float *c, int ldc)
{
    g->status = FRUGL_OK;
    g->ta = ta, g->tb = tb, g->m = m, g->n = n, g->k = k;
    g->lda = lda, g->ldb = ldb, g->ldc = ldc;
    g->alpha = alpha, g->beta = beta;
    g->a = a, g->b = b, g->bh = NULL, g->bq = NULL, g->bs = NULL, g->q4 = 0, g->c = c;
    g->tiles_m = (m + FRUGL_MC - 1) / FRUGL_MC;
    return g->tiles_m * ((n + FRUGL_NC - 1) / FRUGL_NC);
}

FRUGL_GEMM_FN void frugl_sgemm(int ta, int tb, int m, int n, int k, float alpha,
                               const float *a, int lda, const float *b, int ldb, float beta,
                               float *c, int ldc)
{
#if defined(FRUGL_GEMM_BLAS)
    cblas_sgemm(CblasRowMajor, ta ? CblasTrans : CblasNoTrans, tb ? CblasTrans : CblasNoTrans,
                m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
#else
    frugl_gemm g;
    ptrdiff_t tiles = frugl_gemm_init(&g, ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
    frugl_gemm_tiles((uint8_t *)&g, 0, tiles, &g.status);
#endif
}

#if defined(FRUGL_GEMM_CBLAS) && defined(FRUGL_GEMM_BLAS)
/* Fewer rows of C than this are not worth a block of their own. */
#define FRUGL_CBLAS_MIN_ROWS 16

/* Row blocks [lo, hi) of C, of g->tiles_m contiguous blocks, in one call
 * of the library. */
static inline void frugl_cblas_rows(uint8_t *args, ptrdiff_t lo, ptrdiff_t hi, int *status)
{
    const frugl_gemm *g = (const frugl_gemm *)args;
    ptrdiff_t r0 = g->m * lo / g->tiles_m, r1 = g->m * hi / g->tiles_m;
    /* Rows of op(A) are columns of a transposed A. */
    const float *a = g->ta ? g->a + r0 : g->a + r0 * g->lda;
    (void)status;
    cblas_sgemm(CblasRowMajor, g->ta ? CblasTrans : CblasNoTrans,
                g->tb ? CblasTrans : CblasNoTrans, (int)(r1 - r0), g->n, g->k, g->alpha, a,
                g->lda, g->b, g->ldb, g->beta, g->c + r0 * g->ldc, g->ldc);
}
#endif

/* frugl_sgemm with the tiles of C split over the pool's threads. Accelerate
 * runs its own threads. Another library gets one block of rows of C per
 * thread, each in one call. */
FRUGL_GEMM_FN void frugl_sgemm_split(frugl_pool *pool, int ta, int tb, int m, int n, int k,
                                     float alpha, const float *a, int lda, const float *b,
                                     int ldb, float beta, float *c, int ldc)
{
#if defined(FRUGL_GEMM_CBLAS) && defined(FRUGL_GEMM_BLAS)
    frugl_gemm g;
    ptrdiff_t blocks = m / FRUGL_CBLAS_MIN_ROWS, threads = frugl_pool_threads(pool);
    frugl_gemm_init(&g, ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
    g.tiles_m = blocks < 1 ? 1 : blocks > threads ? threads : blocks;
    frugl_parallel(pool, frugl_cblas_rows, (uint8_t *)&g, g.tiles_m);
#elif defined(FRUGL_GEMM_BLAS)
    (void)pool;
    frugl_sgemm(ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
#else
    frugl_gemm g;
    ptrdiff_t tiles = frugl_gemm_init(&g, ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
    if (tiles > 1)
        frugl_parallel(pool, frugl_gemm_tiles, (uint8_t *)&g, tiles);
    else
        frugl_gemm_tiles((uint8_t *)&g, 0, tiles, &g.status);
#endif
}

/* C = alpha * op(A) * op(B) + beta * C with B in bf16, as a param that a
 * model keeps in bf16. Each value of B widens to f32 exactly where it is
 * read, so no f32 copy of B is made.
 *
 * The portable GEMM reads B through frugl_gemm_b and adds the products in
 * the same order as frugl_sgemm, so the result has the same bits as
 * frugl_sgemm on the widened B. With a library, a GEMM of at most
 * FRUGL_BF16_DOT_ROWS rows of C, such as the next token of a sampler,
 * computes each element of C as a dot product with FRUGL_BF16_LANES
 * partial sums, which compilers vectorize, and the pool splits the
 * columns of C. A larger GEMM, such as one of a training step that reads
 * a frozen param, widens blocks of FRUGL_BF16_FLOATS values of op(B) into
 * a buffer of its own and multiplies each block with the library. Another
 * library gets blocks of 256 KiB, which the pool splits. Accelerate runs
 * its own threads, so it gets blocks of 4 MiB one after another: with
 * smaller ones a LoRA step of SmolLM2-135M ran several times slower. */
#define FRUGL_BF16_DOT_ROWS 8
#define FRUGL_BF16_LANES 16
#if defined(FRUGL_GEMM_BLAS) && !defined(FRUGL_GEMM_CBLAS)
#define FRUGL_BF16_FLOATS 1048576
#else
#define FRUGL_BF16_FLOATS 65536
#endif

/* The dot product of the k values of op(A) row i and op(B) column j. */
static inline float frugl_bf16_dot(const frugl_gemm *g, int i, int j)
{
    float acc[FRUGL_BF16_LANES], sum = 0.0f;
    ptrdiff_t sa = g->ta ? g->lda : 1, sb = g->tb ? 1 : g->ldb;
    const float *a = g->ta ? g->a + i : g->a + (ptrdiff_t)i * g->lda;
    const uint16_t *b = g->tb ? g->bh + (ptrdiff_t)j * g->ldb : g->bh + j;
    int l, r, k4 = g->k / FRUGL_BF16_LANES * FRUGL_BF16_LANES;
    for (r = 0; r < FRUGL_BF16_LANES; r++)
        acc[r] = 0.0f;
    if (sa == 1 && sb == 1) {
        for (l = 0; l < k4; l += FRUGL_BF16_LANES)
            for (r = 0; r < FRUGL_BF16_LANES; r++)
                acc[r] = acc[r] + a[l + r] * frugl_bf16_load(b[l + r]);
    } else {
        for (l = 0; l < k4; l += FRUGL_BF16_LANES)
            for (r = 0; r < FRUGL_BF16_LANES; r++)
                acc[r] = acc[r] + a[(l + r) * sa] * frugl_bf16_load(b[(l + r) * sb]);
    }
    for (l = k4; l < g->k; l++)
        acc[l - k4] = acc[l - k4] + a[l * sa] * frugl_bf16_load(b[l * sb]);
    for (r = 0; r < FRUGL_BF16_LANES; r++)
        sum = sum + acc[r];
    return sum;
}

/* The dot product of the k values of op(A) row i and op(B) column j, for
 * B in q8 or q4. If A's rows and B's rows as stored run along k, each
 * block of B adds the products of its codes in FRUGL_QBLOCK / 2 partial
 * sums, which compilers vectorize, and multiplies them by its scale once.
 * Otherwise each product widens its value of B. */
static inline float frugl_q_dot(const frugl_gemm *g, int i, int j)
{
    enum { H = FRUGL_QBLOCK / 2 };
    float acc[H], sum = 0.0f;
    ptrdiff_t sa = g->ta ? g->lda : 1, sb = g->tb ? 1 : g->ldb;
    ptrdiff_t b0 = g->tb ? (ptrdiff_t)j * g->ldb : j;
    const float *a = g->ta ? g->a + i : g->a + (ptrdiff_t)i * g->lda;
    int l = 0, r;
    for (r = 0; r < H; r++)
        acc[r] = 0.0f;
    if (sa == 1 && sb == 1) {
        const uint16_t *s = g->bs + b0 / FRUGL_QBLOCK;
        for (; l + FRUGL_QBLOCK <= g->k; l += FRUGL_QBLOCK, a += FRUGL_QBLOCK) {
            float p[H], scale = frugl_bf16_load(*s++);
            if (g->q4) {
                const uint8_t *q = g->bq + (b0 + l) / 2;
                for (r = 0; r < H; r++)
                    p[r] = a[r] * (float)((q[r] & 15) - 8) + a[r + H] * (float)((q[r] >> 4) - 8);
            } else {
                /* Widening the codes to int32 first lets clang convert
                 * them with two vector moves instead of shifts: twice as
                 * fast on an M4. */
                const int8_t *q = (const int8_t *)g->bq + b0 + l;
                int32_t w[FRUGL_QBLOCK];
                for (r = 0; r < FRUGL_QBLOCK; r++)
                    w[r] = q[r];
                for (r = 0; r < H; r++)
                    p[r] = a[r] * (float)w[r] + a[r + H] * (float)w[r + H];
            }
            for (r = 0; r < H; r++)
                acc[r] = acc[r] + p[r] * scale;
        }
        a -= l;
    }
    for (; l < g->k; l++)
        acc[l % H] = acc[l % H] + a[l * sa] * frugl_gemm_b(g, b0 + l * sb);
    for (r = 0; r < H; r++)
        sum = sum + acc[r];
    return sum;
}

/* Columns [lo, hi) of C, as dot products. */
static inline void frugl_bf16_dot_cols(uint8_t *args, ptrdiff_t lo, ptrdiff_t hi, int *status)
{
    const frugl_gemm *g = (const frugl_gemm *)args;
    ptrdiff_t j;
    int i;
    (void)status;
    for (j = lo; j < hi; j++)
        for (i = 0; i < g->m; i++) {
            float *c = g->c + (ptrdiff_t)i * g->ldc + j;
            float d = g->bq ? frugl_q_dot(g, i, (int)j) : frugl_bf16_dot(g, i, (int)j);
            float v = g->alpha * d;
            *c = g->beta != 0.0f ? v + g->beta * *c : v;
        }
}

#if defined(FRUGL_GEMM_BLAS)
/* Blocks [lo, hi) of g->tiles_m columns of C: each widens its columns of
 * op(B) and multiplies them with the library. */
static inline void frugl_bf16_blocks(uint8_t *args, ptrdiff_t lo, ptrdiff_t hi, int *status)
{
    const frugl_gemm *g = (const frugl_gemm *)args;
    ptrdiff_t cols = g->tiles_m, t;
    float *w = (float *)malloc(sizeof(float) * (cols < g->n ? cols : g->n) * g->k);
    if (!w) {
        frugl_bf16_dot_cols(args, lo * cols, hi * cols < g->n ? hi * cols : g->n, status);
        return;
    }
    for (t = lo; t < hi; t++) {
        ptrdiff_t j0 = t * cols, nb = g->n - j0 < cols ? g->n - j0 : cols, jj, l;
        /* op(B) columns j0.. as stored: rows of B with tb, else columns. */
        if (g->tb) {
            for (jj = 0; jj < nb; jj++)
                for (l = 0; l < g->k; l++)
                    w[jj * g->k + l] = frugl_gemm_b(g, (j0 + jj) * g->ldb + l);
        } else {
            for (l = 0; l < g->k; l++)
                for (jj = 0; jj < nb; jj++)
                    w[l * nb + jj] = frugl_gemm_b(g, l * g->ldb + j0 + jj);
        }
        cblas_sgemm(CblasRowMajor, g->ta ? CblasTrans : CblasNoTrans,
                    g->tb ? CblasTrans : CblasNoTrans, g->m, (int)nb, g->k, g->alpha, g->a,
                    g->lda, w, g->tb ? g->k : (int)nb, g->beta, g->c + j0, g->ldc);
    }
    free(w);
}
#endif

/* Sets up the bf16 GEMM and returns how many blocks of columns of C it
 * runs in, for fn. */
static inline ptrdiff_t frugl_bf16_init(frugl_gemm *g, frugl_rows_fn *fn, int ta, int tb, int m,
                                        int n, int k, float alpha, const float *a, int lda,
                                        const uint16_t *b, int ldb, float beta, float *c, int ldc)
{
    ptrdiff_t tiles = frugl_gemm_init(g, ta, tb, m, n, k, alpha, a, lda, NULL, ldb, beta, c, ldc);
    g->bh = b;
#if defined(FRUGL_GEMM_BLAS)
    (void)tiles;
    if (m > FRUGL_BF16_DOT_ROWS) {
        ptrdiff_t cols = FRUGL_BF16_FLOATS / (k > 0 ? k : 1);
        g->tiles_m = cols < 1 ? 1 : cols;
        *fn = frugl_bf16_blocks;
        return (n + g->tiles_m - 1) / g->tiles_m;
    }
    *fn = frugl_bf16_dot_cols;
    return n;
#else
    *fn = frugl_gemm_tiles;
    return tiles;
#endif
}

FRUGL_GEMM_FN void frugl_sgemm_bf16(int ta, int tb, int m, int n, int k, float alpha,
                                    const float *a, int lda, const uint16_t *b, int ldb,
                                    float beta, float *c, int ldc)
{
    frugl_gemm g;
    frugl_rows_fn fn;
    ptrdiff_t count =
        frugl_bf16_init(&g, &fn, ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
    fn((uint8_t *)&g, 0, count, &g.status);
}

/* Runs the count blocks of g with fn, split over the pool's threads. */
static inline void frugl_narrow_split(frugl_pool *pool, frugl_gemm *g, frugl_rows_fn fn,
                                      ptrdiff_t count)
{
    int split = count > 1;
#if defined(FRUGL_GEMM_BLAS) && !defined(FRUGL_GEMM_CBLAS)
    /* Accelerate runs its own threads, as in frugl_sgemm_split, so the
     * blocks of a larger GEMM run here one after another. */
    split = split && g->m <= FRUGL_BF16_DOT_ROWS;
#endif
    if (split)
        frugl_parallel(pool, fn, (uint8_t *)g, count);
    else
        fn((uint8_t *)g, 0, count, &g->status);
}

/* frugl_sgemm_bf16 with its blocks split over the pool's threads. */
FRUGL_GEMM_FN void frugl_sgemm_bf16_split(frugl_pool *pool, int ta, int tb, int m, int n, int k,
                                          float alpha, const float *a, int lda,
                                          const uint16_t *b, int ldb, float beta, float *c,
                                          int ldc)
{
    frugl_gemm g;
    frugl_rows_fn fn;
    ptrdiff_t count =
        frugl_bf16_init(&g, &fn, ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
    frugl_narrow_split(pool, &g, fn, count);
}

/* C = alpha * op(A) * op(B) + beta * C with B in q8 (q4 = 0) or q4, as a
 * param that a model keeps quantized: codes b and scales s. It runs as
 * the bf16 GEMM does, with each value of B widened by frugl_gemm_b, so
 * the portable GEMM gives the same bits as frugl_sgemm on the widened B.
 * The dot products of a few rows of C use frugl_q_dot. */
static inline ptrdiff_t frugl_q_init(frugl_gemm *g, frugl_rows_fn *fn, int q4, int ta, int tb,
                                     int m, int n, int k, float alpha, const float *a, int lda,
                                     const uint8_t *b, const uint16_t *s, int ldb, float beta,
                                     float *c, int ldc)
{
    ptrdiff_t count =
        frugl_bf16_init(g, fn, ta, tb, m, n, k, alpha, a, lda, NULL, ldb, beta, c, ldc);
    g->bq = b, g->bs = s, g->q4 = q4;
    return count;
}

FRUGL_GEMM_FN void frugl_sgemm_q(int q4, int ta, int tb, int m, int n, int k, float alpha,
                                 const float *a, int lda, const uint8_t *b, const uint16_t *s,
                                 int ldb, float beta, float *c, int ldc)
{
    frugl_gemm g;
    frugl_rows_fn fn;
    ptrdiff_t count =
        frugl_q_init(&g, &fn, q4, ta, tb, m, n, k, alpha, a, lda, b, s, ldb, beta, c, ldc);
    fn((uint8_t *)&g, 0, count, &g.status);
}

FRUGL_GEMM_FN void frugl_sgemm_q_split(frugl_pool *pool, int q4, int ta, int tb, int m, int n,
                                       int k, float alpha, const float *a, int lda,
                                       const uint8_t *b, const uint16_t *s, int ldb, float beta,
                                       float *c, int ldc)
{
    frugl_gemm g;
    frugl_rows_fn fn;
    ptrdiff_t count =
        frugl_q_init(&g, &fn, q4, ta, tb, m, n, k, alpha, a, lda, b, s, ldb, beta, c, ldc);
    frugl_narrow_split(pool, &g, fn, count);
}
#endif

/* The convolution y of n images x of c x h x w with o filters w of c x kh x kw,
 * and its gradients with respect to x and w. Each is GEMMs that read one
 * operand unfolded (im2col): a row for each element of a filter, with the
 * element of an image that it multiplies for each place of the filter. Only a
 * block that fits in the cache is unfolded at a time, in memory of the thread.
 *
 * Every GEMM adds the products of an element in the order of Op::Conv2d and its
 * gradients, and a block goes on from the sum of the one before it. So with the
 * portable GEMM the result depends on neither the blocks nor the threads. */
#define FRUGL_CONV_ROWS 256
/* The elements of a block, and those of a block on the stack if there is no
 * memory for a large one. */
#define FRUGL_CONV_FLOATS 65536
#define FRUGL_CONV_FEW 256

typedef struct {
    int status; /* first, where frugl_parallel reports errors: never set */
    int n, o, c, kh, kw, h, w, oh, ow, stride;
    const float *a; /* the operand that is not unfolded: w or dy */
    const float *b; /* the operand to unfold: x or dy */
    float *out;
    /* What an image's places are split into, or for a gradient of w the c x kh x kw
     * elements of a filter. */
    ptrdiff_t parts;
} frugl_conv;

static inline ptrdiff_t frugl_min(ptrdiff_t a, ptrdiff_t b)
{
    return a < b ? a : b;
}

/* Rows [k0, k0 + kc) and columns [j0, j0 + nc) of an unfolded image of planes of
 * h x w at b. Row k is for the element (p, q) = (k / kw % kh, k % kw) of plane
 * k / kw / kh. Its column j is for the place (j / ow, j % ow) and holds the
 * element at step * place + sign * (p, q), or 0 outside the plane. */
static inline void frugl_unfold(const float *b, int h, int w, int kh, int kw, int ow, int step,
                                int sign, ptrdiff_t k0, ptrdiff_t kc, ptrdiff_t j0, ptrdiff_t nc,
                                float *to)
{
    ptrdiff_t k, end = j0 + nc;
    for (k = k0; k < k0 + kc; k++) {
        const float *plane = b + k / kw / kh * h * w;
        ptrdiff_t p = sign * (k / kw % kh), q = sign * (k % kw), at = j0;
        while (at < end) {
            ptrdiff_t y = at / ow * step + p, j = at % ow;
            ptrdiff_t last = frugl_min(ow, j + end - at);
            /* Places [in, out) lie in the plane. */
            ptrdiff_t in = q < 0 ? (-q + step - 1) / step : 0;
            ptrdiff_t out = w > q ? (w - q + step - 1) / step : 0;
            const float *row = plane + y * w + q;
            at += last - j;
            if (y < 0 || y >= h)
                out = 0;
            for (; j < last && j < in; j++)
                *to++ = 0.0f;
            if (step == 1 && j < frugl_min(last, out)) {
                memcpy(to, row + j, sizeof(float) * (size_t)(frugl_min(last, out) - j));
                to += frugl_min(last, out) - j;
                j = frugl_min(last, out);
            }
            for (; j < last && j < out; j++)
                *to++ = row[j * step];
            for (; j < last; j++)
                *to++ = 0.0f;
        }
    }
}

/* Room for two blocks of `floats` elements: memory of its own, or `few`. */
static inline float *frugl_conv_room(float *few, ptrdiff_t *floats)
{
    float *room = (float *)malloc(sizeof(float) * 2 * FRUGL_CONV_FLOATS);
    *floats = room ? FRUGL_CONV_FLOATS : FRUGL_CONV_FEW;
    return room ? room : few;
}

/* Parts [lo, hi) of the images of y: for each the filters times the unfolded
 * image. */
static inline void frugl_conv_y(uint8_t *args, ptrdiff_t lo, ptrdiff_t hi, int *status)
{
    const frugl_conv *g = (const frugl_conv *)args;
    float few[2 * FRUGL_CONV_FEW], *room;
    ptrdiff_t k = (ptrdiff_t)g->c * g->kh * g->kw, places = (ptrdiff_t)g->oh * g->ow;
    ptrdiff_t floats, i, k0, j0, rows, cols;
    (void)status;
    room = frugl_conv_room(few, &floats);
    rows = frugl_min(k, frugl_min(FRUGL_CONV_ROWS, floats));
    cols = floats / rows;
    for (i = lo; i < hi; i++) {
        ptrdiff_t t = i / g->parts, part = i % g->parts, end = places * (part + 1) / g->parts;
        for (j0 = places * part / g->parts; j0 < end; j0 += cols)
            for (k0 = 0; k0 < k; k0 += rows) {
                int nc = (int)frugl_min(cols, end - j0), kc = (int)frugl_min(rows, k - k0);
                frugl_unfold(g->b + t * g->c * g->h * g->w, g->h, g->w, g->kh, g->kw, g->ow,
                             g->stride, 1, k0, kc, j0, nc, room);
                frugl_sgemm(0, 0, g->o, nc, kc, 1.0f, g->a + k0, (int)k, room, nc,
                            k0 ? 1.0f : 0.0f, g->out + t * g->o * places + j0, (int)places);
            }
    }
    if (room != few)
        free(room);
}

/* Parts [lo, hi) of the elements of every filter, for its gradient: the sum over
 * the images of dy times the transpose of these rows of the unfolded image. */
static inline void frugl_conv_w(uint8_t *args, ptrdiff_t lo, ptrdiff_t hi, int *status)
{
    const frugl_conv *g = (const frugl_conv *)args;
    float few[2 * FRUGL_CONV_FEW], *room;
    ptrdiff_t k = (ptrdiff_t)g->c * g->kh * g->kw, places = (ptrdiff_t)g->oh * g->ow;
    ptrdiff_t floats, t, k0, k1, j0, rows, cols;
    (void)status;
    room = frugl_conv_room(few, &floats);
    k1 = k * hi / g->parts;
    rows = frugl_min(FRUGL_CONV_ROWS, floats);
    for (k0 = k * lo / g->parts; k0 < k1; k0 += rows) {
        int kc = (int)frugl_min(rows, k1 - k0);
        cols = floats / kc;
        for (t = 0; t < g->n; t++)
            for (j0 = 0; j0 < places; j0 += cols) {
                int nc = (int)frugl_min(cols, places - j0);
                frugl_unfold(g->b + t * g->c * g->h * g->w, g->h, g->w, g->kh, g->kw, g->ow,
                             g->stride, 1, k0, kc, j0, nc, room);
                frugl_sgemm(0, 1, g->o, kc, nc, 1.0f, g->a + t * g->o * places + j0, (int)places,
                            room, nc, t || j0 ? 1.0f : 0.0f, g->out + k0, (int)k);
            }
    }
    if (room != few)
        free(room);
}

/* Parts [lo, hi) of the images of the gradient of x. With a stride s the pixels
 * fall into s * s classes, by row and column modulo s, and the pixels of a class
 * read the elements of a filter of that class. That is a convolution of stride 1 of dy
 * with these elements, whose places start before the first element of dy.
 * g->a holds the filters as frugl_conv_pack orders them. */
static inline void frugl_conv_x(uint8_t *args, ptrdiff_t lo, ptrdiff_t hi, int *status)
{
    const frugl_conv *g = (const frugl_conv *)args;
    float few[2 * FRUGL_CONV_FEW], *room;
    ptrdiff_t floats, item, k0, j0, c0, i, j;
    int s = g->stride, p, q;
    (void)status;
    room = frugl_conv_room(few, &floats);
    for (item = lo; item < hi; item++) {
        ptrdiff_t t = item / g->parts, part = item % g->parts;
        const float *a = g->a; /* the filters of the class */
        for (p = 0; p < s && p < g->h; p++)
            for (q = 0; q < s && q < g->w; q++) {
                float *x = g->out + (t * g->c * g->h + p) * g->w + q;
                int kh = p < g->kh ? (g->kh - p + s - 1) / s : 0;
                int kw = q < g->kw ? (g->kw - q + s - 1) / s : 0;
                int h = (g->h - p + s - 1) / s, w = (g->w - q + s - 1) / s;
                ptrdiff_t k = (ptrdiff_t)g->o * kh * kw, places = (ptrdiff_t)h * w;
                ptrdiff_t rows = frugl_min(k ? k : 1, frugl_min(FRUGL_CONV_ROWS, floats));
                ptrdiff_t start = places * part / g->parts, end = places * (part + 1) / g->parts;
                /* Only the pixels of stride 1 lie next to each other. Others go
                 * through the second half of `room`. */
                ptrdiff_t cols = frugl_min(floats / rows, end > start ? end - start : 1);
                ptrdiff_t chans = s == 1 ? g->c : frugl_min(g->c, floats / cols);
                for (c0 = 0; c0 < g->c; c0 += chans)
                    for (j0 = start; j0 < end; j0 += cols) {
                        int nc = (int)frugl_min(cols, end - j0);
                        int cc = (int)frugl_min(chans, g->c - c0);
                        float *to = s == 1 ? x + c0 * places + j0 : room + floats;
                        int ld = s == 1 ? (int)places : nc;
                        if (k == 0)
                            memset(to, 0, sizeof(float) * (size_t)cc * (size_t)nc);
                        for (k0 = 0; k0 < k; k0 += rows) {
                            int kc = (int)frugl_min(rows, k - k0);
                            frugl_unfold(g->b + t * g->o * g->oh * g->ow, g->oh, g->ow, kh, kw, w,
                                         1, -1, k0, kc, j0, nc, room);
                            frugl_sgemm(0, 0, cc, nc, kc, 1.0f, a + c0 * k + k0, (int)k, room, nc,
                                        k0 ? 1.0f : 0.0f, to, ld);
                        }
                        for (i = 0; s > 1 && i < cc; i++) {
                            const float *from = to + i * nc;
                            float *plane = x + (c0 + i) * g->h * g->w;
                            for (j = j0; j < j0 + nc;) {
                                float *row = plane + j / w * s * g->w - j / w * w * s;
                                ptrdiff_t last = frugl_min((j / w + 1) * w, j0 + nc);
                                for (; j < last; j++)
                                    row[j * s] = *from++;
                            }
                        }
                    }
                a += k * g->c;
            }
    }
    if (room != few)
        free(room);
}

/* Copies the filters w class by class, each class as [c, o, p, q]. */
static inline void frugl_conv_pack(const frugl_conv *g, const float *w, float *to)
{
    int s = g->stride, p0, q0, c, o, p, q;
    for (p0 = 0; p0 < s && p0 < g->h; p0++)
        for (q0 = 0; q0 < s && q0 < g->w; q0++)
            for (c = 0; c < g->c; c++)
                for (o = 0; o < g->o; o++)
                    for (p = p0; p < g->kh; p += s)
                        for (q = q0; q < g->kw; q += s)
                            *to++ = w[(((ptrdiff_t)o * g->c + c) * g->kh + p) * g->kw + q];
}

static inline frugl_conv frugl_conv_init(int n, int o, int c, int kh, int kw, int h, int w,
                                         int stride, const float *a, const float *b, float *out)
{
    frugl_conv g;
    g.status = FRUGL_OK;
    g.n = n, g.o = o, g.c = c, g.kh = kh, g.kw = kw, g.h = h, g.w = w, g.stride = stride;
    g.oh = (h - kh) / stride + 1, g.ow = (w - kw) / stride + 1;
    g.a = a, g.b = b, g.out = out, g.parts = 1;
    return g;
}

/* Runs `count` items of `fn` on the pool, or on this thread without one. */
static inline void frugl_conv_run(frugl_pool *pool, frugl_rows_fn fn, frugl_conv *g,
                                  ptrdiff_t count)
{
    if (pool)
        frugl_parallel(pool, fn, (uint8_t *)g, count);
    else
        fn((uint8_t *)g, 0, count, &g->status);
}

/* The parts of `places` that give every thread work with n images. */
static inline ptrdiff_t frugl_conv_parts(frugl_pool *pool, int n, ptrdiff_t places)
{
    ptrdiff_t parts = pool ? (4 * frugl_pool_threads(pool) + n - 1) / n : 1;
    return places < 64 ? 1 : frugl_min(parts, places / 64);
}

static inline void frugl_conv2d(frugl_pool *pool, int n, int o, int c, int kh, int kw, int h,
                                int w, int stride, const float *x, const float *f, float *y)
{
    frugl_conv g = frugl_conv_init(n, o, c, kh, kw, h, w, stride, f, x, y);
    g.parts = frugl_conv_parts(pool, n, (ptrdiff_t)g.oh * g.ow);
    frugl_conv_run(pool, frugl_conv_y, &g, n * g.parts);
}

/* `room` has the size of the filters f. */
static inline void frugl_conv2d_input(frugl_pool *pool, int n, int o, int c, int kh, int kw,
                                      int h, int w, int stride, const float *dy, const float *f,
                                      float *x, float *room)
{
    frugl_conv g = frugl_conv_init(n, o, c, kh, kw, h, w, stride, room, dy, x);
    frugl_conv_pack(&g, f, room);
    g.parts = frugl_conv_parts(pool, n, (ptrdiff_t)h * w);
    frugl_conv_run(pool, frugl_conv_x, &g, n * g.parts);
}

static inline void frugl_conv2d_weight(frugl_pool *pool, int n, int o, int c, int kh, int kw,
                                       int h, int w, int stride, const float *dy,
                                       const float *x, float *f)
{
    frugl_conv g = frugl_conv_init(n, o, c, kh, kw, h, w, stride, dy, x, f);
    if (pool)
        g.parts = frugl_min((ptrdiff_t)c * kh * kw, frugl_pool_threads(pool));
    frugl_conv_run(pool, frugl_conv_w, &g, g.parts);
}

/* Moves the file `from` to `to` and replaces a file that is there. rename
 * does that on POSIX systems but fails on Windows. Returns 0 on success. */
#if defined(_WIN32)
__declspec(dllimport) int __stdcall MoveFileExA(const char *from, const char *to,
                                                unsigned long flags);
static inline int frugl_replace(const char *from, const char *to)
{
    return MoveFileExA(from, to, 1 /* MOVEFILE_REPLACE_EXISTING */) ? 0 : -1;
}
#else
#define frugl_replace rename
#endif

/* Saves or loads tensors as raw native-endian bytes after an 8-byte magic
 * and the total byte count. Returns 0 on success. Saving writes to
 * `path` with ".tmp" added and then moves that file to `path`, so a
 * failed save leaves the old file as it was. */
static inline int frugl_save(const char *path, const frugl_tensor_info *t, int count,
                             const uint8_t *const *data)
{
    uint64_t total = 0;
    int i, ok;
    size_t n = strlen(path);
    char *tmp = (char *)malloc(n + 5);
    FILE *f;
    if (!tmp)
        return -1;
    memcpy(tmp, path, n);
    memcpy(tmp + n, ".tmp", 5);
    f = fopen(tmp, "wb");
    if (!f) {
        free(tmp);
        return -1;
    }
    for (i = 0; i < count; i++)
        total += t[i].bytes;
    ok = fwrite("FRUGLP01", 1, 8, f) == 8 && fwrite(&total, sizeof total, 1, f) == 1;
    for (i = 0; ok && i < count; i++)
        ok = fwrite(data[i], 1, t[i].bytes, f) == t[i].bytes;
    ok = fclose(f) == 0 && ok && frugl_replace(tmp, path) == 0;
    if (!ok)
        remove(tmp);
    free(tmp);
    return ok ? 0 : -1;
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
