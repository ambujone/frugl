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
 *                        with MinGW-w64, large parallel kernels split one
 *                        of their loops, and large portable GEMMs their tiles
 *                        of C, over a thread pool (link with -pthread where
 *                        needed).
 *   FRUGL_NO_AMX         multiply bf16 weights as on a processor without AMX.
 *                        Otherwise, with FRUGL_GEMM_CBLAS on x86-64 Linux, the
 *                        program asks the processor when it runs.
 *   FRUGL_GEMM_EXTERN    only declare the GEMMs, which another file of the
 *                        program defines: one that defines
 *                        FRUGL_GEMM_DEFINE before it includes this header
 *                        and is compiled with the same options. The files
 *                        of a model then do not each compile the GEMMs.
 *   FRUGL_CONV           define the convolutions, which only a model that has
 *                        some needs. With FRUGL_CONV_GEMM they run as GEMMs
 *                        of unfolded images on every system, as on macOS
 *                        with Accelerate.
 *   FRUGL_CHIP           use no function of a math library in the helpers that
 *                        kernels call, as `frugl build --target c` does.
 *   FRUGL_KERNELS_ONLY   only the helpers that kernels call, for a compiler
 *                        that has no C library. The file that includes this
 *                        header then declares the types of stdint.h, the
 *                        limits of int32_t and ptrdiff_t.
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
 * per performance core on macOS and one per CPU that the process may use
 * elsewhere. The outer iterations are split into contiguous blocks, each
 * block runs on one thread and each iteration runs exactly as on one thread,
 * so results do not depend on the thread count.
 *
 * Indices and counts are ptrdiff_t, which has 64 bits on every 64-bit system.
 * long has only 32 on Windows.
 */
#ifndef FRUGL_RT_H
#define FRUGL_RT_H

#if !defined(FRUGL_KERNELS_ONLY)
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#if defined(FRUGL_CONV) && defined(__AVX__)
#include <immintrin.h>
#endif
#endif

#if !defined(FRUGL_CHUNK)
#define FRUGL_CHUNK 1
#endif

#if !defined(FRUGL_NO_THREADS) && !defined(FRUGL_CALLER_THREADS) && defined(__GNUC__) &&                                             \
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
#if defined(__linux__)
#include <sys/syscall.h>
#if !defined(__cplusplus)
/* unistd.h leaves it out with -std=c99. */
long syscall(long number, ...);
#endif
#endif
#endif

/* Fully unrolled, a short loop over sums keeps them in registers, as the
 * micro-kernel of the GEMM does with its block of C. */
#if defined(__GNUC__)
#define FRUGL_UNROLL _Pragma("GCC unroll 16")
#else
#define FRUGL_UNROLL
#endif

/* Results must not depend on how ops were grouped into expressions. */
#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif

/* For a CPU with AVX-512, GCC 13 may compile (c ? x : 0) + (c ? 0 : x) as
 * c ? x : 0, and so with a product. It does so only where arithmetic may
 * trap. No value depends on that. */
#if defined(__GNUC__) && !defined(__clang__) && __GNUC__ == 13
#pragma GCC optimize("no-trapping-math")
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
#if defined(FRUGL_CBLAS_ONE_THREAD)
/* Tells the library to stay on one thread, at the first product that does
 * not go through the pool. A model with only small kernels never starts
 * the pool, which tells the library too. The library's threads would take
 * every core for products that are too small to split. This holds for the
 * whole process, as it does once the pool has started. */
static inline void frugl_cblas_one_thread(void)
{
    static int told;
    if (!__atomic_load_n(&told, __ATOMIC_RELAXED)) {
        FRUGL_CBLAS_ONE_THREAD();
        __atomic_store_n(&told, 1, __ATOMIC_RELAXED);
    }
}
#endif
#elif defined(__APPLE__)
#define FRUGL_GEMM_BLAS 1
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#endif

/* Asks for the cache lines of the n bytes at p ahead of their use. The
 * dot products of a sampler's step read each row of the weights once,
 * and a CPU that does not see that far ahead waits for each row. An
 * address past the weights asks for nothing. */
#if defined(__GNUC__)
#define FRUGL_PREFETCH(p, n)                                                                 \
    do {                                                                                     \
        uintptr_t at_ = (uintptr_t)(p), end_ = at_ + (uintptr_t)(n);                         \
        for (; at_ < end_; at_ += 64)                                                        \
            __builtin_prefetch((const void *)at_);                                           \
    } while (0)
#else
#define FRUGL_PREFETCH(p, n) ((void)0)
#endif

/* How many rows of `bytes` bytes ahead a dot product asks for: the first
 * row that starts at least FRUGL_AHEAD bytes on. */
#define FRUGL_AHEAD 1024
#define FRUGL_ROWS_AHEAD(bytes) ((FRUGL_AHEAD + (bytes) - 1) / ((bytes) > 0 ? (bytes) : 1))

/* The helpers that kernels call. A backend whose kernels run on another
 * device, such as CUDA, defines FRUGL_FN before it includes this header. */
#if !defined(FRUGL_FN)
#define FRUGL_FN static inline
#endif

/* Storage dtypes, in the order of the Graph IR. */
enum { FRUGL_F32, FRUGL_BF16, FRUGL_F16, FRUGL_I32, FRUGL_I8, FRUGL_BOOL, FRUGL_Q8, FRUGL_Q4, FRUGL_TERNARY,
       FRUGL_FP4 };

/* Step errors reported by <model>_error(). */
enum { FRUGL_OK = 0, FRUGL_ERR_INDEX = 1, FRUGL_ERR_CROSS = 4, FRUGL_ERR_DISK = 6 };

/* How a step that runs on one of two cards passes values to the step on the
 * other. The entry after the last input of <model>_step_v points to one.
 * `pass` sends the `bytes` at `data` as value `id`, or with `takes` waits for
 * that value and writes it there. It returns 0, or 1 if the other step failed,
 * which ends this one with FRUGL_ERR_CROSS. */
typedef struct {
    int (*pass)(void *with, int id, int takes, void *data, size_t bytes);
    void *with;
} frugl_cross;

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
 * Elsewhere they may return either zero, as x86-64 and CUDA do. On a CPU the
 * tests then have no branch and no call, so that GCC makes vectors of a loop
 * of them, such as a ReLU.
 *
 * frugl_topf is the same maximum for a loop that carries one from value to
 * value: its branch is easy to predict, so the next value need not wait. */
#if defined(__aarch64__) && !defined(__CUDACC__) && !defined(FRUGL_CHIP)
#define frugl_maxf fmaxf
#define frugl_minf fminf
#define frugl_topf fmaxf
#else
#if defined(FRUGL_CHIP)
#define frugl_topf frugl_maxf
#else
FRUGL_FN float frugl_topf(float x, float y)
{
    if (x == y)
        return signbit(x) ? y : x;
    return fmaxf(x, y);
}
#endif

#ifdef __CUDACC__
#define frugl_maxf frugl_topf
FRUGL_FN float frugl_minf(float x, float y)
{
    if (x == y)
        return signbit(x) ? x : y;
    return fminf(x, y);
}
#else
FRUGL_FN float frugl_maxf(float x, float y)
{
    return (x > y) | (y != y) | ((x == y) & !signbit(x)) ? x : y;
}

FRUGL_FN float frugl_minf(float x, float y)
{
    return (x < y) | (y != y) | ((x == y) & !!signbit(x)) ? x : y;
}
#endif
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

/* The functions below are frugl's own, so that a step gives the same bits on
 * every processor and system: those of the C library differ in the last bit
 * from one to the next. They use only sums, products and quotients, which
 * round the same everywhere. The interpreter runs the same operations in the
 * same order. A kernel on an NVIDIA GPU calls the functions of CUDA and is
 * compared within a tolerance. For it the compiler sets __CUDA_ARCH__. The
 * host code that nvcc compiles from the same file, such as the draws of the
 * first weights, has the functions below. */

/* exp(x). Every result is within 1.03 ulp of the true value. That was
 * measured over all 2^32 inputs. There is no call in it and nothing that a
 * compiler has to turn into a branch, so a loop of it becomes vector code,
 * which a loop of expf cannot.
 *
 * x = k * ln 2 + r with |r| <= 0.35, where ln 2 is split so that the
 * product with its upper 16 bits is exact. exp(r) is the Taylor series up to
 * r^7. Two factors make 2^k, so that neither overflows where the result is
 * finite and a subnormal result is rounded once. The clamp keeps k in
 * range: above 89 the result is infinity. From -104 down it is 0, such as for
 * what a mask left out. A product that underflows can take three times as long,
 * so those compute e^0 and then take the 0. So does a NaN, which the last line
 * puts back. */
FRUGL_FN float frugl_expf(float x)
{
#if defined(__CUDA_ARCH__)
    return expf(x);
#else
    float z = x > -104.0f ? x : 0.0f;
    float t, r, q, kf;
    int32_t k;
    z = z < 89.0f ? z : 89.0f;
    t = z * 1.442695f;
    /* The nearest integer, found without a choice by the sign of t. */
    k = (int32_t)(t + 256.5f) - 256;
    kf = (float)k;
    r = z - kf * 0.69314575f;
    r = r - kf * 1.4286068e-6f;
    q = 0.0001984127f;
    q = q * r + 0.0013888889f;
    q = q * r + 0.008333334f;
    q = q * r + 0.041666668f;
    q = q * r + 0.16666667f;
    q = q * r + 0.5f;
    q = 1.0f + (r + r * r * q);
    q = q * frugl_float((uint32_t)(k / 2 + 127) << 23);
    q = q * frugl_float((uint32_t)(k - k / 2 + 127) << 23);
    q = x > -104.0f ? q : 0.0f;
    return q + (x == x ? 0.0f : x);
#endif
}

#if !defined(FRUGL_CHIP) /* frugl build refuses these for a chip */
#if !defined(FRUGL_KERNELS_ONLY)
/* The next ones compute in double precision and round once, so nearly every
 * result is the float closest to the true value. The polynomials are Taylor
 * series cut where the next term is below the rounding. frugl_ir::math has
 * the same operations. */
FRUGL_FN double frugl_double(uint64_t u)
{
    double x;
    memcpy(&x, &u, 8);
    return x;
}

FRUGL_FN uint64_t frugl_bits64(double x)
{
    uint64_t u;
    memcpy(&u, &x, 8);
    return u;
}

/* x is 2^k * m with m between sqrt(1/2) and sqrt(2), and ln(m) is
 * 2 * atanh(s) with s = (m - 1) / (m + 1). No subnormal double comes here. */
FRUGL_FN double frugl_log(double x)
{
    uint64_t u = frugl_bits64(x) - 0x3FE6A09E667F3BCDu;
    int32_t k = (int32_t)((int64_t)u >> 52);
    double m = frugl_double((u & 0xFFFFFFFFFFFFFu) + 0x3FE6A09E667F3BCDu);
    double s = (m - 1.0) / (m + 1.0), z = s * s, p = 1.0 / 21.0;
    p = p * z + 1.0 / 19.0;
    p = p * z + 1.0 / 17.0;
    p = p * z + 1.0 / 15.0;
    p = p * z + 1.0 / 13.0;
    p = p * z + 1.0 / 11.0;
    p = p * z + 1.0 / 9.0;
    p = p * z + 1.0 / 7.0;
    p = p * z + 1.0 / 5.0;
    p = p * z + 1.0 / 3.0;
    p = 2.0 * s + 2.0 * s * z * p + (double)k * 0.6931471805599453;
    p = x == (double)INFINITY ? x : p;
    p = x == 0.0 ? -(double)INFINITY : p;
    return x >= 0.0 ? p : (double)NAN;
}

/* x * 2 / pi less a multiple of 4, for an x with the bits of a float. Each
 * piece of 2 / pi has 24 bits, so its product with x is exact and so is what
 * is left of it. */
FRUGL_FN double frugl_quarters(double x)
{
    static const double pieces[8] = {10680707.0, 7228996.0,  1387004.0, 2578385.0,
                                     16069853.0, 12639074.0, 9804092.0, 4427841.0};
    double unit = 1.0, sum = 0.0;
    int i;
    for (i = 0; i < 8; i++) {
        double part;
        unit *= 1.0 / 16777216.0;
        part = x * (pieces[i] * unit);
        sum += part - 4.0 * floor(part * 0.25);
    }
    return sum;
}

/* The sine of x + q * pi / 2. Takes a multiple k of pi / 2 off x in three
 * parts, of which the first two have 33 bits, so their products are exact.
 * Adding and subtracting 1.5 * 2^52 rounds to the nearest integer, which is
 * then in the low bits of the sum. */
FRUGL_FN double frugl_sin(double x, int q)
{
    double t, k, r, z, s, c;
    uint32_t n;
    if (fabs(x) > 1e6)
        x = frugl_quarters(x) * 1.5707963267948966;
    t = x * 0.6366197723675814 + 6755399441055744.0;
    k = t - 6755399441055744.0;
    r = x - k * 1.5707963267341256 - k * 6.077100506303966e-11 - k * 2.0222662487959506e-21;
    z = r * r;
    n = (uint32_t)frugl_bits64(t) + (uint32_t)q;
    s = -1.0 / 1307674368000.0;
    s = s * z + 1.0 / 6227020800.0;
    s = s * z + -1.0 / 39916800.0;
    s = s * z + 1.0 / 362880.0;
    s = s * z + -1.0 / 5040.0;
    s = s * z + 1.0 / 120.0;
    s = s * z + -1.0 / 6.0;
    s = (s * z + 1.0) * r;
    c = 1.0 / 20922789888000.0;
    c = c * z + -1.0 / 87178291200.0;
    c = c * z + 1.0 / 479001600.0;
    c = c * z + -1.0 / 3628800.0;
    c = c * z + 1.0 / 40320.0;
    c = c * z + -1.0 / 720.0;
    c = c * z + 1.0 / 24.0;
    c = c * z + -0.5;
    c = c * z + 1.0;
    s = n & 1 ? c : s;
    return n & 2 ? -s : s;
}
#endif

FRUGL_FN float frugl_logf(float x)
{
#if defined(__CUDA_ARCH__)
    return logf(x);
#else
    return (float)frugl_log(x);
#endif
}

FRUGL_FN float frugl_sinf(float x)
{
#if defined(__CUDA_ARCH__)
    return sinf(x);
#else
    return (float)frugl_sin(x, 0);
#endif
}

FRUGL_FN float frugl_cosf(float x)
{
#if defined(__CUDA_ARCH__)
    return cosf(x);
#else
    return (float)frugl_sin(x, 1);
#endif
}

/* x to the power y with the special cases of powf: e^(y * ln(|x|)), which is
 * s + s * p where s is a power of 2 and p is e^r - 1 with |r| <= 0.35. */
FRUGL_FN float frugl_power(float x, float y)
{
#if defined(__CUDA_ARCH__)
    return powf(x, y);
#else
    int whole = truncf(y) == y, odd = whole && truncf(y * 0.5f) != y * 0.5f;
    double z = (double)y * frugl_log(fabsf(x)), t, r, s, p = 1.0 / 39916800.0;
    z = z < -104.0 ? -104.0 : z > 89.0 ? 89.0 : z;
    t = z * 1.4426950408889634 + 6755399441055744.0;
    r = z - (t - 6755399441055744.0) * 0.6931471805599453;
    p = p * r + 1.0 / 3628800.0;
    p = p * r + 1.0 / 362880.0;
    p = p * r + 1.0 / 40320.0;
    p = p * r + 1.0 / 5040.0;
    p = p * r + 1.0 / 720.0;
    p = p * r + 1.0 / 120.0;
    p = p * r + 1.0 / 24.0;
    p = p * r + 1.0 / 6.0;
    p = p * r + 0.5;
    p = p * r * r + r;
    s = frugl_double((frugl_bits64(t) + 1023) << 52);
    p = fabsf(x) == 1.0f ? 1.0 : s * p + s;
    p = signbit(x) && odd ? -p : p;
    p = x < 0.0f && x != -INFINITY && !whole ? (double)NAN : p;
    return x == 1.0f || y == 0.0f ? 1.0f : x != x || y != y ? NAN : (float)p;
#endif
}
#endif

/* The IR's pow, with the bits of the interpreter: x * x for an exponent of 2,
 * x for one of 1, which the gradient of a square needs, and 1 / x for one of
 * -1. With a constant exponent the compiler keeps one of them, so none costs
 * more than that. */
FRUGL_FN float frugl_powf(float x, float y)
{
    if (y == 2.0f)
        return x * x;
    if (y == 1.0f)
        return x;
    if (y == -1.0f)
        return 1.0f / x;
#if defined(FRUGL_CHIP)
    return NAN; /* frugl build refuses every other power */
#else
    return frugl_power(x, y);
#endif
}

FRUGL_FN float frugl_bf16_load(uint16_t h)
{
    return frugl_float((uint32_t)h << 16);
}

/* NaN stays NaN with its sign and top payload bits, and made quiet.
 * Adds half a step, less one if the last bit kept is 0, so that a tie goes
 * to even. Keep the 0x8000: it is what raddhn of Arm64 adds, so a loop that
 * a compiler turns into raddhn gives the same bits. */
FRUGL_FN uint16_t frugl_bf16_store(float x)
{
    uint32_t u = frugl_bits(x);
    if (x != x)
        return (uint16_t)((u >> 16) | 0x40);
    return (uint16_t)((u - (~(u >> 16) & 1) + 0x8000) >> 16);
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

/* q8, q4 and fp4 store weights in blocks of FRUGL_QBLOCK values with one bf16
 * scale each, as frugl_ir::DType describes: a tensor's codes, then its
 * scales. Element i is its code times its block's scale, in f32. A q8 code
 * is a byte. In each block of q4, byte j holds code j plus 8 in its low 4
 * bits and code j + 16 plus 8 in its high 4 bits. ternary has 4 codes plus 1
 * in a byte, the first in the lowest bits, and one f16 scale for
 * FRUGL_TERNARY_BLOCK values. fp4 has its codes where q4 has them, but the
 * high bit of the 4 is the sign and the others pick one of 0, 1, 2, 3, 4, 6, 8
 * and 12. */
#define FRUGL_QBLOCK 32
#define FRUGL_TERNARY_BLOCK 128

/* The number that the low 4 bits of n stand for in fp4, without a branch and
 * without a load, so compilers make vectors of loops over it. */
FRUGL_FN int frugl_fp4_code(int n)
{
    int v = (int)(0xC8643210u >> 4 * (n & 7) & 15), sign = -(n >> 3 & 1);
    return (v ^ sign) - sign;
}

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

FRUGL_FN float frugl_ternary_at(const uint8_t *c, const uint16_t *s, ptrdiff_t i)
{
    return (float)((c[i / 4] >> (i % 4 * 2) & 3) - 1) * frugl_f16_load(s[i / FRUGL_TERNARY_BLOCK]);
}

FRUGL_FN float frugl_fp4_at(const uint8_t *c, const uint16_t *s, ptrdiff_t i)
{
    uint8_t b = c[i / FRUGL_QBLOCK * (FRUGL_QBLOCK / 2) + i % (FRUGL_QBLOCK / 2)];
    int q = frugl_fp4_code(i % FRUGL_QBLOCK < FRUGL_QBLOCK / 2 ? b : b >> 4);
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

FRUGL_FN float frugl_ternary_load(const uint8_t *p, ptrdiff_t scales, ptrdiff_t i)
{
    return frugl_ternary_at(p, (const uint16_t *)(p + scales), i);
}

FRUGL_FN float frugl_fp4_load(const uint8_t *p, ptrdiff_t scales, ptrdiff_t i)
{
    return frugl_fp4_at(p, (const uint16_t *)(p + scales), i);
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

/* End of the helpers that kernels call. */
#if !defined(FRUGL_KERNELS_ONLY)
/* Stores the FRUGL_TERNARY_BLOCK values x as the block of element i of the ternary
 * tensor at p, as frugl_q_store does. */
static inline void frugl_ternary_store(const float *x, uint8_t *p, ptrdiff_t scales, ptrdiff_t i)
{
    float top = 0.0f, half;
    uint16_t h;
    int j;
    for (j = 0; j < FRUGL_TERNARY_BLOCK; j++)
        top = fmaxf(top, fabsf(x[j]));
    h = frugl_f16_store(top);
    half = frugl_f16_load(h) / 2.0f;
    memcpy(p + scales + i / FRUGL_TERNARY_BLOCK * 2, &h, 2);
    memset(p + i / 4, 0, FRUGL_TERNARY_BLOCK / 4);
    for (j = 0; j < FRUGL_TERNARY_BLOCK; j++)
        p[(i + j) / 4] |= (uint8_t)((1 + (x[j] > half) - (x[j] < -half)) << j % 4 * 2);
}

/* The bits in bf16 of the scale of a block of fp4 whose largest magnitude is
 * most: the smallest power of two s with 14 * s > most, from 2^-133 to 2^124,
 * or infinity for infinity. */
static inline uint16_t frugl_fp4_scale(float most)
{
    /* Times 2^32 a small number has no exponent of 0. With most from
     * 1.75 * 2^e on the sum carries into the exponent. */
    int small = most < 1.0f, e;
    if (frugl_bits(most) == 0x7F800000u)
        return 0x7F80;
    e = (int)((frugl_bits(small ? most * 4294967296.0f : most) + 0x200000u) >> 23);
    e -= small ? 35 : 3;
    if (e > 0)
        return (uint16_t)((e < 251 ? e : 251) << 7);
    return (uint16_t)(0x80 >> (1 - e < 7 ? 1 - e : 7));
}

/* Stores the FRUGL_QBLOCK values x as the block of element i of the fp4 tensor
 * at p, as frugl_q_store does. */
static inline void frugl_fp4_store(const float *x, uint8_t *p, ptrdiff_t scales, ptrdiff_t i)
{
    float top = 0.0f, s;
    uint8_t q[FRUGL_QBLOCK];
    uint16_t h;
    int j;
    /* A NaN is not larger, also where the compiler takes a NaN for a number in
     * fmaxf. */
    for (j = 0; j < FRUGL_QBLOCK; j++)
        top = fabsf(x[j]) > top ? fabsf(x[j]) : top;
    h = frugl_fp4_scale(top);
    s = frugl_bf16_load(h);
    /* All values round to 0. */
    if (top < 0.5f * s && h != 0x7F80)
        h = 0;
    for (j = 0; j < FRUGL_QBLOCK; j++) {
        float v = fabsf(x[j] / s);
        int n = (v >= 0.5f) + (v >= 1.5f) + (v >= 2.5f) + (v >= 3.5f) + (v >= 5.0f) +
                (v >= 7.0f) + (v >= 10.0f);
        q[j] = (uint8_t)(n && x[j] < 0.0f ? n | 8 : n);
    }
    memcpy(p + scales + i / FRUGL_QBLOCK * 2, &h, 2);
    for (j = 0; j < FRUGL_QBLOCK / 2; j++)
        p[i / 2 + j] = (uint8_t)(q[j] | q[j + FRUGL_QBLOCK / 2] << 4);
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
    /* A scale below 2^-100, whose exponent is 27 with the bias, is 0. */
    h = (h >> 7 & 0xFF) < 27 ? 0 : h;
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
#endif

#if !defined(FRUGL_KERNELS_ONLY)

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

/* Polls before a thread sleeps: a worker waiting for the next job, or the
 * caller waiting for the last block. Kernels often run back to back and
 * waking a sleeping thread takes longer than many of them. */
#define FRUGL_SPIN 20000

/* What a poll does between two looks. On x86 it tells the CPU that the
 * thread waits, which leaves the core to its other thread and makes a
 * poll long enough that FRUGL_PAUSES of them outlast most serial kernels
 * between two jobs of a sampler's step. Without it the workers slept
 * there and each job waited for them to wake. More pauses gained nothing
 * and used up the time of a container with a CPU quota. A pool with more
 * threads than CPUs does not pause: a thread that polls there keeps a CPU
 * from one that has work, so it should sleep soon. */
#if defined(__x86_64__) || defined(__i386__)
#define FRUGL_PAUSE() __builtin_ia32_pause()
#define FRUGL_PAUSES 6000
#else
#define FRUGL_PAUSE() ((void)0)
#define FRUGL_PAUSES FRUGL_SPIN
#endif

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
    int pause;    /* whether a poll pauses: each thread has a CPU */
    int polls;    /* before a thread sleeps */
    int sleeping; /* workers waiting on `wake` */
    int err;      /* the first index error of the job */
    unsigned long long next;
    ptrdiff_t finished; /* blocks finished */
    frugl_rows_fn fn;
    uint8_t *A;
    ptrdiff_t count, blocks;
    pthread_t tid[FRUGL_MAX_THREADS];
} frugl_pool;

/* The CPUs that this process may run on. On Linux `taskset` or a container
 * can leave it fewer than are online. */
static inline long frugl_cpus(void)
{
#if defined(__linux__)
    unsigned long set[1024 / sizeof(unsigned long)] = {0};
    size_t i;
    long n = 0;
    if (syscall(SYS_sched_getaffinity, 0, sizeof set, set) > 0)
        for (i = 0; i < sizeof set / sizeof set[0]; i++)
            n += __builtin_popcountl(set[i]);
    if (n > 0)
        return n;
#endif
#if defined(_WIN32)
    return pthread_num_processors_np();
#else
    return sysconf(_SC_NPROCESSORS_ONLN);
#endif
}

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
    if (n <= 0)
        n = frugl_cpus();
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
        for (spin = 0; spin < p->polls; spin++) {
            job = __atomic_load_n(&p->next, __ATOMIC_ACQUIRE) >> 32;
            if (job != seen)
                break;
            if (p->pause)
                FRUGL_PAUSE();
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

/* Runs fn on [0, count) in up to `each` blocks per thread, or on this thread
 * without a pool or while the pool is busy. */
static inline void frugl_parallel_in(frugl_pool *p, frugl_rows_fn fn, uint8_t *A, ptrdiff_t count,
                                     int each)
{
    unsigned long long job;
    int spin;
    if (!p || pthread_mutex_trylock(&p->busy) != 0) {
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
        p->pause = want <= frugl_cpus();
        p->polls = p->pause ? FRUGL_PAUSES : FRUGL_SPIN;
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
    p->blocks = count < (ptrdiff_t)p->threads * each ? count : (ptrdiff_t)p->threads * each;
    p->err = FRUGL_OK;
    __atomic_store_n(&p->finished, 0, __ATOMIC_RELAXED);
    job = frugl_publish(p, (unsigned long long)p->blocks);
    pthread_mutex_unlock(&p->mu);
    frugl_work(p, job);
    for (spin = 0; spin < p->polls; spin++) {
        if (__atomic_load_n(&p->finished, __ATOMIC_ACQUIRE) == p->blocks)
            break;
        if (p->pause)
            FRUGL_PAUSE();
    }
    if (spin == p->polls) {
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

#elif defined(FRUGL_CALLER_THREADS)

/* The threads of the program that loaded the step. Two pools would take the
 * cores from each other. `team` is the GOMP_parallel of its OpenMP library,
 * which runs fn(data) on each of `threads` threads. */
typedef void frugl_team(void (*fn)(void *), void *data, unsigned threads, unsigned flags);

typedef struct {
    frugl_team *team;
    int threads;
} frugl_pool;

typedef struct {
    frugl_rows_fn fn;
    uint8_t *A;
    ptrdiff_t count, blocks;
    ptrdiff_t next; /* the first block that no thread has taken */
    int err;        /* the first index error */
} frugl_team_job;

static inline void frugl_team_work(void *arg)
{
    frugl_team_job *j = (frugl_team_job *)arg;
    for (;;) {
        ptrdiff_t i = __atomic_fetch_add(&j->next, 1, __ATOMIC_RELAXED);
        int status = FRUGL_OK;
        if (i >= j->blocks)
            return;
        j->fn(j->A, j->count * i / j->blocks, j->count * (i + 1) / j->blocks, &status);
        if (status != FRUGL_OK)
            __atomic_store_n(&j->err, status, __ATOMIC_RELAXED);
    }
}

static inline void frugl_parallel_in(frugl_pool *p, frugl_rows_fn fn, uint8_t *A, ptrdiff_t count,
                                     int each)
{
    ptrdiff_t blocks = p ? (ptrdiff_t)p->threads * each : 0;
    frugl_team_job j = {fn, A, count, count < blocks ? count : blocks, 0, FRUGL_OK};
    if (!p || p->threads < 2 || count < 2) {
        fn(A, 0, count, (int *)A);
        return;
    }
    p->team(frugl_team_work, &j, (unsigned)p->threads, 0);
    if (j.err != FRUGL_OK)
        *(int *)A = j.err;
}

static inline int frugl_pool_threads(frugl_pool *p)
{
    return p->threads > 0 ? p->threads : 1;
}

/* Defines the pool and <pool>_use, which says whose threads and how many. */
#define FRUGL_POOL(name)                                                                     \
    FRUGL_HIDDEN frugl_pool name;                                                            \
    void name##_use(frugl_team *team, int threads)                                           \
    {                                                                                        \
        name.team = team;                                                                    \
        name.threads = team ? threads : 1;                                                   \
    }

#else

typedef int frugl_pool;

#define FRUGL_POOL(name) FRUGL_HIDDEN frugl_pool name;

static inline int frugl_pool_threads(frugl_pool *p)
{
    (void)p;
    return 1;
}

static inline void frugl_parallel_in(frugl_pool *p, frugl_rows_fn fn, uint8_t *A, ptrdiff_t count,
                                     int each)
{
    (void)each;
    (void)p;
    fn(A, 0, count, (int *)A);
}

#endif

/* Blocks of rows per thread. More blocks than threads keep every thread
 * busy when some run slower, such as on efficiency cores or when other
 * programs take a core. */
#define FRUGL_BLOCKS_PER_THREAD 4

static inline void frugl_parallel(frugl_pool *p, frugl_rows_fn fn, uint8_t *A, ptrdiff_t count)
{
    frugl_parallel_in(p, fn, A, count, FRUGL_BLOCKS_PER_THREAD);
}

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
    return sqrt(-2.0 * frugl_log(u)) * frugl_sin(2.0 * 3.141592653589793 * v, 1);
}

/* A GEMM of few rows of C with a transposed f32 B has dot products of its
 * own only with a CBLAS library other than Accelerate. */
#if !(defined(FRUGL_GEMM_CBLAS) && defined(FRUGL_GEMM_BLAS))
#define frugl_sgemm_few frugl_sgemm
#define frugl_sgemm_few_split frugl_sgemm_split
#endif

/* What brings the matrices of tables that lie on the disk into the memory,
 * which has room for some. It lies in the arena, where the caller set it.
 * `need` asks for the matrices ids[0..n) of `table`, counted from matrix
 * `first`, and writes the place of matrix i to slot[i] and to `turn` the order
 * of ids to take them in: those that are there come first. They stay until
 * the next call. `wait` returns once the matrix in a place is there, or not 0
 * if the disk did not give it. Several threads may wait at once. */
typedef struct {
    void *on;
    void (*need)(void *on, int table, int first, int n, const int *ids, int *slot, int *turn);
    int (*wait)(void *on, int table, int slot);
} frugl_keep;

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
FRUGL_HIDDEN void frugl_sgemm_q(int q, int ta, int tb, int m, int n, int k, float alpha,
                                const float *a, int lda, const uint8_t *b, const uint16_t *s,
                                int ldb, float beta, float *c, int ldc);
FRUGL_HIDDEN void frugl_sgemm_q_split(frugl_pool *pool, int q, int ta, int tb, int m, int n,
                                      int k, float alpha, const float *a, int lda,
                                      const uint8_t *b, const uint16_t *s, int ldb, float beta,
                                      float *c, int ldc);
FRUGL_HIDDEN void frugl_sgemm_picked(frugl_pool *pool, int *status, const frugl_keep *keep,
                                     int table, int first, const int32_t *ix,
                                     ptrdiff_t next_ix, ptrdiff_t bound, ptrdiff_t batch,
                                     int kind, int ta, int tb, int m, int n, int k, float alpha,
                                     const float *a, ptrdiff_t next_a, int lda, const void *b,
                                     const uint16_t *s, ptrdiff_t next_b, int ldb, float beta,
                                     float *c, ptrdiff_t next_c, int ldc);
#else
/* The GEMMs that kernels call are functions of each file that includes
 * this header, or with FRUGL_GEMM_DEFINE those of the whole program, which
 * a library of it does not export. */
#if defined(FRUGL_GEMM_DEFINE)
#define FRUGL_GEMM_FN FRUGL_HIDDEN
#else
#define FRUGL_GEMM_FN static inline
#endif

/* Eight floats in an AVX2 register, for the dot products of a few rows.
 * GCC 13 keeps the partial sums of their plain loops in memory. With this
 * type they stay in registers, with the same products and sums in the
 * same order, so the bits are the same. It needs no header. */
#if defined(__AVX2__) && !defined(__CUDACC__) && (defined(__clang__) || __GNUC__ >= 9)
#define FRUGL_F8
typedef float frugl_f8 __attribute__((vector_size(32)));

static inline frugl_f8 frugl_f8_zero(void)
{
    frugl_f8 v = {0.0f};
    return v;
}

static inline frugl_f8 frugl_f8_load(const float *p)
{
    frugl_f8 v;
    memcpy(&v, p, sizeof v);
    return v;
}

static inline void frugl_f8_store(float *p, frugl_f8 v)
{
    memcpy(p, &v, sizeof v);
}
#endif

/* Portable GEMM: C = alpha * op(A) * op(B) + beta * C, row-major.
 *
 * For every FRUGL_COLS columns of C and FRUGL_KC values of k, op(B) is packed
 * once in panels of FRUGL_NR columns, which all threads of a pool read. Then
 * the pool splits C into tiles of up to FRUGL_MC x FRUGL_NC. Each thread packs
 * the rows of alpha * op(A) of its tiles in panels of FRUGL_MR rows, so the
 * micro-kernel reads both contiguously and keeps a FRUGL_MR x FRUGL_NR block
 * of C in registers: 24 with AVX-512 and 12 with AVX, SSE2 or NEON. Tiles
 * are small so that a thread on a slow core holds up the others less.
 *
 * Each element of C is accumulated in increasing k from 0 (or from
 * beta * C), one multiply and one add per k, so with alpha = 1 and beta = 0
 * the result equals a naive sequential dot product. It does not depend on
 * the tiles or the thread count. Next to a CBLAS library, where only frozen
 * weights come here, the multiply and the add are one FMA.
 *
 * A build for another processor may define FRUGL_MR to keep fewer rows of C
 * in registers, and FRUGL_GEMM_KERNEL as a function that adds the products
 * itself, such as with an instruction that C has no name for. */
#if defined(__GNUC__) && defined(__x86_64__) && defined(__linux__) && !defined(__CUDACC__) &&    \
    !defined(FRUGL_GEMM_KERNEL)
/* The micro-kernel names its vectors. GCC makes vectors of plain loops only
 * from -O3 on. Other targets keep those loops until this is timed there. */
#define FRUGL_GEMM_VECTORS 1
#include <xmmintrin.h>
#endif
#if defined(FRUGL_MR) || !defined(FRUGL_GEMM_VECTORS) || !defined(__AVX__)
#define FRUGL_NR 8
#elif defined(__AVX512F__)
#define FRUGL_MR 12
#define FRUGL_NR 32
#else
#define FRUGL_NR 16
#endif
#if !defined(FRUGL_MR)
#define FRUGL_MR 6
#endif
#if defined(FRUGL_GEMM_CBLAS) && defined(FRUGL_GEMM_BLAS) && defined(FRUGL_GEMM_VECTORS)
/* Next to a library this GEMM only multiplies frozen bf16 and quantized weights,
 * as in a LoRA step. Longer blocks pack B fewer times and let the threads
 * wait for each other less often. */
#define FRUGL_KC 512
#define FRUGL_MC ((48 + FRUGL_MR - 1) / FRUGL_MR * FRUGL_MR)
#define FRUGL_COLS 2048
#else
#define FRUGL_KC 256
#if defined(FRUGL_GEMM_VECTORS)
#define FRUGL_MC ((36 + FRUGL_MR - 1) / FRUGL_MR * FRUGL_MR)
#else
#define FRUGL_MC ((60 + FRUGL_MR - 1) / FRUGL_MR * FRUGL_MR)
#endif
#define FRUGL_COLS 1024
#endif
#define FRUGL_NC 256
#define FRUGL_TILES_PER_THREAD 16

typedef struct {
    int status; /* first, where frugl_parallel reports errors: never set */
    int ta, tb, m, n, k, lda, ldb, ldc;
    float alpha, beta;
    const float *a, *b;
    const uint16_t *bh; /* B in bf16, read instead of b if set */
    const uint8_t *bq;  /* the codes of a quantized B, read instead of b if set */
    const uint16_t *bs; /* the scales of bq */
    int bits;           /* of a code: 8 for q8, 4 for q4 and fp4 and 2 for ternary */
    int fp;             /* whether the 4 bits are those of fp4 */
    float *c;
    /* Tiles in a column of tiles, or row blocks for a library, or the first
     * row of a run of rows of B. */
    ptrdiff_t tiles_m;
    /* What the portable GEMM works on: columns [j0, j0 + nc) of C with values
     * [k0, k0 + kc) of k, whose part of op(B) is packed at bp. */
    int j0, nc, k0, kc;
    float *bp;
    float *ap; /* room for a block of op(A), or NULL if each thread takes its own */
} frugl_gemm;

/* Takes the quantized B whose codes are b and scales s, in q8 (q = 0), q4 (q = 1),
 * ternary (q = 2) or fp4 (q = 3). */
static inline void frugl_gemm_quantized(frugl_gemm *g, int q, const uint8_t *b, const uint16_t *s)
{
    g->bq = b, g->bs = s, g->fp = q == 3, g->bits = g->fp ? 4 : 8 >> q;
}

/* The scale of element i of a quantized B. */
static inline float frugl_gemm_scale(const frugl_gemm *g, ptrdiff_t i)
{
    return g->bits == 2 ? frugl_f16_load(g->bs[i / FRUGL_TERNARY_BLOCK])
                        : frugl_bf16_load(g->bs[i / FRUGL_QBLOCK]);
}

/* Element i of B, which widens if B is stored in less than f32. */
static inline float frugl_gemm_b(const frugl_gemm *g, ptrdiff_t i)
{
    if (g->bq)
        return g->fp          ? frugl_fp4_at(g->bq, g->bs, i)
               : g->bits == 2 ? frugl_ternary_at(g->bq, g->bs, i)
               : g->bits == 4 ? frugl_q4_at(g->bq, g->bs, i)
                              : frugl_q8_at(g->bq, g->bs, i);
    return g->bh ? frugl_bf16_load(g->bh[i]) : g->b[i];
}

/* The rows of a panel that holds mr rows of C: with few of them a smaller
 * micro-kernel does less. */
static inline int frugl_gemm_height(int mr)
{
#if defined(FRUGL_GEMM_VECTORS)
    int h = 1;
    while (h < mr)
        h = h < 8 ? 2 * h : FRUGL_MR;
    return h < FRUGL_MR ? h : FRUGL_MR;
#else
    (void)mr;
    return FRUGL_MR;
#endif
}

/* Copies n floats, a row of a small block, in pieces of fixed sizes, which
 * need no call. */
static inline void frugl_gemm_copy(float *to, const float *from, int n)
{
    for (; n >= 16; n -= 16, to += 16, from += 16)
        memcpy(to, from, 16 * sizeof(float));
    if (n & 8)
        memcpy(to, from, 8 * sizeof(float)), to += 8, from += 8;
    if (n & 4)
        memcpy(to, from, 4 * sizeof(float)), to += 4, from += 4;
    if (n & 2)
        memcpy(to, from, 2 * sizeof(float)), to += 2, from += 2;
    if (n & 1)
        *to = *from;
}

/* Writes `rows` rows of n floats at `from`, which are ld apart, as the first
 * columns of a panel of `width` columns. */
static inline void frugl_gemm_turn(const float *from, ptrdiff_t ld, int rows, int n, int width,
                                   float *panel)
{
    int l = 0, r;
#if defined(FRUGL_GEMM_VECTORS)
    for (; l + 4 <= n && rows >= 4; l += 4) {
        for (r = 0; r + 4 <= rows; r += 4) {
            const float *s = from + r * ld + l;
            float *to = panel + (ptrdiff_t)l * width + r;
            __m128 a = _mm_loadu_ps(s), b = _mm_loadu_ps(s + ld);
            __m128 c = _mm_loadu_ps(s + 2 * ld), d = _mm_loadu_ps(s + 3 * ld);
            _MM_TRANSPOSE4_PS(a, b, c, d);
            _mm_storeu_ps(to, a);
            _mm_storeu_ps(to + width, b);
            _mm_storeu_ps(to + 2 * width, c);
            _mm_storeu_ps(to + 3 * width, d);
        }
        for (; r < rows; r++) {
            const float *s = from + r * ld + l;
            float *to = panel + (ptrdiff_t)l * width + r;
            to[0] = s[0], to[width] = s[1], to[2 * width] = s[2], to[3 * width] = s[3];
        }
    }
    for (; l < n; l++)
        for (r = 0; r < rows; r++)
            panel[(ptrdiff_t)l * width + r] = from[r * ld + l];
#else
    /* A whole panel: clang unrolls these loops because their length is fixed. */
    if (rows == FRUGL_NR)
        for (; l < n; l++)
            for (r = 0; r < FRUGL_NR; r++)
                panel[(ptrdiff_t)l * width + r] = from[r * ld + l];
    else if (rows == FRUGL_MR)
        for (; l < n; l++)
            for (r = 0; r < FRUGL_MR; r++)
                panel[(ptrdiff_t)l * width + r] = from[r * ld + l];
    else
        for (r = 0; r < rows; r++)
            for (l = 0; l < n; l++)
                panel[(ptrdiff_t)l * width + r] = from[r * ld + l];
#endif
}

/* Packs rows [i0, i0 + mc) and k values [k0, k0 + kc) of alpha * op(A) in
 * panels of FRUGL_MR rows. The last one has the rows of frugl_gemm_height and
 * is padded with zeros. */
static inline void frugl_pack_a(const frugl_gemm *g, int i0, int mc, int k0, int kc, float *ap)
{
    int ir, l;
    for (ir = 0; ir < mc; ir += FRUGL_MR, ap += (ptrdiff_t)FRUGL_MR * kc) {
        int mr = mc - ir < FRUGL_MR ? mc - ir : FRUGL_MR, h = frugl_gemm_height(mr);
        const float *s = g->ta ? g->a + (ptrdiff_t)k0 * g->lda + i0 + ir
                               : g->a + (ptrdiff_t)(i0 + ir) * g->lda + k0;
        if (mr < h)
            memset(ap, 0, sizeof(float) * (size_t)h * (size_t)kc);
        if (g->ta && mr == FRUGL_MR)
            /* A panel of a transposed A is already in the order of its rows. */
            for (l = 0; l < kc; l++)
                memcpy(ap + l * FRUGL_MR, s + (ptrdiff_t)l * g->lda, sizeof(float) * FRUGL_MR);
        else if (g->ta)
            for (l = 0; l < kc; l++)
                frugl_gemm_copy(ap + l * h, s + (ptrdiff_t)l * g->lda, mr);
        else
            frugl_gemm_turn(s, g->lda, mr, kc, h, ap);
        if (g->alpha != 1.0f)
            for (l = 0; l < h * kc; l++)
                ap[l] = g->alpha * ap[l];
    }
}

#if defined(FRUGL_F8)
/* Eight ints in an AVX2 register, for the codes of a quantized B. */
typedef int32_t frugl_i8 __attribute__((vector_size(32)));

/* Eight bytes as signed ints. */
static inline frugl_i8 frugl_i8_bytes(const uint8_t *q)
{
#if defined(__clang__)
    typedef int8_t codes __attribute__((vector_size(8)));
    codes c;
    memcpy(&c, q, sizeof c);
    return __builtin_convertvector(c, frugl_i8);
#else
    /* GCC 13 compiles that to a shift for each code. This is one
     * instruction, which the function of immintrin.h stands for too. */
    typedef char codes __attribute__((vector_size(16)));
    typedef long long halves __attribute__((vector_size(16)));
    long long low;
    memcpy(&low, q, sizeof low);
    halves c = {low, 0};
    return (frugl_i8)__builtin_ia32_pmovsxbd256((codes)c);
#endif
}

/* Eight ternary codes from two bytes. */
static inline frugl_i8 frugl_i8_ternary(const uint8_t *q)
{
    int32_t w = q[0] | q[1] << 8;
    frugl_i8 all = {w, w, w, w, w, w, w, w}, by = {0, 2, 4, 6, 8, 10, 12, 14};
    return (all >> by & 3) - 1;
}

/* frugl_fp4_code of each of c. */
static inline frugl_i8 frugl_i8_fp4(frugl_i8 c)
{
    typedef uint32_t words __attribute__((vector_size(32)));
    const uint32_t m = 0xC8643210u;
    const words all = {m, m, m, m, m, m, m, m};
    frugl_i8 v = (frugl_i8)(all >> (words)((c & 7) * 4) & 15), sign = -(c >> 3 & 1);
    return (v ^ sign) - sign;
}

/* The FRUGL_QBLOCK codes at q of the quantized B of g, in the order that
 * frugl_q_dot adds their products in. */
static inline void frugl_i8_codes(const frugl_gemm *g, const uint8_t *q, frugl_i8 *c)
{
    int bits = g->bits;
    if (bits == 2) {
        c[0] = frugl_i8_ternary(q), c[1] = frugl_i8_ternary(q + 2);
        c[2] = frugl_i8_ternary(q + 4), c[3] = frugl_i8_ternary(q + 6);
        return;
    }
    c[0] = frugl_i8_bytes(q), c[1] = frugl_i8_bytes(q + 8);
    if (g->fp) {
        c[2] = frugl_i8_fp4(c[0] >> 4), c[3] = frugl_i8_fp4(c[1] >> 4);
        c[0] = frugl_i8_fp4(c[0]), c[1] = frugl_i8_fp4(c[1]);
    } else if (bits == 4) {
        c[2] = (c[0] >> 4 & 15) - 8, c[3] = (c[1] >> 4 & 15) - 8;
        c[0] = (c[0] & 15) - 8, c[1] = (c[1] & 15) - 8;
    } else {
        c[2] = frugl_i8_bytes(q + 16), c[3] = frugl_i8_bytes(q + 24);
    }
}
#endif

#if defined(FRUGL_GEMM_VECTORS)
/* Writes the n values of B from i on as floats. The loops of bf16 values and
 * of FRUGL_QBLOCK codes have a fixed length, so compilers make vectors of
 * them. */
static inline void frugl_gemm_widen(const frugl_gemm *g, ptrdiff_t i, int n, float *to)
{
    int l = 0, r;
    if (g->bh)
        for (; l + 16 <= n; l += 16)
            for (r = 0; r < 16; r++)
                to[l + r] = frugl_bf16_load(g->bh[i + l + r]);
    else if (g->bq && i % FRUGL_QBLOCK == 0)
        for (; l + FRUGL_QBLOCK <= n; l += FRUGL_QBLOCK) {
            enum { H = FRUGL_QBLOCK / 2 };
            float scale = frugl_gemm_scale(g, i + l);
#if defined(FRUGL_F8) && FRUGL_QBLOCK == 32
            /* GCC 13 runs the loops below at a quarter of this speed. */
            frugl_i8 c[4];
            frugl_i8_codes(g, g->bq + (i + l) * g->bits / 8, c);
            for (r = 0; r < 4; r++)
                frugl_f8_store(to + l + 8 * r, __builtin_convertvector(c[r], frugl_f8) * scale);
#else
            int32_t c[FRUGL_QBLOCK];
            if (g->fp) {
                const uint8_t *q = g->bq + (i + l) / 2;
                for (r = 0; r < H; r++) {
                    c[r] = frugl_fp4_code(q[r]);
                    c[r + H] = frugl_fp4_code(q[r] >> 4);
                }
            } else if (g->bits == 2) {
                const uint8_t *q = g->bq + (i + l) / 4;
                for (r = 0; r < FRUGL_QBLOCK; r++)
                    c[r] = (q[r / 4] >> r % 4 * 2 & 3) - 1;
            } else if (g->bits == 4) {
                const uint8_t *q = g->bq + (i + l) / 2;
                for (r = 0; r < H; r++) {
                    c[r] = (q[r] & 15) - 8;
                    c[r + H] = (q[r] >> 4) - 8;
                }
            } else {
                const int8_t *q = (const int8_t *)g->bq + i + l;
                for (r = 0; r < FRUGL_QBLOCK; r++)
                    c[r] = q[r];
            }
            for (r = 0; r < FRUGL_QBLOCK; r++)
                to[l + r] = (float)c[r] * scale;
#endif
        }
    for (; l < n; l++)
        to[l] = frugl_gemm_b(g, i + l);
}
#endif

/* Packs columns [j0, j0 + nc) and k values [k0, k0 + kc) of op(B) in
 * panels of FRUGL_NR columns, padded with zeros. */
static inline void frugl_pack_b(const frugl_gemm *g, int j0, int nc, int k0, int kc, float *bp)
{
    int jr, jj, l;
#if defined(FRUGL_GEMM_VECTORS)
    if (!g->tb && !g->b) {
        /* The rows of B widen FRUGL_QBLOCK codes at a time, which
         * frugl_gemm_widen takes at once. A panel can be narrower. */
        for (jj = 0; jj < nc; jj += FRUGL_QBLOCK)
            for (l = 0; l < kc; l++) {
                float w[FRUGL_QBLOCK];
                int n = nc - jj < FRUGL_QBLOCK ? nc - jj : FRUGL_QBLOCK;
                if (n < FRUGL_QBLOCK)
                    memset(w, 0, sizeof w);
                frugl_gemm_widen(g, (ptrdiff_t)(k0 + l) * g->ldb + j0 + jj, n, w);
                for (jr = 0; jr < n; jr += FRUGL_NR)
                    memcpy(bp + (ptrdiff_t)(jj + jr) * kc + l * FRUGL_NR, w + jr,
                           sizeof(float) * FRUGL_NR);
            }
        return;
    }
#endif
    for (jr = 0; jr < nc; jr += FRUGL_NR, bp += (ptrdiff_t)FRUGL_NR * kc) {
        int nr = nc - jr < FRUGL_NR ? nc - jr : FRUGL_NR;
        ptrdiff_t at = g->tb ? (ptrdiff_t)(j0 + jr) * g->ldb + k0
                             : (ptrdiff_t)k0 * g->ldb + j0 + jr;
        if (nr < FRUGL_NR)
            memset(bp, 0, sizeof(float) * FRUGL_NR * (size_t)kc);
        if (!g->tb && nr == FRUGL_NR && g->b)
            for (l = 0; l < kc; l++)
                memcpy(bp + l * FRUGL_NR, g->b + at + (ptrdiff_t)l * g->ldb,
                       sizeof(float) * FRUGL_NR);
        else if (!g->tb && g->b)
            for (l = 0; l < kc; l++)
                frugl_gemm_copy(bp + l * FRUGL_NR, g->b + at + (ptrdiff_t)l * g->ldb, nr);
        else if (g->b)
            frugl_gemm_turn(g->b + at, g->ldb, nr, kc, FRUGL_NR, bp);
#if defined(FRUGL_GEMM_VECTORS)
        else
            /* FRUGL_QBLOCK codes, which frugl_gemm_widen takes at once. */
            for (l = 0; l < kc; l += FRUGL_QBLOCK) {
                float w[FRUGL_NR * FRUGL_QBLOCK];
                int n = kc - l < FRUGL_QBLOCK ? kc - l : FRUGL_QBLOCK;
                for (jj = 0; jj < nr; jj++)
                    frugl_gemm_widen(g, at + (ptrdiff_t)jj * g->ldb + l, n, w + jj * FRUGL_QBLOCK);
                frugl_gemm_turn(w, FRUGL_QBLOCK, nr, n, FRUGL_NR, bp + l * FRUGL_NR);
            }
#else
        else if (nr == FRUGL_NR)
            /* A fixed length again, as in frugl_gemm_turn. */
            for (l = 0; l < kc; l++)
                for (jj = 0; jj < FRUGL_NR; jj++)
                    bp[l * FRUGL_NR + jj] = frugl_gemm_b(g, g->tb ? at + (ptrdiff_t)jj * g->ldb + l
                                                                 : at + (ptrdiff_t)l * g->ldb + jj);
        else
            for (l = 0; l < kc; l++)
                for (jj = 0; jj < nr; jj++)
                    bp[l * FRUGL_NR + jj] = frugl_gemm_b(g, g->tb ? at + (ptrdiff_t)jj * g->ldb + l
                                                                 : at + (ptrdiff_t)l * g->ldb + jj);
#endif
    }
}

#if defined(FRUGL_GEMM_VECTORS)
#if defined(__AVX512F__) && FRUGL_NR == 32
#define FRUGL_GEMM_WIDTH 16
#elif defined(__AVX__)
#define FRUGL_GEMM_WIDTH 8
#else
#define FRUGL_GEMM_WIDTH 4
#endif
typedef float frugl_gemm_vec __attribute__((vector_size(FRUGL_GEMM_WIDTH * sizeof(float))));

#if defined(__FMA__) && defined(FRUGL_F8) && FRUGL_GEMM_WIDTH >= 8
/* a * b + c, rounded once, for products whose last bits are free, as they are
 * with a library. The builtins need no header. */
#define FRUGL_FMA
static inline __attribute__((always_inline)) frugl_gemm_vec
frugl_gemm_fma(frugl_gemm_vec a, frugl_gemm_vec b, frugl_gemm_vec c)
{
#if defined(__clang__) && __clang_major__ >= 17
    return __builtin_elementwise_fma(a, b, c);
#elif FRUGL_GEMM_WIDTH == 16
    return __builtin_ia32_vfmaddps512_mask(a, b, c, (unsigned short)-1, 4);
#else
    return __builtin_ia32_vfmaddps256(a, b, c);
#endif
}
#endif

/* Adds the products of a panel of h rows to the rows of acc. Inlined with a
 * constant h, it keeps them in registers. Clang splits vectors of 512 bits
 * for some processors unless a function asks for them. */
#if defined(__clang__)
__attribute__((__min_vector_width__(8 * FRUGL_GEMM_WIDTH * sizeof(float))))
#endif
static inline __attribute__((always_inline)) void
frugl_gemm_sum(int h, int kc, const float *ap, const float *bp, float (*acc)[FRUGL_NR])
{
    enum { W = FRUGL_GEMM_WIDTH, V = FRUGL_NR / W };
    frugl_gemm_vec sum[FRUGL_MR][V], b[V];
    int l, r, v;
    FRUGL_UNROLL for (r = 0; r < h; r++)
        FRUGL_UNROLL for (v = 0; v < V; v++)
            memcpy(&sum[r][v], &acc[r][v * W], sizeof sum[r][v]);
    for (l = 0; l < kc; l++, ap += h, bp += FRUGL_NR) {
        FRUGL_UNROLL for (v = 0; v < V; v++)
            memcpy(&b[v], bp + v * W, sizeof b[v]);
        FRUGL_UNROLL for (r = 0; r < h; r++)
            FRUGL_UNROLL for (v = 0; v < V; v++)
#if defined(FRUGL_GEMM_CBLAS) && defined(FRUGL_GEMM_BLAS) && defined(FRUGL_FMA)
                sum[r][v] = frugl_gemm_fma(ap[r] - (frugl_gemm_vec){0.0f}, b[v], sum[r][v]);
#else
                sum[r][v] = sum[r][v] + ap[r] * b[v];
#endif
    }
    FRUGL_UNROLL for (r = 0; r < h; r++)
        FRUGL_UNROLL for (v = 0; v < V; v++)
            memcpy(&acc[r][v * W], &sum[r][v], sizeof sum[r][v]);
}
#endif

/* Adds the products of a packed panel of h rows and one of FRUGL_NR columns. */
static inline void frugl_gemm_kernel(int h, int kc, const float *ap, const float *bp,
                                     float (*acc)[FRUGL_NR])
{
#if defined(FRUGL_GEMM_KERNEL)
    (void)h;
    FRUGL_GEMM_KERNEL(kc, ap, bp, acc);
#elif defined(FRUGL_GEMM_VECTORS)
    if (h == FRUGL_MR)
        frugl_gemm_sum(FRUGL_MR, kc, ap, bp, acc);
#if FRUGL_MR > 8
    else if (h == 8)
        frugl_gemm_sum(8, kc, ap, bp, acc);
#endif
#if FRUGL_MR > 4
    else if (h == 4)
        frugl_gemm_sum(4, kc, ap, bp, acc);
#endif
#if FRUGL_MR > 2
    else if (h == 2)
        frugl_gemm_sum(2, kc, ap, bp, acc);
#endif
    else
        frugl_gemm_sum(1, kc, ap, bp, acc);
#else
    int l, r, jj;
    (void)h;
    for (l = 0; l < kc; l++, ap += FRUGL_MR, bp += FRUGL_NR)
        FRUGL_UNROLL for (r = 0; r < FRUGL_MR; r++)
            FRUGL_UNROLL for (jj = 0; jj < FRUGL_NR; jj++)
                acc[r][jj] = acc[r][jj] + ap[r] * bp[jj];
#endif
}

/* Adds packed panels ap and bp over kc values of k to the mr x nr block of
 * C at c. The first pass starts from 0, or from beta * C. Most blocks are
 * whole and start from 0 or from C, so those copy rows and test nothing for
 * each element. */
static inline void frugl_gemm_block(const frugl_gemm *g, int first, int kc, const float *ap,
                                    const float *bp, float *c, int mr, int nr)
{
    float acc[FRUGL_MR][FRUGL_NR];
    int r, jj, h = frugl_gemm_height(mr), whole = nr == FRUGL_NR;
    if ((first && g->beta == 0.0f) || mr < h || !whole)
        for (r = 0; r < h; r++)
            memset(acc[r], 0, sizeof acc[r]);
    if (!first || g->beta != 0.0f) {
        for (r = 0; r < mr; r++) {
            const float *from = c + (ptrdiff_t)r * g->ldc;
            if (first)
                for (jj = 0; jj < nr; jj++)
                    acc[r][jj] = g->beta * from[jj];
            else if (whole)
                memcpy(acc[r], from, sizeof acc[r]);
            else
                frugl_gemm_copy(acc[r], from, nr);
        }
    }
    frugl_gemm_kernel(h, kc, ap, bp, acc);
    for (r = 0; r < mr; r++)
        if (whole)
            memcpy(c + (ptrdiff_t)r * g->ldc, acc[r], sizeof acc[r]);
        else
            frugl_gemm_copy(c + (ptrdiff_t)r * g->ldc, acc[r], nr);
}

/* Packs panels [lo, hi) of g's part of op(B). */
static inline void frugl_gemm_pack(uint8_t *args, ptrdiff_t lo, ptrdiff_t hi, int *status)
{
    const frugl_gemm *g = (const frugl_gemm *)args;
    int j = (int)lo * FRUGL_NR, end = hi * FRUGL_NR < g->nc ? (int)hi * FRUGL_NR : g->nc;
    (void)status;
    frugl_pack_b(g, g->j0 + j, end - j, g->k0, g->kc, g->bp + (ptrdiff_t)j * g->kc);
}

/* Memory for `floats` floats that starts at a cache line, or NULL. *base is
 * what to free. */
static inline float *frugl_gemm_room(ptrdiff_t floats, void **base)
{
    *base = malloc(sizeof(float) * (size_t)floats + 64);
    return *base ? (float *)(((uintptr_t)*base + 63) / 64 * 64) : NULL;
}

/* The floats of a packed block of op(A) for kc values of k. */
static inline ptrdiff_t frugl_gemm_floats(const frugl_gemm *g, int kc)
{
    ptrdiff_t rows = ((ptrdiff_t)g->m + FRUGL_MR - 1) / FRUGL_MR * FRUGL_MR;
    return (rows < FRUGL_MC ? rows : FRUGL_MC) * kc;
}

/* Computes tiles [lo, hi) of g's part of the sums, numbered along each row of
 * tiles. Tiles in the same row share each packed block of op(A). */
static inline void frugl_gemm_tiles(uint8_t *args, ptrdiff_t lo, ptrdiff_t hi, int *status)
{
    const frugl_gemm *g = (const frugl_gemm *)args;
    ptrdiff_t tiles_n = (g->nc + FRUGL_NC - 1) / FRUGL_NC;
    ptrdiff_t panels = ((ptrdiff_t)g->m + FRUGL_MR - 1) / FRUGL_MR, t, end;
    float few[FRUGL_MR * FRUGL_KC];
    void *base = NULL;
    float *ap = g->ap ? g->ap : frugl_gemm_room(frugl_gemm_floats(g, g->kc), &base);
    /* Without memory for a block of op(A) it packs one panel at a time. */
    int step = ap ? FRUGL_MC : FRUGL_MR;
    (void)status;
    if (!ap)
        ap = few;
    for (t = lo; t < hi; t = end) {
        ptrdiff_t row = t / tiles_n;
        int i = (int)(panels * row / g->tiles_m) * FRUGL_MR;
        ptrdiff_t rows = panels * (row + 1) / g->tiles_m * FRUGL_MR;
        int i1 = rows < g->m ? (int)rows : g->m;
        int j = (int)(t - row * tiles_n) * FRUGL_NC, j1;
        end = (row + 1) * tiles_n < hi ? (row + 1) * tiles_n : hi;
        j1 = (int)(end - row * tiles_n) * FRUGL_NC;
        j1 = j1 < g->nc ? j1 : g->nc;
        for (; i < i1; i += step) {
            int mc = i1 - i < step ? i1 - i : step, ir, jr;
            frugl_pack_a(g, i, mc, g->k0, g->kc, ap);
            for (jr = j; jr < j1; jr += FRUGL_NR)
                for (ir = 0; ir < mc; ir += FRUGL_MR)
                    frugl_gemm_block(g, g->k0 == 0, g->kc, ap + (ptrdiff_t)ir * g->kc,
                                     g->bp + (ptrdiff_t)jr * g->kc,
                                     g->c + (ptrdiff_t)(i + ir) * g->ldc + g->j0 + jr,
                                     mc - ir < FRUGL_MR ? mc - ir : FRUGL_MR,
                                     j1 - jr < FRUGL_NR ? j1 - jr : FRUGL_NR);
        }
    }
    free(base);
}

/* Runs `count` items of `fn` on the pool in up to `each` blocks per thread, or on
 * this thread without a pool. */
static inline void frugl_gemm_each(frugl_pool *pool, frugl_rows_fn fn, frugl_gemm *g,
                                   ptrdiff_t count, int each)
{
    if (pool && count > 1)
        frugl_parallel_in(pool, fn, (uint8_t *)g, count, each);
    else
        fn((uint8_t *)g, 0, count, &g->status);
}

/* Computes columns [from, to) of C with the portable GEMM g, split over the
 * threads of the pool if there is one. */
static inline void frugl_gemm_cols(frugl_pool *pool, frugl_gemm *g, int from, int to)
{
    ptrdiff_t at, tiles_n, threads;
    ptrdiff_t panels = ((ptrdiff_t)g->m + FRUGL_MR - 1) / FRUGL_MR;
    float few[FRUGL_NR * FRUGL_KC];
    void *base;
    int kp = g->k < FRUGL_KC ? g->k : FRUGL_KC;
    int cols = to - from < FRUGL_COLS ? (to - from + FRUGL_NR - 1) / FRUGL_NR * FRUGL_NR
                                      : FRUGL_COLS;
    /* One thread asks for one block of memory, which is all that a web page has. */
    g->bp = frugl_gemm_room((ptrdiff_t)cols * kp + (pool ? 0 : frugl_gemm_floats(g, kp)), &base);
    g->ap = g->bp && !pool ? g->bp + (ptrdiff_t)cols * kp : NULL;
    if (!g->bp)
        /* Without memory for a block of op(B) it packs one panel at a time. */
        g->bp = few, cols = FRUGL_NR;
    threads = pool ? frugl_pool_threads(pool) : 1;
    for (at = from; at < to; at += cols) {
        g->j0 = (int)at, g->nc = to - g->j0 < cols ? to - g->j0 : cols;
        tiles_n = (g->nc + FRUGL_NC - 1) / FRUGL_NC;
        g->tiles_m = ((ptrdiff_t)g->m + FRUGL_MC - 1) / FRUGL_MC;
        /* As much work for each thread, if there are enough rows. */
        if (g->tiles_m * tiles_n % threads != 0)
            g->tiles_m = (g->tiles_m + threads - 1) / threads * threads;
        if (g->tiles_m > panels)
            g->tiles_m = panels;
        g->k0 = 0;
        do {
            g->kc = g->k - g->k0 < FRUGL_KC ? g->k - g->k0 : FRUGL_KC;
            frugl_gemm_each(pool, frugl_gemm_pack, g, (g->nc + FRUGL_NR - 1) / FRUGL_NR,
                            FRUGL_TILES_PER_THREAD);
            frugl_gemm_each(pool, frugl_gemm_tiles, g, g->tiles_m * tiles_n,
                            FRUGL_TILES_PER_THREAD);
        } while ((g->k0 += FRUGL_KC) < g->k);
    }
    free(base);
}

/* Computes blocks [lo, hi) of FRUGL_NC columns of C on this thread. */
static inline void frugl_gemm_alone(uint8_t *args, ptrdiff_t lo, ptrdiff_t hi, int *status)
{
    frugl_gemm g = *(const frugl_gemm *)args;
    (void)status;
    frugl_gemm_cols(NULL, &g, (int)lo * FRUGL_NC,
                    hi * FRUGL_NC < g.n ? (int)hi * FRUGL_NC : g.n);
}

/* Runs the portable GEMM g, split over the threads of the pool if there is
 * one. */
static inline void frugl_gemm_run(frugl_pool *pool, frugl_gemm *g)
{
    if (pool && frugl_pool_threads(pool) == 1)
        pool = NULL;
    /* Threads cannot share a packed op(B) if C has only one panel of rows, such
     * as for the next token of a sampler. Each then packs its own columns. The
     * plain loops do so for all rows of a tile. */
#if defined(FRUGL_GEMM_VECTORS)
    if (g->m <= FRUGL_MR)
#else
    if (pool && g->m <= FRUGL_MC)
#endif
        frugl_gemm_each(pool, frugl_gemm_alone, g,
                        ((ptrdiff_t)g->n + FRUGL_NC - 1) / FRUGL_NC, FRUGL_TILES_PER_THREAD);
    else
        frugl_gemm_cols(pool, g, 0, g->n);
}

/* Sets up C = alpha * op(A) * op(B) + beta * C. */
static inline void frugl_gemm_init(frugl_gemm *g, int ta, int tb, int m, int n, int k,
                                   float alpha, const float *a, int lda, const float *b, int ldb,
                                   float beta, float *c, int ldc)
{
    g->status = FRUGL_OK;
    g->ta = ta, g->tb = tb, g->m = m, g->n = n, g->k = k;
    g->lda = lda, g->ldb = ldb, g->ldc = ldc;
    g->alpha = alpha, g->beta = beta;
    g->a = a, g->b = b, g->bh = NULL, g->bq = NULL, g->bs = NULL, g->bits = 0, g->fp = 0, g->c = c;
    g->tiles_m = 1;
}

#if defined(FRUGL_GEMM_CBLAS) && defined(FRUGL_GEMM_BLAS)
/* A GEMM of at most FRUGL_F32_DOT_ROWS rows of C with a transposed B, a
 * param as PyTorch stores it, and an A that is not transposed does not go
 * to the library: the generated C calls frugl_sgemm_few for it, so only
 * a file with such a GEMM compiles the code below. The next token
 * of a sampler has one row and OpenBLAS packs all of B for each call,
 * which took most of the time of a token. Each element of C is computed
 * here instead, as the dot product of a row of A and a row of B in
 * FRUGL_F32_DOT_LANES partial sums, which compilers vectorize, and the pool
 * splits the columns of C. The sums differ in their last bits from those
 * of the library, whose sums no caller may rely on. They depend neither on
 * the thread count nor on the other rows of A. */
#define FRUGL_F32_DOT_ROWS 8
#define FRUGL_F32_DOT_LANES 16

/* The dot products of rows i to i + 3 of A with the row b of B, in d. The
 * four rows go through b together: each has its own partial sums, added in
 * the same order as for one row, so the bits are the same and the sums of
 * the rows do not wait for each other. */
static inline void frugl_f32_dot4(const frugl_gemm *g, int i, const float *b, float *d)
{
    const float *a0 = g->a + (ptrdiff_t)i * g->lda, *a1 = a0 + g->lda;
    const float *a2 = a1 + g->lda, *a3 = a2 + g->lda;
    float s0[FRUGL_F32_DOT_LANES], s1[FRUGL_F32_DOT_LANES];
    float s2[FRUGL_F32_DOT_LANES], s3[FRUGL_F32_DOT_LANES];
    int k4 = g->k / FRUGL_F32_DOT_LANES * FRUGL_F32_DOT_LANES, l, r;
    for (r = 0; r < FRUGL_F32_DOT_LANES; r++)
        s0[r] = s1[r] = s2[r] = s3[r] = 0.0f;
    l = 0;
#if defined(FRUGL_F8) && FRUGL_F32_DOT_LANES == 16
    {
        /* The loop below with the partial sums in registers: the same
         * products and sums in the same order, so the same bits. GCC 13
         * kept them in memory. */
        frugl_f8 x0 = frugl_f8_zero(), x1 = x0, x2 = x0, x3 = x0;
        frugl_f8 y0 = x0, y1 = x0, y2 = x0, y3 = x0;
        for (; l < k4; l += 16) {
            frugl_f8 u = frugl_f8_load(b + l), v = frugl_f8_load(b + l + 8);
            x0 = x0 + frugl_f8_load(a0 + l) * u;
            y0 = y0 + frugl_f8_load(a0 + l + 8) * v;
            x1 = x1 + frugl_f8_load(a1 + l) * u;
            y1 = y1 + frugl_f8_load(a1 + l + 8) * v;
            x2 = x2 + frugl_f8_load(a2 + l) * u;
            y2 = y2 + frugl_f8_load(a2 + l + 8) * v;
            x3 = x3 + frugl_f8_load(a3 + l) * u;
            y3 = y3 + frugl_f8_load(a3 + l + 8) * v;
        }
        frugl_f8_store(s0, x0);
        frugl_f8_store(s0 + 8, y0);
        frugl_f8_store(s1, x1);
        frugl_f8_store(s1 + 8, y1);
        frugl_f8_store(s2, x2);
        frugl_f8_store(s2 + 8, y2);
        frugl_f8_store(s3, x3);
        frugl_f8_store(s3 + 8, y3);
    }
#endif
    for (; l < k4; l += FRUGL_F32_DOT_LANES)
        for (r = 0; r < FRUGL_F32_DOT_LANES; r++) {
            s0[r] = s0[r] + a0[l + r] * b[l + r];
            s1[r] = s1[r] + a1[l + r] * b[l + r];
            s2[r] = s2[r] + a2[l + r] * b[l + r];
            s3[r] = s3[r] + a3[l + r] * b[l + r];
        }
    for (l = k4; l < g->k; l++) {
        s0[l - k4] = s0[l - k4] + a0[l] * b[l];
        s1[l - k4] = s1[l - k4] + a1[l] * b[l];
        s2[l - k4] = s2[l - k4] + a2[l] * b[l];
        s3[l - k4] = s3[l - k4] + a3[l] * b[l];
    }
    d[0] = d[1] = d[2] = d[3] = 0.0f;
    for (r = 0; r < FRUGL_F32_DOT_LANES; r++) {
        d[0] = d[0] + s0[r];
        d[1] = d[1] + s1[r];
        d[2] = d[2] + s2[r];
        d[3] = d[3] + s3[r];
    }
}

/* Columns [lo, hi) of C = alpha * A * B' + beta * C. */
static inline void frugl_f32_dot_cols(uint8_t *args, ptrdiff_t lo, ptrdiff_t hi, int *status)
{
    const frugl_gemm *g = (const frugl_gemm *)args;
    int k4 = g->k / FRUGL_F32_DOT_LANES * FRUGL_F32_DOT_LANES, i, l, r;
    ptrdiff_t row = (ptrdiff_t)sizeof(float) * g->ldb, ahead = FRUGL_ROWS_AHEAD(row), j;
    (void)status;
    for (j = lo; j < hi; j++) {
        const float *b = g->b + j * g->ldb;
        FRUGL_PREFETCH((uintptr_t)b + (uintptr_t)(ahead * row), sizeof(float) * g->k);
        for (i = 0; i + 4 <= g->m; i += 4) {
            float d[4];
            frugl_f32_dot4(g, i, b, d);
            for (r = 0; r < 4; r++) {
                float *c = g->c + (ptrdiff_t)(i + r) * g->ldc + j, v = g->alpha * d[r];
                *c = g->beta != 0.0f ? v + g->beta * *c : v;
            }
        }
        for (; i < g->m; i++) {
            const float *a = g->a + (ptrdiff_t)i * g->lda;
            float *c = g->c + (ptrdiff_t)i * g->ldc + j;
            float acc[FRUGL_F32_DOT_LANES], sum = 0.0f;
            for (r = 0; r < FRUGL_F32_DOT_LANES; r++)
                acc[r] = 0.0f;
            l = 0;
#if defined(FRUGL_F8) && FRUGL_F32_DOT_LANES == 16
            {
                /* As in frugl_f32_dot4. */
                frugl_f8 x = frugl_f8_zero(), y = x;
                for (; l < k4; l += 16) {
                    x = x + frugl_f8_load(a + l) * frugl_f8_load(b + l);
                    y = y + frugl_f8_load(a + l + 8) * frugl_f8_load(b + l + 8);
                }
                frugl_f8_store(acc, x);
                frugl_f8_store(acc + 8, y);
            }
#endif
            for (; l < k4; l += FRUGL_F32_DOT_LANES)
                for (r = 0; r < FRUGL_F32_DOT_LANES; r++)
                    acc[r] = acc[r] + a[l + r] * b[l + r];
            for (l = k4; l < g->k; l++)
                acc[l - k4] = acc[l - k4] + a[l] * b[l];
            for (r = 0; r < FRUGL_F32_DOT_LANES; r++)
                sum = sum + acc[r];
            sum = g->alpha * sum;
            *c = g->beta != 0.0f ? sum + g->beta * *c : sum;
        }
    }
}
#endif

FRUGL_GEMM_FN void frugl_sgemm(int ta, int tb, int m, int n, int k, float alpha,
                               const float *a, int lda, const float *b, int ldb, float beta,
                               float *c, int ldc)
{
#if defined(FRUGL_GEMM_BLAS)
#if defined(FRUGL_CBLAS_ONE_THREAD)
    frugl_cblas_one_thread();
#endif
    cblas_sgemm(CblasRowMajor, ta ? CblasTrans : CblasNoTrans, tb ? CblasTrans : CblasNoTrans,
                m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
#else
    frugl_gemm g;
    frugl_gemm_init(&g, ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
    frugl_gemm_run(NULL, &g);
#endif
}

#if defined(FRUGL_GEMM_CBLAS) && defined(FRUGL_GEMM_BLAS)
/* Fewer rows or columns of C than this are not worth a block of their own. */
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

/* As frugl_cblas_rows with blocks of columns of C. */
static inline void frugl_cblas_cols(uint8_t *args, ptrdiff_t lo, ptrdiff_t hi, int *status)
{
    const frugl_gemm *g = (const frugl_gemm *)args;
    ptrdiff_t c0 = g->n * lo / g->tiles_m, c1 = g->n * hi / g->tiles_m;
    const float *b = g->tb ? g->b + c0 * g->ldb : g->b + c0;
    (void)status;
    cblas_sgemm(CblasRowMajor, g->ta ? CblasTrans : CblasNoTrans,
                g->tb ? CblasTrans : CblasNoTrans, g->m, (int)(c1 - c0), g->k, g->alpha, g->a,
                g->lda, b, g->ldb, g->beta, g->c + c0, g->ldc);
}
#endif

/* frugl_sgemm with the tiles of C split over the pool's threads. Accelerate
 * runs its own threads. Another library gets one block of rows of C per
 * thread, each in one call, or one of columns if C has too few rows for that,
 * such as the gradient of a LoRA factor of 16 rows. */
FRUGL_GEMM_FN void frugl_sgemm_split(frugl_pool *pool, int ta, int tb, int m, int n, int k,
                                     float alpha, const float *a, int lda, const float *b,
                                     int ldb, float beta, float *c, int ldc)
{
#if defined(FRUGL_GEMM_CBLAS) && defined(FRUGL_GEMM_BLAS)
    frugl_gemm g;
    ptrdiff_t blocks = m / FRUGL_CBLAS_MIN_ROWS, threads = frugl_pool_threads(pool);
    int cols = blocks < threads && n > m;
    blocks = cols ? n / FRUGL_CBLAS_MIN_ROWS : blocks;
    frugl_gemm_init(&g, ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
    g.tiles_m = blocks < 1 ? 1 : blocks > threads ? threads : blocks;
    frugl_parallel(pool, cols ? frugl_cblas_cols : frugl_cblas_rows, (uint8_t *)&g, g.tiles_m);
#elif defined(FRUGL_GEMM_BLAS)
    (void)pool;
    frugl_sgemm(ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
#else
    frugl_gemm g;
    frugl_gemm_init(&g, ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
    frugl_gemm_run(pool, &g);
#endif
}

#if defined(FRUGL_GEMM_CBLAS) && defined(FRUGL_GEMM_BLAS)
/* frugl_sgemm for a GEMM of few rows: ta is 0 and tb is 1. */
FRUGL_GEMM_FN void frugl_sgemm_few(int ta, int tb, int m, int n, int k, float alpha,
                                   const float *a, int lda, const float *b, int ldb,
                                   float beta, float *c, int ldc)
{
    frugl_gemm g;
    frugl_gemm_init(&g, ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
    frugl_f32_dot_cols((uint8_t *)&g, 0, n, &g.status);
}

/* The same with the columns of C split over the pool's threads. */
FRUGL_GEMM_FN void frugl_sgemm_few_split(frugl_pool *pool, int ta, int tb, int m, int n, int k,
                                         float alpha, const float *a, int lda, const float *b,
                                         int ldb, float beta, float *c, int ldc)
{
    frugl_gemm g;
    frugl_gemm_init(&g, ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
    frugl_parallel(pool, frugl_f32_dot_cols, (uint8_t *)&g, n);
}
#endif

/* C = alpha * op(A) * op(B) + beta * C with B in bf16, as a param that a
 * model keeps in bf16. Each value of B widens to f32 where it is read or
 * into a buffer that lives for the call, so no f32 copy of B is kept. The
 * buffer holds a block or a run of B: 16 MiB for each thread at most, or
 * one row of B that is longer.
 *
 * The portable GEMM reads B through frugl_gemm_b and adds the products in
 * the same order as frugl_sgemm, so the result has the same bits as
 * frugl_sgemm on the widened B. With a library, a GEMM of at most
 * FRUGL_BF16_DOT_ROWS rows of C and a transposed B, such as the next token
 * of a sampler, computes each element of C as a dot product with
 * FRUGL_BF16_LANES partial sums, which compilers vectorize, and the pool
 * splits the columns of C. Those of a B that is not transposed would read
 * it across its rows. Another GEMM, such as one of a training step that reads
 * a frozen param, widens blocks of columns of op(B) into a buffer of its
 * own and multiplies each block with the library. A block has
 * FRUGL_BF16_FLOATS values. Another library gets blocks of 256 KiB, which
 * the pool splits. Accelerate runs its own threads, so it gets blocks of
 * 4 MiB one after another: with smaller ones a LoRA step of SmolLM2-135M
 * ran several times slower.
 *
 * The library reads all of A for each block. Where the rows of op(B) are
 * as long as a vocabulary, as in the gradient of a tied LM head, 256 KiB
 * hold one column and reading A took most of that step. Such a product
 * gets blocks of up to FRUGL_BF16_COLS columns in at most 16 MiB for each
 * thread.
 *
 * Most GEMMs that the pool splits for a library other than Accelerate run
 * in frugl_narrow_runs, and the blocks only where it returns 0. With FMA
 * those of a prompt run in frugl_prompt_run instead, and on x86-64 Linux all
 * others of more than FRUGL_BF16_DOT_ROWS rows in the GEMM of this file. It
 * widens B where it packs it, so no widened copy goes to the library, and
 * adds with FMA, as the bits are the library's to choose. The sum of each
 * element of C then depends neither on the threads nor on the blocks. On a
 * processor with AMX frugl_amx_run takes those with B in bf16 first. */
#define FRUGL_BF16_DOT_ROWS 8
#define FRUGL_BF16_LANES 16
#if defined(FRUGL_GEMM_BLAS) && !defined(FRUGL_GEMM_CBLAS)
#define FRUGL_BF16_FLOATS 1048576
#else
#define FRUGL_BF16_FLOATS 65536
#define FRUGL_BF16_COLS 64
#define FRUGL_BF16_COLS_FLOATS 4194304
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
 * a quantized B. If A's rows and B's rows as stored run along k, each
 * FRUGL_QBLOCK values of B add the products of their codes in FRUGL_QBLOCK / 2 partial
 * sums, which compilers vectorize, and multiply them by their scale once.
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
#if defined(FRUGL_F8) && FRUGL_QBLOCK == 32
        /* The blocks as below, with the partial sums in two registers:
         * the same products and sums in the same order, so the same bits.
         * GCC 13 kept them in memory. */
        const uint8_t *q = g->bq + b0 * g->bits / 8;
        frugl_f8 lo = frugl_f8_zero(), hi = frugl_f8_zero();
        for (; l + 32 <= g->k; l += 32, a += 32, q += 4 * g->bits) {
            float scale = frugl_gemm_scale(g, b0 + l);
            frugl_i8 c[4];
            frugl_i8_codes(g, q, c);
            lo = lo + (frugl_f8_load(a) * __builtin_convertvector(c[0], frugl_f8) +
                       frugl_f8_load(a + 16) * __builtin_convertvector(c[2], frugl_f8)) * scale;
            hi = hi + (frugl_f8_load(a + 8) * __builtin_convertvector(c[1], frugl_f8) +
                       frugl_f8_load(a + 24) * __builtin_convertvector(c[3], frugl_f8)) * scale;
        }
        frugl_f8_store(acc, lo);
        frugl_f8_store(acc + 8, hi);
#endif
        for (; l + FRUGL_QBLOCK <= g->k; l += FRUGL_QBLOCK, a += FRUGL_QBLOCK) {
            float p[H], scale = frugl_gemm_scale(g, b0 + l);
            if (g->fp) {
                const uint8_t *q = g->bq + (b0 + l) / 2;
                for (r = 0; r < H; r++)
                    p[r] = a[r] * (float)frugl_fp4_code(q[r]) +
                           a[r + H] * (float)frugl_fp4_code(q[r] >> 4);
            } else if (g->bits == 2) {
                const uint8_t *q = g->bq + (b0 + l) / 4, *t = q + H / 4;
                for (r = 0; r < H; r++)
                    p[r] = a[r] * (float)((q[r / 4] >> r % 4 * 2 & 3) - 1) +
                           a[r + H] * (float)((t[r / 4] >> r % 4 * 2 & 3) - 1);
            } else if (g->bits == 4) {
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

/* frugl_bf16_dot for rows i to i + 3 of A and row j of B as stored, in d.
 * Each value of B widens once for the four rows. Each row keeps its own
 * partial sums in the order of frugl_bf16_dot, so the bits are the same. */
static inline void frugl_bf16_dot4(const frugl_gemm *g, int i, int j, float *d)
{
    const float *a0 = g->a + (ptrdiff_t)i * g->lda, *a1 = a0 + g->lda;
    const float *a2 = a1 + g->lda, *a3 = a2 + g->lda;
    const uint16_t *b = g->bh + (ptrdiff_t)j * g->ldb;
    float s0[FRUGL_BF16_LANES], s1[FRUGL_BF16_LANES], s2[FRUGL_BF16_LANES], s3[FRUGL_BF16_LANES];
    int l, r, k4 = g->k / FRUGL_BF16_LANES * FRUGL_BF16_LANES;
    for (r = 0; r < FRUGL_BF16_LANES; r++)
        s0[r] = s1[r] = s2[r] = s3[r] = 0.0f;
    for (l = 0; l < k4; l += FRUGL_BF16_LANES)
        for (r = 0; r < FRUGL_BF16_LANES; r++) {
            float w = frugl_bf16_load(b[l + r]);
            s0[r] = s0[r] + a0[l + r] * w;
            s1[r] = s1[r] + a1[l + r] * w;
            s2[r] = s2[r] + a2[l + r] * w;
            s3[r] = s3[r] + a3[l + r] * w;
        }
    for (l = k4; l < g->k; l++) {
        float w = frugl_bf16_load(b[l]);
        s0[l - k4] = s0[l - k4] + a0[l] * w;
        s1[l - k4] = s1[l - k4] + a1[l] * w;
        s2[l - k4] = s2[l - k4] + a2[l] * w;
        s3[l - k4] = s3[l - k4] + a3[l] * w;
    }
    d[0] = d[1] = d[2] = d[3] = 0.0f;
    for (r = 0; r < FRUGL_BF16_LANES; r++) {
        d[0] = d[0] + s0[r];
        d[1] = d[1] + s1[r];
        d[2] = d[2] + s2[r];
        d[3] = d[3] + s3[r];
    }
}

/* frugl_q_dot for rows i to i + 3 of A and row j of B as stored, in d.
 * The codes of a block widen once for the four rows. Each row keeps its
 * own partial sums in the order of frugl_q_dot, so the bits are the
 * same. */
static inline void frugl_q_dot4(const frugl_gemm *g, int i, int j, float *d)
{
    enum { H = FRUGL_QBLOCK / 2 };
    const float *a[4];
    float acc[4][H];
    ptrdiff_t b0 = (ptrdiff_t)j * g->ldb;
    int l = 0, r, t;
    for (t = 0; t < 4; t++)
        a[t] = g->a + (ptrdiff_t)(i + t) * g->lda;
    for (t = 0; t < 4; t++)
        for (r = 0; r < H; r++)
            acc[t][r] = 0.0f;
#if defined(FRUGL_F8) && FRUGL_QBLOCK == 32
    {
        const uint8_t *q = g->bq + b0 * g->bits / 8;
        frugl_f8 lo[4], hi[4];
        for (t = 0; t < 4; t++)
            lo[t] = hi[t] = frugl_f8_zero();
        for (; l + 32 <= g->k; l += 32, q += 4 * g->bits) {
            float scale = frugl_gemm_scale(g, b0 + l);
            frugl_i8 c[4];
            frugl_f8 w0, w1, w2, w3;
            frugl_i8_codes(g, q, c);
            w0 = __builtin_convertvector(c[0], frugl_f8);
            w1 = __builtin_convertvector(c[1], frugl_f8);
            w2 = __builtin_convertvector(c[2], frugl_f8);
            w3 = __builtin_convertvector(c[3], frugl_f8);
            for (t = 0; t < 4; t++) {
                const float *x = a[t] + l;
                frugl_f8 p0 = frugl_f8_load(x) * w0 + frugl_f8_load(x + 16) * w2;
                frugl_f8 p1 = frugl_f8_load(x + 8) * w1 + frugl_f8_load(x + 24) * w3;
                lo[t] = lo[t] + p0 * scale;
                hi[t] = hi[t] + p1 * scale;
            }
        }
        for (t = 0; t < 4; t++) {
            frugl_f8_store(acc[t], lo[t]);
            frugl_f8_store(acc[t] + 8, hi[t]);
        }
    }
#endif
    for (; l + FRUGL_QBLOCK <= g->k; l += FRUGL_QBLOCK) {
        float w[FRUGL_QBLOCK], scale = frugl_gemm_scale(g, b0 + l);
        if (g->fp) {
            const uint8_t *q = g->bq + (b0 + l) / 2;
            for (r = 0; r < H; r++) {
                w[r] = (float)frugl_fp4_code(q[r]);
                w[r + H] = (float)frugl_fp4_code(q[r] >> 4);
            }
        } else if (g->bits == 2) {
            const uint8_t *q = g->bq + (b0 + l) / 4;
            for (r = 0; r < FRUGL_QBLOCK; r++)
                w[r] = (float)((q[r / 4] >> r % 4 * 2 & 3) - 1);
        } else if (g->bits == 4) {
            const uint8_t *q = g->bq + (b0 + l) / 2;
            for (r = 0; r < H; r++) {
                w[r] = (float)((q[r] & 15) - 8);
                w[r + H] = (float)((q[r] >> 4) - 8);
            }
        } else {
            const int8_t *q = (const int8_t *)g->bq + b0 + l;
            int32_t c[FRUGL_QBLOCK];
            for (r = 0; r < FRUGL_QBLOCK; r++)
                c[r] = q[r];
            for (r = 0; r < FRUGL_QBLOCK; r++)
                w[r] = (float)c[r];
        }
        for (t = 0; t < 4; t++) {
            const float *x = a[t] + l;
            float p[H];
            for (r = 0; r < H; r++)
                p[r] = x[r] * w[r] + x[r + H] * w[r + H];
            for (r = 0; r < H; r++)
                acc[t][r] = acc[t][r] + p[r] * scale;
        }
    }
    for (; l < g->k; l++) {
        float w = frugl_gemm_b(g, b0 + l);
        for (t = 0; t < 4; t++)
            acc[t][l % H] = acc[t][l % H] + a[t][l] * w;
    }
    for (t = 0; t < 4; t++) {
        d[t] = 0.0f;
        for (r = 0; r < H; r++)
            d[t] = d[t] + acc[t][r];
    }
}

/* Columns [lo, hi) of C for a B that is not transposed. A column of C reads a
 * value of each row of B, far apart in memory, so this reads B row by row and
 * keeps the partial sums of up to FRUGL_ADD_COLS columns. They are those of
 * frugl_bf16_dot and frugl_q_dot in the same order, so the bits are the same. */
#define FRUGL_ADD_COLS 256
static inline void frugl_bf16_add_rows(const frugl_gemm *g, ptrdiff_t lo, ptrdiff_t hi)
{
    ptrdiff_t l;
    int i, j, r;
    for (; lo < hi; lo += FRUGL_ADD_COLS) {
        int n = hi - lo < FRUGL_ADD_COLS ? (int)(hi - lo) : FRUGL_ADD_COLS;
        for (i = 0; i < g->m; i++) {
            const float *a = g->ta ? g->a + i : g->a + (ptrdiff_t)i * g->lda;
            float acc[FRUGL_BF16_LANES][FRUGL_ADD_COLS], w[FRUGL_ADD_COLS];
            float *c = g->c + (ptrdiff_t)i * g->ldc + lo;
            for (r = 0; r < FRUGL_BF16_LANES; r++)
                for (j = 0; j < n; j++)
                    acc[r][j] = 0.0f;
            for (l = 0; l < g->k; l++) {
                float x = a[g->ta ? l * g->lda : l], *s = acc[l % FRUGL_BF16_LANES];
#if defined(FRUGL_GEMM_VECTORS)
                frugl_gemm_widen(g, l * g->ldb + lo, n, w);
#else
                for (j = 0; j < n; j++)
                    w[j] = frugl_gemm_b(g, l * g->ldb + lo + j);
#endif
                for (j = 0; j < n; j++)
                    s[j] = s[j] + x * w[j];
            }
            for (j = 0; j < n; j++) {
                float d = 0.0f, v;
                for (r = 0; r < FRUGL_BF16_LANES; r++)
                    d = d + acc[r][j];
                v = g->alpha * d;
                c[j] = g->beta != 0.0f ? v + g->beta * c[j] : v;
            }
        }
    }
}

/* Columns [lo, hi) of C, as dot products. */
static inline void frugl_bf16_dot_cols(uint8_t *args, ptrdiff_t lo, ptrdiff_t hi, int *status)
{
    const frugl_gemm *g = (const frugl_gemm *)args;
    /* The rows of a transposed B as stored: bf16 values, or the codes of a
     * quantized one. The scales of a row are few. */
    const uint8_t *b = g->bq ? g->bq : (const uint8_t *)g->bh;
    ptrdiff_t row = (ptrdiff_t)g->ldb * (g->bq ? g->bits : 16) / 8;
    ptrdiff_t used = (ptrdiff_t)g->k * (g->bq ? g->bits : 16) / 8;
    ptrdiff_t ahead = FRUGL_ROWS_AHEAD(row), j;
    int i;
    (void)status;
    if (!g->tb) {
        frugl_bf16_add_rows(g, lo, hi);
        return;
    }
    for (j = lo; j < hi; j++) {
        FRUGL_PREFETCH((uintptr_t)b + (uintptr_t)((j + ahead) * row), used);
        for (i = 0; !g->ta && i + 4 <= g->m; i += 4) {
            float d[4];
            int r;
            if (g->bq)
                frugl_q_dot4(g, i, (int)j, d);
            else
                frugl_bf16_dot4(g, i, (int)j, d);
            for (r = 0; r < 4; r++) {
                float *c = g->c + (ptrdiff_t)(i + r) * g->ldc + j, v = g->alpha * d[r];
                *c = g->beta != 0.0f ? v + g->beta * *c : v;
            }
        }
        for (; i < g->m; i++) {
            float *c = g->c + (ptrdiff_t)i * g->ldc + j;
            float d = g->bq ? frugl_q_dot(g, i, (int)j) : frugl_bf16_dot(g, i, (int)j);
            float v = g->alpha * d;
            *c = g->beta != 0.0f ? v + g->beta * *c : v;
        }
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
        if (g->tb && g->bh) {
            /* The type is known before the loop, which compilers then
             * vectorize. */
            const uint16_t *b = g->bh + j0 * g->ldb;
            for (jj = 0; jj < nb; jj++)
                for (l = 0; l < g->k; l++)
                    w[jj * g->k + l] = frugl_bf16_load(b[jj * g->ldb + l]);
        } else if (g->tb) {
            for (jj = 0; jj < nb; jj++)
                for (l = 0; l < g->k; l++)
                    w[jj * g->k + l] = frugl_gemm_b(g, (j0 + jj) * g->ldb + l);
        } else {
            for (l = 0; l < g->k; l++)
                for (jj = 0; jj < nb; jj++)
                    w[l * nb + jj] = frugl_gemm_b(g, l * g->ldb + j0 + jj);
        }
#if defined(FRUGL_CBLAS_ONE_THREAD)
        frugl_cblas_one_thread();
#endif
        cblas_sgemm(CblasRowMajor, g->ta ? CblasTrans : CblasNoTrans,
                    g->tb ? CblasTrans : CblasNoTrans, g->m, (int)nb, g->k, g->alpha, g->a,
                    g->lda, w, g->tb ? g->k : (int)nb, g->beta, g->c + j0, g->ldc);
    }
    free(w);
}
#endif

#if defined(FRUGL_GEMM_CBLAS) && defined(FRUGL_GEMM_BLAS)
/* A run of rows of B widens into at most this many floats, 4 MiB, or
 * into one row that is longer. */
#define FRUGL_NARROW_RUN 1048576
/* A run of fewer rows of B than this that is not all of B is not worth
 * it: without tb it adds that many terms to all of C, and with tb it is
 * that many columns of C, for which the library reads all of A. */
#define FRUGL_NARROW_THIN 64
/* With fewer rows of C than this for each of several threads, the blocks
 * of rows are so thin that blocks of columns take less time. */
#define FRUGL_NARROW_ROWS 64

/* Rows [lo, hi) of a run of rows of B, widened into the buffer g->b. The
 * run starts at row g->tiles_m of B. */
static inline void frugl_narrow_widen(uint8_t *args, ptrdiff_t lo, ptrdiff_t hi, int *status)
{
    const frugl_gemm *g = (const frugl_gemm *)args;
    /* A row of B as stored holds g->n values without tb and g->k with it. */
    ptrdiff_t len = g->tb ? g->k : g->n, r, i;
    float *w = (float *)g->b;
    (void)status;
    for (r = lo; r < hi; r++) {
        ptrdiff_t at = (g->tiles_m + r) * g->ldb;
        if (g->bh)
            for (i = 0; i < len; i++)
                w[r * len + i] = frugl_bf16_load(g->bh[at + i]);
        else
            for (i = 0; i < len; i++)
                w[r * len + i] = frugl_gemm_b(g, at + i);
    }
}

/* The narrow GEMM of g for a library that the pool splits: the pool widens
 * one run of rows of B after another into one buffer, and each run is a
 * product that frugl_sgemm_split shares out by rows of C. Without tb a run
 * holds terms of every sum and adds to C, with tb it holds columns of C.
 * Blocks of columns for each thread would make the library pack all of A
 * for each block.
 *
 * Returns 0 and does nothing where the blocks or the dot products do the
 * work: for fewer rows of C than FRUGL_NARROW_ROWS for each of several
 * threads or FRUGL_CBLAS_MIN_ROWS for one, for runs of under
 * FRUGL_NARROW_THIN rows of B that are not all of B, for a GEMM without
 * elements and without memory for the buffer. The last bits can change with
 * the number of threads, as those of a GEMM of f32 weights do with a
 * library. */
static inline int frugl_narrow_runs(frugl_pool *pool, const frugl_gemm *g)
{
    ptrdiff_t rows = g->tb ? g->n : g->k, len = g->tb ? g->k : g->n;
    ptrdiff_t run = len > 0 ? FRUGL_NARROW_RUN / len : 0, r0;
    ptrdiff_t threads = frugl_pool_threads(pool);
    frugl_gemm w = *g;
    float *buf;
    if (rows < 1 || len < 1 ||
        g->m < (threads > 1 ? FRUGL_NARROW_ROWS * threads : FRUGL_CBLAS_MIN_ROWS))
        return 0;
    run = run < 1 ? 1 : run > rows ? rows : run;
    if (run < rows && run < FRUGL_NARROW_THIN)
        return 0;
    buf = (float *)malloc(sizeof(float) * run * len);
    if (!buf)
        return 0;
    w.b = buf;
    for (r0 = 0; r0 < rows; r0 += run) {
        ptrdiff_t nr = rows - r0 < run ? rows - r0 : run;
        w.tiles_m = r0;
        frugl_parallel(pool, frugl_narrow_widen, (uint8_t *)&w, nr);
        if (g->tb)
            frugl_sgemm_split(pool, g->ta, 1, g->m, (int)nr, g->k, g->alpha, g->a, g->lda, buf,
                              g->k, g->beta, g->c + r0, g->ldc);
        else
            frugl_sgemm_split(pool, g->ta, 0, g->m, g->n, (int)nr, g->alpha,
                              g->a + (g->ta ? r0 * g->lda : r0), g->lda, buf, g->n,
                              r0 ? 1.0f : g->beta, g->c, g->ldc);
    }
    free(buf);
    return 1;
}
#endif

#if defined(FRUGL_GEMM_CBLAS) && defined(FRUGL_GEMM_BLAS) && defined(FRUGL_FMA)
/* The rows of A and of B that share a loop over k, as many as leave the
 * partial sums in registers, and the most rows of B whose products with all
 * of A run one after another. Those of a model of 3072 hidden values take
 * 384 KiB in bf16 and 768 KiB as floats, so they stay in the L2 cache. */
#define FRUGL_PROMPT_A 6
#define FRUGL_PROMPT_B (FRUGL_GEMM_WIDTH / 4)
#define FRUGL_PROMPT_COLS 64
#define FRUGL_PROMPT_FLOATS 196608
/* The most rows of C of these products. For more rows the GEMM of this file
 * gains more from packing both matrices than that takes. The bf16 values that
 * AVX-512 reads are ahead of it for all the tokens that `frugl serve` reads at
 * once. */
#define FRUGL_PROMPT_MANY(g) (FRUGL_GEMM_WIDTH == 16 && (g)->bh ? 256 : 16)

/* A vector of bf16 values as floats. */
static inline __attribute__((always_inline)) frugl_gemm_vec frugl_prompt_widen(const uint16_t *p)
{
    typedef uint32_t bits __attribute__((vector_size(FRUGL_GEMM_WIDTH * sizeof(uint32_t))));
#if defined(__clang__)
    typedef uint16_t half __attribute__((vector_size(FRUGL_GEMM_WIDTH * sizeof(uint16_t))));
    half h;
    memcpy(&h, p, sizeof h);
    return (frugl_gemm_vec)(__builtin_convertvector(h, bits) << 16);
#else
    /* GCC 13 takes four instructions for that and this is one, which the
     * function of immintrin.h stands for too. */
    typedef short half __attribute__((vector_size(FRUGL_GEMM_WIDTH * sizeof(short))));
    half h;
    memcpy(&h, p, sizeof h);
#if FRUGL_GEMM_WIDTH == 16
    typedef int ints __attribute__((vector_size(64)));
    return (frugl_gemm_vec)((bits)__builtin_ia32_pmovzxwd512_mask(h, (ints){0},
                                                                  (unsigned short)-1) << 16);
#else
    return (frugl_gemm_vec)((bits)__builtin_ia32_pmovzxwd256(h) << 16);
#endif
#endif
}

/* The dot products of k values of FRUGL_PROMPT_A rows at a and
 * FRUGL_PROMPT_B rows at b, which holds floats or, with bf16, such values.
 * Zeros stand for the values past k in the last vector. */
#if defined(__clang__)
__attribute__((__min_vector_width__(8 * FRUGL_GEMM_WIDTH * sizeof(float))))
#endif
static inline __attribute__((always_inline)) void
frugl_prompt_dots(int bf16, int k, const float *a, ptrdiff_t lda, const void *b, ptrdiff_t ldb,
                  float (*d)[FRUGL_PROMPT_B])
{
    enum { W = FRUGL_GEMM_WIDTH, A = FRUGL_PROMPT_A, B = FRUGL_PROMPT_B };
    frugl_gemm_vec sum[A][B], x, w[B];
    float last_a[A * W], last_b[B * W];
    ptrdiff_t size = bf16 ? sizeof(uint16_t) : sizeof(float);
    int l, r, c, whole = k / W * W;
    FRUGL_UNROLL for (r = 0; r < A; r++)
        FRUGL_UNROLL for (c = 0; c < B; c++)
            sum[r][c] = (frugl_gemm_vec){0.0f};
    for (l = 0; l < whole; l += W) {
        FRUGL_UNROLL for (c = 0; c < B; c++) {
            const uint8_t *p = (const uint8_t *)b + (c * ldb + l) * size;
            if (bf16) {
                w[c] = frugl_prompt_widen((const uint16_t *)p);
            } else {
                memcpy(&w[c], p, sizeof w[c]);
                /* The rows that the next loop reads. */
                __builtin_prefetch(p + B * ldb * size);
            }
        }
        FRUGL_UNROLL for (r = 0; r < A; r++) {
            memcpy(&x, a + r * lda + l, sizeof x);
            FRUGL_UNROLL for (c = 0; c < B; c++)
                sum[r][c] = frugl_gemm_fma(x, w[c], sum[r][c]);
        }
    }
    if (whole < k) {
        memset(last_a, 0, sizeof last_a);
        memset(last_b, 0, sizeof last_b);
        for (l = whole; l < k; l++) {
            for (r = 0; r < A; r++)
                last_a[r * W + l - whole] = a[r * lda + l];
            for (c = 0; c < B; c++)
                last_b[c * W + l - whole] = bf16
                                                ? frugl_bf16_load(((const uint16_t *)b)[c * ldb + l])
                                                : ((const float *)b)[c * ldb + l];
        }
        for (r = 0; r < A; r++)
            for (c = 0; c < B; c++) {
                memcpy(&x, last_a + r * W, sizeof x);
                memcpy(&w[c], last_b + c * W, sizeof x);
                sum[r][c] = frugl_gemm_fma(x, w[c], sum[r][c]);
            }
    }
    for (r = 0; r < A; r++)
        for (c = 0; c < B; c++) {
            float v[W], half[8];
            __m128 s;
            /* The two halves of the partial sums, then those of the result. */
            memcpy(v, &sum[r][c], sizeof v);
            frugl_f8_store(half, W == 16 ? frugl_f8_load(v) + frugl_f8_load(v + W - 8)
                                         : frugl_f8_load(v));
            s = _mm_add_ps(_mm_loadu_ps(half), _mm_loadu_ps(half + 4));
            s = _mm_add_ps(s, _mm_movehl_ps(s, s));
            d[r][c] = _mm_cvtss_f32(_mm_add_ss(s, _mm_shuffle_ps(s, s, 1)));
        }
}

/* Blocks [lo, hi) of g->tiles_m columns of C, for an A and a B whose rows as
 * stored run along k, as those of a weight do. A bf16 value widens where it
 * is read and the rows of a quantized B widen a block at a time. The last loop
 * over some rows or columns starts early enough to have all of its rows and
 * stores only the new ones. */
static inline void frugl_prompt_blocks(uint8_t *args, ptrdiff_t lo, ptrdiff_t hi, int *status)
{
    enum { A = FRUGL_PROMPT_A, B = FRUGL_PROMPT_B };
    const frugl_gemm *g = (const frugl_gemm *)args;
    ptrdiff_t cols = g->tiles_m, row = 2 * (ptrdiff_t)g->ldb, ahead = FRUGL_ROWS_AHEAD(row);
    float *wide = NULL;
    ptrdiff_t t, j;
    int i, r, c;
    if (g->bq && !(wide = (float *)malloc(sizeof(float) * (size_t)cols * (size_t)g->k))) {
        frugl_bf16_dot_cols(args, lo * cols, hi * cols < g->n ? hi * cols : g->n, status);
        return;
    }
    for (t = lo; t < hi; t++) {
        ptrdiff_t j1 = (t + 1) * cols < g->n ? (t + 1) * cols : g->n;
        /* A block of fewer than B columns starts in the one before it. */
        ptrdiff_t j0 = t * cols < j1 - B ? t * cols : j1 - B;
        for (j = j0; wide && j < j1; j++)
            frugl_gemm_widen(g, j * g->ldb, g->k, wide + (j - j0) * g->k);
        for (i = 0; i < g->m; i += A)
            for (j = t * cols; j < j1; j += B) {
                int i0 = i < g->m - A ? i : g->m - A;
                ptrdiff_t from = j < j1 - B ? j : j1 - B;
                const float *a = g->a + (ptrdiff_t)i0 * g->lda;
                float d[A][B];
                if (wide) {
                    frugl_prompt_dots(0, g->k, a, g->lda, wide + (from - j0) * g->k, g->k, d);
                } else {
                    /* As frugl_bf16_dot_cols does, for the first rows of A. */
                    for (r = 0; i == 0 && r < B; r++)
                        FRUGL_PREFETCH((uintptr_t)g->bh + (uintptr_t)((from + ahead + r) * row),
                                       2 * (size_t)g->k);
                    frugl_prompt_dots(1, g->k, a, g->lda, g->bh + from * g->ldb, g->ldb, d);
                }
                for (r = i - i0; r < A; r++)
                    for (c = (int)(j - from); c < B; c++) {
                        float *to = g->c + (ptrdiff_t)(i0 + r) * g->ldc + from + c;
                        float v = g->alpha * d[r][c];
                        *to = g->beta != 0.0f ? v + g->beta * *to : v;
                    }
            }
    }
    free(wide);
}

/* Runs the narrow GEMM g in those blocks. Returns 0 and does nothing for
 * another shape, for the few rows of C of the next token and for many. */
static inline int frugl_prompt_run(frugl_pool *pool, frugl_gemm *g)
{
    ptrdiff_t cols = g->k > 0 ? FRUGL_PROMPT_FLOATS / g->k / FRUGL_PROMPT_B * FRUGL_PROMPT_B : 0;
    if (g->ta || !g->tb || g->m <= FRUGL_BF16_DOT_ROWS || g->m > FRUGL_PROMPT_MANY(g) ||
        g->n < FRUGL_PROMPT_B || cols < 1)
        return 0;
    g->tiles_m = cols < FRUGL_PROMPT_COLS ? (int)cols : FRUGL_PROMPT_COLS;
    frugl_gemm_each(pool, frugl_prompt_blocks, g, (g->n + g->tiles_m - 1) / g->tiles_m,
                    FRUGL_BLOCKS_PER_THREAD);
    return 1;
}
#endif

/* FRUGL_AMX: a compiler that knows the tiles of AMX. frugl_amx_ready says
 * whether the processor and the system have them too. */
#if defined(FRUGL_GEMM_BLAS) && defined(FRUGL_GEMM_CBLAS) && defined(__x86_64__) &&              \
    defined(__linux__) && !defined(__CUDACC__) && !defined(FRUGL_NO_AMX) &&    \
    (defined(__clang__) ? __clang_major__ >= 12 : defined(__GNUC__) && __GNUC__ >= 11)
#define FRUGL_AMX 1
#include <cpuid.h>
#include <immintrin.h>
#include <sys/syscall.h>
#include <unistd.h>
#if !defined(__cplusplus)
/* unistd.h leaves it out with -std=c99. */
long syscall(long number, ...);
#endif
#endif

#if defined(FRUGL_AMX)
/* C = alpha * op(A) * op(B) for a B in bf16 with the AMX of a processor, whose
 * instruction adds the products of 16 rows of A, 16 columns of B and 32 values
 * of k. It takes both in bf16 and the sums are floats. B is exact. Each value of
 * alpha * op(A) becomes the sum of three bf16 values: the nearest one, the
 * nearest to what that leaves and the rest. Each takes 8 bits or more of the 24
 * of a float, so the sum is exact too. With the first one alone, as in the bf16
 * autocast of PyTorch, the loss of SmolLM2-135M moved by 0.5% before the first
 * step. The instruction takes a value under 2^-126 as 0.
 *
 * For every FRUGL_AMX_KC values of k the pool first packs op(A) in panels of
 * 16 rows. Then each thread takes blocks of 32 columns of C, packs those of
 * op(B), which stay in its cache, and multiplies them with all of op(A). The
 * weights are packed again for each product: that takes a few percent of its
 * time and a packed copy that stays would need memory outside the plan. */
#define FRUGL_AMX_KC 1024
#define FRUGL_AMX_PARTS 3
#define FRUGL_AMX_FN                                                                         \
    static __attribute__((target("avx512f,avx512bw,avx512vl,avx512bf16,amx-tile,amx-bf16")))

/* Whether the processor has AMX with bf16 and AVX-512 with bf16 and the system
 * lets this process use the tiles, which Linux wants to be asked for. */
static inline int frugl_amx_ready(void)
{
    static int known; /* 0 before the first call, then 1 or 2 */
    int ready = __atomic_load_n(&known, __ATOMIC_RELAXED);
    if (ready == 0) {
        /* The states that the system saves: AVX, AVX-512 and the tiles. */
        const unsigned states = 0x600e6;
        unsigned a = 0, b = 0, c = 0, d = 0, a1 = 0, b1, c1, d1, low = 0, high;
        if (__get_cpuid(1, &a, &b, &c, &d) && (c >> 27 & 1))
            __asm__("xgetbv" : "=a"(low), "=d"(high) : "c"(0));
        a = b = c = d = 0;
        if (__get_cpuid_count(7, 0, &a, &b, &c, &d) && a >= 1)
            __cpuid_count(7, 1, a1, b1, c1, d1);
        ready = 1;
        /* AVX512F, BW and VL, AMX-BF16 and its tiles, AVX512-BF16. The call is
         * arch_prctl(ARCH_REQ_XCOMP_PERM, XFEATURE_XTILEDATA). */
        if ((low & states) == states && (b >> 16 & 1) && (b >> 30 & 1) && (b >> 31 & 1) &&
            (d >> 22 & 1) && (d >> 24 & 1) && (a1 >> 5 & 1) &&
            syscall(SYS_arch_prctl, 0x1023, 18) == 0)
            ready = 2;
        __atomic_store_n(&known, ready, __ATOMIC_RELAXED);
    }
    return ready == 2;
}

/* Values [k0, k0 + kc) of k of the GEMM g. ap has op(A) for them, with zeros up
 * to kp values, a multiple of 32, and up to a multiple of 16 rows. Each value
 * takes FRUGL_AMX_PARTS of bf16. */
typedef struct {
    int status; /* first, as in frugl_gemm */
    const frugl_gemm *g;
    int k0, kc, kp;
    uint16_t *ap;
} frugl_amx;

/* The 32 values of two registers in bf16. */
FRUGL_AMX_FN inline __m512i frugl_amx_round(__m512 low, __m512 high)
{
    __m512bh both = _mm512_cvtne2ps_pbh(high, low);
    __m512i v;
    memcpy(&v, &both, sizeof v);
    return v;
}

/* 16 bf16 values as floats. */
FRUGL_AMX_FN inline __m512 frugl_amx_widen(__m256i v)
{
    return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(v), 16));
}

/* v without the bf16 values near, and 0 where they are infinite. */
FRUGL_AMX_FN inline __m512 frugl_amx_rest(__m512 v, __m256i near)
{
    __m512 w = frugl_amx_widen(near);
    __mmask16 finite = _mm512_cmp_ps_mask(_mm512_abs_ps(w), _mm512_set1_ps(INFINITY), _CMP_LT_OQ);
    return _mm512_maskz_sub_ps(finite, v, w);
}

/* Packs panels [lo, hi) of 16 rows of alpha * A. A tile is 16 rows of 32
 * values. A panel has FRUGL_AMX_PARTS tiles for every 32 values of k. */
FRUGL_AMX_FN void frugl_amx_pack_a(uint8_t *args, ptrdiff_t lo, ptrdiff_t hi, int *status)
{
    const frugl_amx *x = (const frugl_amx *)args;
    const frugl_gemm *g = x->g;
    const __m512 alpha = _mm512_set1_ps(g->alpha);
    ptrdiff_t i;
    int l, part;
    (void)status;
    for (i = lo * 16; i < hi * 16; i++) {
        uint16_t *to = x->ap + i / 16 * 16 * FRUGL_AMX_PARTS * x->kp + i % 16 * 32;
        const float *a = g->a + (i < g->m ? i : 0) * g->lda + x->k0;
        for (l = 0; l < x->kp; l += 32) {
            int n = i >= g->m ? 0 : x->kc - l < 32 ? x->kc - l : 32;
            __mmask32 some = n == 32 ? 0xffffffffu : (1u << n) - 1;
            __m512 low = _mm512_mul_ps(alpha, _mm512_maskz_loadu_ps((__mmask16)some, a + l));
            __m512 high = _mm512_mul_ps(
                alpha, _mm512_maskz_loadu_ps((__mmask16)(some >> 16), a + l + 16));
            FRUGL_UNROLL for (part = 0; part < FRUGL_AMX_PARTS; part++, to += 512) {
                __m512i near = frugl_amx_round(low, high);
                _mm512_storeu_si512(to, near);
                low = frugl_amx_rest(low, _mm512_castsi512_si256(near));
                high = frugl_amx_rest(high, _mm512_extracti64x4_epi64(near, 1));
            }
        }
    }
}

/* Transposes the 16 x 16 pairs of values in v. */
FRUGL_AMX_FN inline void frugl_amx_turn(__m512i *v)
{
    __m512i t[16];
    int i;
    for (i = 0; i < 16; i += 2) {
        t[i] = _mm512_unpacklo_epi32(v[i], v[i + 1]);
        t[i + 1] = _mm512_unpackhi_epi32(v[i], v[i + 1]);
    }
    for (i = 0; i < 16; i += 4) {
        v[i] = _mm512_unpacklo_epi64(t[i], t[i + 2]);
        v[i + 1] = _mm512_unpackhi_epi64(t[i], t[i + 2]);
        v[i + 2] = _mm512_unpacklo_epi64(t[i + 1], t[i + 3]);
        v[i + 3] = _mm512_unpackhi_epi64(t[i + 1], t[i + 3]);
    }
    for (i = 0; i < 4; i++) {
        t[i] = _mm512_shuffle_i32x4(v[i], v[i + 4], 0x88);
        t[i + 4] = _mm512_shuffle_i32x4(v[i], v[i + 4], 0xdd);
        t[i + 8] = _mm512_shuffle_i32x4(v[i + 8], v[i + 12], 0x88);
        t[i + 12] = _mm512_shuffle_i32x4(v[i + 8], v[i + 12], 0xdd);
    }
    for (i = 0; i < 8; i++) {
        v[i] = _mm512_shuffle_i32x4(t[i], t[i + 8], 0x88);
        v[i + 8] = _mm512_shuffle_i32x4(t[i], t[i + 8], 0xdd);
    }
}

/* Packs nr <= 16 columns of op(B) from j on, with zeros up to 16. A row of a
 * tile has the values of k two by two for each column. */
FRUGL_AMX_FN void frugl_amx_pack_b(const frugl_amx *x, int j, int nr, uint16_t *to)
{
    const frugl_gemm *g = x->g;
    const uint16_t *b = g->bh + (g->tb ? (ptrdiff_t)j * g->ldb + x->k0
                                       : (ptrdiff_t)x->k0 * g->ldb + j);
    const __mmask16 cols = (__mmask16)((1u << nr) - 1);
    __m512i v[16];
    int l, r;
    for (l = 0; l < x->kp; l += 32, to += 512) {
        int n = x->kc - l < 32 ? x->kc - l : 32;
        __mmask32 some = n == 32 ? 0xffffffffu : (1u << n) - 1;
        for (r = 0; r < 16; r++) {
            const uint16_t *at = b + (ptrdiff_t)(l + 2 * r) * g->ldb;
            v[r] = _mm512_setzero_si512();
            if (g->tb && r < nr)
                v[r] = _mm512_maskz_loadu_epi16(some, b + (ptrdiff_t)r * g->ldb + l);
            if (!g->tb && 2 * r < n)
                v[r] = _mm512_cvtepu16_epi32(_mm256_maskz_loadu_epi16(cols, at));
            if (!g->tb && 2 * r + 1 < n) {
                __m256i next = _mm256_maskz_loadu_epi16(cols, at + g->ldb);
                v[r] = _mm512_or_si512(v[r], _mm512_slli_epi32(_mm512_cvtepu16_epi32(next), 16));
            }
        }
        if (g->tb)
            frugl_amx_turn(v);
        memcpy(to, v, sizeof v);
    }
}

/* Adds the products of na panels of A and nb of B, one or two each, to the
 * block of 16 * na rows and 16 * nb columns at c. The first pass starts from
 * 0. The numbers of the tiles have to be constants. */
FRUGL_AMX_FN inline void frugl_amx_block(int na, int nb, int first, int kp, const uint16_t *a,
                                         const uint16_t *b, float *c, ptrdiff_t ldc)
{
    ptrdiff_t row = ldc * (ptrdiff_t)sizeof(float), next = 16 * (ptrdiff_t)kp, t;
    float *down = c + 16 * ldc;
    _tile_zero(0);
    _tile_zero(1);
    _tile_zero(2);
    _tile_zero(3);
    if (!first) {
        _tile_loadd(0, c, row);
        if (nb > 1)
            _tile_loadd(1, c + 16, row);
        if (na > 1)
            _tile_loadd(2, down, row);
        if (na > 1 && nb > 1)
            _tile_loadd(3, down + 16, row);
    }
    for (t = 0; t < next; t += 512) {
        int part;
        _tile_loadd(6, b + t, 64);
        if (nb > 1)
            _tile_loadd(7, b + next + t, 64);
        FRUGL_UNROLL for (part = 0; part < FRUGL_AMX_PARTS; part++) {
            const uint16_t *at = a + FRUGL_AMX_PARTS * t + part * 512;
            _tile_loadd(4, at, 64);
            _tile_dpbf16ps(0, 4, 6);
            if (nb > 1)
                _tile_dpbf16ps(1, 4, 7);
            if (na < 2)
                continue;
            _tile_loadd(5, at + FRUGL_AMX_PARTS * next, 64);
            _tile_dpbf16ps(2, 5, 6);
            if (nb > 1)
                _tile_dpbf16ps(3, 5, 7);
        }
    }
    _tile_stored(0, c, row);
    if (nb > 1)
        _tile_stored(1, c + 16, row);
    if (na > 1)
        _tile_stored(2, down, row);
    if (na > 1 && nb > 1)
        _tile_stored(3, down + 16, row);
}

/* Computes blocks [lo, hi) of 32 columns of C. */
FRUGL_AMX_FN void frugl_amx_cols(uint8_t *args, ptrdiff_t lo, ptrdiff_t hi, int *status)
{
    const frugl_amx *x = (const frugl_amx *)args;
    const frugl_gemm *g = x->g;
    /* The configuration of the tiles: each has 16 rows of 64 bytes. */
    struct {
        uint8_t palette, start, zero[14];
        uint16_t bytes[16];
        uint8_t rows[16];
    } tiles = {1, 0, {0}, {64, 64, 64, 64, 64, 64, 64, 64}, {16, 16, 16, 16, 16, 16, 16, 16}};
    __attribute__((aligned(64))) uint16_t bp[2 * 16 * FRUGL_AMX_KC];
    __attribute__((aligned(64))) float part[32][32];
    int first = x->k0 == 0, i, r;
    ptrdiff_t t;
    (void)status;
    _tile_loadconfig(&tiles);
    for (t = lo; t < hi; t++) {
        int j = (int)t * 32, nr = g->n - j < 32 ? g->n - j : 32, nb = nr > 16 ? 2 : 1;
        frugl_amx_pack_b(x, j, nr < 16 ? nr : 16, bp);
        if (nb > 1)
            frugl_amx_pack_b(x, j + 16, nr - 16, bp + 16 * x->kp);
        for (i = 0; i < g->m; i += 32) {
            int mr = g->m - i < 32 ? g->m - i : 32, na = mr > 16 ? 2 : 1;
            const uint16_t *ap = x->ap + FRUGL_AMX_PARTS * (ptrdiff_t)i * x->kp;
            float *c = g->c + (ptrdiff_t)i * g->ldc + j;
            if (mr % 16 == 0 && nr % 16 == 0) {
                frugl_amx_block(na, nb, first, x->kp, ap, bp, c, g->ldc);
                continue;
            }
            memset(part, 0, sizeof part);
            for (r = 0; !first && r < mr; r++)
                memcpy(part[r], c + r * (ptrdiff_t)g->ldc, sizeof(float) * (size_t)nr);
            frugl_amx_block(na, nb, first, x->kp, ap, bp, part[0], 32);
            for (r = 0; r < mr; r++)
                memcpy(c + r * (ptrdiff_t)g->ldc, part[r], sizeof(float) * (size_t)nr);
        }
    }
    _tile_release();
}

/* As frugl_gemm_each. */
static inline void frugl_amx_each(frugl_pool *pool, frugl_rows_fn fn, frugl_amx *x,
                                  ptrdiff_t count, int each)
{
    if (pool && count > 1)
        frugl_parallel_in(pool, fn, (uint8_t *)x, count, each);
    else
        fn((uint8_t *)x, 0, count, &x->status);
}

/* Runs the GEMM g with AMX. Returns 0 and does nothing without it, for another
 * shape than that of a weight and without memory for op(A). */
static inline int frugl_amx_run(frugl_pool *pool, const frugl_gemm *g)
{
    frugl_amx x;
    void *base;
    ptrdiff_t panels = ((ptrdiff_t)g->m + 15) / 16;
    int most = g->k < FRUGL_AMX_KC ? (g->k + 31) / 32 * 32 : FRUGL_AMX_KC;
    if (!g->bh || g->ta || g->beta != 0.0f || g->n < 1 || g->k < 1 || !frugl_amx_ready())
        return 0;
    x.status = FRUGL_OK, x.g = g;
    x.ap = (uint16_t *)frugl_gemm_room(panels * 8 * FRUGL_AMX_PARTS * most, &base);
    if (!x.ap)
        return 0;
    for (x.k0 = 0; x.k0 < g->k; x.k0 += FRUGL_AMX_KC) {
        x.kc = g->k - x.k0 < FRUGL_AMX_KC ? g->k - x.k0 : FRUGL_AMX_KC;
        x.kp = (x.kc + 31) / 32 * 32;
        frugl_amx_each(pool, frugl_amx_pack_a, &x, panels, 1);
        frugl_amx_each(pool, frugl_amx_cols, &x, ((ptrdiff_t)g->n + 31) / 32,
                       FRUGL_TILES_PER_THREAD);
    }
    free(base);
    return 1;
}
#endif

/* Runs the GEMM g whose B is in bf16 or quantized, split over the pool's threads
 * if there is a pool. */
static inline void frugl_narrow_run(frugl_pool *pool, frugl_gemm *g)
{
#if defined(FRUGL_GEMM_BLAS)
#if defined(FRUGL_GEMM_CBLAS)
#if defined(FRUGL_AMX)
    if (g->m > FRUGL_BF16_DOT_ROWS && frugl_amx_run(pool, g))
        return;
#endif
#if defined(FRUGL_FMA)
    if (frugl_prompt_run(pool, g))
        return;
#if defined(FRUGL_GEMM_VECTORS)
    /* A training step that reads frozen weights. */
    if (g->m > FRUGL_BF16_DOT_ROWS || !g->tb) {
        frugl_gemm_run(pool, g);
        return;
    }
#endif
#endif
    if (pool && frugl_narrow_runs(pool, g))
        return;
#endif
    if (g->m > FRUGL_BF16_DOT_ROWS || !g->tb) {
        ptrdiff_t cols = FRUGL_BF16_FLOATS / (g->k > 0 ? g->k : 1);
#if defined(FRUGL_BF16_COLS)
        if (cols < FRUGL_BF16_COLS) {
            cols = FRUGL_BF16_COLS_FLOATS / (g->k > 0 ? g->k : 1);
            cols = cols > FRUGL_BF16_COLS ? FRUGL_BF16_COLS : cols;
        }
#endif
        g->tiles_m = cols < 1 ? 1 : cols;
#if !defined(FRUGL_GEMM_CBLAS)
        /* Accelerate runs its own threads, as in frugl_sgemm_split, so the
         * blocks of a larger GEMM run here one after another. */
        pool = NULL;
#endif
        frugl_gemm_each(pool, frugl_bf16_blocks, g, (g->n + g->tiles_m - 1) / g->tiles_m,
                        FRUGL_BLOCKS_PER_THREAD);
    } else
        frugl_gemm_each(pool, frugl_bf16_dot_cols, g, g->n, FRUGL_BLOCKS_PER_THREAD);
#else
    frugl_gemm_run(pool, g);
#endif
}

/* frugl_sgemm_bf16 with its blocks split over the pool's threads. */
FRUGL_GEMM_FN void frugl_sgemm_bf16_split(frugl_pool *pool, int ta, int tb, int m, int n, int k,
                                          float alpha, const float *a, int lda,
                                          const uint16_t *b, int ldb, float beta, float *c,
                                          int ldc)
{
    frugl_gemm g;
    frugl_gemm_init(&g, ta, tb, m, n, k, alpha, a, lda, NULL, ldb, beta, c, ldc);
    g.bh = b;
    frugl_narrow_run(pool, &g);
}

FRUGL_GEMM_FN void frugl_sgemm_bf16(int ta, int tb, int m, int n, int k, float alpha,
                                    const float *a, int lda, const uint16_t *b, int ldb,
                                    float beta, float *c, int ldc)
{
    frugl_sgemm_bf16_split(NULL, ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
}

/* C = alpha * op(A) * op(B) + beta * C with B in q8 (q = 0), q4 (q = 1), ternary
 * (q = 2) or fp4 (q = 3), as a param that a model keeps quantized: codes b and scales s. It runs as
 * the bf16 GEMM does, with each value of B widened by frugl_gemm_b, so
 * the portable GEMM gives the same bits as frugl_sgemm on the widened B.
 * The dot products of a few rows of C use frugl_q_dot. */
FRUGL_GEMM_FN void frugl_sgemm_q_split(frugl_pool *pool, int q, int ta, int tb, int m, int n,
                                       int k, float alpha, const float *a, int lda,
                                       const uint8_t *b, const uint16_t *s, int ldb, float beta,
                                       float *c, int ldc)
{
    frugl_gemm g;
    frugl_gemm_init(&g, ta, tb, m, n, k, alpha, a, lda, NULL, ldb, beta, c, ldc);
    frugl_gemm_quantized(&g, q, b, s);
    frugl_narrow_run(pool, &g);
}

FRUGL_GEMM_FN void frugl_sgemm_q(int q, int ta, int tb, int m, int n, int k, float alpha,
                                 const float *a, int lda, const uint8_t *b, const uint16_t *s,
                                 int ldb, float beta, float *c, int ldc)
{
    frugl_sgemm_q_split(NULL, q, ta, tb, m, n, k, alpha, a, lda, b, s, ldb, beta, c, ldc);
}

/* GEMMs that each pick their B from a table of matrices, as the tokens of a
 * mixture of experts do. */
typedef struct {
    int status; /* first, as in frugl_gemm */
    const frugl_gemm *g; /* the GEMM of the first batch with the first matrix */
    int kind;
    ptrdiff_t next_a, next_b, next_c;
    const int32_t *ix;
    ptrdiff_t next_ix, bound;
    /* The batches, those with the same matrix next to each other, and where
     * those of each matrix start. */
    const int *order, *start;
    /* With `keep`, the place of each matrix in the memory and the order to
     * take those of `start` in. */
    const frugl_keep *keep;
    int table;
    const int *slot, *turn;
} frugl_picks;

/* g with the matrix that batch p picks. */
static inline frugl_gemm frugl_picked(const frugl_picks *x, ptrdiff_t p, int *status)
{
    frugl_gemm g = *x->g;
    ptrdiff_t at = frugl_index(status, x->ix[p * x->next_ix], x->bound);
    if (x->keep) {
        at = x->slot[at];
        if (x->keep->wait(x->keep->on, x->table, (int)at))
            *status = FRUGL_ERR_DISK;
    }
    at *= x->next_b;
    if (x->kind == 0)
        g.b += at;
    else if (x->kind == 1)
        g.bh += at;
    else
        g.bq += at * g.bits / 8, g.bs += at / (g.bits == 2 ? FRUGL_TERNARY_BLOCK : FRUGL_QBLOCK);
    return g;
}

/* Runs g on this thread. */
static inline void frugl_picked_run(frugl_gemm *g)
{
    if (!g->b)
        frugl_narrow_run(NULL, g);
    else if (g->m <= 8 && !g->ta && g->tb)
        frugl_sgemm_few(0, 1, g->m, g->n, g->k, g->alpha, g->a, g->lda, g->b, g->ldb, g->beta,
                        g->c, g->ldc);
    else
        frugl_sgemm(g->ta, g->tb, g->m, g->n, g->k, g->alpha, g->a, g->lda, g->b, g->ldb, g->beta,
                    g->c, g->ldc);
}

/* Batches [lo, hi), one after another. */
static inline void frugl_picked_each(uint8_t *args, ptrdiff_t lo, ptrdiff_t hi, int *status)
{
    const frugl_picks *x = (const frugl_picks *)args;
    ptrdiff_t p;
    for (p = lo; p < hi; p++) {
        frugl_gemm g = frugl_picked(x, p, status);
        g.a += p * x->next_a, g.c += p * x->next_c;
        frugl_picked_run(&g);
    }
}

/* The most floats of A and C that a thread copies for a GEMM of joined batches,
 * 4 MiB. The plan does not count them. */
#define FRUGL_PICKED_FLOATS (1 << 20)

/* The batches of matrices [lo, hi) of x->start. Those of a matrix are GEMMs
 * with the rows of as many as FRUGL_PICKED_FLOATS holds, which are copied next
 * to each other. */
static inline void frugl_picked_joined(uint8_t *args, ptrdiff_t lo, ptrdiff_t hi, int *status)
{
    const frugl_picks *x = (const frugl_picks *)args;
    int m = x->g->m, n = x->g->n, k = x->g->k, r;
    ptrdiff_t each = (ptrdiff_t)m * ((ptrdiff_t)k + n), t, u, i, first, end;
    ptrdiff_t most = each < FRUGL_PICKED_FLOATS ? FRUGL_PICKED_FLOATS / each : 1;
    for (u = lo; u < hi; u++) {
        t = x->turn ? x->turn[u] : u;
        for (first = x->start[t]; first < x->start[t + 1]; first = end) {
            const int *p = x->order + first;
            ptrdiff_t left = x->start[t + 1] - first, count = left < most ? left : most;
            float *a = count > 1 ? (float *)malloc(sizeof(float) * (size_t)(count * each)) : NULL;
            float *c = a + (a ? count * m * k : 0);
            frugl_gemm g = frugl_picked(x, *p, status);
            end = first + count;
            if (!a) {
                for (i = 0; i < count; i++)
                    frugl_picked_each(args, p[i], p[i] + 1, status);
                continue;
            }
            for (i = 0; i < count; i++)
                for (r = 0; r < m; r++)
                    memcpy(a + (i * m + r) * k, g.a + p[i] * x->next_a + (ptrdiff_t)r * g.lda,
                           sizeof(float) * (size_t)k);
            g.a = a, g.lda = k, g.c = c, g.ldc = n, g.m = (int)(count * m);
            frugl_picked_run(&g);
            for (i = 0; i < count; i++)
                for (r = 0; r < m; r++)
                    memcpy(x->g->c + p[i] * x->next_c + (ptrdiff_t)r * x->g->ldc,
                           c + (i * m + r) * n, sizeof(float) * (size_t)n);
            free(a);
        }
    }
}

/* For each batch p: C = alpha * op(A) * op(B) + beta * C, where B is matrix
 * ix[p * next_ix] of the `bound` ones at b. A, B and C of the next batch or
 * matrix start next_a, next_b and next_c values later. The kind of B is 0 for
 * f32, 1 for bf16, 2 for q8, 3 for q4, 4 for ternary and 5 for fp4, with the
 * scales s for the last four.
 *
 * Each batch has few rows, often the one of a token, and reading B takes
 * longer than multiplying it. So the batches that pick a matrix run as one GEMM
 * where they can, and the pool takes several matrices at once. The portable
 * GEMM gives each row the same bits alone or with others.
 *
 * With `keep` the matrices from `first` on of its `table` lie on the disk, and
 * b and s are the places in the memory for those that are brought. */
FRUGL_GEMM_FN void frugl_sgemm_picked(frugl_pool *pool, int *status, const frugl_keep *keep,
                                      int table, int first, const int32_t *ix,
                                      ptrdiff_t next_ix, ptrdiff_t bound, ptrdiff_t batch,
                                      int kind, int ta, int tb, int m, int n, int k, float alpha,
                                      const float *a, ptrdiff_t next_a, int lda, const void *b,
                                      const uint16_t *s, ptrdiff_t next_b, int ldb, float beta,
                                      float *c, ptrdiff_t next_c, int ldc)
{
    frugl_gemm g;
    frugl_picks x;
    frugl_rows_fn fn = frugl_picked_each;
    ptrdiff_t count = batch, p, t;
    int *start = NULL, *order, *ids;
    int join = !ta && beta == 0.0f && m > 0 && batch > 1 && batch <= INT32_MAX / m;
    frugl_gemm_init(&g, ta, tb, m, n, k, alpha, a, lda, NULL, ldb, beta, c, ldc);
    if (kind == 0)
        g.b = (const float *)b;
    else if (kind == 1)
        g.bh = (const uint16_t *)b;
    else
        frugl_gemm_quantized(&g, kind - 2, (const uint8_t *)b, s);
    x.status = FRUGL_OK, x.g = &g, x.kind = kind;
    x.next_a = next_a, x.next_b = next_b, x.next_c = next_c;
    x.ix = ix, x.next_ix = next_ix, x.bound = bound, x.order = x.start = NULL;
    x.keep = keep, x.table = table, x.slot = x.turn = NULL;
    if (join || keep)
        start = (int *)malloc(sizeof(int) *
                              ((size_t)bound * (keep ? 4 : 1) + 2 + (size_t)batch));
    if (keep && !start) {
        *status = FRUGL_ERR_DISK;
        return;
    }
    if (start) {
        memset(start, 0, sizeof(int) * ((size_t)bound + 2));
        /* A counting sort: start[i + 1] becomes the place of the next batch
         * that picks matrix i. */
        order = start + bound + 2;
        for (p = 0; p < batch; p++)
            start[frugl_index(&x.status, ix[p * next_ix], bound) + 2]++;
        for (t = 2; t < bound + 2; t++)
            start[t] += start[t - 1];
        for (p = 0; p < batch; p++)
            order[start[frugl_index(&x.status, ix[p * next_ix], bound) + 1]++] = (int)p;
        /* Only the matrices that a batch picks. */
        for (count = 0, t = 1; t <= bound; t++)
            if (start[t] > start[count])
                start[++count] = start[t];
        if (keep) {
            ids = order + batch;
            for (t = 0; t < count; t++)
                ids[t] = (int)frugl_index(&x.status, ix[order[start[t]] * next_ix], bound);
            keep->need(keep->on, table, first, (int)count, ids, ids + bound, ids + 2 * bound);
            x.slot = ids + bound, x.turn = ids + 2 * bound;
        }
        if (join)
            x.order = order, x.start = start, fn = frugl_picked_joined;
        else
            count = batch;
    }
    frugl_parallel_in(pool, fn, (uint8_t *)&x, count, FRUGL_TILES_PER_THREAD);
    if (x.status != FRUGL_OK)
        *status = x.status;
    free(start);
}
#endif

#if defined(FRUGL_CONV)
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
    ptrdiff_t chans; /* the filters of a block, for the gradient of w */
    /* Memory of `floats` floats for each thread, in `room`, and a bit for each that a
     * thread has now. */
    void *room;
    float *own;
    ptrdiff_t floats;
    int slots;
    unsigned long long used;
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
    g.a = a, g.b = b, g.out = out, g.parts = 1, g.chans = 0;
    g.room = NULL, g.own = NULL, g.floats = 0, g.slots = 0, g.used = 0;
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

#if defined(__GNUC__) && !defined(FRUGL_CONV_GEMM) &&                                              \
    (!defined(FRUGL_GEMM_BLAS) ||                                                                  \
     (defined(FRUGL_GEMM_CBLAS) &&                                                                 \
      (defined(__AVX512F__) || (defined(__AVX__) && defined(__FMA__)))))
/* Convolutions that read the pixels where they lie instead of unfolding them,
 * which took as long as the GEMMs. Accelerate multiplies faster than these
 * kernels can on macOS, so there and for other compilers the GEMMs above run.
 * So they do next to another library if the C is compiled without FMA, which
 * the library finds out for itself when it runs.
 * FRUGL_CONV_GEMM asks for them elsewhere.
 *
 * The three kernels are one. A tile holds the sums of FRUGL_TILE outputs, each
 * for two vectors of channels, in registers. For each k in the order of
 * Op::Conv2d it adds one number of every output's own place in an image times
 * two vectors that all outputs share. So each sum adds the same products in the
 * same order as the GEMM and the result depends on neither the tiles nor the
 * threads. What the vectors hold is packed first: the filters for y and for the
 * gradient of x, and dy for the gradient of w. */
#define FRUGL_CONV_DIRECT 1

#if defined(__AVX512F__)
#define FRUGL_LANES 16
#define FRUGL_LOW 0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23
#define FRUGL_HIGH 8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31
#elif defined(__AVX__)
#define FRUGL_LANES 8
#define FRUGL_LOW 0, 8, 1, 9, 2, 10, 3, 11
#define FRUGL_HIGH 4, 12, 5, 13, 6, 14, 7, 15
#else
#define FRUGL_LANES 4
#define FRUGL_LOW 0, 4, 1, 5
#define FRUGL_HIGH 2, 6, 3, 7
#endif
#define FRUGL_WIDE (2 * FRUGL_LANES)
/* Even. The sums, the two vectors and a number fit in 32 or 16 registers. */
#if defined(__AVX512F__) || defined(__aarch64__)
#define FRUGL_TILE 14
#else
#define FRUGL_TILE 6
#endif
/* The outputs whose sums are kept until they are written, so that each channel
 * gets a run of them. Planes often lie a multiple of 4096 bytes apart, where
 * writes to many of them in turn push each other out of the L1 cache. */
#define FRUGL_GROUP (8 * FRUGL_TILE)
/* The floats of a thread's memory for dy, and the most it may take. */
#define FRUGL_CONV_ROOM 24576
#define FRUGL_CONV_MOST 131072

typedef float frugl_vec __attribute__((vector_size(4 * FRUGL_LANES), aligned(4), may_alias));
#if defined(__clang__)
#define FRUGL_MIX(a, b, ...) __builtin_shufflevector(a, b, __VA_ARGS__)
#else
typedef int frugl_ints __attribute__((vector_size(4 * FRUGL_LANES)));
#define FRUGL_MIX(a, b, ...) __builtin_shuffle(a, b, (frugl_ints){__VA_ARGS__})
#endif

/* s + x * w. The portable GEMM rounds the product, as the interpreter does. A
 * library rounds only the sum, so next to one this may too. */
#if defined(FRUGL_GEMM_BLAS) && defined(__AVX512F__)
#define FRUGL_ADD(s, x, w) (frugl_vec) _mm512_fmadd_ps(_mm512_set1_ps(x), (__m512)(w), (__m512)(s))
#elif defined(FRUGL_GEMM_BLAS) && defined(__AVX__) && defined(__FMA__)
#define FRUGL_ADD(s, x, w) (frugl_vec) _mm256_fmadd_ps(_mm256_set1_ps(x), (__m256)(w), (__m256)(s))
#else
#define FRUGL_ADD(s, x, w) ((s) + (x) * (w))
#endif

/* How far from an output's own place the numbers lie that k visits: three loops,
 * the last one innermost. A tile reads them from a table, as the innermost loop
 * of a 3x3 filter is too short to start a loop of the tile for. The table and
 * the vectors for FRUGL_CONV_ROWS of k fit in the L1 cache. */
typedef struct {
    ptrdiff_t start, n[3], step[3];
} frugl_walk;

/* Adds the products of k numbers for a tile of `rows` outputs to the sums, which
 * lie FRUGL_WIDE apart. w holds one vector for each k, or two. */
static inline __attribute__((always_inline)) void
frugl_conv_tile(int rows, int two, ptrdiff_t k, const ptrdiff_t *at, const float *const *from,
                const float *w, float *sums)
{
    frugl_vec s[FRUGL_TILE], t[FRUGL_TILE];
    ptrdiff_t i;
    int r;
    FRUGL_UNROLL for (r = 0; r < rows; r++) {
        s[r] = *(const frugl_vec *)(sums + r * FRUGL_WIDE);
        if (two)
            t[r] = *(const frugl_vec *)(sums + r * FRUGL_WIDE + FRUGL_LANES);
    }
    for (i = 0; i < k; i++, w += two ? FRUGL_WIDE : FRUGL_LANES) {
        const frugl_vec *v = (const frugl_vec *)w;
        FRUGL_UNROLL for (r = 0; r < rows; r++) {
            float x = from[r][at[i]];
            s[r] = FRUGL_ADD(s[r], x, v[0]);
            if (two)
                t[r] = FRUGL_ADD(t[r], x, v[1]);
        }
    }
    FRUGL_UNROLL for (r = 0; r < rows; r++) {
        *(frugl_vec *)(sums + r * FRUGL_WIDE) = s[r];
        if (two)
            *(frugl_vec *)(sums + r * FRUGL_WIDE + FRUGL_LANES) = t[r];
    }
}

/* The tiles of `count` outputs for `chans` channels. A last tile that is not
 * full computes its last output more than once, so `from` and `sums` have room
 * for whole tiles. */
static FRUGL_APART void frugl_conv_tiles(const frugl_walk *walk, const float **from,
                                         ptrdiff_t count, ptrdiff_t chans, const float *w,
                                         float *sums)
{
    ptrdiff_t at[FRUGL_CONV_ROWS], all = walk->n[0] * walk->n[1] * walk->n[2];
    ptrdiff_t i, k, k0, a = 0, b = 0, c = 0, half = FRUGL_TILE / 2;
    int two = chans > FRUGL_LANES;
    for (i = count; i % half; i++)
        from[i] = from[count - 1];
    for (k0 = 0; k0 < all; k0 += k, w += k * (two ? FRUGL_WIDE : FRUGL_LANES)) {
        k = frugl_min(FRUGL_CONV_ROWS, all - k0);
        for (i = 0; i < k; i++) {
            at[i] = walk->start + a * walk->step[0] + b * walk->step[1] + c * walk->step[2];
            if (++c == walk->n[2]) {
                c = 0;
                if (++b == walk->n[1])
                    b = 0, a++;
            }
        }
        for (i = 0; i < count; i += FRUGL_TILE) {
            const float *const *f = from + i;
            float *s = sums + i * FRUGL_WIDE;
            if (count - i > half && two)
                frugl_conv_tile(FRUGL_TILE, 1, k, at, f, w, s);
            else if (count - i > half)
                frugl_conv_tile(FRUGL_TILE, 0, k, at, f, w, s);
            else if (two)
                frugl_conv_tile(FRUGL_TILE / 2, 1, k, at, f, w, s);
            else
                frugl_conv_tile(FRUGL_TILE / 2, 0, k, at, f, w, s);
        }
    }
}

/* Element (r, c) of rows x cols at `from`, with rows lf apart, goes to (c, r) at
 * `to`, with rows lt apart. */
static inline void frugl_turn(const float *from, ptrdiff_t lf, ptrdiff_t rows, ptrdiff_t cols,
                              float *to, ptrdiff_t lt)
{
    ptrdiff_t r, c, r1 = rows - rows % FRUGL_LANES, c1 = cols - cols % FRUGL_LANES;
    int i, n;
    for (c = 0; c < c1; c += FRUGL_LANES)
        for (r = 0; r < r1; r += FRUGL_LANES) {
            frugl_vec v[FRUGL_LANES], u[FRUGL_LANES];
            FRUGL_UNROLL for (i = 0; i < FRUGL_LANES; i++)
                v[i] = *(const frugl_vec *)(from + (r + i) * lf + c);
            /* Each round pairs row i with row i + FRUGL_LANES / 2. */
            FRUGL_UNROLL for (n = 1; n < FRUGL_LANES; n *= 2) {
                FRUGL_UNROLL for (i = 0; i < FRUGL_LANES / 2; i++) {
                    u[2 * i] = FRUGL_MIX(v[i], v[i + FRUGL_LANES / 2], FRUGL_LOW);
                    u[2 * i + 1] = FRUGL_MIX(v[i], v[i + FRUGL_LANES / 2], FRUGL_HIGH);
                }
                FRUGL_UNROLL for (i = 0; i < FRUGL_LANES; i++)
                    v[i] = u[i];
            }
            FRUGL_UNROLL for (i = 0; i < FRUGL_LANES; i++)
                *(frugl_vec *)(to + (c + i) * lt + r) = v[i];
        }
    for (c = 0; c < cols; c++)
        for (r = c < c1 ? r1 : 0; r < rows; r++)
            to[c * lt + r] = from[r * lf + c];
}

/* The channels of the block of up to `most` at c0 of c, and those it has room
 * for. */
static inline ptrdiff_t frugl_conv_chans(ptrdiff_t c, ptrdiff_t c0, ptrdiff_t most,
                                         ptrdiff_t *wide)
{
    ptrdiff_t chans = frugl_min(most, c - c0);
    *wide = chans > FRUGL_LANES ? FRUGL_WIDE : FRUGL_LANES;
    return chans;
}

/* Packs `rows` channels of k floats at `from` as k rows of `wide`, with zeros
 * for the channels that there are not. */
static inline void frugl_conv_block(const float *from, ptrdiff_t lf, ptrdiff_t rows, ptrdiff_t k,
                                    ptrdiff_t wide, float *to)
{
    ptrdiff_t i, l;
    frugl_turn(from, lf, rows, k, to, wide);
    for (i = 0; rows < wide && i < k; i++)
        for (l = rows; l < wide; l++)
            to[i * wide + l] = 0.0f;
}

/* Tiles [lo, hi) of the places of all images of y. g->a holds the filters in
 * blocks of FRUGL_WIDE, each as [c, p, q, o]. */
static inline void frugl_direct_y(uint8_t *args, ptrdiff_t lo, ptrdiff_t hi, int *status)
{
    const frugl_conv *g = (const frugl_conv *)args;
    float sums[FRUGL_GROUP * FRUGL_WIDE] __attribute__((aligned(64)));
    const float *from[FRUGL_GROUP];
    ptrdiff_t places = (ptrdiff_t)g->oh * g->ow, image = (ptrdiff_t)g->c * g->h * g->w;
    ptrdiff_t k = (ptrdiff_t)g->c * g->kh * g->kw, i, i0, i1, m, o, wide;
    ptrdiff_t end = frugl_min(hi * FRUGL_TILE, g->n * places);
    /* The places whose pixels fit in the cache. They run for one block of filters
     * after the other, so that few planes of y are written at a time. */
    ptrdiff_t near = FRUGL_CONV_ROOM / ((ptrdiff_t)g->c * g->stride * g->stride * FRUGL_GROUP);
    frugl_walk walk = {0, {g->c, g->kh, g->kw}, {(ptrdiff_t)g->h * g->w, g->w, 1}};
    (void)status;
    near = near > 1 ? near * FRUGL_GROUP : FRUGL_GROUP;
    for (i1 = lo * FRUGL_TILE; i1 < end; i1 += near)
        for (o = 0; o < g->o; o += FRUGL_WIDE) {
            ptrdiff_t chans = frugl_conv_chans(g->o, o, FRUGL_WIDE, &wide);
            for (i0 = i1; i0 < frugl_min(end, i1 + near); i0 += FRUGL_GROUP) {
                ptrdiff_t count = frugl_min(FRUGL_GROUP, end - i0);
                for (i = 0; i < count; i++) {
                    ptrdiff_t j = (i0 + i) % places;
                    from[i] = g->b + (i0 + i) / places * image +
                              (j / g->ow * g->w + j % g->ow) * g->stride;
                }
                memset(sums, 0, sizeof sums);
                frugl_conv_tiles(&walk, from, count, chans, g->a + o * k, sums);
                for (i = 0; i < count; i += m) {
                    ptrdiff_t t = (i0 + i) / places, j = (i0 + i) % places;
                    m = frugl_min(count - i, places - j);
                    frugl_turn(sums + i * FRUGL_WIDE, FRUGL_WIDE, m, chans,
                               g->out + (t * g->o + o) * places + j, places);
                }
            }
        }
}

/* Takes the memory of a thread, which no other thread has now. There is one for
 * each thread of the pool. If the pool was still starting threads when they were
 * counted, a thread waits until another one is done. */
static inline float *frugl_conv_take(frugl_conv *g, int *slot)
{
    unsigned long long used = __atomic_load_n(&g->used, __ATOMIC_RELAXED);
    for (;;) {
        for (*slot = 0; *slot < g->slots && (used >> *slot & 1);)
            ++*slot;
        if (*slot == g->slots)
            used = __atomic_load_n(&g->used, __ATOMIC_RELAXED);
        else if (__atomic_compare_exchange_n(&g->used, &used, used | 1ull << *slot, 0,
                                             __ATOMIC_ACQUIRE, __ATOMIC_RELAXED))
            break;
    }
    return g->own + *slot * g->floats;
}

static inline void frugl_conv_give(frugl_conv *g, int slot)
{
    __atomic_fetch_and(&g->used, ~(1ull << slot), __ATOMIC_RELEASE);
}

/* Rows and columns of zeros above and left of dy that the gradient of x reads,
 * the columns of dy with these and those after it, and the rows of a class that
 * run at a time. That many rows of all planes of dy fit in `floats` floats, or if
 * these are few, enough that most rows of dy are copied once. Returns the floats
 * of a plane of dy for them. */
static inline ptrdiff_t frugl_conv_band(const frugl_conv *g, ptrdiff_t floats, ptrdiff_t *top,
                                        ptrdiff_t *left, ptrdiff_t *cols, ptrdiff_t *band)
{
    int s = g->stride;
    ptrdiff_t rows = (g->h + s - 1) / s, few;
    *top = (g->kh - 1) / s, *left = (g->kw - 1) / s;
    *cols = *left + (g->w + s - 1) / s;
    few = 2 * *top + 4;
    *band = floats / (g->o * *cols) - *top;
    *band = frugl_min(rows, *band > few ? *band : few);
    *band = (rows + (rows + *band - 1) / *band - 1) / ((rows + *band - 1) / *band);
    return (*top + *band) * *cols;
}

/* Parts [lo, hi) of the images of the gradient of x, with the classes of
 * frugl_conv_x. g->a holds the filters class by class in blocks of FRUGL_WIDE
 * channels, each as [o, p, q, c]. */
static inline void frugl_direct_x(uint8_t *args, ptrdiff_t lo, ptrdiff_t hi, int *status)
{
    frugl_conv *g = (frugl_conv *)args;
    float sums[FRUGL_GROUP * FRUGL_WIDE] __attribute__((aligned(64)));
    float turned[FRUGL_GROUP * FRUGL_WIDE];
    const float *from[FRUGL_GROUP];
    ptrdiff_t top, left, cols, band;
    ptrdiff_t plane = frugl_conv_band(g, FRUGL_CONV_ROOM, &top, &left, &cols, &band);
    ptrdiff_t dense = (ptrdiff_t)g->h * g->w, item, o0, o, b, i, i0, m, c, r, j, wide;
    ptrdiff_t os = frugl_min(g->o, g->floats / plane);
    int s = g->stride, p, q, slot;
    float *dy = frugl_conv_take(g, &slot);
    (void)status;
    for (item = lo; item < hi; item++) {
        ptrdiff_t t = item / g->parts, part = item % g->parts, all = (g->h + s - 1) / s;
        /* The rows of the part: other classes than the first may have one less. */
        ptrdiff_t b1 = (all * (part + 1) + g->parts - 1) / g->parts;
        for (b = (all - 1) * part / g->parts; b < b1; b += band)
            for (o0 = 0; o0 < g->o; o0 += os) {
                ptrdiff_t oc = frugl_min(os, g->o - o0);
                const float *a = g->a;
                memset(dy, 0, sizeof(float) * (size_t)(oc * plane));
                for (o = 0; o < oc; o++)
                    for (i = b > top ? 0 : top - b; i < top + band && b - top + i < g->oh; i++)
                        memcpy(dy + o * plane + i * cols + left,
                               g->b + ((t * g->o + o0 + o) * g->oh + b - top + i) * g->ow,
                               sizeof(float) * (size_t)g->ow);
                for (p = 0; p < s && p < g->h; p++)
                    for (q = 0; q < s && q < g->w; q++) {
                        ptrdiff_t kh = p < g->kh ? (g->kh - p + s - 1) / s : 0;
                        ptrdiff_t kw = q < g->kw ? (g->kw - q + s - 1) / s : 0;
                        ptrdiff_t w = (g->w - q + s - 1) / s, places = (g->h - p + s - 1) / s * w;
                        ptrdiff_t start = places * part / g->parts;
                        ptrdiff_t end = frugl_min(places * (part + 1) / g->parts, (b + band) * w);
                        frugl_walk walk = {top * cols + left, {oc, kh, kw}, {plane, -cols, -1}};
                        for (i0 = start > b * w ? start : b * w; i0 < end; i0 += FRUGL_GROUP) {
                            ptrdiff_t count = frugl_min(FRUGL_GROUP, end - i0);
                            for (i = 0; i < count; i++)
                                from[i] = dy + ((i0 + i) / w - b) * cols + (i0 + i) % w;
                            for (c = 0; c < g->c; c += FRUGL_WIDE) {
                                ptrdiff_t chans = frugl_conv_chans(g->c, c, FRUGL_WIDE, &wide);
                                float *x = g->out + (t * g->c + c) * dense + p * g->w + q;
                                memset(sums, 0, sizeof sums);
                                for (i = 0; o0 && i < count; i++)
                                    for (r = 0; r < chans; r++)
                                        sums[i * FRUGL_WIDE + r] =
                                            x[r * dense +
                                              ((i0 + i) / w * g->w + (i0 + i) % w) * s];
                                frugl_conv_tiles(&walk, from, count, chans,
                                                 a + c * g->o * kh * kw + o0 * kh * kw * wide,
                                                 sums);
                                if (s == 1) {
                                    frugl_turn(sums, FRUGL_WIDE, count, chans, x + i0, dense);
                                    continue;
                                }
                                frugl_turn(sums, FRUGL_WIDE, count, chans, turned, FRUGL_GROUP);
                                for (r = 0; r < chans; r++)
                                    for (i = 0; i < count; i += m) {
                                        float *row = x + r * dense + (i0 + i) / w * s * g->w;
                                        m = frugl_min(count - i, w - (i0 + i) % w);
                                        for (j = 0; j < m; j++)
                                            row[((i0 + i) % w + j) * s] =
                                                turned[r * FRUGL_GROUP + i + j];
                                    }
                            }
                        }
                        a += (g->c + FRUGL_LANES - 1) / FRUGL_LANES * FRUGL_LANES * g->o * kh * kw;
                    }
            }
    }
    frugl_conv_give(g, slot);
}

/* Packs blocks [lo, hi) of FRUGL_WIDE filters from g->b into g->out for
 * frugl_direct_y. */
static inline void frugl_pack_y(uint8_t *args, ptrdiff_t lo, ptrdiff_t hi, int *status)
{
    const frugl_conv *g = (const frugl_conv *)args;
    ptrdiff_t k = (ptrdiff_t)g->c * g->kh * g->kw, o, wide;
    (void)status;
    for (o = lo * FRUGL_WIDE; o < frugl_min(g->o, hi * FRUGL_WIDE); o += FRUGL_WIDE) {
        ptrdiff_t chans = frugl_conv_chans(g->o, o, FRUGL_WIDE, &wide);
        frugl_conv_block(g->b + o * k, k, chans, k, wide, g->out + o * k);
    }
}

/* Packs blocks [lo, hi) of FRUGL_WIDE channels of the filters from g->b into
 * g->out class by class, each class as frugl_direct_x reads it. */
static inline void frugl_pack_x(uint8_t *args, ptrdiff_t lo, ptrdiff_t hi, int *status)
{
    const frugl_conv *g = (const frugl_conv *)args;
    int s = g->stride, p0, q0, p, q;
    ptrdiff_t c, i, o, wide;
    float *all = g->out;
    (void)status;
    for (p0 = 0; p0 < s && p0 < g->h; p0++)
        for (q0 = 0; q0 < s && q0 < g->w; q0++) {
            ptrdiff_t kh = p0 < g->kh ? (g->kh - p0 + s - 1) / s : 0;
            ptrdiff_t kw = q0 < g->kw ? (g->kw - q0 + s - 1) / s : 0;
            for (c = lo * FRUGL_WIDE; c < frugl_min(g->c, hi * FRUGL_WIDE); c += FRUGL_WIDE) {
                ptrdiff_t chans = frugl_conv_chans(g->c, c, FRUGL_WIDE, &wide);
                float *to = all + c * g->o * kh * kw;
                for (o = 0; o < g->o; o++)
                    for (p = p0; p < g->kh; p += s)
                        for (q = q0; q < g->kw; q += s) {
                            const float *f = g->b + ((o * g->c + c) * g->kh + p) * g->kw + q;
                            for (i = 0; i < wide; i++)
                                *to++ = i < chans ? f[i * g->kh * g->kw] : 0.0f;
                        }
            }
            all += (g->c + FRUGL_LANES - 1) / FRUGL_LANES * FRUGL_LANES * g->o * kh * kw;
        }
}

/* Packs the filters f of g into `room`. Few are not worth waking the pool. */
static inline void frugl_conv_fill(frugl_pool *pool, frugl_rows_fn fn, frugl_conv g, const float *f,
                                   float *room, ptrdiff_t chans)
{
    ptrdiff_t floats = (ptrdiff_t)g.o * g.c * g.kh * g.kw;
    g.b = f, g.out = room;
    frugl_conv_run(floats < 65536 ? NULL : pool, fn, &g, (chans + FRUGL_WIDE - 1) / FRUGL_WIDE);
}

/* Items [lo, hi) of the gradient of w, each a part of the elements of a block of
 * g->chans filters: the sums over the places of all images. One half of the
 * thread's memory holds dy for some places as [place, o] and one the sums. */
static inline void frugl_direct_w(uint8_t *args, ptrdiff_t lo, ptrdiff_t hi, int *status)
{
    frugl_conv *g = (frugl_conv *)args;
    const float *from[FRUGL_CONV_ROOM / 2 / FRUGL_WIDE];
    ptrdiff_t most = FRUGL_CONV_ROOM / 2 / FRUGL_WIDE / FRUGL_TILE * FRUGL_TILE;
    ptrdiff_t k = (ptrdiff_t)g->c * g->kh * g->kw, places = (ptrdiff_t)g->oh * g->ow;
    ptrdiff_t image = (ptrdiff_t)g->c * g->h * g->w, half = FRUGL_TILE / 2;
    ptrdiff_t halves = (k + half - 1) / half, item, e, e0, i, j, t, rows, cols, wide;
    int slot;
    float *dy = frugl_conv_take(g, &slot), *sums = dy + FRUGL_CONV_ROOM / 2;
    (void)status;
    for (item = lo; item < hi; item++) {
        ptrdiff_t o = item / g->parts * g->chans, part = item % g->parts;
        ptrdiff_t chans = frugl_conv_chans(g->o, o, g->chans, &wide);
        ptrdiff_t end = frugl_min(k, halves * (part + 1) / g->parts * half);
        for (e0 = halves * part / g->parts * half; e0 < end; e0 += most) {
            ptrdiff_t count = frugl_min(most, end - e0);
            for (e = 0; e < count; e++) {
                ptrdiff_t at = e0 + e, q = at % g->kw, p = at / g->kw % g->kh;
                from[e] = g->b + (at / g->kw / g->kh * g->h + p) * g->w + q;
            }
            memset(sums, 0, sizeof(float) * FRUGL_CONV_ROOM / 2);
            for (t = 0; t < g->n; t++)
                for (i = 0; i < g->oh; i += rows) {
                    rows = most < g->ow ? 1 : frugl_min(g->oh - i, most / g->ow);
                    for (j = 0; j < g->ow; j += cols) {
                        cols = frugl_min(most, g->ow - j);
                        frugl_walk walk = {t * image + (i * g->w + j) * g->stride,
                                           {1, rows, cols},
                                           {0, (ptrdiff_t)g->stride * g->w, g->stride}};
                        frugl_conv_block(g->a + (t * g->o + o) * places + i * g->ow + j, places,
                                         chans, rows * cols, wide, dy);
                        frugl_conv_tiles(&walk, from, count, chans, dy, sums);
                    }
                }
            frugl_turn(sums, FRUGL_WIDE, count, chans, g->out + o * k + e0, k);
        }
    }
    frugl_conv_give(g, slot);
}

/* Gives every thread of the pool `floats` floats. 0 if there is no memory. */
static inline int frugl_conv_rooms(frugl_pool *pool, frugl_conv *g, ptrdiff_t floats)
{
    ptrdiff_t threads = pool ? frugl_pool_threads(pool) : 1;
    g->slots = (int)threads;
    g->floats = (floats + 15) / 16 * 16;
    g->room = malloc(sizeof(float) * (size_t)(threads * g->floats) + 64);
    g->own = (float *)(((uintptr_t)g->room + 63) / 64 * 64);
    return g->room != NULL;
}
#endif

/* `room` has the size of the filters f with their number rounded up to a
 * multiple of 16. */
static inline void frugl_conv2d(frugl_pool *pool, int n, int o, int c, int kh, int kw, int h,
                                int w, int stride, const float *x, const float *f, float *y,
                                float *room)
{
    frugl_conv g = frugl_conv_init(n, o, c, kh, kw, h, w, stride, f, x, y);
#if defined(FRUGL_CONV_DIRECT)
    frugl_conv_fill(pool, frugl_pack_y, g, f, room, o);
    g.a = room;
    frugl_conv_run(pool, frugl_direct_y, &g,
                   ((ptrdiff_t)n * g.oh * g.ow + FRUGL_TILE - 1) / FRUGL_TILE);
#else
    (void)room;
    g.parts = frugl_conv_parts(pool, n, (ptrdiff_t)g.oh * g.ow);
    frugl_conv_run(pool, frugl_conv_y, &g, n * g.parts);
#endif
}

/* `room` has the size of the filters f with their channels rounded up to a
 * multiple of 16. */
static inline void frugl_conv2d_input(frugl_pool *pool, int n, int o, int c, int kh, int kw,
                                      int h, int w, int stride, const float *dy, const float *f,
                                      float *x, float *room)
{
    frugl_conv g = frugl_conv_init(n, o, c, kh, kw, h, w, stride, room, dy, x);
    g.parts = frugl_conv_parts(pool, n, (ptrdiff_t)h * w);
#if defined(FRUGL_CONV_DIRECT)
    {
        ptrdiff_t top, left, cols, band;
        ptrdiff_t plane = frugl_conv_band(&g, FRUGL_CONV_ROOM, &top, &left, &cols, &band);
        if (plane <= FRUGL_CONV_MOST &&
            frugl_conv_rooms(pool, &g, plane > FRUGL_CONV_ROOM ? plane : FRUGL_CONV_ROOM)) {
            frugl_conv_fill(pool, frugl_pack_x, g, f, room, c);
            frugl_conv_run(pool, frugl_direct_x, &g, n * g.parts);
            free(g.room);
            return;
        }
    }
#endif
    frugl_conv_pack(&g, f, room);
    frugl_conv_run(pool, frugl_conv_x, &g, n * g.parts);
}

static inline void frugl_conv2d_weight(frugl_pool *pool, int n, int o, int c, int kh, int kw,
                                       int h, int w, int stride, const float *dy,
                                       const float *x, float *f)
{
    frugl_conv g = frugl_conv_init(n, o, c, kh, kw, h, w, stride, dy, x, f);
    ptrdiff_t k = (ptrdiff_t)c * kh * kw, threads = pool ? frugl_pool_threads(pool) : 1;
#if defined(FRUGL_CONV_DIRECT)
    if (frugl_conv_rooms(pool, &g, FRUGL_CONV_ROOM)) {
        /* The parts of a block each turn its dy for themselves. That takes a large
         * part of the time of small filters, so there a block is one vector if
         * there are more threads than blocks of two. */
        ptrdiff_t blocks = (o + FRUGL_WIDE - 1) / FRUGL_WIDE;
        g.chans = FRUGL_WIDE;
        if (blocks < threads && k < 32 * threads)
            blocks = (o + FRUGL_LANES - 1) / FRUGL_LANES, g.chans = FRUGL_LANES;
        g.parts = frugl_min((k + FRUGL_TILE / 2 - 1) / (FRUGL_TILE / 2),
                            (threads + blocks - 1) / blocks);
        frugl_conv_run(pool, frugl_direct_w, &g, blocks * g.parts);
        free(g.room);
        return;
    }
#endif
    g.parts = frugl_min(k, threads);
    frugl_conv_run(pool, frugl_conv_w, &g, g.parts);
}

#endif /* FRUGL_CONV */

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

#endif
