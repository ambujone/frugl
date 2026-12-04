/* frugl runtime for generated C99 training steps.
 *
 * Build options:
 *   FRUGL_GEMM_PORTABLE  use the portable blocked GEMM even on macOS, where
 *                        Accelerate's cblas_sgemm is the default (link with
 *                        -framework Accelerate).
 *   -fopenmp             parallelize outer kernel loops (optional).
 */
#ifndef FRUGL_RT_H
#define FRUGL_RT_H

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

/* Results must not depend on how ops were grouped into expressions. */
#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif

#if defined(_OPENMP)
#define FRUGL_PARALLEL_FOR _Pragma("omp parallel for schedule(static)")
#else
#define FRUGL_PARALLEL_FOR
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
