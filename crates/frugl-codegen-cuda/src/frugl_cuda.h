/* frugl CUDA host for generated training steps.
 *
 * A generated <model>.cu holds the kernels and the API of <model>.h. It
 * builds in two ways:
 *
 *   nvcc -shared -Xcompiler -fPIC --fmad=false <model>.cu -lcublas
 *       The kernels run on the GPU and the GEMMs in cuBLAS.
 *   cc -x c -DFRUGL_CUDA_EMULATE <model>.cu
 *       The same source as plain C. Each launch runs the blocks and
 *       threads of its kernel one after another on the CPU. The GEMMs
 *       run in frugl_sgemm. With FRUGL_CUDA_REVERSE as well, blocks and
 *       threads run from last to first. A kernel is only correct on a GPU
 *       if both orders give the same bits.
 *
 * The caller's arena has the C backend's layout, but the kernels run on a
 * copy of it in device memory, made by the first step. Models that share
 * an arena share the copy, so a persistent tensor at the same place in two
 * models is the same tensor on the device too. The host arena holds the
 * params and optimizer state the caller reads and writes, and the outputs
 * it asks for:
 *
 *   <model>_persistent_data downloads the tensor if the device holds it,
 *       and the next step uploads it again, since the caller may write it.
 *   <model>_step_v uploads the inputs and scalars, and downloads only the
 *       step status and the loss.
 *   <model>_output downloads the output.
 *   <model>_reserve makes the device memory of an arena as large as the
 *       largest model that shares it needs, so that no step grows it.
 *   <model>_release frees the device memory of an arena. Call it before
 *       freeing or reusing an arena that ran a step.
 *
 * Kernels and GEMMs run in order on the default stream. A failed CUDA or
 * cuBLAS call sets the step status to FRUGL_ERR_GPU and prints why.
 */
#ifndef FRUGL_CUDA_H
#define FRUGL_CUDA_H

#if defined(FRUGL_CUDA_EMULATE)
#define FRUGL_FN static inline
#else
#include <cublas_v2.h>
#include <cuda_runtime.h>
#define FRUGL_FN __host__ __device__ static inline
#endif

/* The thread pool is for kernels that run on the CPU. */
#define FRUGL_NO_THREADS
#include "frugl_rt.h"

enum { FRUGL_ERR_GPU = 2 };

/* Threads per block of the kernels that run one thread per element or per
 * outer iteration. */
#define FRUGL_CUDA_BLOCK 256

/* The most f32 values that a bf16, q8 or q4 GEMM widens at a time, unless
 * one row of B has more: 16 MiB. */
#define FRUGL_CUDA_WIDE (1 << 22)

#if defined(FRUGL_CUDA_EMULATE)

/* A kernel is a function that runs once per thread and finds its place in
 * blockIdx and threadIdx. A kernel whose threads wait for each other is
 * split at each FRUGL_SYNC into phases: FRUGL_PHASE(n) guards the code
 * between two of them. A launch runs phase n for every thread of a
 * block before phase n + 1. Only memory outlives a phase, so such a
 * kernel keeps what later phases need in FRUGL_SHARED memory. */
typedef struct {
    unsigned x;
} frugl_cuda_dim;

static frugl_cuda_dim blockIdx, threadIdx;
static int frugl_cuda_phase;

#define __global__ FRUGL_KERNEL
#define FRUGL_SHARED static
#define FRUGL_PHASE(n) if (frugl_cuda_phase == (n))
#define FRUGL_SYNC

#if defined(FRUGL_CUDA_REVERSE)
#define FRUGL_CUDA_ORDER(i, n) ((n) - 1 - (i))
#else
#define FRUGL_CUDA_ORDER(i, n) (i)
#endif

#define FRUGL_LAUNCH(m, f, grid, block, phases, args)                                        \
    do {                                                                                     \
        unsigned g_, t_;                                                                     \
        (void)(m);                                                                           \
        for (g_ = 0; g_ < (unsigned)(grid); g_++) {                                          \
            blockIdx.x = FRUGL_CUDA_ORDER(g_, (unsigned)(grid));                             \
            for (frugl_cuda_phase = 0; frugl_cuda_phase < (phases); frugl_cuda_phase++)      \
                for (t_ = 0; t_ < (unsigned)(block); t_++) {                                 \
                    threadIdx.x = FRUGL_CUDA_ORDER(t_, (unsigned)(block));                   \
                    f args;                                                                  \
                }                                                                            \
        }                                                                                    \
    } while (0)

#else

#define FRUGL_SHARED __shared__
#define FRUGL_PHASE(n)
#define FRUGL_SYNC __syncthreads()

/* After a failure the step launches nothing more. */
#define FRUGL_LAUNCH(m, f, grid, block, phases, args)                                        \
    do {                                                                                     \
        if ((m)->err == FRUGL_OK)                                                            \
            f<<<(grid), (block)>>> args;                                                     \
    } while (0)

#endif

/* Four f32 or u32 values next to each other in memory, which a GEMV
 * kernel loads at once from an address that is a multiple of 16 bytes. */
#if defined(FRUGL_CUDA_EMULATE)
typedef struct {
    float x, y, z, w;
} frugl_f4;
typedef struct {
    uint32_t x, y, z, w;
} frugl_u4;
#else
typedef float4 frugl_f4;
typedef uint4 frugl_u4;
#endif

FRUGL_FN frugl_f4 frugl_load_f4(const float *p)
{
#if defined(FRUGL_CUDA_EMULATE)
    frugl_f4 v;
    memcpy(&v, p, sizeof v);
    return v;
#else
    return *(const float4 *)p;
#endif
}

/* Eight bf16 values: element 2i is the low half of word i. */
FRUGL_FN frugl_u4 frugl_load_u4(const uint16_t *p)
{
#if defined(FRUGL_CUDA_EMULATE)
    frugl_u4 v;
    memcpy(&v, p, sizeof v);
    return v;
#else
    return *(const uint4 *)p;
#endif
}

/* The place of a persistent tensor in the arena. */
typedef struct {
    size_t at, bytes;
} frugl_cuda_range;

/* A growing list of tensors. */
typedef struct {
    frugl_cuda_range *at;
    int len, cap;
} frugl_cuda_ranges;

/* What the device holds of one arena, for every model in it. The host
 * arena keeps a pointer to it in its header, after the step status. */
typedef struct {
    uint8_t *dev; /* the arena in device memory */
    size_t bytes; /* its size: the most any model in the arena needs */
    int err;      /* FRUGL_ERR_GPU after a failed call */
    /* The persistent tensors the device holds. Its copy is the newer one. */
    frugl_cuda_ranges on_dev;
    /* Tensors the caller may have written since, which the next step
     * uploads. */
    frugl_cuda_ranges written;
    /* The models whose persistent tensors are all on the device, known by
     * their tables of offsets. */
    const size_t *synced[8];
    int n_synced;
    /* Memory outside the arena that bf16, q8 and q4 GEMMs widen B into,
     * of wide_floats f32 values. */
    float *wide;
    size_t wide_floats;
} frugl_cuda_model;

#define FRUGL_CUDA_SLOT(H) (*(frugl_cuda_model **)((uint8_t *)(H) + 8))

static inline int frugl_cuda_fail(frugl_cuda_model *m, const char *what, const char *why)
{
    if (m->err == FRUGL_OK)
        fprintf(stderr, "frugl: %s: %s\n", what, why);
    m->err = FRUGL_ERR_GPU;
    return FRUGL_ERR_GPU;
}

#if defined(FRUGL_CUDA_EMULATE)

static inline uint8_t *frugl_cuda_alloc(size_t bytes)
{
    return (uint8_t *)calloc(bytes, 1);
}

static inline void frugl_cuda_free(uint8_t *dev)
{
    free(dev);
}

static inline void frugl_cuda_upload(frugl_cuda_model *m, size_t at, const void *src,
                                     size_t bytes)
{
    memcpy(m->dev + at, src, bytes);
}

static inline void frugl_cuda_download(frugl_cuda_model *m, void *dst, size_t at, size_t bytes)
{
    memcpy(dst, m->dev + at, bytes);
}

static inline void frugl_cuda_copy(frugl_cuda_model *m, uint8_t *dst, size_t bytes)
{
    memcpy(dst, m->dev, bytes);
}

/* Reports a failed launch, if any. */
static inline void frugl_cuda_check(frugl_cuda_model *m)
{
    (void)m;
}

static inline void frugl_cuda_sgemm(frugl_cuda_model *m, int ta, int tb, int mm, int n, int k,
                                    float alpha, const float *a, int lda, const float *b,
                                    int ldb, float beta, float *c, int ldc)
{
    (void)m;
    frugl_sgemm(ta, tb, mm, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
}

#else

static inline uint8_t *frugl_cuda_alloc(size_t bytes)
{
    void *dev = NULL;
    cudaError_t e = cudaMalloc(&dev, bytes);
    if (e == cudaSuccess)
        e = cudaMemset(dev, 0, bytes);
    if (e != cudaSuccess) {
        fprintf(stderr, "frugl: cannot allocate %zu bytes on the GPU: %s\n", bytes,
                cudaGetErrorString(e));
        if (dev)
            cudaFree(dev);
        return NULL;
    }
    return (uint8_t *)dev;
}

static inline void frugl_cuda_free(uint8_t *dev)
{
    cudaFree(dev);
}

/* Both copies wait for the kernels launched before them. */
static inline void frugl_cuda_upload(frugl_cuda_model *m, size_t at, const void *src,
                                     size_t bytes)
{
    cudaError_t e;
    if (m->err != FRUGL_OK)
        return;
    e = cudaMemcpy(m->dev + at, src, bytes, cudaMemcpyHostToDevice);
    if (e != cudaSuccess)
        frugl_cuda_fail(m, "copy to the GPU failed", cudaGetErrorString(e));
}

static inline void frugl_cuda_download(frugl_cuda_model *m, void *dst, size_t at, size_t bytes)
{
    cudaError_t e;
    if (m->err != FRUGL_OK)
        return;
    e = cudaMemcpy(dst, m->dev + at, bytes, cudaMemcpyDeviceToHost);
    if (e != cudaSuccess)
        frugl_cuda_fail(m, "copy from the GPU failed", cudaGetErrorString(e));
}

/* Copies the first `bytes` of the device arena to `dst` on the device. */
static inline void frugl_cuda_copy(frugl_cuda_model *m, uint8_t *dst, size_t bytes)
{
    cudaError_t e = cudaMemcpy(dst, m->dev, bytes, cudaMemcpyDeviceToDevice);
    if (e != cudaSuccess)
        frugl_cuda_fail(m, "copy on the GPU failed", cudaGetErrorString(e));
}

static inline void frugl_cuda_check(frugl_cuda_model *m)
{
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess)
        frugl_cuda_fail(m, "a kernel failed", cudaGetErrorString(e));
}

/* One cuBLAS handle for every model of this file, made by the first GEMM. */
static cublasHandle_t frugl_cublas;
static int frugl_cublas_made;

/* True if cuBLAS is ready and no call has failed. */
static inline int frugl_cuda_blas(frugl_cuda_model *m)
{
    if (m->err == FRUGL_OK && !frugl_cublas_made) {
        cublasStatus_t s = cublasCreate(&frugl_cublas);
        if (s != CUBLAS_STATUS_SUCCESS)
            frugl_cuda_fail(m, "cannot start cuBLAS", cublasGetStatusString(s));
        else
            frugl_cublas_made = 1;
    }
    return m->err == FRUGL_OK;
}

/* cuBLAS stores matrices by column. A row-major matrix is the transpose
 * of the column-major matrix with the same storage. C = A B is
 * C^T = B^T A^T, so the operands swap places and m swaps with n. */
static inline void frugl_cuda_sgemm(frugl_cuda_model *m, int ta, int tb, int mm, int n, int k,
                                    float alpha, const float *a, int lda, const float *b,
                                    int ldb, float beta, float *c, int ldc)
{
    cublasStatus_t s;
    if (!frugl_cuda_blas(m))
        return;
    s = cublasSgemm(frugl_cublas, tb ? CUBLAS_OP_T : CUBLAS_OP_N, ta ? CUBLAS_OP_T : CUBLAS_OP_N,
                    n, mm, k, &alpha, b, ldb, a, lda, &beta, c, ldc);
    if (s != CUBLAS_STATUS_SUCCESS)
        frugl_cuda_fail(m, "a cuBLAS GEMM failed", cublasGetStatusString(s));
}

#endif

/* For each batch p: C = alpha * op(A) * op(B) + beta * C, row-major, with
 * the operands at byte offsets a, b and c of the arena. A batch stride is
 * in floats, 0 for an operand shared across the batch. */
static inline void frugl_cuda_gemm(frugl_cuda_model *m, int ta, int tb, long batch, int mm,
                                   int n, int k, float alpha, size_t a, int lda, long sa,
                                   size_t b, int ldb, long sb, float beta, size_t c, int ldc,
                                   long sc)
{
    const float *pa = (const float *)(m->dev + a), *pb = (const float *)(m->dev + b);
    float *pc = (float *)(m->dev + c);
    long p;
#if !defined(FRUGL_CUDA_EMULATE)
    /* cuBLAS documents no batched GEMM with a shared operand. */
    if (batch > 1 && sa > 0 && sb > 0) {
        cublasStatus_t s;
        if (!frugl_cuda_blas(m))
            return;
        s = cublasSgemmStridedBatched(frugl_cublas, tb ? CUBLAS_OP_T : CUBLAS_OP_N,
                                      ta ? CUBLAS_OP_T : CUBLAS_OP_N, n, mm, k, &alpha, pb, ldb,
                                      sb, pa, lda, sa, &beta, pc, ldc, sc, (int)batch);
        if (s != CUBLAS_STATUS_SUCCESS)
            frugl_cuda_fail(m, "a batched cuBLAS GEMM failed", cublasGetStatusString(s));
        return;
    }
#endif
    for (p = 0; p < batch; p++)
        frugl_cuda_sgemm(m, ta, tb, mm, n, k, alpha, pa + p * sa, lda, pb + p * sb, ldb, beta,
                         pc + p * sc, ldc);
}

/* Element i of a B in bf16 (q = 0), q8 (q = 1) or q4 (q = 2) whose codes,
 * or bf16 values, start at b and whose scales start at s. */
FRUGL_FN float frugl_cuda_narrow_at(int q, const uint8_t *b, const uint16_t *s, long i)
{
    if (q == 2)
        return frugl_q4_at(b, s, i);
    if (q == 1)
        return frugl_q8_at(b, s, i);
    return frugl_bf16_load(((const uint16_t *)b)[i]);
}

#if !defined(FRUGL_CUDA_EMULATE)
/* Widens `rows` rows of `cols` values of a B as frugl_cuda_narrow_at reads
 * it, from element `first` on and `ld` values apart, to rows of f32 next
 * to each other, one thread per value. */
__global__ static void frugl_cuda_widen_k(int q, const uint8_t *b, const uint16_t *s, long first,
                                          long ld, float *w, int rows, int cols)
{
    unsigned t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t < (unsigned)(rows * cols))
        w[t] = frugl_cuda_narrow_at(q, b, s,
                                    first + (long)(t / (unsigned)cols) * ld + t % (unsigned)cols);
}

/* The f32 memory of at least `floats` values that narrow GEMMs widen B
 * into, or NULL after a failure. */
static inline float *frugl_cuda_wide(frugl_cuda_model *m, size_t floats)
{
    if (m->err != FRUGL_OK)
        return NULL;
    if (floats > m->wide_floats) {
        void *w = NULL;
        cudaError_t e;
        cudaFree(m->wide);
        m->wide = NULL;
        m->wide_floats = 0;
        e = cudaMalloc(&w, floats * sizeof(float));
        if (e != cudaSuccess) {
            frugl_cuda_fail(m, "no GPU memory to widen bf16 or quantized weights",
                            cudaGetErrorString(e));
            return NULL;
        }
        m->wide = (float *)w;
        m->wide_floats = floats;
    }
    return m->wide;
}
#endif

/* frugl_cuda_gemm with B in bf16 (q = 0), q8 (q = 1) or q4 (q = 2), for a
 * GEMM that no GEMV kernel takes: a C of many rows, or a q8 or q4 B as
 * stored. B's first element is at byte
 * offset b, as its bf16 value or its code, and the scale of its block at
 * byte offset s. cuBLAS has no GEMM of an f32 A and a narrow B, so B is
 * widened to f32 a slice at a time, of at most FRUGL_CUDA_WIDE values or
 * one row, into memory outside the arena, and cuBLAS multiplies each
 * slice: the columns of C that a slice of a transposed B gives, or the
 * part of the sums over k of a slice of B as stored. A batch stride of B
 * is in values. */
static inline void frugl_cuda_gemm_narrow(frugl_cuda_model *m, int q, int ta, int tb, long batch,
                                          int mm, int n, int k, float alpha, size_t a, int lda,
                                          long sa, size_t b, size_t s, int ldb, long sb,
                                          float beta, size_t c, int ldc, long sc)
{
    const float *pa = (const float *)(m->dev + a);
    const uint8_t *pb = m->dev + b;
    const uint16_t *ps = (const uint16_t *)(m->dev + s);
    float *pc = (float *)(m->dev + c);
    long p;
#if defined(FRUGL_CUDA_EMULATE)
    for (p = 0; p < batch; p++) {
        long at = p * sb;
        if (q == 0)
            frugl_sgemm_bf16(ta, tb, mm, n, k, alpha, pa + p * sa, lda,
                             (const uint16_t *)pb + at, ldb, beta, pc + p * sc, ldc);
        else
            frugl_sgemm_q(q == 2, ta, tb, mm, n, k, alpha, pa + p * sa, lda,
                          pb + (q == 2 ? at / 2 : at), ps + at / FRUGL_QBLOCK, ldb, beta,
                          pc + p * sc, ldc);
    }
#else
    /* Rows of B as stored and their length. */
    int rows = tb ? n : k, cols = tb ? k : n;
    int step = FRUGL_CUDA_WIDE / cols > 0 ? FRUGL_CUDA_WIDE / cols : 1, r;
    float *w = frugl_cuda_wide(m, (size_t)(step < rows ? step : rows) * (size_t)cols);
    if (!w)
        return;
    for (p = 0; p < batch; p++)
        for (r = 0; r < rows; r += step) {
            int nr = rows - r < step ? rows - r : step;
            unsigned threads = (unsigned)nr * (unsigned)cols;
            frugl_cuda_widen_k<<<(threads + 255) / 256, 256>>>(q, pb, ps, p * sb + (long)r * ldb,
                                                               ldb, w, nr, cols);
            frugl_cuda_check(m);
            if (tb)
                frugl_cuda_sgemm(m, ta, 1, mm, nr, k, alpha, pa + p * sa, lda, w, cols, beta,
                                 pc + p * sc + r, ldc);
            else
                frugl_cuda_sgemm(m, ta, 0, mm, n, nr, alpha,
                                 pa + p * sa + (ta ? (long)r * lda : (long)r), lda, w, cols,
                                 r ? 1.0f : beta, pc + p * sc, ldc);
        }
#endif
}

/* The index of the tensor at `at` in `r`, or -1. */
static inline int frugl_cuda_find(const frugl_cuda_ranges *r, size_t at)
{
    int i;
    for (i = 0; i < r->len; i++)
        if (r->at[i].at == at)
            return i;
    return -1;
}

/* Adds a tensor to `r`. Returns 0 if there is no memory for it. */
static inline int frugl_cuda_push(frugl_cuda_ranges *r, size_t at, size_t bytes)
{
    if (r->len == r->cap) {
        int cap = r->cap ? 2 * r->cap : 64;
        frugl_cuda_range *p = (frugl_cuda_range *)realloc(r->at, (size_t)cap * sizeof *p);
        if (!p)
            return 0;
        r->at = p;
        r->cap = cap;
    }
    r->at[r->len].at = at;
    r->at[r->len].bytes = bytes;
    r->len++;
    return 1;
}

/* The device copy of the host arena H, made or grown to at least `bytes`.
 * Growing it holds the old copy and the new one at once. Returns NULL if
 * the GPU has no room. */
static inline frugl_cuda_model *frugl_cuda_arena(uint8_t *H, size_t bytes)
{
    frugl_cuda_model *m = FRUGL_CUDA_SLOT(H);
    if (!m) {
        m = (frugl_cuda_model *)calloc(1, sizeof *m);
        if (!m) {
            *(int *)H = FRUGL_ERR_GPU;
            return NULL;
        }
        FRUGL_CUDA_SLOT(H) = m;
    }
    m->err = FRUGL_OK;
    if (bytes > m->bytes) {
        uint8_t *dev = frugl_cuda_alloc(bytes);
        if (dev && m->dev)
            frugl_cuda_copy(m, dev, m->bytes);
        if (!dev || m->err != FRUGL_OK) {
            if (dev)
                frugl_cuda_free(dev);
            *(int *)H = FRUGL_ERR_GPU;
            return NULL;
        }
        if (m->dev)
            frugl_cuda_free(m->dev);
        m->dev = dev;
        m->bytes = bytes;
    }
    return m;
}

/* Starts a step on the host arena H: makes the device arena on the first
 * step, or grows it for a model that needs more memory, clears the step
 * status and uploads the tensors the caller may have written and the
 * persistent tensors of this model the device does not hold yet. Returns
 * NULL if the GPU has no room. */
static inline frugl_cuda_model *frugl_cuda_begin(uint8_t *H, size_t bytes, int count,
                                                 const size_t *offset,
                                                 const frugl_tensor_info *info)
{
    frugl_cuda_model *m = frugl_cuda_arena(H, bytes);
    int i, zero = FRUGL_OK;
    if (!m)
        return NULL;
    frugl_cuda_upload(m, 0, &zero, sizeof zero);
    for (i = 0; i < m->written.len; i++) {
        frugl_cuda_range r = m->written.at[i];
        frugl_cuda_upload(m, r.at, H + r.at, r.bytes);
        if (frugl_cuda_find(&m->on_dev, r.at) < 0 && !frugl_cuda_push(&m->on_dev, r.at, r.bytes))
            frugl_cuda_fail(m, "cannot track a tensor", "out of memory");
    }
    m->written.len = 0;
    for (i = 0; i < m->n_synced && m->synced[i] != offset; i++)
        ;
    if (i == m->n_synced) {
        for (i = 0; i < count; i++)
            if (frugl_cuda_find(&m->on_dev, offset[i]) < 0) {
                frugl_cuda_upload(m, offset[i], H + offset[i], info[i].bytes);
                if (!frugl_cuda_push(&m->on_dev, offset[i], info[i].bytes))
                    frugl_cuda_fail(m, "cannot track a tensor", "out of memory");
            }
        if (m->n_synced < (int)(sizeof m->synced / sizeof m->synced[0]))
            m->synced[m->n_synced++] = offset;
    }
    return m;
}

/* The step status so far: an index error that a kernel reported, or a
 * failed call. Waits for the kernels launched before it. */
static inline int frugl_cuda_status(frugl_cuda_model *m)
{
    int status = FRUGL_OK;
    frugl_cuda_download(m, &status, 0, sizeof status);
    frugl_cuda_check(m);
    return m->err != FRUGL_OK ? m->err : status;
}

/* Ends a step: stores its status in the host arena and returns the f32 at
 * byte offset `loss` of the arena, 0 if `loss` is 0, or NAN if the step
 * failed. */
static inline float frugl_cuda_end(frugl_cuda_model *m, uint8_t *H, size_t loss)
{
    float v = 0.0f;
    int status = frugl_cuda_status(m);
    if (status == FRUGL_OK && loss)
        frugl_cuda_download(m, &v, loss, sizeof v);
    if (m->err != FRUGL_OK)
        status = m->err;
    *(int *)H = status;
    return status == FRUGL_OK ? v : NAN;
}

/* The host copy of the persistent tensor of `bytes` bytes at offset `at`
 * of the arena, made current. With `write` the caller may change it, so
 * the next step uploads it. NULL if the download failed. */
static inline void *frugl_cuda_persistent(uint8_t *H, size_t at, size_t bytes, int write)
{
    frugl_cuda_model *m = FRUGL_CUDA_SLOT(H);
    if (!m || frugl_cuda_find(&m->written, at) >= 0)
        return H + at;
    if (frugl_cuda_find(&m->on_dev, at) >= 0) {
        m->err = FRUGL_OK;
        frugl_cuda_download(m, H + at, at, bytes);
        if (m->err != FRUGL_OK)
            return NULL;
    }
    if (write && !frugl_cuda_push(&m->written, at, bytes))
        return NULL;
    return H + at;
}

/* The host copy of an output of the last step, or NULL if the download
 * failed. */
static inline const void *frugl_cuda_output(uint8_t *H, size_t at, size_t bytes)
{
    frugl_cuda_model *m = FRUGL_CUDA_SLOT(H);
    if (m) {
        m->err = FRUGL_OK;
        frugl_cuda_download(m, H + at, at, bytes);
        if (m->err != FRUGL_OK)
            return NULL;
    }
    return H + at;
}

static inline void frugl_cuda_release(uint8_t *H)
{
    frugl_cuda_model *m = FRUGL_CUDA_SLOT(H);
    if (!m)
        return;
    frugl_cuda_free(m->dev);
#if !defined(FRUGL_CUDA_EMULATE)
    cudaFree(m->wide);
#endif
    free(m->on_dev.at);
    free(m->written.at);
    free(m);
    FRUGL_CUDA_SLOT(H) = NULL;
}

#endif
