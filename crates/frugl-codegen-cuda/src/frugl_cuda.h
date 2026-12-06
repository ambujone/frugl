/* frugl CUDA host for generated training steps.
 *
 * A generated <model>.cu holds the kernels and the API of <model>.h. It
 * builds in two ways:
 *
 *   nvcc -shared -Xcompiler -fPIC --fmad=false <model>.cu -lcublas
 *       The kernels run on the GPU and the GEMMs in cuBLAS.
 *   cc -x c -DFRUGL_CUDA_EMULATE <model>.cu
 *       The same source as plain C. Each launch runs the blocks and
 *       threads of its kernel one after another on the CPU, and the GEMMs
 *       run in frugl_sgemm. With FRUGL_CUDA_REVERSE as well, blocks and
 *       threads run from last to first. A kernel is only correct on a GPU
 *       if both orders give the same bits.
 *
 * The caller's arena has the C backend's layout, but the kernels run on a
 * copy of it in device memory, made by the first step. The host arena
 * holds the params and optimizer state the caller reads and writes, and
 * the outputs it asks for:
 *
 *   <model>_persistent_data downloads the tensor if a step changed it,
 *       and the next step uploads it again, since the caller may write it.
 *   <model>_step_v uploads the inputs and scalars, and downloads only the
 *       step status and the loss.
 *   <model>_output downloads the output.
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

#if defined(FRUGL_CUDA_EMULATE)

/* A kernel is a function that runs once per thread and finds its place in
 * blockIdx and threadIdx. A kernel whose threads wait for each other is
 * split at each FRUGL_SYNC into phases: FRUGL_PHASE(n) guards the code
 * between two of them, and a launch runs phase n for every thread of a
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

/* What the device holds of one arena. The host arena keeps a pointer to
 * it in its header, after the step status. */
typedef struct {
    uint8_t *dev; /* the arena in device memory */
    int count;    /* persistent tensors */
    int err;      /* FRUGL_ERR_GPU after a failed call */
    /* Per persistent tensor: 1 if the host copy may be newer, so the next
     * step uploads it, and 1 if the device copy is newer. */
    uint8_t *host_new, *dev_new;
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
 * of the column-major matrix with the same storage, and C = A B is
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

/* Starts a step on the host arena H: makes the device arena on the first
 * step, clears the step status and uploads the persistent tensors the
 * caller may have written. Returns NULL if the GPU has no room. */
static inline frugl_cuda_model *frugl_cuda_begin(uint8_t *H, size_t bytes, int count,
                                                 const size_t *offset,
                                                 const frugl_tensor_info *info)
{
    frugl_cuda_model *m = FRUGL_CUDA_SLOT(H);
    int i, zero = FRUGL_OK;
    if (!m) {
        m = (frugl_cuda_model *)calloc(1, sizeof *m);
        if (m) {
            m->dev = frugl_cuda_alloc(bytes);
            m->host_new = (uint8_t *)malloc(2 * (size_t)count + 1);
        }
        if (!m || !m->dev || !m->host_new) {
            if (m) {
                if (m->dev)
                    frugl_cuda_free(m->dev);
                free(m->host_new);
                free(m);
            }
            *(int *)H = FRUGL_ERR_GPU;
            return NULL;
        }
        m->count = count;
        m->dev_new = m->host_new + count;
        memset(m->host_new, 1, (size_t)count);
        memset(m->dev_new, 0, (size_t)count);
        FRUGL_CUDA_SLOT(H) = m;
    }
    m->err = FRUGL_OK;
    frugl_cuda_upload(m, 0, &zero, sizeof zero);
    for (i = 0; i < count; i++)
        if (m->host_new[i]) {
            frugl_cuda_upload(m, offset[i], H + offset[i], info[i].bytes);
            m->host_new[i] = 0;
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
 * failed. A step that fails early may still have changed nothing, but the
 * device copies count as newer either way. */
static inline float frugl_cuda_end(frugl_cuda_model *m, uint8_t *H, size_t loss)
{
    float v = 0.0f;
    int status = frugl_cuda_status(m);
    if (status == FRUGL_OK && loss)
        frugl_cuda_download(m, &v, loss, sizeof v);
    if (m->err != FRUGL_OK)
        status = m->err;
    memset(m->dev_new, 1, (size_t)m->count);
    *(int *)H = status;
    return status == FRUGL_OK ? v : NAN;
}

/* The host copy of `bytes` bytes at offset `at` of the arena, which
 * persistent tensor i holds, made current. With `write` the caller may
 * change it, so the next step uploads it. NULL if the download failed. */
static inline void *frugl_cuda_persistent(uint8_t *H, int i, size_t at, size_t bytes, int write)
{
    frugl_cuda_model *m = FRUGL_CUDA_SLOT(H);
    if (m) {
        if (m->dev_new[i]) {
            m->err = FRUGL_OK;
            frugl_cuda_download(m, H + at, at, bytes);
            if (m->err != FRUGL_OK)
                return NULL;
            m->dev_new[i] = 0;
        }
        if (write)
            m->host_new[i] = 1;
    }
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
    free(m->host_new);
    free(m);
    FRUGL_CUDA_SLOT(H) = NULL;
}

#endif
