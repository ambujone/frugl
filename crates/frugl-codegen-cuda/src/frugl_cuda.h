/* frugl CUDA host for generated training steps.
 *
 * A generated <model>.cu holds the kernels and the API of <model>.h. It
 * builds in four ways:
 *
 *   nvcc -shared -Xcompiler -fPIC --fmad=false <model>.cu -lcublas
 *       The kernels run on the GPU and the GEMMs in cuBLAS.
 *   nvcc -fatbin -DFRUGL_CUDA_KERNELS --fmad=false <model>.cu
 *   nvcc -x c++ -c -DFRUGL_CUDA_HOST <model>.cu
 *       The same in two halves that compile next to each other, where the
 *       command above takes one after the other. The first gives the
 *       kernels. The second gives the host code, which loads them from
 *       frugl_cuda_pieces with the NVIDIA driver.
 *   NVRTC with -DFRUGL_CUDA_KERNELS --fmad=false on a file of only kernels
 *   cc -x c++ -c -DFRUGL_CUDA_HOST -DFRUGL_CUDA_DRIVER <model>.cu
 *       The same two halves without the CUDA toolkit. The host code calls
 *       the NVIDIA driver through frugl_driver.h and links to cuBLAS.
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
 *   <model>_device makes a GPU the one that the calling thread's steps run
 *       on, for a caller that trains on several GPUs at once. Each GPU
 *       then needs a copy of the library of its own, whose state such as
 *       the cuBLAS handle and the loaded kernels belong to that GPU.
 *
 * Kernels and GEMMs run in order on the default stream. A failed CUDA or
 * cuBLAS call sets the step status to FRUGL_ERR_GPU and prints why.
 *
 * A model whose step takes nothing from the host and only launches kernels
 * also has <model>_queue and <model>_finish, for a caller that queues a
 * step before the one before it is done (see frugl_cuda_queue).
 */
#ifndef FRUGL_CUDA_H
#define FRUGL_CUDA_H

#if defined(FRUGL_CUDA_EMULATE)
#define FRUGL_FN static inline
#elif defined(__CUDACC_RTC__)
/* NVRTC has the math functions and the types of cuda_runtime.h but no
 * headers of a C library. */
#define FRUGL_FN __device__ static inline
typedef signed char int8_t;
typedef unsigned char uint8_t;
typedef unsigned short uint16_t;
typedef int int32_t;
typedef unsigned uint32_t;
typedef long long int64_t;
typedef unsigned long long uint64_t;
typedef long ptrdiff_t;
#define INT32_MAX 2147483647
#define INT32_MIN (-INT32_MAX - 1)
#define INFINITY __int_as_float(0x7F800000)
#define NAN __int_as_float(0x7FC00000)
#define FRUGL_KERNELS_ONLY
#else
#if defined(FRUGL_CUDA_DRIVER)
#include "frugl_driver.h"
#else
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#endif
#if defined(FRUGL_CUDA_HOST)
#include <dlfcn.h>
#endif
#define FRUGL_FN __host__ __device__ static inline
#endif

/* Only with weights in host memory: */
#if !defined(_WIN32) && !defined(FRUGL_KERNELS_ONLY)
#include <sys/mman.h>
#include <unistd.h>
#endif
/* Always: */

/* The thread pool is for kernels that run on the CPU. */
#define FRUGL_NO_THREADS
#include "frugl_rt.h"

/* A failed call, and a value too large for a matmul in f16. */
enum { FRUGL_ERR_GPU = 2, FRUGL_ERR_F16 = 3, FRUGL_ERR_GRAD = 5 };

/* Threads per block of the kernels that run one thread per element or per
 * outer iteration. */
#define FRUGL_CUDA_BLOCK 256

/* The most values of B that a GEMM widens at a time, unless one row of B or a
 * slice of frugl_cuda_step has more: 16 MiB in f32 and 8 MiB in f16. */
#define FRUGL_CUDA_WIDE (1 << 22)

/* The most steps that are queued at once, and the most i32 states of one
 * element that a queued step reports to the host. */
#define FRUGL_CUDA_AHEAD 8
#define FRUGL_CUDA_REPORT 7
/* Only with weights in host memory: */
/* The most copies from host memory that are on their way at once, and as many
 * back. */
#define FRUGL_CUDA_COPIES 16
/* Only with weights on the disk: */
/* The buffers in host memory that what comes from the disk passes through. */
#define FRUGL_CUDA_STAGES 8
/* Always: */

#if defined(FRUGL_CUDA_EMULATE)

/* A kernel is a function that runs once per thread and finds its place in
 * blockIdx and threadIdx, and the size of its launch in gridDim and
 * blockDim. A kernel whose threads wait for each other is
 * split at each FRUGL_SYNC into phases: FRUGL_PHASE(n) guards the code
 * between two of them. A launch runs phase n for every thread of a
 * block before phase n + 1. Only memory outlives a phase, so such a
 * kernel keeps what later phases need in FRUGL_SHARED memory. */
typedef struct {
    unsigned x;
} frugl_cuda_dim;

static frugl_cuda_dim blockIdx, threadIdx, gridDim, blockDim;
static int frugl_cuda_phase;

#define __global__ FRUGL_KERNEL
/* A kernel of this header. */
#define FRUGL_CUDA_KERNEL __global__
#define FRUGL_CUDA_LONG
#define FRUGL_SHARED static
#define FRUGL_PHASE(n) if (frugl_cuda_phase == (n))
#define FRUGL_SYNC
#define FRUGL_UNROLL_ALL
static void atomicMax(unsigned *p, unsigned v)
{
    *p = v > *p ? v : *p;
}

#if defined(FRUGL_CUDA_REVERSE)
#define FRUGL_CUDA_ORDER(i, n) ((n) - 1 - (i))
#else
#define FRUGL_CUDA_ORDER(i, n) (i)
#endif

#define FRUGL_LAUNCH(m, f, grid, block, phases, args)                                        \
    do {                                                                                     \
        unsigned g_, t_;                                                                     \
        (void)(m);                                                                           \
        gridDim.x = (unsigned)(grid);                                                        \
        blockDim.x = (unsigned)(block);                                                      \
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

#define FRUGL_PHASE(n)
#define FRUGL_ARGS(...) __VA_ARGS__

#if defined(FRUGL_CUDA_HOST)

/* The kernels are in the other half. Here those of this header only give the
 * types of their arguments, so what they call needs to compile and never
 * runs. */
#define FRUGL_CUDA_KERNEL static inline
#define FRUGL_CUDA_LONG
#define FRUGL_SHARED static
#define FRUGL_SYNC
#define FRUGL_UNROLL_ALL
static dim3 blockIdx, threadIdx, blockDim, gridDim;
static inline void atomicMax(unsigned *p, unsigned v)
{
    *p = v > *p ? v : *p;
}

#define FRUGL_LAUNCH_ON(m, stream, f, grid, block, args)                                     \
    do {                                                                                     \
        static void *k_;                                                                     \
        if (k_ || frugl_cuda_kernel(m, #f, &k_))                                             \
            frugl_cuda_launch(m, stream, k_, (decltype(&f))0, grid, block, FRUGL_ARGS args); \
    } while (0)

/* The line of a step that runs its kernel f on the arena, whose arguments are
 * places in the arena. A step has thousands of these. As numbers in a table
 * they take gcc a fraction of the time that calls with these arguments take. */
#define FRUGL_RUN(f, grid, block, phases, ...)                                               \
    do {                                                                                     \
        static const long at_[] = {grid, block, __VA_ARGS__};                                \
        frugl_cuda_run(m_, A_, &f, at_, sizeof at_ / sizeof *at_);                           \
    } while (0)

#else

#if defined(FRUGL_CUDA_OWN_KERNELS)
/* Another file of the library compiles the kernels of this header, so here
 * they are functions that nothing calls. */
#define FRUGL_CUDA_KERNEL __device__ static inline
#elif defined(FRUGL_CUDA_KERNELS)
#define FRUGL_CUDA_KERNEL extern "C" __global__
#else
#define FRUGL_CUDA_KERNEL __global__ static
#endif
/* Before the name of a kernel with blocks of 1024 threads. The compiler then
 * gives a thread no more registers than the GPU has for that many. */
#define FRUGL_CUDA_LONG __launch_bounds__(1024)
#define FRUGL_SHARED __shared__
#define FRUGL_SYNC __syncthreads()
/* Unrolls the loop after it, so that its arrays can be registers. */
#define FRUGL_UNROLL_ALL _Pragma("unroll")
#define FRUGL_LAUNCH_ON(m, stream, f, grid, block, args)                                     \
    frugl_cuda_launch(m, stream, NULL, f, grid, block, FRUGL_ARGS args)

#endif

/* Kernels and GEMMs run in order on the default stream. */
#define FRUGL_LAUNCH(m, f, grid, block, phases, args) FRUGL_LAUNCH_ON(m, NULL, f, grid, block, args)

#endif

#if !defined(FRUGL_RUN)
#define FRUGL_RUN(f, grid, block, phases, ...)                                               \
    FRUGL_LAUNCH(m_, f, grid, block, phases, (A_, __VA_ARGS__))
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

/* Eight bf16 or f16 values: element 2i is the low half of word i. */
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

/* c plus the dot product of the four bytes of a, each below 128, and those
 * of b, modulo 2^32. The bytes of b have a sign or not. */
FRUGL_FN uint32_t frugl_cuda_dot_u8(uint32_t a, uint32_t b, uint32_t c)
{
#if defined(__CUDA_ARCH__)
    return __dp4a(a, b, c);
#else
    int i;
    for (i = 0; i < 32; i += 8)
        c += (a >> i & 255u) * (b >> i & 255u);
    return c;
#endif
}

FRUGL_FN uint32_t frugl_cuda_dot_i8(uint32_t a, uint32_t b, uint32_t c)
{
#if defined(__CUDA_ARCH__)
    return (uint32_t)__dp4a((int)a, (int)b, (int)c);
#else
    int i;
    for (i = 0; i < 32; i += 8)
        c += (a >> i & 255u) * (uint32_t)(int32_t)(int8_t)(b >> i & 255u);
    return c;
#endif
}

/* The values of A that a block of q4 weights multiplies, as whole numbers
 * times `unit`: at most 2^22 in size and off by at most half a unit, which is
 * 2^-22 of the largest value. Word j of byte[p] holds byte p of values 4j to
 * 4j + 3. The last byte has the sign. `eight` is 8 times their sum. */
typedef struct {
    uint32_t byte[3][FRUGL_QBLOCK / 4];
    uint32_t eight;
    float unit;
} frugl_whole;

FRUGL_FN frugl_whole frugl_cuda_whole(const float *x)
{
    frugl_whole w;
    /* The bits of a NaN or an infinity are above those of any other size. The
     * first size keeps the unit of a block of zeros a normal number. */
    uint32_t most = 30u << 23, sum = 0, one;
    float shift;
    int i;
    FRUGL_UNROLL_ALL
    for (i = 0; i < FRUGL_QBLOCK; i++) {
        uint32_t size = frugl_bits(x[i]) & 0x7FFFFFFFu;
        most = size > most ? size : most;
    }
    most &= 0x7F800000u;
    /* Added to `shift`, a value leaves its whole number in the low bits. */
    shift = frugl_float((most + (2u << 23)) | 0x400000u);
    one = frugl_bits(shift);
    FRUGL_UNROLL_ALL
    for (i = 0; i < FRUGL_QBLOCK; i += 4) {
        uint32_t a = frugl_bits(x[i] + shift) - one;
        uint32_t b = frugl_bits(x[i + 1] + shift) - one;
        uint32_t c = frugl_bits(x[i + 2] + shift) - one;
        uint32_t d = frugl_bits(x[i + 3] + shift) - one;
        uint32_t ac = (a & 0xFFFFu) | c << 16, bd = (b & 0xFFFFu) | d << 16;
        sum += a + b + c + d;
        w.byte[0][i / 4] = (ac & 0x00FF00FFu) | (bd & 0x00FF00FFu) << 8;
        w.byte[1][i / 4] = (ac >> 8 & 0x00FF00FFu) | (bd & 0xFF00FF00u);
        ac = (a >> 16) | (c & 0xFFFF0000u), bd = (b >> 16) | (d & 0xFFFF0000u);
        w.byte[2][i / 4] = (ac & 0x00FF00FFu) | (bd & 0x00FF00FFu) << 8;
    }
    w.eight = 8 * sum;
    /* A block with a value of 2^123 or more gives a NaN, as one with a NaN. */
    w.unit = most < 250u << 23 ? frugl_float(most - (21u << 23)) : NAN;
    return w;
}

/* The sum of the products of a block of q4 codes and those values. It is
 * exact up to the rounding of the sum to f32: a sum is at most 2^30, so what
 * wraps around on the way does no harm. */
FRUGL_FN float frugl_cuda_q4_dot(frugl_u4 codes, const frugl_whole *x)
{
    uint32_t word[4], sum = 0;
    int p, i;
    word[0] = codes.x, word[1] = codes.y, word[2] = codes.z, word[3] = codes.w;
    FRUGL_UNROLL_ALL
    for (p = 2; p >= 0; p--) {
        uint32_t s = 0;
        FRUGL_UNROLL_ALL
        for (i = 0; i < 4; i++) {
            uint32_t low = word[i] & 0x0F0F0F0Fu, high = word[i] >> 4 & 0x0F0F0F0Fu;
            const uint32_t *b = x->byte[p];
            s = p == 2 ? frugl_cuda_dot_i8(low, b[i], s) : frugl_cuda_dot_u8(low, b[i], s);
            s = p == 2 ? frugl_cuda_dot_i8(high, b[i + 4], s)
                       : frugl_cuda_dot_u8(high, b[i + 4], s);
        }
        sum = (sum << 8) + s;
    }
    return (float)(int32_t)(sum - x->eight) * x->unit;
}

/* The f16 value with the bits h in f32, as frugl_f16_load gives it, which
 * a GPU has an instruction for. */
FRUGL_FN float frugl_cuda_f16(uint16_t h)
{
#if defined(FRUGL_CUDA_EMULATE) || defined(FRUGL_CUDA_DRIVER)
    return frugl_f16_load(h);
#elif defined(__CUDACC_RTC__)
    /* cuda_fp16.h is not part of NVRTC. */
    float x;
    asm("cvt.f32.f16 %0, %1;" : "=f"(x) : "h"(h));
    return x;
#else
    __half v;
    memcpy(&v, &h, sizeof v);
    return __half2float(v);
#endif
}

/* x rounded to the bits of an f16 value, as frugl_f16_store rounds it,
 * which a GPU has an instruction for. */
FRUGL_FN uint16_t frugl_cuda_to_f16(float x)
{
#if defined(FRUGL_CUDA_EMULATE) || defined(FRUGL_CUDA_DRIVER)
    return frugl_f16_store(x);
#elif defined(__CUDACC_RTC__)
    uint16_t h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(x));
    return h;
#else
    __half v = __float2half_rn(x);
    uint16_t h;
    memcpy(&h, &v, sizeof h);
    return h;
#endif
}

/* For the kernel of an attention (see attention.rs). FRUGL_REGS, which
 * frugl_cuda_tiles_k uses too, declares n registers that a thread keeps between
 * phases. FRUGL_QUAD is register i of
 * the thread whose place in its group of four differs in the bits of `by`,
 * as an earlier phase left it. FRUGL_STEPS runs what follows for each b below
 * n, in `each` phases from `first` on.
 *
 * FRUGL_MMA(c, j, a, i, b, at, ld) adds a product of f16 matrices of 16 x 8
 * and 8 x 8 values to one in f32, on the tensor cores of a GPU that has
 * them. Thread 4g + l of a warp holds
 *   of the first, values 2l and 2l + 1 of rows g and g + 8, in registers
 *       a[i] and a[i + 1],
 *   of the second, values 2l and 2l + 1 of column g, which it reads from
 *       word at + g * ld + l of b in shared memory,
 *   of the sum, columns 2l and 2l + 1 of row g and then of row g + 8, in
 *       registers c[j] to c[j + 3].
 * That is how the PTX manual lays out mma.m16n8k8. */
FRUGL_FN uint32_t frugl_cuda_pair(float x, float y)
{
    return frugl_cuda_to_f16(x) | (uint32_t)frugl_cuda_to_f16(y) << 16;
}

#if defined(FRUGL_CUDA_EMULATE)
#define FRUGL_REGS(type, name, n)                                                            \
    static type name##of_[256][n];                                                           \
    type *name = name##of_[threadIdx.x]
#define FRUGL_QUAD(name, i, by) name##of_[threadIdx.x ^ (by)][i]
#define FRUGL_STEPS(b, first, each, n)                                                       \
    for (b = ((unsigned)frugl_cuda_phase - (first)) / (each);                                \
         frugl_cuda_phase >= (first) && b == ((unsigned)frugl_cuda_phase - (first)) / (each) \
         && b < (n);                                                                         \
         b++)
#define FRUGL_MMA(c, j, a, i, b, at, ld)                                                     \
    frugl_cuda_mma(c + (j), &a##of_[threadIdx.x & ~31u][i], sizeof a##of_[0] / 4, b, at, ld)

static inline void frugl_cuda_mma(float *c, const uint32_t *a, size_t each, const uint32_t *b,
                                  unsigned at, unsigned ld)
{
    unsigned g = threadIdx.x / 4 % 8, l = threadIdx.x % 4, i, q;
    for (i = 0; i < 4; i++) {
        float sum = 0.0f;
        for (q = 0; q < 4; q++) {
            uint32_t x = a[(4 * g + q) * each + i / 2], y = b[at + (2 * l + i % 2) * ld + q];
            sum += frugl_cuda_f16((uint16_t)x) * frugl_cuda_f16((uint16_t)y);
            sum += frugl_cuda_f16((uint16_t)(x >> 16)) * frugl_cuda_f16((uint16_t)(y >> 16));
        }
        c[i] += sum;
    }
}
#else
#define FRUGL_REGS(type, name, n) type name[n]
#define FRUGL_STEPS(b, first, each, n) for (b = 0; b < (n); b++)
#define FRUGL_MMA(c, j, a, i, b, at, ld) frugl_cuda_mma(c + (j), a + (i), b, at, ld)
#if defined(FRUGL_CUDA_HOST)
#define FRUGL_QUAD(name, i, by) name[i]
static inline void frugl_cuda_mma(float *, const uint32_t *, const uint32_t *, unsigned, unsigned)
{
}
#else
#define FRUGL_QUAD(name, i, by) __shfl_xor_sync(0xffffffffu, name[i], by)
__device__ __forceinline__ static void frugl_cuda_mma(float *c, const uint32_t *a,
                                                      const uint32_t *b, unsigned at, unsigned ld)
{
#if __CUDA_ARCH__ >= 750
    uint32_t y = b[at + threadIdx.x / 4 % 8 * ld + threadIdx.x % 4];
    asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(y));
#else
    /* An older GPU, or code for one, adds the products one at a time. */
    unsigned l = threadIdx.x % 4, i, q;
    FRUGL_UNROLL_ALL
    for (q = 0; q < 4; q++) {
        uint32_t x[2];
        x[0] = __shfl_sync(0xffffffffu, a[0], threadIdx.x % 32 / 4 * 4 + q);
        x[1] = __shfl_sync(0xffffffffu, a[1], threadIdx.x % 32 / 4 * 4 + q);
        FRUGL_UNROLL_ALL
        for (i = 0; i < 4; i++) {
            uint32_t y = b[at + (2 * l + i % 2) * ld + q];
            c[i] += frugl_cuda_f16((uint16_t)x[i / 2]) * frugl_cuda_f16((uint16_t)y);
            c[i] += frugl_cuda_f16((uint16_t)(x[i / 2] >> 16)) * frugl_cuda_f16((uint16_t)(y >> 16));
        }
    }
#endif
}
#endif
#endif

/* The bits of x in f16. A finite x that f16 rounds to infinity, one of
 * 65520 or more, sets *status to `error`, unless the step failed before: what
 * comes after a failure has no meaning. */
FRUGL_FN uint16_t frugl_cuda_fit_f16(int *status, int error, float x)
{
    uint32_t size = frugl_bits(x) & 0x7fffffffu;
    if (size >= 0x477FF000u && size < 0x7F800000u && *status == FRUGL_OK)
        *status = error;
    return frugl_cuda_to_f16(x);
}

/* Sets *status as frugl_cuda_fit_f16 does if x, which a GEMM stored in f16, is
 * infinite or NaN: only an overflow makes it so, as its operands are finite. */
FRUGL_FN void frugl_cuda_finite(int *status, int error, float x)
{
    if ((frugl_bits(x) & 0x7F800000u) == 0x7F800000u && *status == FRUGL_OK)
        *status = error;
}

#if !defined(FRUGL_KERNELS_ONLY)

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
    /* Which f16 copies of params the model that ran last keeps, 0 for none.
     * Models that make the same copies at the same place have one number. */
    uint64_t kept;
    /* Whether a step has to make its f16 copies of params again: since the
     * last one a tensor was uploaded, a model with others ran, a step failed or a
     * step stored a param that is too large for its copy, which the second
     * int of the arena says. */
    int changed;
    /* Memory outside the arena that GEMMs widen a bf16, f16 or quantized B
     * into and store A in f16 in, of wide_floats f32 values. */
    float *wide;
    size_t wide_floats;
    /* The values at the start of it that frugl_cuda_thin keeps for later
     * GEMMs of the step. */
    size_t held;
    /* Only with weights in host memory: */
    /* That memory, once a step tried to pin it. NULL if it could not be
     * pinned. */
    uint8_t *pinned;
    int tried_pin;
    /* Only with weights on the disk: */
    /* FRUGL_CUDA_STAGES buffers of `stage_bytes` one after another, and how
     * many parts came from the disk so far. */
    uint8_t *stages;
    size_t stage_bytes, reads;
#if !defined(FRUGL_CUDA_EMULATE)
    /* Reached when the GPU has what a buffer held. */
    cudaEvent_t sent[FRUGL_CUDA_STAGES];
#endif
    /* Only with a cache of experts: */
    /* Which matrices of the tables in host memory the device holds, or NULL
     * if none. */
    struct frugl_cuda_cache *cache;
    /* Only with weights in host memory: */
#if defined(FRUGL_CUDA_EMULATE)
    /* The copies that have started and do not count as done yet. */
    struct {
        size_t at, bytes;
        const uint8_t *src;
        uint8_t *dst;
    } copy[FRUGL_CUDA_COPIES], back[FRUGL_CUDA_COPIES];
#else
    /* The stream of the copies, which run next to the kernels, an event that
     * the kernels before a copy reach and one that each copy reaches. */
    cudaStream_t copies;
    cudaEvent_t ran, arrived[FRUGL_CUDA_COPIES];
    /* The same for the copies back to the host. */
    cudaStream_t backs;
    cudaEvent_t landed[FRUGL_CUDA_COPIES];
#endif
    /* Always: */
    /* The steps that are queued, oldest first from `first`, and what each
     * reports once it is done: its status and its i32 states of one
     * element, one row of `reports` for each. */
    int first, queued;
    int32_t (*reports)[FRUGL_CUDA_REPORT + 1];
#if !defined(FRUGL_CUDA_EMULATE)
    int32_t *report;                    /* the row of the last step, on the device */
    cudaEvent_t done[FRUGL_CUDA_AHEAD]; /* reached when a step's row is copied */
#endif
    /* How the sums of the gradients go to the other devices of a run on
     * several, or NULL. */
    struct frugl_cuda_exchange *x;
} frugl_cuda_model;

struct frugl_cuda_exchange;
static int frugl_cuda_gather(frugl_cuda_model *m, int failed);
static int frugl_cuda_settle(frugl_cuda_model *m, int host);
static void frugl_cuda_unshare(frugl_cuda_model *m);

#define FRUGL_CUDA_SLOT(H) (*(frugl_cuda_model **)((uint8_t *)(H) + 8))

static inline int frugl_cuda_fail(frugl_cuda_model *m, const char *what, const char *why)
{
    if (m->err == FRUGL_OK)
        fprintf(stderr, "frugl: %s: %s\n", what, why);
    m->err = FRUGL_ERR_GPU;
    return FRUGL_ERR_GPU;
}

#if defined(FRUGL_CUDA_HOST)

/* The compiled kernels of all models in the library, in pieces that hold
 * some kernels each, and the module of each piece that is on the GPU. The
 * last entry has no code. A kernel has the same name in every piece that
 * holds it, and is the same there. */
extern "C" struct frugl_cuda_piece {
    const unsigned char *code;
    void *module;
} frugl_cuda_pieces[] __attribute__((visibility("hidden")));

/* The functions of the NVIDIA driver that load and start the kernels.
 * cuda.h declares these, but a toolkit can come without it. Each returns 0,
 * or an error as the runtime numbers it. */
static struct frugl_cuda_driver {
    int (*load)(void **module, const void *bytes);
    int (*unload)(void *module);
    int (*find)(void **kernel, void *module, const char *name);
    int (*launch)(void *kernel, unsigned gx, unsigned gy, unsigned gz, unsigned bx, unsigned by,
                  unsigned bz, unsigned shared, void *stream, void **args, void **extra);

    ~frugl_cuda_driver()
    {
        struct frugl_cuda_piece *p;
        for (p = frugl_cuda_pieces; unload && p->code; p++) {
            if (p->module)
                unload(p->module);
            p->module = NULL;
        }
    }
} frugl_cuda_gpu;

/* Sets *k to the kernel `name`. Returns 0 after a failure. */
static int frugl_cuda_kernel(frugl_cuda_model *m, const char *name, void **k)
{
    struct frugl_cuda_driver *g = &frugl_cuda_gpu;
    struct frugl_cuda_piece *p;
    int e = cudaErrorSymbolNotFound;
    if (m->err != FRUGL_OK)
        return 0;
    if (!g->launch) {
        void *so = dlopen("libcuda.so.1", RTLD_NOW);
        if (so) {
            *(void **)&g->load = dlsym(so, "cuModuleLoadData");
            *(void **)&g->unload = dlsym(so, "cuModuleUnload");
            *(void **)&g->find = dlsym(so, "cuModuleGetFunction");
            *(void **)&g->launch = dlsym(so, "cuLaunchKernel");
        }
    }
    if (!g->load || !g->unload || !g->find || !g->launch) {
        frugl_cuda_fail(m, "cannot load the kernels", "the NVIDIA driver is too old");
        return 0;
    }
    for (p = frugl_cuda_pieces; e == cudaErrorSymbolNotFound && p->code; p++) {
        e = p->module ? 0 : g->load(&p->module, p->code);
        if (e == 0)
            e = g->find(k, p->module, name);
    }
    if (e != 0)
        frugl_cuda_fail(m, "cannot load a kernel", cudaGetErrorString((cudaError_t)e));
    return e == 0;
}

/* A kernel of a step and what the driver calls it, once a step ran it. */
struct frugl_cuda_fn {
    const char *name;
    void *k;
};

/* Runs the kernel f on the arena A. `at` holds its blocks, the threads of each
 * and its other arguments, n numbers in all. */
static void frugl_cuda_run(frugl_cuda_model *m, uint8_t *A, struct frugl_cuda_fn *f, const long *at,
                           size_t n)
{
    void *args[n - 1];
    size_t i;
    int e;
    if (m->err != FRUGL_OK || (!f->k && !frugl_cuda_kernel(m, f->name, &f->k)))
        return;
    args[0] = &A;
    for (i = 2; i < n; i++)
        args[i - 1] = (void *)&at[i];
    e = frugl_cuda_gpu.launch(f->k, (unsigned)at[0], 1, 1, (unsigned)at[1], 1, 1, 0, NULL, args,
                              NULL);
    if (e != 0)
        frugl_cuda_fail(m, "a kernel failed", cudaGetErrorString((cudaError_t)e));
}

#endif

#if !defined(FRUGL_CUDA_EMULATE)
template <typename T> struct frugl_cuda_arg {
    typedef T type;
};

/* Launches the kernel f, which is k to the driver if the host code compiles
 * on its own. After a failure the step launches nothing more. Kernels with
 * equally many arguments share one instance of this function. */
template <typename... T>
__attribute__((noinline)) static void
frugl_cuda_launch(frugl_cuda_model *m, void *stream, void *k, void (*f)(T...), unsigned grid,
                  unsigned block, typename frugl_cuda_arg<T>::type... args)
{
    void *at[] = {(void *)&args...};
    if (m->err != FRUGL_OK)
        return;
#if defined(FRUGL_CUDA_HOST)
    int e = frugl_cuda_gpu.launch(k, grid, 1, 1, block, 1, 1, 0, stream, at, NULL);
    (void)f;
    if (e != 0)
        frugl_cuda_fail(m, "a kernel failed", cudaGetErrorString((cudaError_t)e));
#else
    (void)k;
    cudaLaunchKernel(f, dim3(grid), dim3(block), at, 0, (cudaStream_t)stream);
#endif
}
#endif

/* Only with weights in host memory: */
/* Gives the whole pages of the `bytes` at p back to the system. The GPU has
 * their values, and a caller that reads them copies them back. Without a GPU
 * they hold NaNs first, so that a step that still read them would show it. */
static inline void frugl_cuda_forget(uint8_t *p, size_t bytes)
{
#if defined(FRUGL_CUDA_EMULATE)
    memset(p, 0xFF, bytes);
#endif
#if defined(__linux__)
    size_t page = (size_t)sysconf(_SC_PAGESIZE);
    size_t from = ((size_t)p + page - 1) / page * page, to = ((size_t)p + bytes) / page * page;
    if (from < to)
        madvise((void *)from, to - from, MADV_DONTNEED);
#else
    (void)p;
    (void)bytes;
#endif
}

/* Only with weights on the disk: */
/* Tells the system that the pages of the file that hold the `bytes` at p will
 * be needed or, without `soon`, that they are not. */
static inline void frugl_cuda_advise(const uint8_t *p, size_t bytes, int soon)
{
#if !defined(_WIN32)
    size_t page = (size_t)sysconf(_SC_PAGESIZE), before = (size_t)p % page;
    if (bytes)
        madvise((void *)(p - before), before + bytes, soon ? MADV_WILLNEED : MADV_DONTNEED);
#else
    (void)p;
    (void)bytes;
    (void)soon;
#endif
}

/* Takes the pages of the file that hold the `bytes` at p out of the memory of
 * this process. The file keeps them. Memory without a file would lose what it
 * holds, so this does nothing unless FRUGL_CUDA_FILE says that a shared mapping
 * of a file holds the weights on the disk. */
static inline void frugl_cuda_unmap(const uint8_t *p, size_t bytes)
{
#if defined(FRUGL_CUDA_FILE)
    frugl_cuda_advise(p, bytes, 0);
#else
    (void)p;
    (void)bytes;
#endif
}

/* Starts to read the `bytes` at p. Linux reads only the first few MB of a
 * large request, so this makes small ones. */
static inline void frugl_cuda_will_need(const uint8_t *p, size_t bytes)
{
    size_t i, n = 128 << 10;
    for (i = 0; i < bytes; i += n)
        frugl_cuda_advise(p + i, bytes - i < n ? bytes - i : n, 1);
}

/* Always: */
#if defined(FRUGL_CUDA_EMULATE)

static inline uint8_t *frugl_cuda_alloc(size_t bytes)
{
    return (uint8_t *)calloc(bytes, 1);
}

static inline void frugl_cuda_free(uint8_t *dev)
{
    free(dev);
}

static inline void frugl_cuda_put(frugl_cuda_model *m, void *dst, const void *src, size_t bytes)
{
    (void)m;
    memcpy(dst, src, bytes);
}

static inline void frugl_cuda_download(frugl_cuda_model *m, void *dst, size_t at, size_t bytes)
{
    memcpy(dst, m->dev + at, bytes);
}

static inline void frugl_cuda_copy(frugl_cuda_model *m, uint8_t *dst, size_t at, size_t bytes)
{
    memcpy(dst, m->dev + at, bytes);
}

/* Only with weights in host memory: */
static inline void frugl_cuda_pin(frugl_cuda_model *m, uint8_t *p, size_t bytes)
{
    (void)m;
    (void)p;
    (void)bytes;
}

/* On a GPU a copy ends at some time between its start and the wait for it.
 * Here it runs at its start or, with FRUGL_CUDA_REVERSE, at the wait, with
 * NaNs in its place until then. A step is only correct if both give the same
 * bits. */
static inline void frugl_cuda_start(frugl_cuda_model *m, int slot, size_t at, const uint8_t *src,
                                    size_t bytes)
{
#if defined(FRUGL_CUDA_REVERSE)
    memset(m->dev + at, 0xFF, bytes);
#else
    memcpy(m->dev + at, src, bytes);
#endif
    m->copy[slot].at = at;
    m->copy[slot].src = src;
    m->copy[slot].bytes = bytes;
}

static inline void frugl_cuda_arrive(frugl_cuda_model *m, int slot)
{
#if defined(FRUGL_CUDA_REVERSE)
    memcpy(m->dev + m->copy[slot].at, m->copy[slot].src, m->copy[slot].bytes);
#endif
    m->copy[slot].bytes = 0;
}

/* The same for a copy back to the host. */
static inline void frugl_cuda_put_back(frugl_cuda_model *m, int slot, uint8_t *dst, size_t at,
                                       size_t bytes)
{
#if defined(FRUGL_CUDA_REVERSE)
    memset(dst, 0xFF, bytes);
#else
    memcpy(dst, m->dev + at, bytes);
#endif
    m->back[slot].at = at;
    m->back[slot].dst = dst;
    m->back[slot].bytes = bytes;
}

static inline void frugl_cuda_landed(frugl_cuda_model *m, int slot)
{
#if defined(FRUGL_CUDA_REVERSE)
    memcpy(m->back[slot].dst, m->dev + m->back[slot].at, m->back[slot].bytes);
#endif
    m->back[slot].bytes = 0;
}

/* Only with weights on the disk: */
static inline uint8_t *frugl_cuda_stages(size_t bytes)
{
    return (uint8_t *)malloc(bytes);
}

static inline void frugl_cuda_free_stages(frugl_cuda_model *m)
{
    free(m->stages);
}

/* Ends the copy from buffer k, which gets other bytes next. */
static inline void frugl_cuda_drain(frugl_cuda_model *m, int k)
{
    int i;
    for (i = 0; i < FRUGL_CUDA_COPIES; i++)
        if (m->copy[i].bytes && m->copy[i].src == m->stages + k * m->stage_bytes)
            frugl_cuda_arrive(m, i);
}

static inline void frugl_cuda_sent(frugl_cuda_model *m, int k)
{
    (void)m;
    (void)k;
}

/* Always: */
/* Clears `bytes` of device memory at p. */
static inline void frugl_cuda_clear(frugl_cuda_model *m, void *p, size_t bytes)
{
    (void)m;
    memset(p, 0, bytes);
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
static inline void frugl_cuda_put(frugl_cuda_model *m, void *dst, const void *src, size_t bytes)
{
    cudaError_t e;
    if (m->err != FRUGL_OK)
        return;
    e = cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice);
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

/* Copies `bytes` from offset `at` of the device arena to `dst` on the
 * device. */
static inline void frugl_cuda_copy(frugl_cuda_model *m, uint8_t *dst, size_t at, size_t bytes)
{
    cudaError_t e = cudaMemcpy(dst, m->dev + at, bytes, cudaMemcpyDeviceToDevice);
    if (e != cudaSuccess)
        frugl_cuda_fail(m, "copy on the GPU failed", cudaGetErrorString(e));
}

/* Only with weights in host memory: */
/* Pins the pages of the `bytes` of host memory at p, so that the GPU copies
 * from them itself. Without that, which a system may refuse, the copies are
 * slower and just as right. */
static inline void frugl_cuda_pin(frugl_cuda_model *m, uint8_t *p, size_t bytes)
{
    size_t before = (size_t)p % 4096;
    /* A step that failed may have left copies on their way. */
    if (m->copies || m->backs)
        cudaDeviceSynchronize();
    if (m->tried_pin)
        return;
    m->tried_pin = 1;
    if (cudaHostRegister(p - before, (bytes + before + 4095) / 4096 * 4096,
                         cudaHostRegisterDefault) == cudaSuccess)
        m->pinned = p - before;
    else {
        cudaGetLastError();
        fprintf(stderr,
                "note: the system did not lock the %.2f GiB in host memory in place, "
                "so each step copies them slower than planned\n",
                (double)bytes / (1 << 30));
    }
}

/* The start of a copy on `stream`: it waits for the kernels launched before
 * it. Makes the stream and the event that it reaches on the first use. */
static inline cudaError_t frugl_cuda_after(frugl_cuda_model *m, cudaStream_t *stream,
                                           cudaEvent_t *reached)
{
    cudaError_t e = cudaSuccess;
    if (!*stream)
        e = cudaStreamCreateWithFlags(stream, cudaStreamNonBlocking);
    if (e == cudaSuccess && !m->ran)
        e = cudaEventCreateWithFlags(&m->ran, cudaEventDisableTiming);
    if (e == cudaSuccess && !*reached)
        e = cudaEventCreateWithFlags(reached, cudaEventDisableTiming);
    if (e == cudaSuccess)
        e = cudaEventRecord(m->ran, NULL);
    if (e == cudaSuccess)
        e = cudaStreamWaitEvent(*stream, m->ran, 0);
    return e;
}

/* Starts a copy of `bytes` at src in host memory to the arena at `at`. It
 * waits for the kernels launched before it, which may use that memory, and
 * those launched after it do not wait for it until frugl_cuda_arrive(). */
static inline void frugl_cuda_start(frugl_cuda_model *m, int slot, size_t at, const uint8_t *src,
                                    size_t bytes)
{
    cudaError_t e;
    if (m->err != FRUGL_OK)
        return;
    e = frugl_cuda_after(m, &m->copies, &m->arrived[slot]);
    if (e == cudaSuccess)
#if defined(FRUGL_CUDA_DRIVER)
        e = frugl_driver_to_device(m->dev + at, src, bytes, m->copies);
#else
        e = cudaMemcpyAsync(m->dev + at, src, bytes, cudaMemcpyHostToDevice, m->copies);
#endif
    if (e == cudaSuccess)
        e = cudaEventRecord(m->arrived[slot], m->copies);
    if (e != cudaSuccess)
        frugl_cuda_fail(m, "copy to the GPU failed", cudaGetErrorString(e));
}

/* Starts a copy of `bytes` of the arena at `at` back to dst in host memory. No
 * kernel writes them before frugl_cuda_landed(). */
static inline void frugl_cuda_put_back(frugl_cuda_model *m, int slot, uint8_t *dst, size_t at,
                                       size_t bytes)
{
    cudaError_t e;
    if (m->err != FRUGL_OK)
        return;
    e = frugl_cuda_after(m, &m->backs, &m->landed[slot]);
    if (e == cudaSuccess)
        e = cudaMemcpyAsync(dst, m->dev + at, bytes, cudaMemcpyDeviceToHost, m->backs);
    if (e == cudaSuccess)
        e = cudaEventRecord(m->landed[slot], m->backs);
    if (e != cudaSuccess)
        frugl_cuda_fail(m, "copy from the GPU failed", cudaGetErrorString(e));
}

/* Makes the kernels launched from here on wait for a copy. */
static inline void frugl_cuda_await(frugl_cuda_model *m, cudaEvent_t copied)
{
    cudaError_t e;
    if (m->err != FRUGL_OK)
        return;
    e = cudaStreamWaitEvent(NULL, copied, 0);
    if (e != cudaSuccess)
        frugl_cuda_fail(m, "cannot wait for a copy", cudaGetErrorString(e));
}

static inline void frugl_cuda_arrive(frugl_cuda_model *m, int slot)
{
    frugl_cuda_await(m, m->arrived[slot]);
}

static inline void frugl_cuda_landed(frugl_cuda_model *m, int slot)
{
    frugl_cuda_await(m, m->landed[slot]);
}

/* Only with weights on the disk: */
/* Memory of `bytes` that the GPU copies from itself. */
static inline uint8_t *frugl_cuda_stages(size_t bytes)
{
    void *p = NULL;
    return cudaMallocHost(&p, bytes) == cudaSuccess ? (uint8_t *)p : NULL;
}

static inline void frugl_cuda_free_stages(frugl_cuda_model *m)
{
    int i;
    if (m->stages)
        cudaFreeHost(m->stages);
    for (i = 0; i < FRUGL_CUDA_STAGES; i++) {
        if (m->sent[i])
            cudaEventDestroy(m->sent[i]);
        m->sent[i] = NULL;
    }
}

/* Waits until the GPU has what buffer k held. */
static inline void frugl_cuda_drain(frugl_cuda_model *m, int k)
{
    if (m->sent[k] && cudaEventSynchronize(m->sent[k]) != cudaSuccess)
        frugl_cuda_fail(m, "cannot wait for a copy", "the GPU stopped");
}

static inline void frugl_cuda_sent(frugl_cuda_model *m, int k)
{
    cudaError_t e = cudaSuccess;
    if (!m->sent[k])
        e = cudaEventCreateWithFlags(&m->sent[k], cudaEventDisableTiming);
    if (e == cudaSuccess)
        e = cudaEventRecord(m->sent[k], m->copies);
    if (e != cudaSuccess)
        frugl_cuda_fail(m, "cannot wait for a copy", cudaGetErrorString(e));
}

/* Always: */
static inline void frugl_cuda_clear(frugl_cuda_model *m, void *p, size_t bytes)
{
    cudaError_t e;
    if (m->err != FRUGL_OK)
        return;
    e = cudaMemsetAsync(p, 0, bytes);
    if (e != cudaSuccess)
        frugl_cuda_fail(m, "cannot clear GPU memory", cudaGetErrorString(e));
}

static inline void frugl_cuda_check(frugl_cuda_model *m)
{
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess)
        frugl_cuda_fail(m, "a kernel failed", cudaGetErrorString(e));
}

/* One cuBLAS handle for every model of this file, made by the first GEMM and
 * freed with the last arena, since it holds memory of the GPU. A picture opens
 * a library, runs it once and closes it. */
static cublasHandle_t frugl_cublas;
static int frugl_cublas_made;
static int frugl_cuda_arenas; /* that the GPU holds */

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

/* Copies `bytes` from the host to byte offset `at` of the arena. */
static inline void frugl_cuda_upload(frugl_cuda_model *m, size_t at, const void *src,
                                     size_t bytes)
{
    frugl_cuda_put(m, m->dev + at, src, bytes);
}

/* Only with weights on the disk: */
/* As frugl_cuda_start() for `n` bytes at src and the `more` bytes at `by`,
 * which go right after them. A file holds both. They are read into the buffer
 * that was used longest ago, of at least `most` bytes, while the GPU runs the
 * kernels launched so far. */
static inline void frugl_cuda_read(frugl_cuda_model *m, int slot, size_t at, const uint8_t *src,
                                   size_t n, const uint8_t *by, size_t more, size_t most)
{
    int k;
    uint8_t *stage;
    if (m->err != FRUGL_OK)
        return;
    if (m->stage_bytes < most) {
        for (k = 0; k < FRUGL_CUDA_STAGES; k++)
            frugl_cuda_drain(m, k);
        frugl_cuda_free_stages(m);
        m->stages = frugl_cuda_stages(FRUGL_CUDA_STAGES * most);
        m->stage_bytes = m->stages ? most : 0;
        if (!m->stages) {
            frugl_cuda_fail(m, "cannot read the weights on the disk", "out of memory");
            return;
        }
    }
    k = (int)(m->reads++ % FRUGL_CUDA_STAGES);
    stage = m->stages + k * m->stage_bytes;
    frugl_cuda_drain(m, k);
    frugl_cuda_will_need(src, n);
    frugl_cuda_will_need(by, more);
    memcpy(stage, src, n);
    memcpy(stage + n, by, more);
    frugl_cuda_unmap(src, n);
    frugl_cuda_unmap(by, more);
    frugl_cuda_start(m, slot, at, stage, n + more);
    frugl_cuda_sent(m, k);
}

/* Only with weights in host memory: */
/* Copies the `n` rows that `pick` names of a matrix of `bound` rows in host
 * memory to the arena at `at`, one after another: the `codes` bytes of each
 * row at src and then, if it is quantized, the `scales` bytes of each at by.
 * An index out of range sets the step status, as it does in a kernel. */
static inline void frugl_cuda_rows(frugl_cuda_model *m, size_t at, const uint8_t *src,
                                   size_t codes, const uint8_t *by, size_t scales,
                                   const int32_t *pick, size_t n, int32_t bound)
{
    uint8_t *rows = (uint8_t *)malloc(n * (codes + scales));
    int status = FRUGL_OK;
    size_t i;
    if (!rows) {
        frugl_cuda_fail(m, "cannot copy the rows of a batch", "out of memory");
        return;
    }
    for (i = 0; i < n; i++) {
        size_t r = 0;
        if (pick[i] < 0 || pick[i] >= bound)
            status = FRUGL_ERR_INDEX;
        else
            r = (size_t)pick[i];
        memcpy(rows + i * codes, src + r * codes, codes);
        if (scales)
            memcpy(rows + n * codes + i * scales, by + r * scales, scales);
    }
    frugl_cuda_upload(m, at, rows, n * (codes + scales));
    if (status != FRUGL_OK)
        frugl_cuda_upload(m, 0, &status, sizeof status);
    free(rows);
}

/* Only with a cache of experts: */
/* A table of matrices in host memory: the byte offsets of its codes and
 * scales in the host arena and of the cached ones in the arena on the device,
 * and the bytes that a matrix has of each. One that is not quantized has
 * only codes. */
typedef struct {
    size_t from, from_scales, to, to_scales, codes, scales;
} frugl_cuda_table;

/* The cache has slots for some matrices of each table. Matrix i of every
 * table is in the same slot, slot[i], or -1. Slot s holds matrix holds[s], or
 * -1. The slots are a ring in the order of their last use. The entry after
 * them all, which is no slot, comes before the newest and after the oldest.
 *
 * The calls of frugl_cuda_keep are counted. when[s] is the last one that used
 * slot s and last[f] the last one of the layer whose first matrix is f, or 0. */
typedef struct frugl_cuda_cache {
    int32_t *slot, *holds, *newer, *older;
    uint32_t *when, *last, calls;
} frugl_cuda_cache;

static inline frugl_cuda_cache *frugl_cuda_cache_new(int32_t matrices, int32_t slots)
{
    size_t n = (size_t)slots + 1, i;
    frugl_cuda_cache *c = (frugl_cuda_cache *)malloc(
        sizeof *c + (2 * (size_t)matrices + 4 * n) * sizeof(int32_t));
    if (!c)
        return NULL;
    c->calls = 0;
    c->slot = (int32_t *)(c + 1);
    c->holds = c->slot + matrices;
    c->newer = c->holds + n;
    c->older = c->newer + n;
    c->when = (uint32_t *)(c->older + n);
    c->last = c->when + n;
    memset(c->slot, -1, ((size_t)matrices + n) * sizeof(int32_t));
    memset(c->when, 0, ((size_t)matrices + n) * sizeof(uint32_t));
    for (i = 0; i < n; i++) {
        c->older[i] = (int32_t)((i + 1) % n);
        c->newer[(i + 1) % n] = (int32_t)i;
    }
    return c;
}

/* Makes slot s of `slots` the one used last. */
static inline void frugl_cuda_use(frugl_cuda_cache *c, int32_t slots, int32_t s)
{
    c->when[s] = c->calls;
    c->older[c->newer[s]] = c->older[s];
    c->newer[c->older[s]] = c->newer[s];
    c->older[s] = c->older[slots];
    c->newer[s] = slots;
    c->newer[c->older[s]] = s;
    c->older[slots] = s;
}

/* The slot that a new matrix takes in a call of a layer whose last call was
 * `before`: a free one or the one used longest ago, if no layer used it since.
 *
 * Otherwise the layers since then used every slot and will do so again in the
 * same order, as those that read a long prompt chunk by chunk do. The one
 * used longest ago is then needed next. So the matrix takes the slot used last
 * before this call, whose layer has the longest wait. `at` is where the
 * search for that one goes on. */
static inline int32_t frugl_cuda_slot(const frugl_cuda_cache *c, int32_t slots, uint32_t before,
                                      int32_t *at)
{
    int32_t s = c->newer[slots];
    if (c->holds[s] < 0 || c->when[s] < before)
        return s;
    while (*at == slots || c->when[*at] == c->calls)
        *at = c->older[*at];
    return *at;
}

/* Brings the matrices that the next GEMMs pick to the device and stores the
 * slot of each at `to`. Batch p picks matrix `first` plus the i32 at `at` +
 * p * `stride`, which has to be below `bound`. One out of range sets the step
 * status, as it does in a kernel. The matrices held already count as used
 * before any other gives up its slot, so with a slot for each pick none of
 * them does. */
static inline void frugl_cuda_keep(frugl_cuda_model *m, const uint8_t *H,
                                   const frugl_cuda_table *table, int tables, int32_t matrices,
                                   int32_t slots, size_t at, size_t stride, size_t batch,
                                   int32_t first, int32_t bound, size_t to)
{
    size_t span = (batch - 1) * stride + 1, p;
    int32_t *pick = (int32_t *)malloc((span + batch) * sizeof(int32_t)), *slot = pick + span;
    int status = FRUGL_OK, t;
    int32_t top = slots;
    uint32_t before;
    frugl_cuda_cache *c;
    if (!m->cache)
        m->cache = frugl_cuda_cache_new(matrices, slots);
    c = m->cache;
    if (!pick || !c) {
        frugl_cuda_fail(m, "cannot cache experts on the GPU", "out of memory");
        free(pick);
        return;
    }
    frugl_cuda_download(m, pick, at, span * sizeof(int32_t));
    if (m->err != FRUGL_OK) {
        free(pick);
        return;
    }
    before = c->last[first];
    c->last[first] = ++c->calls;
    for (p = 0; p < batch; p++) {
        int32_t i = pick[p * stride];
        if (i < 0 || i >= bound) {
            status = FRUGL_ERR_INDEX;
            i = 0;
        }
        slot[p] = first + i;
        if (c->slot[first + i] >= 0)
            frugl_cuda_use(c, slots, c->slot[first + i]);
    }
    for (p = 0; p < batch; p++) {
        int32_t i = slot[p], s = c->slot[i];
        if (s < 0) {
            s = frugl_cuda_slot(c, slots, before, &top);
            if (c->holds[s] >= 0)
                c->slot[c->holds[s]] = -1;
            c->holds[s] = i;
            c->slot[i] = s;
            frugl_cuda_use(c, slots, s);
            for (t = 0; t < tables; t++) {
                const frugl_cuda_table *x = table + t;
                frugl_cuda_upload(m, x->to + (size_t)s * x->codes,
                                  H + x->from + (size_t)i * x->codes, x->codes);
                if (x->scales)
                    frugl_cuda_upload(m, x->to_scales + (size_t)s * x->scales,
                                      H + x->from_scales + (size_t)i * x->scales, x->scales);
            }
        }
        slot[p] = s;
    }
    frugl_cuda_upload(m, to, slot, batch * sizeof(int32_t));
    if (status != FRUGL_OK)
        frugl_cuda_upload(m, 0, &status, sizeof status);
    free(pick);
    /* A copy that failed left its slot without the matrix. */
    if (m->err != FRUGL_OK) {
        free(m->cache);
        m->cache = NULL;
    }
}

/* Always: */
/* For each batch p: C = alpha * op(A) * op(B) + beta * C, row-major. A
 * batch stride is in floats, 0 for an operand shared across the batch. */
static inline void frugl_cuda_batches(frugl_cuda_model *m, int ta, int tb, long batch, int mm,
                                      int n, int k, float alpha, const float *a, int lda, long sa,
                                      const float *b, int ldb, long sb, float beta, float *c,
                                      int ldc, long sc)
{
    long p;
#if !defined(FRUGL_CUDA_EMULATE)
    /* cuBLAS documents no batched GEMM with a shared operand. */
    if (batch > 1 && sa > 0 && sb > 0) {
        cublasStatus_t s;
        if (!frugl_cuda_blas(m))
            return;
        s = cublasSgemmStridedBatched(frugl_cublas, tb ? CUBLAS_OP_T : CUBLAS_OP_N,
                                      ta ? CUBLAS_OP_T : CUBLAS_OP_N, n, mm, k, &alpha, b, ldb, sb,
                                      a, lda, sa, &beta, c, ldc, sc, (int)batch);
        if (s != CUBLAS_STATUS_SUCCESS)
            frugl_cuda_fail(m, "a batched cuBLAS GEMM failed", cublasGetStatusString(s));
        return;
    }
#endif
    for (p = 0; p < batch; p++)
        frugl_cuda_sgemm(m, ta, tb, mm, n, k, alpha, a + p * sa, lda, b + p * sb, ldb, beta,
                         c + p * sc, ldc);
}

/* frugl_cuda_batches with the operands at byte offsets a, b and c of the
 * arena. */
static inline void frugl_cuda_gemm(frugl_cuda_model *m, int ta, int tb, long batch, int mm,
                                   int n, int k, float alpha, size_t a, int lda, long sa,
                                   size_t b, int ldb, long sb, float beta, size_t c, int ldc,
                                   long sc)
{
    frugl_cuda_batches(m, ta, tb, batch, mm, n, k, alpha, (const float *)(m->dev + a), lda, sa,
                       (const float *)(m->dev + b), ldb, sb, beta, (float *)(m->dev + c), ldc, sc);
}

/* The memory of at least `floats` f32 values that GEMMs keep a widened B
 * and an A in f16 in, after what is held there, or NULL after a failure.
 * `wide_bytes` in lib.rs says how large the GEMMs of a model make it, so the
 * GEMMs that call this and it change together. */
static inline float *frugl_cuda_wide(frugl_cuda_model *m, size_t floats)
{
    if (m->err != FRUGL_OK)
        return NULL;
    floats += m->held;
    if (floats > m->wide_floats) {
        void *w = NULL;
        /* Growing it would lose the matrix that it holds. */
        if (m->held) {
            frugl_cuda_fail(m, "cannot widen a matrix", "a GEMM needs more memory than planned");
            return NULL;
        }
#if defined(FRUGL_CUDA_EMULATE)
        free(m->wide);
        w = malloc(floats * sizeof(float));
        if (!w)
            frugl_cuda_fail(m, "cannot widen a matrix", "out of memory");
#else
        cudaError_t e;
        cudaFree(m->wide);
        e = cudaMalloc(&w, floats * sizeof(float));
        if (e != cudaSuccess) {
            frugl_cuda_fail(m, "no GPU memory to widen a matrix", cudaGetErrorString(e));
            w = NULL;
        }
#endif
        m->wide = (float *)w;
        m->wide_floats = w ? floats : 0;
    }
    return m->wide ? m->wide + m->held : NULL;
}

#endif

/* Where value `i` of rows of `cols` values, `ld` values apart, lies. Rows
 * next to each other need no division, which a GPU is slow at. */
FRUGL_FN long frugl_cuda_at(unsigned i, unsigned cols, long ld)
{
    return ld == (long)cols ? (long)i : (long)(i / cols) * ld + i % cols;
}

/* Widens `rows` rows of `cols` f16 values of each batch of b, `ld` values
 * apart, to f32 rows next to each other at w, one thread per value of the
 * `count` in all. */
FRUGL_CUDA_KERNEL void frugl_cuda_widen_f16_k(const uint16_t *b, long sb, long ld, float *w,
                                              unsigned rows, unsigned cols, unsigned count)
{
    unsigned t = blockIdx.x * FRUGL_CUDA_BLOCK + threadIdx.x;
    if (t < count)
        w[t] = frugl_cuda_f16(b[(long)(t / (rows * cols)) * sb +
                                frugl_cuda_at(t % (rows * cols), cols, ld)]);
}

#if !defined(FRUGL_KERNELS_ONLY)

/* frugl_cuda_gemm with B in f16, such as a KV cache, for a C of many rows.
 * A batch stride of B is in values. cuBLAS has no GEMM of an f32 A and an
 * f16 B, so each slice of B, of at most FRUGL_CUDA_WIDE values or one row
 * of each batch, is widened to f32 for all batches at once and multiplied.
 * f32 holds every f16 value. */
static inline void frugl_cuda_gemm_f16(frugl_cuda_model *m, int ta, int tb, long batch, int mm,
                                       int n, int k, float alpha, size_t a, int lda, long sa,
                                       size_t b, int ldb, long sb, float beta, size_t c, int ldc,
                                       long sc)
{
    const float *pa = (const float *)(m->dev + a);
    const uint16_t *pb = (const uint16_t *)(m->dev + b);
    float *pc = (float *)(m->dev + c), *w;
    /* Rows of B as stored and their length, and the values of one row of
     * every batch. */
    int rows = tb ? n : k, cols = tb ? k : n, r = 0;
    long each = (sb > 0 ? batch : 1) * cols;
    int step = each < FRUGL_CUDA_WIDE ? (int)(FRUGL_CUDA_WIDE / each) : 1;
    size_t floats = 1 << 16;
    step = step < rows ? step : rows;
    /* The filled part of a cache grows, so the memory grows in powers of
     * two and not with each call. */
    while (floats < (size_t)step * (size_t)each)
        floats *= 2;
    w = frugl_cuda_wide(m, floats);
    /* Without rows along k, C is still scaled by beta. */
    do {
        int nr = rows - r < step ? rows - r : step;
        unsigned count = (unsigned)nr * (unsigned)each;
        if (m->err != FRUGL_OK)
            return;
        if (count > 0)
            FRUGL_LAUNCH(m, frugl_cuda_widen_f16_k, (count + FRUGL_CUDA_BLOCK - 1) / FRUGL_CUDA_BLOCK,
                         FRUGL_CUDA_BLOCK, 1,
                         (pb + (long)r * ldb, sb, ldb, w, (unsigned)nr, (unsigned)cols, count));
        frugl_cuda_check(m);
        /* A slice of a transposed B gives columns of C, and one of B as
         * stored a part of the sums over k. */
        if (tb)
            frugl_cuda_batches(m, ta, tb, batch, mm, nr, k, alpha, pa, lda, sa, w, cols,
                               sb > 0 ? (long)nr * cols : 0, beta, pc + r, ldc, sc);
        else
            frugl_cuda_batches(m, ta, tb, batch, mm, n, nr, alpha, pa + (ta ? (long)r * lda : r),
                               lda, sa, w, cols, sb > 0 ? (long)nr * cols : 0, r ? 1.0f : beta, pc,
                               ldc, sc);
        r += step;
    } while (r < rows);
}

#endif

/* Element i of a B in bf16 (q = 0), q8 (q = 1), q4 (q = 2), f32 (q = 3),
 * f16 (q = 4), ternary (q = 5) or fp4 (q = 6) whose codes, or values, start at b and whose scales start at
 * s. */
FRUGL_FN float frugl_cuda_narrow_at(int q, const uint8_t *b, const uint16_t *s, long i)
{
    if (q == 6)
        return frugl_fp4_at(b, s, i);
    if (q == 5)
        return frugl_ternary_at(b, s, i);
    if (q == 4)
        return frugl_cuda_f16(((const uint16_t *)b)[i]);
    if (q == 3)
        return ((const float *)b)[i];
    if (q == 2)
        return frugl_q4_at(b, s, i);
    if (q == 1)
        return frugl_q8_at(b, s, i);
    return frugl_bf16_load(((const uint16_t *)b)[i]);
}

/* What a GEMM in f16 multiplies by, in device memory. A is stored in f16
 * times a power of two that brings its largest magnitude to 2^14 or more
 * and below 2^15, so that no value overflows and only values 2^28 times
 * smaller than the largest lose bits to f16's small exponents. alpha makes
 * up for it. B is stored so too if its largest magnitude is given. */
typedef struct {
    unsigned top, top_b; /* the bits of the largest magnitudes in A and B */
    float alpha, beta, one;
} frugl_cuda_factors;

/* The power of two, at most `most`, that a matrix is stored in f16 times
 * if `top` holds the bits of its largest magnitude. A matrix of zeros, or
 * with an infinity or a NaN, keeps its scale. */
FRUGL_FN int frugl_cuda_up(unsigned top, int most)
{
    int e = (int)(top >> 23), up = e == 0 || e == 255 ? 0 : 127 + 14 - e;
    return up < most ? up : most;
}

/* The most for B. With 100 for A, alpha is at least 2^-126 times what it
 * was, which f32 holds. */
#define FRUGL_CUDA_UP_B 26

/* 2 to the power e, which f32 holds. */
FRUGL_FN float frugl_cuda_pow2(int e)
{
    return frugl_float((uint32_t)(127 + e) << 23);
}

/* Widens `rows` rows of `cols` values of a B as frugl_cuda_narrow_at reads
 * it, from element `first` on and `ld` values apart, to rows next to each
 * other at w, one thread per value, in f32, or with `half` in f16, scaled
 * as `f` says if `half` is 2. An f32 B that keeps its scale, with `half` 1,
 * may hold a value that f16 rounds to infinity, which sets *status. */
FRUGL_CUDA_KERNEL void frugl_cuda_widen_k(int half, int q, const uint8_t *b, const uint16_t *s,
                                          long first, long ld, void *w, int rows, int cols,
                                          const frugl_cuda_factors *f, int *status)
{
    unsigned t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t < (unsigned)(rows * cols)) {
        float v = frugl_cuda_narrow_at(q, b, s, first + frugl_cuda_at(t, (unsigned)cols, ld));
        uint32_t size = frugl_bits(v) & 0x7fffffffu;
        if (half == 1 && q == 3 && size >= 0x477FF000u && size < 0x7F800000u)
            *status = FRUGL_ERR_F16;
        if (half == 2)
            v *= frugl_cuda_pow2(frugl_cuda_up(f->top_b, FRUGL_CUDA_UP_B));
        if (half)
            ((uint16_t *)w)[t] = frugl_cuda_to_f16(v);
        else
            ((float *)w)[t] = v;
    }
}

/* The number that the 4 bits n stand for in q4, or with `fp4` in fp4. */
FRUGL_FN float frugl_cuda_code(int fp4, uint32_t n)
{
    return (float)(fp4 ? frugl_fp4_code((int)n) : (int)n - 8);
}

/* Thread t of the two kernels below. `fp4` is a constant in each of them, so
 * none decides at run time. */
FRUGL_FN void frugl_cuda_widen_block(int fp4, unsigned t, const uint8_t *b, const uint16_t *s,
                                     long first, long ld, frugl_u4 *w, int rows, int cols)
{
    unsigned each = (unsigned)cols / FRUGL_QBLOCK;
    if (t < (unsigned)rows * each) {
        long at = first / FRUGL_QBLOCK + frugl_cuda_at(t, each, ld / FRUGL_QBLOCK);
        frugl_u4 c = frugl_load_u4((const uint16_t *)(b + at * (FRUGL_QBLOCK / 2)));
        uint32_t words[4];
        float scale = frugl_bf16_load(s[at]);
        int i, j;
        words[0] = c.x, words[1] = c.y, words[2] = c.z, words[3] = c.w;
        /* Value j is in the low half of byte j and value j + 16 in the high
         * half, so 8 values come from two words. */
        FRUGL_UNROLL_ALL
        for (i = 0; i < 4; i++) {
            uint32_t v[4];
            FRUGL_UNROLL_ALL
            for (j = 0; j < 4; j++) {
                uint32_t two = words[i % 2 * 2 + j / 2] >> (j % 2 * 16 + i / 2 * 4);
                float lo = frugl_cuda_code(fp4, two & 15) * scale;
                float hi = frugl_cuda_code(fp4, two >> 8 & 15) * scale;
                v[j] = frugl_cuda_to_f16(lo) | (uint32_t)frugl_cuda_to_f16(hi) << 16;
            }
            c.x = v[0], c.y = v[1], c.z = v[2], c.w = v[3];
            w[(long)t * 4 + i] = c;
        }
    }
}

/* frugl_cuda_widen_k for a B in q4 to f16 at its own scale, whose rows are
 * whole blocks of FRUGL_QBLOCK values. One thread widens a block: it loads
 * the codes and the scale once and stores 8 values at a time. */
FRUGL_CUDA_KERNEL void frugl_cuda_widen_q4_k(const uint8_t *b, const uint16_t *s, long first,
                                             long ld, frugl_u4 *w, int rows, int cols)
{
    frugl_cuda_widen_block(0, blockIdx.x * blockDim.x + threadIdx.x, b, s, first, ld, w, rows,
                           cols);
}

/* The same for a B in fp4. */
FRUGL_CUDA_KERNEL void frugl_cuda_widen_fp4_k(const uint8_t *b, const uint16_t *s, long first,
                                              long ld, frugl_u4 *w, int rows, int cols)
{
    frugl_cuda_widen_block(1, blockIdx.x * blockDim.x + threadIdx.x, b, s, first, ld, w, rows,
                           cols);
}

/* The same for a ternary B, whose values are 0 and the scale with either
 * sign, so their f16 bits are those of the scale. */
FRUGL_CUDA_KERNEL void frugl_cuda_widen_ternary_k(const uint8_t *b, const uint16_t *s, long first,
                                                  long ld, frugl_u4 *w, int rows, int cols)
{
    unsigned t = blockIdx.x * blockDim.x + threadIdx.x, each = (unsigned)cols / FRUGL_QBLOCK;
    if (t < (unsigned)rows * each) {
        long at = first / FRUGL_QBLOCK + frugl_cuda_at(t, each, ld / FRUGL_QBLOCK);
        const uint32_t *codes = (const uint32_t *)(b + at * (FRUGL_QBLOCK / 4));
        uint32_t scale = s[at / (FRUGL_TERNARY_BLOCK / FRUGL_QBLOCK)];
        int i, j;
        FRUGL_UNROLL_ALL
        for (i = 0; i < 4; i++) {
            uint32_t c = codes[i / 2] >> i % 2 * 16, v[4];
            frugl_u4 out;
            FRUGL_UNROLL_ALL
            for (j = 0; j < 4; j++) {
                /* The low bit of a code says 0 and the high one plus. */
                uint32_t two = c >> j * 4;
                uint32_t lo = two & 1 ? 0 : two & 2 ? scale : scale ^ 0x8000u;
                uint32_t hi = two & 4 ? 0 : two & 8 ? scale : scale ^ 0x8000u;
                v[j] = lo | hi << 16;
            }
            out.x = v[0], out.y = v[1], out.z = v[2], out.w = v[3];
            w[(long)t * 4 + i] = out;
        }
    }
}

/* Raises *most to the bits of the largest magnitude of `rows` rows of
 * `cols` values of a, `ld` values apart. */
FRUGL_CUDA_KERNEL void frugl_cuda_top_k(const float *a, long ld, unsigned rows, unsigned cols,
                                        unsigned *most)
{
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x, top = 0;
    for (; i < rows * cols; i += gridDim.x * blockDim.x) {
        unsigned v = frugl_bits(a[frugl_cuda_at(i, cols, ld)]) & 0x7fffffffu;
        top = v > top ? v : top;
    }
    atomicMax(most, top);
}

/* Stores A, whose largest magnitude has the bits *top, in f16 at h, its
 * rows next to each other, and the factors that go with it and with B. `by`
 * holds the alpha and the beta to use if they are in device memory. */
FRUGL_CUDA_KERNEL void frugl_cuda_half_k(const float *a, long ld, unsigned rows, unsigned cols,
                                         float alpha, float beta, const float *by,
                                         const unsigned *top, frugl_cuda_factors *f, uint16_t *h)
{
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    int up = frugl_cuda_up(*top, 100);
    if (i == 0) {
        int up_b = frugl_cuda_up(f->top_b, FRUGL_CUDA_UP_B);
        f->alpha = (by ? by[0] : alpha) * frugl_cuda_pow2(-up) * frugl_cuda_pow2(-up_b);
        f->beta = by ? by[1] : beta;
        f->one = 1.0f;
    }
    if (i < rows * cols)
        h[i] = frugl_cuda_to_f16(a[frugl_cuda_at(i, cols, ld)] * frugl_cuda_pow2(up));
}

/* The rows and the columns of a tile of FRUGL_CUDA_SIDE^2 values, one half
 * of a block's threads for each. */
#define FRUGL_CUDA_SIDE 128u

/* For each j below n, the sums over one tile of a, of `rows` rows of `cols`
 * values, of its columns times column j of b and of its rows times column j
 * of d. A b or a d that is NULL counts as zeros. The 256 sums for j of tile
 * i, first those with b, start at element (i * n + j) * 256 of `sums`. The
 * threads of a block are 16 rows of 16, and each keeps every 16th value of
 * every 16th row of the tile in registers, so a is read once. */
FRUGL_CUDA_KERNEL void frugl_cuda_tiles_k(const float *a, long lda, unsigned rows, unsigned cols,
                                         unsigned n, const float *b, long ldb, const float *d,
                                         long ldd, float *sums)
{
    FRUGL_SHARED float by_[256], part_[4096];
    FRUGL_REGS(float, x, 64);
    unsigned across = (cols + FRUGL_CUDA_SIDE - 1) / FRUGL_CUDA_SIDE;
    unsigned row = blockIdx.x / across * FRUGL_CUDA_SIDE, col = blockIdx.x % across * FRUGL_CUDA_SIDE;
    unsigned t = threadIdx.x, tx = t % 16, ty = t / 16, i, j, k;
    FRUGL_PHASE(0) {
        FRUGL_UNROLL_ALL
        for (i = 0; i < 8; i++) {
            unsigned r = row + ty + 16 * i;
            const float *of = a + (long)r * lda + col + tx;
            FRUGL_UNROLL_ALL
            for (k = 0; k < 8; k++)
                x[i * 8 + k] = r < rows && col + tx + 16 * k < cols ? of[16 * k] : 0.0f;
        }
    }
    for (j = 0; j < n; j++) {
        FRUGL_SYNC;
        FRUGL_PHASE(1 + 3 * (int)j) {
            unsigned c = col + t, r = row + t - FRUGL_CUDA_SIDE;
            if (t < FRUGL_CUDA_SIDE)
                by_[t] = b && c < cols ? b[c * ldb + j] : 0.0f;
            else
                by_[t] = d && r < rows ? d[r * ldd + j] : 0.0f;
        }
        FRUGL_SYNC;
        FRUGL_PHASE(2 + 3 * (int)j) {
            float u[8], down[8];
            FRUGL_UNROLL_ALL
            for (k = 0; k < 8; k++) {
                u[k] = by_[tx + 16 * k];
                down[k] = 0.0f;
            }
            FRUGL_UNROLL_ALL
            for (i = 0; i < 8; i++) {
                float w = by_[FRUGL_CUDA_SIDE + ty + 16 * i], along = 0.0f;
                FRUGL_UNROLL_ALL
                for (k = 0; k < 8; k++) {
                    along = fmaf(x[i * 8 + k], u[k], along);
                    down[k] = fmaf(x[i * 8 + k], w, down[k]);
                }
                part_[(ty + 16 * i) * 16 + tx] = along;
            }
            FRUGL_UNROLL_ALL
            for (k = 0; k < 8; k++)
                part_[(FRUGL_CUDA_SIDE + tx + 16 * k) * 16 + ty] = down[k];
        }
        FRUGL_SYNC;
        FRUGL_PHASE(3 + 3 * (int)j) {
            float s = 0.0f;
            FRUGL_UNROLL_ALL
            for (i = 0; i < 16; i++)
                s += part_[t * 16 + i];
            sums[((size_t)blockIdx.x * n + j) * 256 + t] = s;
        }
    }
}

/* Stores alpha times the sums over `tiles` tiles of frugl_cuda_tiles_k, each
 * `next` tiles after the one before it, in c, `rows` rows of n values. The
 * tiles of one side of rows start `down` tiles after those of the side before
 * it. */
FRUGL_CUDA_KERNEL void frugl_cuda_sum_k(const float *sums, unsigned rows, unsigned n, unsigned tiles,
                                        unsigned next, unsigned down, float alpha, float *c,
                                        long ldc)
{
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x, r = i % rows, j = i / rows, t;
    if (i < rows * n) {
        float s = 0.0f;
        for (t = 0; t < tiles; t++) {
            size_t tile = r / FRUGL_CUDA_SIDE * down + t * next;
            s += sums[(tile * n + j) * 256 + r % FRUGL_CUDA_SIDE];
        }
        c[r * ldc + j] = alpha * s;
    }
}

/* A matrix in f32 that is rounded to f16 at h, its rows next to each other,
 * and the alpha of the GEMM that multiplies it. One of no rows is none. */
typedef struct {
    const float *x;
    long ld;
    unsigned rows, cols;
    float alpha;
    uint16_t *h;
} frugl_cuda_operand;

/* The A of thin GEMMs and what multiplies it (see frugl_cuda_thin). */
typedef struct {
    frugl_cuda_operand of[3];
} frugl_cuda_operands;

/* Raises f[j].top to the bits of the largest magnitude of matrix j of `r`, in
 * one launch for all three. */
FRUGL_CUDA_KERNEL void frugl_cuda_tops_k(frugl_cuda_operands r, frugl_cuda_factors *f)
{
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x, j;
    FRUGL_UNROLL_ALL
    for (j = 0; j < 3; j++) {
        unsigned n = r.of[j].rows * r.of[j].cols, top = 0;
        for (; i < n; i += gridDim.x * blockDim.x) {
            float x = r.of[j].x[frugl_cuda_at(i, r.of[j].cols, r.of[j].ld)];
            unsigned v = frugl_bits(x) & 0x7fffffffu;
            top = v > top ? v : top;
        }
        if (top > 0)
            atomicMax(&f[j].top, top);
        i -= n;
    }
}

/* Stores the matrices of `r` in f16 times powers of two from f[j].top, and in
 * f[j] the factors that go with matrix j and the first. */
FRUGL_CUDA_KERNEL void frugl_cuda_operands_k(frugl_cuda_operands r, frugl_cuda_factors *f)
{
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x, at = i, j;
    int up = frugl_cuda_up(f->top, 100);
    FRUGL_UNROLL_ALL
    for (j = 0; j < 3; j++) {
        unsigned n = r.of[j].rows * r.of[j].cols;
        int up_b = j > 0 ? frugl_cuda_up(f[j].top, FRUGL_CUDA_UP_B) : 0;
        if (i == j && n > 0) {
            f[j].alpha = r.of[j].alpha * frugl_cuda_pow2(-up) * frugl_cuda_pow2(-up_b);
            f[j].one = 1.0f;
        }
        /* Past the end of a matrix `at` goes on in the next. Before its start
         * it wraps around and is larger than any place in it. */
        if (at < n)
            r.of[j].h[at] = frugl_cuda_to_f16(r.of[j].x[frugl_cuda_at(at, r.of[j].cols, r.of[j].ld)] *
                                              frugl_cuda_pow2(j > 0 ? up_b : up));
        at -= n;
    }
}

#if !defined(FRUGL_KERNELS_ONLY)

/* Raises *most to the bits of the largest magnitude in a matrix, as
 * frugl_cuda_top_k does. */
static inline void frugl_cuda_top(frugl_cuda_model *m, const float *a, long ld, unsigned rows,
                                  unsigned cols, unsigned *most)
{
    unsigned grid = (rows * cols + 255) / 256;
    FRUGL_LAUNCH(m, frugl_cuda_top_k, (grid < 256 ? grid : 256), 256, 1, (a, ld, rows, cols, most));
}

/* Stores the A of a GEMM in f16 at h and its factors at f, which is clear
 * but for the largest magnitude in B. */
static inline void frugl_cuda_half(frugl_cuda_model *m, const float *a, long ld, unsigned rows,
                                   unsigned cols, float alpha, float beta, const float *by,
                                   frugl_cuda_factors *f, uint16_t *h)
{
    frugl_cuda_top(m, a, ld, rows, cols, &f->top);
    FRUGL_LAUNCH(m, frugl_cuda_half_k, (rows * cols + 255) / 256, 256, 1,
                 (a, ld, rows, cols, alpha, beta, by, &f->top, f, h));
    frugl_cuda_check(m);
}

/* frugl_cuda_sgemm with A and B in f16, sums in f32, and alpha and beta in
 * device memory. C is in f16 with `half`. cuBLAS may add up parts of a sum in
 * C, so one part that overflows leaves an infinity or a NaN there too. */
#if defined(FRUGL_CUDA_EMULATE)
static inline void frugl_cuda_hgemm(frugl_cuda_model *m, int ta, int tb, int mm, int n, int k,
                                    const float *alpha, const uint16_t *a, int lda,
                                    const uint16_t *b, int ldb, const float *beta, void *c,
                                    int ldc, int half)
{
    /* f32 holds every f16 value, so a GEMM in f32 sums the same products. */
    size_t na = (size_t)((ta ? k : mm) - 1) * (size_t)lda + (size_t)(ta ? mm : k);
    size_t nb = (size_t)((tb ? n : k) - 1) * (size_t)ldb + (size_t)(tb ? k : n), i, j;
    size_t nc = half ? (size_t)mm * (size_t)n : 0;
    float *w = m->err == FRUGL_OK ? (float *)malloc((na + nb + nc) * sizeof(float)) : NULL, *wc;
    uint16_t *hc = (uint16_t *)c;
    if (!w) {
        frugl_cuda_fail(m, "cannot widen a matrix", "out of memory");
        return;
    }
    for (i = 0; i < na; i++)
        w[i] = frugl_cuda_f16(a[i]);
    for (i = 0; i < nb; i++)
        w[na + i] = frugl_cuda_f16(b[i]);
    wc = half ? w + na + nb : (float *)c;
    for (i = 0; i < nc; i++)
        wc[i] = frugl_cuda_f16(hc[i / (size_t)n * (size_t)ldc + i % (size_t)n]);
    frugl_sgemm(ta, tb, mm, n, k, *alpha, w, lda, w + na, ldb, *beta, wc, half ? n : ldc);
    for (i = 0; i < nc; i += (size_t)n)
        for (j = 0; j < (size_t)n; j++)
            hc[i / (size_t)n * (size_t)ldc + j] = frugl_cuda_to_f16(wc[i + j]);
    free(w);
}
#else
static inline void frugl_cuda_hgemm(frugl_cuda_model *m, int ta, int tb, int mm, int n, int k,
                                    const float *alpha, const uint16_t *a, int lda,
                                    const uint16_t *b, int ldb, const float *beta, void *c,
                                    int ldc, int half)
{
    cublasStatus_t s;
    if (!frugl_cuda_blas(m))
        return;
    s = cublasSetPointerMode(frugl_cublas, CUBLAS_POINTER_MODE_DEVICE);
    if (s == CUBLAS_STATUS_SUCCESS)
        s = cublasGemmEx(frugl_cublas, tb ? CUBLAS_OP_T : CUBLAS_OP_N,
                         ta ? CUBLAS_OP_T : CUBLAS_OP_N, n, mm, k, alpha, b, CUDA_R_16F, ldb, a,
                         CUDA_R_16F, lda, beta, c, half ? CUDA_R_16F : CUDA_R_32F, ldc,
                         CUBLAS_COMPUTE_32F,
                         CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    if (s != CUBLAS_STATUS_SUCCESS)
        frugl_cuda_fail(m, "a cuBLAS GEMM in f16 failed", cublasGetStatusString(s));
    cublasSetPointerMode(frugl_cublas, CUBLAS_POINTER_MODE_HOST);
}
#endif

/* Launches the kernel that widens `rows` rows of a B as frugl_cuda_widen_k
 * does. */
static inline void frugl_cuda_widen(frugl_cuda_model *m, int half, int q, const uint8_t *b,
                                    const uint16_t *s, long first, long ld, void *w, int rows,
                                    int cols, const frugl_cuda_factors *f)
{
    unsigned values = (unsigned)rows * (unsigned)cols;
    if (half == 1 && q == 2 && cols % FRUGL_QBLOCK == 0)
        FRUGL_LAUNCH(m, frugl_cuda_widen_q4_k, (values / FRUGL_QBLOCK + 255) / 256, 256, 1,
                     (b, s, first, ld, (frugl_u4 *)w, rows, cols));
    else if (half == 1 && q == 5 && cols % FRUGL_QBLOCK == 0)
        FRUGL_LAUNCH(m, frugl_cuda_widen_ternary_k, (values / FRUGL_QBLOCK + 255) / 256, 256, 1,
                     (b, s, first, ld, (frugl_u4 *)w, rows, cols));
    else if (half == 1 && q == 6 && cols % FRUGL_QBLOCK == 0)
        FRUGL_LAUNCH(m, frugl_cuda_widen_fp4_k, (values / FRUGL_QBLOCK + 255) / 256, 256, 1,
                     (b, s, first, ld, (frugl_u4 *)w, rows, cols));
    else
        FRUGL_LAUNCH(m, frugl_cuda_widen_k, (values + 255) / 256, 256, 1,
                     (half, q, b, s, first, ld, w, rows, cols, f, (int *)m->dev));
    frugl_cuda_check(m);
}

/* The rows, of `rows` rows of `cols` values of a B, in a slice that a GEMM
 * widens at a time. All slices but the last have a multiple of 8 rows, if 8
 * fit, so that the parts of A and C that go with each start at a multiple of
 * 16 bytes. The cuBLAS guide asks for that and for such sizes "to get the most
 * performance out of Tensor Cores".
 *
 * Each slice of a B as stored adds to all of a C of `sums` rows, which reads
 * and writes C again. So it has about four times as many rows as C or more, or
 * all of them. A transposed B has no `sums`. */
static inline int frugl_cuda_step(int rows, int cols, int sums)
{
    int step = FRUGL_CUDA_WIDE / cols;
    if (sums > 0 && sums >= rows / 4)
        return rows;
    if (step < 4 * sums)
        step = 4 * sums;
    step = step >= 8 ? step / 8 * 8 : step > 0 ? step : 1;
    return step < rows ? step : rows;
}

/* C = alpha * op(A) * op(B) + beta * C with B from element `first` on,
 * widened a slice of `step` rows at a time to w. With `half` A is in f16 already, and f
 * holds the alpha and the beta to use. */
static inline void frugl_cuda_slices(frugl_cuda_model *m, int half, int q, int ta, int tb, int mm,
                                     int n, int k, int step, float alpha, const void *a, int lda,
                                     const uint8_t *b, const uint16_t *s, long first, int ldb,
                                     float *w, const frugl_cuda_factors *f, float beta, float *c,
                                     int ldc)
{
    int rows = tb ? n : k, cols = tb ? k : n, r;
    for (r = 0; r < rows; r += step) {
        int nr = rows - r < step ? rows - r : step;
        /* The rows of op(A) that a slice of B as stored multiplies, and
         * the columns of C that one of a transposed B gives. */
        long ra = tb ? 0 : r, rc = tb ? r : 0, at = ta ? ra * lda : ra;
        int nn = tb ? nr : n, nk = tb ? k : nr;
        frugl_cuda_widen(m, half, q, b, s, first + (long)r * ldb, ldb, w, nr, cols, f);
        if (half)
            frugl_cuda_hgemm(m, ta, tb, mm, nn, nk, &f->alpha, (const uint16_t *)a + at, lda,
                             (const uint16_t *)w, cols, ra || beta == 1.0f ? &f->one : &f->beta,
                             c + rc, ldc, 0);
        else
            frugl_cuda_sgemm(m, ta, tb, mm, nn, nk, alpha, (const float *)a + at, lda, w, cols,
                             ra ? 1.0f : beta, c + rc, ldc);
    }
}

/* frugl_cuda_gemm with B in bf16 (q = 0), q8 (q = 1), q4 (q = 2), ternary
 * (q = 5), fp4 (q = 6) or, to round it to f16, f32 (q = 3), for a GEMM that no GEMV
 * kernel takes: a C of many rows, or a quantized B as stored. B's first element is at byte
 * offset b, as its value or its code, and the scale of its block at byte
 * offset s. cuBLAS has no GEMM of an f32 A and a narrow B, so B is
 * widened a slice of frugl_cuda_step rows at a time into memory outside the
 * arena, and cuBLAS multiplies each slice: the
 * columns of C that a slice of a transposed B gives, or the part of the
 * sums over k of a slice of B as stored. A batch stride of B is in values.
 *
 * B is widened to f32, or with `half` to f16 and A rounded to f16. The sums
 * stay in f32, and the tensor cores of a GPU compute them several times as
 * fast as a GEMM in f32. The 11 bits of f16 hold a bf16 value and a q4, fp4 or
 * ternary code times its scale but not a value of A, so each product is off by up to
 * 2^-12 of its size. A q8 code times its scale needs up to 15 bits and is
 * rounded too, which doubles that. With `half` 1 B keeps its scale: weights
 * of 65520 or more would overflow, which stops the step for an f32 B, and
 * those below 2^-14 keep fewer bits. With 2 an f32 B is scaled as A is, so
 * that neither overflows. With `known`, frugl_cuda_thin holds A in f16. */
static inline void frugl_cuda_gemm_narrow(frugl_cuda_model *m, int half, int q, int ta, int tb,
                                          long batch, int mm, int n, int k, float alpha, size_t a,
                                          int lda, long sa, size_t b, size_t s, int ldb, long sb,
                                          float beta, size_t c, int ldc, long sc, int known)
{
    const float *pa = (const float *)(m->dev + a);
    const uint8_t *pb = m->dev + b;
    const uint16_t *ps = (const uint16_t *)(m->dev + s);
    float *pc = (float *)(m->dev + c);
    long p;
    /* Rows of B as stored and their length, and those of A. */
    int rows = tb ? n : k, cols = tb ? k : n, arows = ta ? k : mm, acols = ta ? mm : k;
    int step = frugl_cuda_step(rows, cols, tb ? 0 : mm);
    size_t slice = (size_t)step * (size_t)cols;
    /* In f16, a slice of B comes first, then A and its factors. */
    size_t bf = (slice + 7) / 8 * 4, af = ((size_t)arows * (size_t)acols + 7) / 8 * 4;
    float *w = frugl_cuda_wide(
        m, known ? bf : half ? bf + af + sizeof(frugl_cuda_factors) / 4 : slice);
    uint16_t *ha;
    frugl_cuda_factors *f;
    if (!w)
        return;
    if (known) {
        frugl_cuda_slices(m, half, q, ta, tb, mm, n, k, step, alpha, m->wide, acols, pb, ps, 0, ldb, w,
                          (frugl_cuda_factors *)(m->wide + af), beta, pc, ldc);
        return;
    }
    ha = (uint16_t *)(w + bf);
    f = (frugl_cuda_factors *)(w + bf + af);
    for (p = 0; p < batch; p++) {
        if (half) {
            frugl_cuda_clear(m, f, sizeof *f);
            if (half == 2)
                frugl_cuda_top(m, (const float *)pb + p * sb, ldb, (unsigned)rows, (unsigned)cols,
                               &f->top_b);
            frugl_cuda_half(m, pa + p * sa, lda, (unsigned)arows, (unsigned)acols, alpha, beta,
                            NULL, f, ha);
        }
        frugl_cuda_slices(m, half, q, ta, tb, mm, n, k, step, alpha, half ? (void *)ha : (void *)(pa + p * sa),
                          half ? acols : lda, pb, ps, p * sb, ldb, w, f, beta, pc + p * sc, ldc);
    }
}

#endif

/* Copies `rows` rows of `cols` values, row order[r] of a, `ld` values
 * apart, to row r at h, in f32, or with `half` in f16 times the power of two
 * that f->top gives. */
FRUGL_CUDA_KERNEL void frugl_cuda_sort_k(int half, const float *a, long ld, const int32_t *order,
                                         unsigned rows, unsigned cols, const frugl_cuda_factors *f,
                                         void *h)
{
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < rows * cols) {
        float v = a[order[i / cols] * ld + i % cols];
        if (half)
            ((uint16_t *)h)[i] =
                frugl_cuda_to_f16(v * frugl_cuda_pow2(frugl_cuda_up(f->top, 100)));
        else
            ((float *)h)[i] = v;
    }
}

/* Copies row r of `rows` rows of `cols` values at v to row order[r] of c,
 * whose rows are `ld` values apart. */
FRUGL_CUDA_KERNEL void frugl_cuda_unsort_k(const float *v, const int32_t *order, unsigned rows,
                                           unsigned cols, float *c, long ld)
{
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < rows * cols)
        c[order[i / cols] * ld + i % cols] = v[i];
}

#if !defined(FRUGL_KERNELS_ONLY)
/* A GEMM of `batch` batches of `mm` rows each, whose batch p multiplies by
 * matrix idx[p * stride] of the `bound` ones at b, `sb` values apart: the
 * experts of a mixture that each token picked. B is as frugl_cuda_narrow_at
 * reads it. The rows of A, `lda` values apart over all batches, are first
 * sorted by matrix. Then each matrix that a batch picked is unpacked once and
 * multiplies all of its rows in one cuBLAS GEMM, and the rows of the result go
 * back to their places in C. A bad index sets the step status and picks matrix
 * 0. */
static inline void frugl_cuda_gemm_picked(frugl_cuda_model *m, int half, int q, int tb, int batch,
                                          int mm, int n, int k, float alpha, size_t a, long lda,
                                          size_t b, size_t s, int ldb, long sb, size_t c, long ldc,
                                          size_t idx, long stride, int bound)
{
    const float *pa = (const float *)(m->dev + a);
    const uint8_t *pb = m->dev + b;
    const uint16_t *ps = (const uint16_t *)(m->dev + s);
    size_t rows = (size_t)batch * (size_t)mm, taken = (size_t)(batch - 1) * (size_t)stride + 1;
    /* cuBLAS reads a B in the dtype of A where it lies. */
    int lies = q == (half ? 4 : 3), step = lies ? 0 : frugl_cuda_step(tb ? n : k, tb ? k : n, 0);
    size_t slice = (size_t)step * (size_t)(tb ? k : n);
    /* A slice of B, the sorted rows of A and of C, their order and the
     * factors lie one after the other. */
    size_t bf = half ? (slice + 7) / 8 * 4 : slice, cf = rows * (size_t)n;
    size_t af = half ? (rows * (size_t)k + 7) / 8 * 4 : rows * (size_t)k;
    float *w = frugl_cuda_wide(m, bf + af + cf + rows + sizeof(frugl_cuda_factors) / 4);
    float *sa = w + bf, *sc = sa + af;
    /* One index can be that of all batches. */
    size_t held = taken > (size_t)batch ? taken : (size_t)batch;
    int32_t *at = (int32_t *)(sc + cf), *picks, *order, *ends;
    frugl_cuda_factors *f = (frugl_cuda_factors *)(at + rows);
    unsigned na = (unsigned)(rows * (size_t)k), nc = (unsigned)cf;
    int bad = 0, e, i, p;
    if (!w)
        return;
    picks = (int32_t *)malloc((held + rows + (size_t)bound + 1) * sizeof(int32_t));
    if (!picks) {
        frugl_cuda_fail(m, "cannot sort the rows of a matmul", "out of memory");
        return;
    }
    order = picks + held;
    ends = order + rows;
    frugl_cuda_download(m, picks, idx, taken * sizeof(int32_t));
    if (m->err != FRUGL_OK) {
        free(picks);
        return;
    }
    memset(ends, 0, ((size_t)bound + 1) * sizeof(int32_t));
    for (p = 0; p < batch; p++) {
        picks[p] = (int32_t)frugl_index(&bad, picks[p * stride], bound);
        ends[picks[p] + 1] += mm;
    }
    for (e = 0; e < bound; e++)
        ends[e + 1] += ends[e];
    /* Before this loop the rows of matrix e start at ends[e], and after it
     * they end there. */
    for (p = 0; p < batch; p++)
        for (i = 0; i < mm; i++)
            order[ends[picks[p]]++] = p * mm + i;
    if (bad)
        frugl_cuda_upload(m, 0, &bad, sizeof bad);
    frugl_cuda_put(m, at, order, rows * sizeof(int32_t));
    if (half) {
        frugl_cuda_clear(m, f, sizeof *f);
        frugl_cuda_top(m, pa, lda, (unsigned)rows, (unsigned)k, &f->top);
        /* An A of no rows leaves only the factors to store. */
        FRUGL_LAUNCH(m, frugl_cuda_half_k, 1, 1, 1, (NULL, 0, 0, 0, alpha, 0.0f, NULL, &f->top, f, NULL));
    }
    FRUGL_LAUNCH(m, frugl_cuda_sort_k, (na + 255) / 256, 256, 1,
                 (half, pa, lda, at, (unsigned)rows, (unsigned)k, f, sa));
    frugl_cuda_check(m);
    for (e = 0, i = 0; e < bound; i = ends[e++]) {
        const void *ea = half ? (void *)((uint16_t *)sa + (long)i * k) : (void *)(sa + (long)i * k);
        float *ec = sc + (long)i * n;
        int nr = ends[e] - i;
        if (nr == 0)
            continue;
        if (lies && half)
            frugl_cuda_hgemm(m, 0, tb, nr, n, k, &f->alpha, (const uint16_t *)ea, k,
                             (const uint16_t *)pb + e * sb, ldb, &f->beta, ec, n, 0);
        else if (lies)
            frugl_cuda_sgemm(m, 0, tb, nr, n, k, alpha, (const float *)ea, k,
                             (const float *)pb + e * sb, ldb, 0.0f, ec, n);
        else
            frugl_cuda_slices(m, half, q, 0, tb, nr, n, k, step, alpha, ea, k, pb, ps, e * sb, ldb, w, f,
                              0.0f, ec, n);
    }
    FRUGL_LAUNCH(m, frugl_cuda_unsort_k, (nc + 255) / 256, 256, 1,
                 (sc, at, (unsigned)rows, (unsigned)n, (float *)(m->dev + c), ldc));
    frugl_cuda_check(m);
    free(picks);
}

/* The sums of A * B and of A^T * D over the tiles of an A of mm rows of k
 * values, for a B and a D of n columns, few enough that cuBLAS would spend
 * its time on reading A, once for each. frugl_cuda_gemm_tiles makes them the
 * products, before another GEMM runs. Offset 0 is no B or no D. */
static inline void frugl_cuda_tiles(frugl_cuda_model *m, int mm, int n, int k, size_t a, int lda,
                                    size_t b, int ldb, size_t d, int ldd)
{
    unsigned side = FRUGL_CUDA_SIDE, rows = (unsigned)mm, cols = (unsigned)k;
    unsigned tiles = (rows + side - 1) / side * ((cols + side - 1) / side);
    float *w = frugl_cuda_wide(m, (size_t)tiles * (size_t)n * 256);
    if (!w)
        return;
    FRUGL_LAUNCH(m, frugl_cuda_tiles_k, tiles, 256, 1 + 3 * n,
                 ((const float *)(m->dev + a), lda, rows, cols, (unsigned)n,
                  b ? (const float *)(m->dev + b) : NULL, ldb,
                  d ? (const float *)(m->dev + d) : NULL, ldd, w));
    frugl_cuda_check(m);
}

/* C = alpha * A * B, or alpha * A^T * D with ta, of mm rows of n values and
 * sums of k products, from the frugl_cuda_tiles before it. */
static inline void frugl_cuda_gemm_tiles(frugl_cuda_model *m, int ta, int mm, int n, int k,
                                         float alpha, size_t c, int ldc)
{
    unsigned side = FRUGL_CUDA_SIDE, rows = (unsigned)mm;
    unsigned tiles = ((unsigned)k + side - 1) / side, across = ta ? (rows + side - 1) / side : tiles;
    if (m->err != FRUGL_OK)
        return;
    FRUGL_LAUNCH(m, frugl_cuda_sum_k, (rows * (unsigned)n + 255) / 256, 256, 1,
                 (m->wide + (ta ? side : 0), rows, (unsigned)n, tiles, ta ? across : 1,
                  ta ? 1 : across, alpha, (float *)(m->dev + c), ldc));
    frugl_cuda_check(m);
}

/* The f32 values that `values` values in f16 take, a multiple of 16 bytes. */
static inline size_t frugl_cuda_halved(size_t values)
{
    return (values + 7) / 8 * 4;
}

/* The f32 values of the factors of the three matrices of frugl_cuda_thin, a
 * multiple of 16 bytes too. */
#define FRUGL_CUDA_FACTORS 16

/* Stores the matrices of `r` in f16 and their factors in `f` with one launch
 * that finds their largest magnitudes and one that rounds them. With `known`
 * the first is stored already. */
static inline void frugl_cuda_store_f16(frugl_cuda_model *m, frugl_cuda_operands r,
                                        frugl_cuda_factors *f, int known)
{
    unsigned values = 0, grid, j;
    for (j = 0; j < 3; j++)
        values += r.of[j].rows * r.of[j].cols;
    grid = (values + 255) / 256;
    frugl_cuda_clear(m, f + (known != 0), (size_t)(3 - (known != 0)) * sizeof *f);
    FRUGL_LAUNCH(m, frugl_cuda_tops_k, (grid < 256 ? grid : 256), 256, 1, (r, f));
    FRUGL_LAUNCH(m, frugl_cuda_operands_k, grid, 256, 1, (r, f));
    frugl_cuda_check(m);
}

/* C = alpha * A * B + beta * C in f16, with a beta of 0 or 1, for an A and a B
 * in f32 that are small next to C, as the update of a LoRA has. cuBLAS stores
 * C in f16 only if A and B are too. */
static inline void frugl_cuda_gemm_rounded(frugl_cuda_model *m, int ta, int tb, int mm, int n,
                                           int k, float alpha, size_t a, int lda, size_t b, int ldb,
                                           float beta, size_t c, int ldc)
{
    int arows = ta ? k : mm, acols = ta ? mm : k, brows = tb ? n : k, bcols = tb ? k : n;
    size_t af = frugl_cuda_halved((size_t)arows * (size_t)acols);
    size_t bf = frugl_cuda_halved((size_t)brows * (size_t)bcols);
    float *w = frugl_cuda_wide(m, af + bf + FRUGL_CUDA_FACTORS);
    frugl_cuda_factors *f;
    frugl_cuda_operands r;
    if (!w)
        return;
    f = (frugl_cuda_factors *)(w + af + bf);
    r.of[0].x = (const float *)(m->dev + a), r.of[0].ld = lda, r.of[0].alpha = 1.0f;
    r.of[0].rows = (unsigned)arows, r.of[0].cols = (unsigned)acols;
    r.of[0].h = (uint16_t *)w;
    r.of[1].x = (const float *)(m->dev + b), r.of[1].ld = ldb, r.of[1].alpha = alpha;
    r.of[1].rows = (unsigned)brows, r.of[1].cols = (unsigned)bcols;
    r.of[1].h = (uint16_t *)(w + af);
    r.of[2] = r.of[1], r.of[2].rows = 0;
    frugl_cuda_store_f16(m, r, f, 0);
    frugl_cuda_hgemm(m, ta, tb, mm, n, k, &f[1].alpha, r.of[0].h, acols, r.of[1].h, bcols,
                     beta == 1.0f ? &f[1].one : &f[1].beta, m->dev + c, ldc, 1);
}

/* Stores what frugl_cuda_gemm_thin multiplies in f16: an A of mm rows of k
 * values, the B of `alpha` * A * B and the D of `alpha_d` * A^T * D, of n
 * columns each. Offset 0 is no B or no D. All three are rounded with one
 * launch that finds their largest magnitudes and one that stores them. A
 * stays at the start of the memory of frugl_cuda_wide for the GEMMs of the
 * step that read it after these, and other GEMMs use what comes after it.
 * With `known` it is there already. */
static inline void frugl_cuda_thin(frugl_cuda_model *m, int known, int mm, int n, int k, size_t a,
                                   int lda, size_t b, int ldb, float alpha, size_t d, int ldd,
                                   float alpha_d)
{
    size_t rows = (size_t)mm, cols = (size_t)k, by = (size_t)n;
    size_t held = frugl_cuda_halved(rows * cols) + FRUGL_CUDA_FACTORS;
    size_t bf = frugl_cuda_halved(cols * by);
    frugl_cuda_factors *f;
    frugl_cuda_operands r;
    float *w;
    m->held = 0;
    w = frugl_cuda_wide(m, held + bf + frugl_cuda_halved(rows * by));
    if (!w)
        return;
    m->held = held;
    f = (frugl_cuda_factors *)(w + held - FRUGL_CUDA_FACTORS);
    r.of[0].x = (const float *)(m->dev + a), r.of[0].ld = lda, r.of[0].alpha = 1.0f;
    r.of[0].rows = known ? 0 : (unsigned)mm, r.of[0].cols = (unsigned)k;
    r.of[0].h = (uint16_t *)w;
    r.of[1].x = (const float *)(m->dev + b), r.of[1].ld = ldb, r.of[1].alpha = alpha;
    r.of[1].rows = b ? (unsigned)k : 0, r.of[1].cols = (unsigned)n;
    r.of[1].h = (uint16_t *)(w + held);
    r.of[2].x = (const float *)(m->dev + d), r.of[2].ld = ldd, r.of[2].alpha = alpha_d;
    r.of[2].rows = d ? (unsigned)mm : 0, r.of[2].cols = (unsigned)n;
    r.of[2].h = (uint16_t *)(w + held + bf);
    frugl_cuda_store_f16(m, r, f, known);
}

/* C = alpha * A * B, or alpha * A^T * D with ta, of mm rows of n values and
 * sums of k products in f32, from the frugl_cuda_thin before it. The tensor
 * cores multiply, and A in f16 is half the bytes to read. */
static inline void frugl_cuda_gemm_thin(frugl_cuda_model *m, int ta, int mm, int n, int k, size_t c,
                                        int ldc)
{
    size_t held = m->held, first = ta ? frugl_cuda_halved((size_t)mm * (size_t)n) : 0;
    const frugl_cuda_factors *f;
    if (m->err != FRUGL_OK)
        return;
    f = (const frugl_cuda_factors *)(m->wide + held - FRUGL_CUDA_FACTORS) + (ta ? 2 : 1);
    frugl_cuda_hgemm(m, ta, 0, mm, n, k, &f->alpha, (const uint16_t *)m->wide, ta ? mm : k,
                     (const uint16_t *)(m->wide + held + first), n, &f->beta, (float *)(m->dev + c),
                     ldc, 0);
}

/* frugl_cuda_gemm_f16 for a B that holds weights, on the tensor cores of
 * the GPU: cuBLAS reads B where it lies, so nothing is widened. A is
 * rounded to f16 as frugl_cuda_gemm_narrow rounds it, and the sums stay in
 * f32. With `known`, frugl_cuda_thin holds A in f16, alpha is 1 and beta 0
 * or 1. C is in f16 with `half`. */
static inline void frugl_cuda_gemm_half(frugl_cuda_model *m, int ta, int tb, long batch, int mm,
                                        int n, int k, float alpha, size_t a, int lda, long sa,
                                        size_t b, int ldb, long sb, float beta, size_t c, int ldc,
                                        long sc, int known, int half)
{
    const float *pa = (const float *)(m->dev + a);
    const uint16_t *pb = (const uint16_t *)(m->dev + b);
    uint8_t *pc = m->dev + c;
    int arows = ta ? k : mm, acols = ta ? mm : k;
    size_t af = ((size_t)arows * (size_t)acols + 7) / 8 * 4;
    float *w = known ? m->wide : frugl_cuda_wide(m, af + sizeof(frugl_cuda_factors) / 4);
    uint16_t *ha = (uint16_t *)w;
    frugl_cuda_factors *f;
    long p;
    if (m->err != FRUGL_OK)
        return;
    f = (frugl_cuda_factors *)(w + af);
    for (p = 0; p < batch; p++) {
        if (!known) {
            frugl_cuda_clear(m, f, sizeof *f);
            frugl_cuda_half(m, pa + p * sa, lda, (unsigned)arows, (unsigned)acols, alpha, beta,
                            NULL, f, ha);
        }
        frugl_cuda_hgemm(m, ta, tb, mm, n, k, &f->alpha, ha, acols, pb + p * sb, ldb,
                         beta == 1.0f ? &f->one : &f->beta, pc + p * sc * (half ? 2 : 4), ldc, half);
    }
}

/* A GEMM of two f16 operands that kernels of the step stored, with f32
 * sums. Byte offset f of the arena holds alpha and beta, where alpha makes
 * up for the scales that the operands were stored times. C is in f16 with
 * `half`. */
static inline void frugl_cuda_gemm_halves(frugl_cuda_model *m, int ta, int tb, int mm, int n, int k,
                                          size_t f, size_t a, int lda, size_t b, int ldb, size_t c,
                                          int ldc, int half)
{
    const float *factors = (const float *)(m->dev + f);
    frugl_cuda_hgemm(m, ta, tb, mm, n, k, factors, (const uint16_t *)(m->dev + a), lda,
                     (const uint16_t *)(m->dev + b), ldb, factors + 1, (float *)(m->dev + c), ldc, half);
}

/* frugl_cuda_gemm_halves for a batch. */
static inline void frugl_cuda_gemm_batch(frugl_cuda_model *m, int ta, int tb, long batch, int mm,
                                         int n, int k, size_t f, size_t a, int lda, long sa,
                                         size_t b, int ldb, long sb, size_t c, int ldc, long sc,
                                         int half)
{
    const float *factors = (const float *)(m->dev + f);
    const uint16_t *pa = (const uint16_t *)(m->dev + a), *pb = (const uint16_t *)(m->dev + b);
    uint8_t *pc = m->dev + c;
    long each = sc * (half ? 2 : 4);
#if defined(FRUGL_CUDA_EMULATE)
    long p;
    for (p = 0; p < batch; p++)
        frugl_cuda_hgemm(m, ta, tb, mm, n, k, factors, pa + p * sa, lda, pb + p * sb, ldb,
                         factors + 1, pc + p * each, ldc, half);
#else
    cublasStatus_t s;
    /* cuBLAS documents no batched GEMM with a shared operand. */
    int one = sa > 0 && sb > 0;
    long p;
    if (!frugl_cuda_blas(m))
        return;
    s = cublasSetPointerMode(frugl_cublas, CUBLAS_POINTER_MODE_DEVICE);
    for (p = 0; p < (one ? 1 : batch) && s == CUBLAS_STATUS_SUCCESS; p++)
        s = cublasGemmStridedBatchedEx(
            frugl_cublas, tb ? CUBLAS_OP_T : CUBLAS_OP_N, ta ? CUBLAS_OP_T : CUBLAS_OP_N, n, mm, k,
            factors, pb + p * sb, CUDA_R_16F, ldb, one ? sb : 1, pa + p * sa, CUDA_R_16F, lda,
            one ? sa : 1, factors + 1, pc + p * each, half ? CUDA_R_16F : CUDA_R_32F, ldc,
            one ? sc : 1, one ? (int)batch : 1, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    if (s != CUBLAS_STATUS_SUCCESS)
        frugl_cuda_fail(m, "a cuBLAS GEMM in f16 failed", cublasGetStatusString(s));
    cublasSetPointerMode(frugl_cublas, CUBLAS_POINTER_MODE_HOST);
#endif
}

/* frugl_cuda_gemm_halves for an f32 A, which is rounded to f16 as
 * frugl_cuda_gemm_narrow rounds it. */
static inline void frugl_cuda_gemm_stored_b(frugl_cuda_model *m, int ta, int tb, int mm, int n,
                                            int k, size_t by, size_t a, int lda, size_t b, int ldb,
                                            size_t c, int ldc)
{
    int arows = ta ? k : mm, acols = ta ? mm : k;
    size_t af = ((size_t)arows * (size_t)acols + 7) / 8 * 4;
    float *w = frugl_cuda_wide(m, af + sizeof(frugl_cuda_factors) / 4);
    frugl_cuda_factors *f;
    if (!w)
        return;
    f = (frugl_cuda_factors *)(w + af);
    frugl_cuda_clear(m, f, sizeof *f);
    frugl_cuda_half(m, (const float *)(m->dev + a), lda, (unsigned)arows, (unsigned)acols, 0.0f,
                    0.0f, (const float *)(m->dev + by), f, (uint16_t *)w);
    frugl_cuda_hgemm(m, ta, tb, mm, n, k, &f->alpha, (const uint16_t *)w, acols,
                     (const uint16_t *)(m->dev + b), ldb, &f->beta, (float *)(m->dev + c), ldc, 0);
}

/* frugl_cuda_gemm_halves for a B as frugl_cuda_narrow_at reads it. One in
 * f32 is scaled, so that none of its values overflows. C is in f16 with
 * `half`. */
static inline void frugl_cuda_gemm_stored_a(frugl_cuda_model *m, int q, int ta, int tb, int mm,
                                            int n, int k, size_t by, size_t a, int lda, size_t b,
                                            size_t s, int ldb, size_t c, int ldc, int half)
{
    const uint16_t *pa = (const uint16_t *)(m->dev + a);
    const uint8_t *pb = m->dev + b;
    const float *factors = (const float *)(m->dev + by);
    float *w;
    int rows = tb ? n : k, cols = tb ? k : n, r;
    int step = frugl_cuda_step(rows, cols, tb ? 0 : mm);
    size_t bf = ((size_t)step * (size_t)cols + 7) / 8 * 4;
    frugl_cuda_factors *f;
    w = frugl_cuda_wide(m, bf + sizeof(frugl_cuda_factors) / 4);
    if (!w)
        return;
    f = (frugl_cuda_factors *)(w + bf);
    if (q == 3 || rows > step) {
        frugl_cuda_clear(m, f, sizeof *f);
        if (q == 3)
            frugl_cuda_top(m, (const float *)pb, ldb, (unsigned)rows, (unsigned)cols, &f->top_b);
        /* An A of no rows leaves only the factors to store. */
        FRUGL_LAUNCH(m, frugl_cuda_half_k, 1, 1, 1,
                     (NULL, 0, 0, 0, 0.0f, 0.0f, factors, &f->top, f, NULL));
        factors = &f->alpha;
    }
    for (r = 0; r < rows; r += step) {
        int nr = rows - r < step ? rows - r : step;
        long ra = tb ? 0 : r, rc = tb ? r : 0;
        frugl_cuda_widen(m, q == 3 ? 2 : 1, q, pb, (const uint16_t *)(m->dev + s), (long)r * ldb,
                         ldb, w, nr, cols, f);
        frugl_cuda_hgemm(m, ta, tb, mm, tb ? nr : n, tb ? k : nr, factors,
                         pa + (ta ? ra * lda : ra), lda, (const uint16_t *)w, cols,
                         ra ? &f->one : factors + 1, m->dev + c + rc * (half ? 2 : 4), ldc, half);
    }
}

/* Makes GPU `gpu` the one that this thread's calls run on. Returns
 * FRUGL_OK, or FRUGL_ERR_GPU and prints why. */
static inline int frugl_cuda_device(int gpu)
{
#if defined(FRUGL_CUDA_EMULATE)
    (void)gpu;
    return FRUGL_OK;
#else
    cudaError_t e = cudaSetDevice(gpu);
    if (e != cudaSuccess) {
        fprintf(stderr, "frugl: cannot use GPU %d: %s\n", gpu, cudaGetErrorString(e));
        return FRUGL_ERR_GPU;
    }
    return FRUGL_OK;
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
#if !defined(FRUGL_CUDA_EMULATE)
        frugl_cuda_arenas++;
#endif
    }
    m->err = FRUGL_OK;
    frugl_cuda_settle(m, 0);
    if (bytes > m->bytes) {
        uint8_t *dev = frugl_cuda_alloc(bytes);
        if (dev && m->dev)
            frugl_cuda_copy(m, dev, 0, m->bytes);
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
 * persistent tensors of this model the device does not hold yet. `kept` is
 * the number of its f16 copies. Returns NULL if the GPU has no room. */
static inline frugl_cuda_model *frugl_cuda_begin(uint8_t *H, size_t bytes, int count,
                                                 const size_t *offset,
                                                 const frugl_tensor_info *info, uint64_t kept)
{
    frugl_cuda_model *m = frugl_cuda_arena(H, bytes);
    int i, zero[2] = {FRUGL_OK, FRUGL_OK};
    if (!m)
        return NULL;
    m->held = 0;
    frugl_cuda_upload(m, 0, zero, sizeof zero);
    for (i = 0; i < m->written.len; i++) {
        frugl_cuda_range r = m->written.at[i];
        /* Only with a cache of experts: */
        if (r.at >= FRUGL_CUDA_HOST_AT) {
            free(m->cache);
            m->cache = NULL;
            continue;
        }
        /* Only with weights in host memory: */
        if (r.at >= m->bytes)
            continue;
        /* Always: */
        m->changed = 1;
        frugl_cuda_upload(m, r.at, H + r.at, r.bytes);
        if (frugl_cuda_find(&m->on_dev, r.at) < 0 && !frugl_cuda_push(&m->on_dev, r.at, r.bytes))
            frugl_cuda_fail(m, "cannot track a tensor", "out of memory");
    }
    m->written.len = 0;
    /* A model with other copies may write params without those that this one
     * has, and has its own values in their place. */
    if (m->kept != kept) {
        m->kept = kept;
        m->changed = 1;
    }
    for (i = 0; i < m->n_synced && m->synced[i] != offset; i++)
        ;
    if (i == m->n_synced) {
        for (i = 0; i < count; i++)
            /* Only with a cache of experts: */
            if (offset[i] < FRUGL_CUDA_HOST_AT)
            /* Only with weights in host memory: */
            if (offset[i] < m->bytes)
            /* Always: */
            if (frugl_cuda_find(&m->on_dev, offset[i]) < 0) {
                m->changed = 1;
                frugl_cuda_upload(m, offset[i], H + offset[i], info[i].bytes);
                if (!frugl_cuda_push(&m->on_dev, offset[i], info[i].bytes))
                    frugl_cuda_fail(m, "cannot track a tensor", "out of memory");
                /* Only with weights in host memory: */
                if (m->err == FRUGL_OK)
                    frugl_cuda_forget(H + offset[i], info[i].bytes);
                /* Always: */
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
    int status[2] = {FRUGL_OK, FRUGL_OK};
    frugl_cuda_download(m, status, 0, sizeof status);
    frugl_cuda_check(m);
    if (status[1] != FRUGL_OK)
        m->changed = 1;
    return m->err != FRUGL_OK ? m->err : status[0];
}

/* The step status after the kernels that made the f16 copies of params
 * again, with `changed` cleared before them. It is FRUGL_ERR_F16 if a param
 * is too large for its copy. */
static inline int frugl_cuda_refreshed(frugl_cuda_model *m)
{
    int status = frugl_cuda_status(m);
    if (status == FRUGL_OK && m->changed) {
        status = FRUGL_ERR_F16;
        frugl_cuda_upload(m, 0, &status, sizeof status);
    }
    return status;
}

/* Ends a step: stores its status in the host arena and returns the f32 at
 * byte offset `loss` of the arena, 0 if `loss` is 0, or NAN if the step
 * failed. */
static inline float frugl_cuda_end(frugl_cuda_model *m, uint8_t *H, size_t loss)
{
    float v = 0.0f;
    int status;
    if (m->x)
        frugl_cuda_gather(m, m->err != FRUGL_OK);
    status = frugl_cuda_status(m);
    if (status == FRUGL_OK && loss)
        frugl_cuda_download(m, &v, loss, sizeof v);
    if (m->err != FRUGL_OK)
        status = m->err;
    if (status != FRUGL_OK)
        m->changed = 1;
    *(int *)H = status;
    return status == FRUGL_OK ? v : NAN;
}

/* Passes value `id`, the `bytes` at offset `at` of the arena, to the step on
 * another card or, with `takes`, takes it from there. A step that has failed
 * passes nothing. Returns the step status. */
static inline int frugl_cuda_cross(frugl_cuda_model *m, uint8_t *H, const frugl_cross *cross,
                                   int id, int takes, size_t at, size_t bytes)
{
    int status = frugl_cuda_status(m);
    if (status == FRUGL_OK && !takes) {
        frugl_cuda_download(m, H + at, at, bytes);
        status = m->err;
    }
    if (status != FRUGL_OK)
        return status;
    if (cross->pass(cross->with, id, takes, H + at, bytes)) {
        status = FRUGL_ERR_CROSS;
        frugl_cuda_upload(m, 0, &status, sizeof status);
    } else if (takes) {
        frugl_cuda_upload(m, at, H + at, bytes);
    }
    return m->err != FRUGL_OK ? m->err : status;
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
        frugl_cuda_settle(m, 1);
        frugl_cuda_download(m, H + at, at, bytes);
        if (m->err != FRUGL_OK)
            return NULL;
    }
    if (write && !frugl_cuda_push(&m->written, at, bytes))
        return NULL;
    return H + at;
}

/* Only with weights in host memory: */
/* Whether the GPU has the values of the persistent tensor at offset `at` and
 * the host may not. */
static inline int frugl_cuda_has(const frugl_cuda_model *m, size_t at)
{
    return m && at < m->bytes && frugl_cuda_find(&m->on_dev, at) >= 0 &&
           frugl_cuda_find(&m->written, at) < 0;
}

/* The host copy of `n` bytes, from byte `from` on, of the persistent tensor at
 * offset `at`, made current for a caller that only reads it. NULL if the
 * download failed. */
static inline const void *frugl_cuda_part(uint8_t *H, size_t at, size_t from, size_t n)
{
    frugl_cuda_model *m = FRUGL_CUDA_SLOT(H);
    if (frugl_cuda_has(m, at)) {
        m->err = FRUGL_OK;
        frugl_cuda_settle(m, 1);
        frugl_cuda_download(m, H + at + from, at + from, n);
        if (m->err != FRUGL_OK)
            return NULL;
    }
    return H + at + from;
}

/* Gives the host copy of these bytes back, if the GPU has their values. */
static inline void frugl_cuda_drop(uint8_t *H, size_t at, size_t from, size_t n)
{
    if (frugl_cuda_has(FRUGL_CUDA_SLOT(H), at))
        frugl_cuda_forget(H + at + from, n);
}

/* Moves `n` bytes, from byte `from` on, of the persistent tensor at offset `at`
 * of the arena to the GPU, for a caller that writes a tensor in parts and has
 * no memory for all of it. It moves every part before the next step. A tensor
 * that waits in host memory stays there. Returns 0, or FRUGL_ERR_GPU. */
static inline int frugl_cuda_take(uint8_t *H, size_t at, size_t bytes, size_t from, size_t n)
{
    frugl_cuda_model *m = FRUGL_CUDA_SLOT(H);
    int i;
    if (!m || at >= m->bytes)
        return FRUGL_OK;
    m->err = FRUGL_OK;
    frugl_cuda_settle(m, 0);
    m->changed = 1;
    frugl_cuda_upload(m, at + from, H + at + from, n);
    if (frugl_cuda_find(&m->on_dev, at) < 0 && !frugl_cuda_push(&m->on_dev, at, bytes))
        frugl_cuda_fail(m, "cannot track a tensor", "out of memory");
    if (m->err != FRUGL_OK)
        return m->err;
    i = frugl_cuda_find(&m->written, at);
    if (i >= 0)
        m->written.at[i] = m->written.at[--m->written.len];
    frugl_cuda_forget(H + at + from, n);
    return FRUGL_OK;
}

/* Always: */
/* Copies `bytes` within the persistent tensor at offset `at` of the arena,
 * from byte `from` to byte `to` of it, where the tensor is current: on the
 * GPU, or in the host arena before the first step has uploaded it or after
 * the caller wrote it. Returns 0, or FRUGL_ERR_GPU. */
static inline int frugl_cuda_move(uint8_t *H, size_t at, size_t to, size_t from, size_t bytes)
{
    frugl_cuda_model *m = FRUGL_CUDA_SLOT(H);
    if (!m || frugl_cuda_find(&m->written, at) >= 0 || frugl_cuda_find(&m->on_dev, at) < 0) {
        memcpy(H + at + to, H + at + from, bytes);
        return FRUGL_OK;
    }
    m->err = FRUGL_OK;
    frugl_cuda_copy(m, m->dev + at + to, at + from, bytes);
    return m->err;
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

/* Queued steps, for a caller that generates text and must not keep the GPU
 * waiting between tokens. <model>_queue starts a step and returns, and
 * <model>_finish waits for the oldest step queued. The i32 states of one
 * element are how the host and such a model talk: the caller sets them in
 * the host arena before the first step of a run, such as the token and the
 * position it starts from, and finds them there after <model>_finish as
 * that step left them, though later steps may have run. With a step
 * queued, the caller must not write to the arena or call anything else on
 * it. */

#endif

#if !defined(FRUGL_CUDA_EMULATE)
/* The byte offsets in the arena of the states that a step reports. */
typedef struct {
    long at[FRUGL_CUDA_REPORT];
} frugl_cuda_places;

/* Copies the step status and the i32 at each of the `n` places to `row`. */
FRUGL_CUDA_KERNEL void frugl_cuda_report_k(const uint8_t *A, frugl_cuda_places at, int n,
                                           int32_t *row)
{
    unsigned t = threadIdx.x;
    if (t == 0)
        row[0] = *(const int32_t *)A;
    else if (t <= (unsigned)n)
        row[t] = *(const int32_t *)(A + at.at[t - 1]);
}
#endif

/* The most devices that train at once. */
#define FRUGL_CUDA_DEVICES 8

/* Where a device reads the sums of the other devices. */
typedef struct {
    const float *at[FRUGL_CUDA_DEVICES];
} frugl_cuda_sums;

#if !defined(FRUGL_CUDA_EMULATE)
/* Sets each of the n values of s to the sum over the first k devices, in
 * their order, of their values: from.at[j] for device j and s itself for
 * device `me`. That adds the sums of the batches in the order of the
 * batches. The other devices' values lie in host memory. */
FRUGL_CUDA_KERNEL void frugl_cuda_gather_k(float *s, frugl_cuda_sums from, int k, int me, long n)
{
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    for (; i < n; i += (long)gridDim.x * blockDim.x) {
        float v = me == 0 ? s[i] : from.at[0][i];
        int j;
        for (j = 1; j < k; j++)
            v += j == me ? s[i] : from.at[j][i];
        s[i] = v;
    }
}
#endif

#if !defined(FRUGL_KERNELS_ONLY)

/* Makes the memory of the reports. Returns 0 after a failure. */
static inline int frugl_cuda_reports(frugl_cuda_model *m)
{
    if (m->reports)
        return 1;
#if defined(FRUGL_CUDA_EMULATE)
    m->reports = (int32_t (*)[FRUGL_CUDA_REPORT + 1])calloc(FRUGL_CUDA_AHEAD, sizeof *m->reports);
    if (!m->reports)
        frugl_cuda_fail(m, "cannot queue a step", "out of memory");
#else
    {
        /* The host memory is pinned, so that the copy into it does not make
         * the host wait. */
        void *rows = NULL, *row = NULL;
        cudaError_t e = cudaMallocHost(&rows, FRUGL_CUDA_AHEAD * sizeof *m->reports);
        int i, made = 0;
        if (e == cudaSuccess)
            e = cudaMalloc(&row, sizeof *m->reports);
        for (; e == cudaSuccess && made < FRUGL_CUDA_AHEAD; made++)
            e = cudaEventCreateWithFlags(&m->done[made], cudaEventDisableTiming);
        if (e != cudaSuccess) {
            frugl_cuda_fail(m, "cannot queue a step", cudaGetErrorString(e));
            /* The last event was not made. */
            for (i = 0; i + 1 < made; i++)
                cudaEventDestroy(m->done[i]);
            if (row)
                cudaFree(row);
            if (rows)
                cudaFreeHost(rows);
            return 0;
        }
        m->reports = (int32_t (*)[FRUGL_CUDA_REPORT + 1])rows;
        m->report = (int32_t *)row;
    }
#endif
    return m->reports != NULL;
}

/* Starts a queued step on the host arena H. `set` holds the byte offsets
 * of the model's `n` i32 states of one element. With no step queued it
 * starts as frugl_cuda_begin does and then uploads those states. With a
 * step queued it takes nothing from the host, which would wait for that
 * step: the new step reads what the one before it left on the device, and
 * the step status stays as it is, so a failure is kept. Returns NULL
 * after a failure, or if FRUGL_CUDA_AHEAD steps are queued. */
static inline frugl_cuda_model *frugl_cuda_queue(uint8_t *H, size_t bytes, int count,
                                                 const size_t *offset,
                                                 const frugl_tensor_info *info, uint64_t kept,
                                                 const size_t *set, int n)
{
    frugl_cuda_model *m = FRUGL_CUDA_SLOT(H);
    int i;
    if (m && m->queued > 0)
        return m->err == FRUGL_OK && m->queued < FRUGL_CUDA_AHEAD ? m : NULL;
    m = frugl_cuda_begin(H, bytes, count, offset, info, kept);
    if (!m)
        return NULL;
    for (i = 0; i < n; i++)
        frugl_cuda_upload(m, set[i], H + set[i], sizeof(int32_t));
    return m->err == FRUGL_OK && frugl_cuda_reports(m) ? m : NULL;
}

/* Ends the launches of a queued step: once its kernels are done, its
 * status and its states at `set` go to the host memory of its report.
 * Returns FRUGL_OK, or FRUGL_ERR_GPU if the step could not be queued. */
static inline int frugl_cuda_queued(frugl_cuda_model *m, const size_t *set, int n)
{
    int slot = (m->first + m->queued) % FRUGL_CUDA_AHEAD, i;
#if defined(FRUGL_CUDA_EMULATE)
    memcpy(&m->reports[slot][0], m->dev, sizeof(int32_t));
    for (i = 0; i < n; i++)
        memcpy(&m->reports[slot][1 + i], m->dev + set[i], sizeof(int32_t));
#else
    if (m->err == FRUGL_OK) {
        frugl_cuda_places at;
        cudaError_t e;
        for (i = 0; i < FRUGL_CUDA_REPORT; i++)
            at.at[i] = i < n ? (long)set[i] : 0;
        FRUGL_LAUNCH(m, frugl_cuda_report_k, 1, FRUGL_CUDA_REPORT + 1, 1,
                     (m->dev, at, n, m->report));
        frugl_cuda_check(m);
        e = cudaMemcpyAsync(m->reports[slot], m->report, sizeof *m->reports,
                            cudaMemcpyDeviceToHost, 0);
        if (e == cudaSuccess)
            e = cudaEventRecord(m->done[slot], 0);
        if (e != cudaSuccess)
            frugl_cuda_fail(m, "cannot queue a step", cudaGetErrorString(e));
    }
#endif
    if (m->err != FRUGL_OK)
        return m->err;
    m->queued++;
    return FRUGL_OK;
}

/* Waits for the oldest queued step of the host arena H and copies its
 * report there: the states at `set` as it left them and the step status.
 * Returns FRUGL_OK or FRUGL_ERR_GPU. */
static inline int frugl_cuda_finish(uint8_t *H, const size_t *set, int n)
{
    frugl_cuda_model *m = FRUGL_CUDA_SLOT(H);
    const int32_t *row;
    int i;
    if (!m || m->queued == 0)
        return FRUGL_ERR_GPU;
    row = m->reports[m->first];
#if !defined(FRUGL_CUDA_EMULATE)
    {
        cudaError_t e = cudaEventSynchronize(m->done[m->first]);
        if (e != cudaSuccess)
            frugl_cuda_fail(m, "waiting for a step failed", cudaGetErrorString(e));
        frugl_cuda_check(m);
    }
#endif
    m->first = (m->first + 1) % FRUGL_CUDA_AHEAD;
    m->queued--;
    if (m->err != FRUGL_OK) {
        *(int *)H = m->err;
        return m->err;
    }
    for (i = 0; i < n; i++)
        memcpy(H + set[i], &row[1 + i], sizeof(int32_t));
    *(int *)H = row[0];
    return FRUGL_OK;
}

static inline void frugl_cuda_release(uint8_t *H)
{
    frugl_cuda_model *m = FRUGL_CUDA_SLOT(H);
    if (!m)
        return;
    frugl_cuda_settle(m, 1);
#if defined(FRUGL_CUDA_EMULATE)
    free(m->reports);
#else
    /* Queued steps still use the memory. */
    cudaDeviceSynchronize();
    if (m->reports) {
        int i;
        for (i = 0; i < FRUGL_CUDA_AHEAD; i++)
            cudaEventDestroy(m->done[i]);
        cudaFreeHost(m->reports);
        cudaFree(m->report);
    }
    /* Only with weights in host memory: */
    if (m->pinned)
        cudaHostUnregister(m->pinned);
    {
        int i;
        for (i = 0; i < FRUGL_CUDA_COPIES; i++) {
            if (m->arrived[i])
                cudaEventDestroy(m->arrived[i]);
            if (m->landed[i])
                cudaEventDestroy(m->landed[i]);
        }
        if (m->ran)
            cudaEventDestroy(m->ran);
        if (m->copies)
            cudaStreamDestroy(m->copies);
        if (m->backs)
            cudaStreamDestroy(m->backs);
    }
    /* Always: */
    if (--frugl_cuda_arenas == 0 && frugl_cublas_made) {
        cublasDestroy(frugl_cublas);
        frugl_cublas_made = 0;
    }
#endif
    frugl_cuda_unshare(m);
    /* Only with weights on the disk: */
    frugl_cuda_free_stages(m);
    /* Only with a cache of experts: */
    free(m->cache);
    /* Always: */
    frugl_cuda_free(m->dev);
    frugl_cuda_free((uint8_t *)m->wide);
    free(m->on_dev.at);
    free(m->written.at);
    free(m);
    FRUGL_CUDA_SLOT(H) = NULL;
}

/* Training on several devices at once. Each device runs one batch of a
 * round, and the sums of its gradients reach the others while its backward
 * pass runs. The step calls frugl_cuda_send for a sum once none of its
 * later kernels reads or writes it. That copies the sum in pieces to the
 * device's pinned host memory, on a stream of its own that waits for the
 * step's kernels so far. Once every device has sent all its sums,
 * frugl_cuda_gather adds the pieces of the others to each sum on another
 * stream, which waits for each piece to be in host memory. The step ends
 * without waiting for the adds, so the host sees when its kernels are done.
 * The kernels of the next model on the device and the host wait for the
 * adds (see frugl_cuda_settle). The kernel that adds reads the host memory
 * directly, so the exchange takes no memory on the device.
 *
 * The host code of each device runs on a thread of its own. Before a
 * round the caller arms each device's exchange with frugl_cuda_round. A
 * device that runs no batch in the round, and one whose step did not run,
 * then calls frugl_cuda_gather itself. After the round every device waits
 * for its adds with frugl_cuda_settle. If one device fails, every
 * device's step of the round fails. A thread that ends early calls
 * frugl_cuda_leave, or the others would wait for its device for good.
 *
 * Emulated on the CPU, the copies and adds go into a queue. A device that
 * waits for its adds runs the ops of every device that can run, one at a
 * time and picked at random, in an order that their streams and events
 * allow. The picks go on through the run, so each step takes another
 * order. A missing event then shows as other bits. */

#if !defined(FRUGL_CUDA_EMULATE)
#include <sched.h>
#endif

/* Values of one piece of a sum: 8 MiB. */
#define FRUGL_CUDA_PIECE ((size_t)1 << 21)

typedef struct frugl_cuda_shared frugl_cuda_shared;

typedef struct frugl_cuda_exchange {
    frugl_cuda_shared *all;
    int me;
    /* The sums: their byte offsets in the arena, their values and the
     * value and the piece each starts at in host memory. */
    int count;
    size_t *at, *floats, *first;
    int *piece;
    /* The round, the devices that run a batch in it, whether this device
     * has yet to gather it, and the sums it sent in their order. */
    int round, batches, armed, sent;
    int *order;
    /* Whether adds of the last round may still run. */
    int owed;
#if !defined(FRUGL_CUDA_EMULATE)
    cudaStream_t out, in;
    cudaEvent_t *final; /* for each sum: the step no longer uses it */
#endif
} frugl_cuda_exchange;

#if defined(FRUGL_CUDA_EMULATE)
enum { FRUGL_OP_COPY, FRUGL_OP_ADD, FRUGL_OP_RECORD, FRUGL_OP_WAIT };

/* A copy, an add or an event on stream 1, which copies, or 2, which adds,
 * of device `dev`. */
typedef struct {
    int kind, dev, stream, ran;
    float *to;
    const float *from;
    frugl_cuda_sums sums;
    int k, me;
    size_t n;
    int event, target;
    /* What a copy reads when it is queued. */
    float *shadow;
} frugl_cuda_op;
#endif

struct frugl_cuda_shared {
    int devices, pieces, users;
    /* The last round that each device arrived at the gather of, and the
     * last round in which a device failed. */
    int arrived[FRUGL_CUDA_DEVICES];
    int failed;
    /* The sums of each device in pinned host memory. */
    float *slot[FRUGL_CUDA_DEVICES];
#if defined(FRUGL_CUDA_EMULATE)
    int lock;
    frugl_cuda_op *ops;
    int n_ops, cap_ops;
    /* For each event the records made and those run: each piece of each
     * device, then the adds of each device. */
    int *issued, *reached;
    unsigned long long seed;
    /* A copy read other values than when it was queued. */
    int stale;
#else
    /* For each device and piece: the piece is in host memory. For each
     * device: its adds are done, so it no longer reads host memory. */
    cudaEvent_t *ready[FRUGL_CUDA_DEVICES];
    cudaEvent_t added[FRUGL_CUDA_DEVICES];
#endif
};

/* The sums of `from`, k devices' values, into the n values of s, which are
 * those of device `me`, as frugl_cuda_gather_k adds them. */
static inline void frugl_cuda_add(float *s, const frugl_cuda_sums *from, int k, int me, size_t n)
{
    size_t i;
    int j;
    for (i = 0; i < n; i++) {
        float v = me == 0 ? s[i] : from->at[0][i];
        for (j = 1; j < k; j++)
            v += j == me ? s[i] : from->at[j][i];
        s[i] = v;
    }
}

#if defined(FRUGL_CUDA_EMULATE)

static inline void frugl_cuda_lock(frugl_cuda_shared *a)
{
    while (__atomic_exchange_n(&a->lock, 1, __ATOMIC_ACQUIRE))
        ;
}

static inline void frugl_cuda_unlock(frugl_cuda_shared *a)
{
    __atomic_store_n(&a->lock, 0, __ATOMIC_RELEASE);
}

static inline unsigned frugl_cuda_random(frugl_cuda_shared *a)
{
    a->seed ^= a->seed << 13;
    a->seed ^= a->seed >> 7;
    a->seed ^= a->seed << 17;
    return (unsigned)(a->seed >> 32);
}

/* Queues `op`, with the lock held. Returns 0 if there is no memory. */
static inline int frugl_cuda_enqueue(frugl_cuda_shared *a, frugl_cuda_op op)
{
    int i, kept = 0;
    if (a->n_ops == a->cap_ops) {
        for (i = 0; i < a->n_ops; i++)
            if (!a->ops[i].ran)
                a->ops[kept++] = a->ops[i];
        a->n_ops = kept;
    }
    if (a->n_ops == a->cap_ops) {
        int cap = a->cap_ops ? 2 * a->cap_ops : 256;
        frugl_cuda_op *ops = (frugl_cuda_op *)realloc(a->ops, cap * sizeof *ops);
        if (!ops)
            return 0;
        a->ops = ops;
        a->cap_ops = cap;
    }
    if (op.kind == FRUGL_OP_RECORD)
        a->issued[op.event]++;
    if (op.kind == FRUGL_OP_WAIT)
        op.target = a->issued[op.event];
    op.ran = 0;
    a->ops[a->n_ops++] = op;
    return 1;
}

/* Whether op i can run: it is the first of its stream not run yet and the
 * record it waits for has run. */
static inline int frugl_cuda_ready(const frugl_cuda_shared *a, int i)
{
    const frugl_cuda_op *op = &a->ops[i];
    int j;
    if (op->ran)
        return 0;
    for (j = 0; j < i; j++)
        if (!a->ops[j].ran && a->ops[j].dev == op->dev && a->ops[j].stream == op->stream)
            return 0;
    return op->kind != FRUGL_OP_WAIT || a->reached[op->event] >= op->target;
}

/* Runs one op that can run, picked at random, with the lock held. Returns
 * 0 if none can. */
static inline int frugl_cuda_run_one(frugl_cuda_shared *a)
{
    int i, can = 0, pick;
    for (i = 0; i < a->n_ops; i++)
        can += frugl_cuda_ready(a, i);
    if (!can)
        return 0;
    pick = (int)(frugl_cuda_random(a) % (unsigned)can);
    for (i = 0; i < a->n_ops; i++)
        if (frugl_cuda_ready(a, i) && pick-- == 0)
            break;
    {
        frugl_cuda_op *op = &a->ops[i];
        if (op->kind == FRUGL_OP_COPY) {
            if (!op->shadow || memcmp(op->shadow, op->from, op->n * sizeof(float)))
                a->stale = 1;
            free(op->shadow);
            op->shadow = NULL;
            memcpy(op->to, op->from, op->n * sizeof(float));
        }
        if (op->kind == FRUGL_OP_ADD)
            frugl_cuda_add(op->to, &op->sums, op->k, op->me, op->n);
        if (op->kind == FRUGL_OP_RECORD)
            a->reached[op->event]++;
        op->ran = 1;
    }
    return 1;
}

/* Queues `op` on device me's stream `stream`. */
static inline void frugl_cuda_queue_op(frugl_cuda_model *m, frugl_cuda_op op, int stream)
{
    frugl_cuda_shared *a = m->x->all;
    int ok;
    op.dev = m->x->me;
    op.stream = stream;
    frugl_cuda_lock(a);
    ok = frugl_cuda_enqueue(a, op);
    frugl_cuda_unlock(a);
    if (!ok)
        frugl_cuda_fail(m, "cannot queue a copy", "out of memory");
}

#endif

/* Waits until device j has arrived at the gather of the round. */
static inline void frugl_cuda_await(frugl_cuda_exchange *x, int j)
{
    while (__atomic_load_n(&x->all->arrived[j], __ATOMIC_ACQUIRE) != x->round) {
#if !defined(FRUGL_CUDA_EMULATE)
        sched_yield();
#endif
    }
}

/* Copies sum i to host memory, which the step calls once no later kernel
 * of it reads or writes the sum. */
static inline void frugl_cuda_send(frugl_cuda_model *m, int i)
{
    frugl_cuda_exchange *x = m->x;
    size_t off, n;
    int p;
    if (!x || !x->armed || x->me >= x->batches || m->err != FRUGL_OK)
        return;
#if !defined(FRUGL_CUDA_EMULATE)
    {
        cudaError_t e = cudaSuccess;
        int j;
        /* The first copy of a round waits until the other devices have
         * added the sums of the last round, which they read from here. */
        for (j = 0; x->sent == 0 && j < x->all->devices && e == cudaSuccess; j++)
            if (j != x->me)
                e = cudaStreamWaitEvent(x->out, x->all->added[j], 0);
        x->order[x->sent++] = i;
        if (e == cudaSuccess)
            e = cudaEventRecord(x->final[i], 0);
        if (e == cudaSuccess)
            e = cudaStreamWaitEvent(x->out, x->final[i], 0);
        for (off = 0, p = x->piece[i]; e == cudaSuccess && off < x->floats[i]; off += n, p++) {
            n = x->floats[i] - off < FRUGL_CUDA_PIECE ? x->floats[i] - off : FRUGL_CUDA_PIECE;
            e = cudaMemcpyAsync(x->all->slot[x->me] + x->first[i] + off,
                                m->dev + x->at[i] + off * sizeof(float), n * sizeof(float),
                                cudaMemcpyDeviceToHost, x->out);
            if (e == cudaSuccess)
                e = cudaEventRecord(x->all->ready[x->me][p], x->out);
        }
        if (e != cudaSuccess)
            frugl_cuda_fail(m, "cannot copy the sums of the gradients", cudaGetErrorString(e));
    }
#else
    {
        frugl_cuda_op op;
        int j;
        memset(&op, 0, sizeof op);
        op.kind = FRUGL_OP_WAIT;
        for (j = 0; x->sent == 0 && j < x->all->devices; j++)
            if (j != x->me) {
                op.event = x->all->devices * x->all->pieces + j;
                frugl_cuda_queue_op(m, op, 1);
            }
    }
    x->order[x->sent++] = i;
    for (off = 0, p = x->piece[i]; off < x->floats[i]; off += n, p++) {
        frugl_cuda_op op;
        memset(&op, 0, sizeof op);
        n = x->floats[i] - off < FRUGL_CUDA_PIECE ? x->floats[i] - off : FRUGL_CUDA_PIECE;
        op.kind = FRUGL_OP_COPY;
        op.to = x->all->slot[x->me] + x->first[i] + off;
        op.from = (const float *)(m->dev + x->at[i]) + off;
        op.n = n;
        /* A kernel that changes the sum after this shows when the copy
         * runs. */
        op.shadow = (float *)malloc(n * sizeof(float));
        if (op.shadow)
            memcpy(op.shadow, op.from, n * sizeof(float));
        frugl_cuda_queue_op(m, op, 1);
        op.shadow = NULL;
        op.kind = FRUGL_OP_RECORD;
        op.event = x->me * x->all->pieces + p;
        frugl_cuda_queue_op(m, op, 1);
    }
#endif
}

/* Ends the round of this device's exchange, if it is armed: waits for
 * every device to send its sums and adds the others' sums to its own on
 * the device, which frugl_cuda_settle waits for. `failed` says that this
 * device's step failed. Returns FRUGL_OK or FRUGL_ERR_GPU. */
static int frugl_cuda_gather(frugl_cuda_model *m, int failed)
{
    frugl_cuda_exchange *x = m->x;
    frugl_cuda_shared *a;
    int s, j, p, k;
    if (!x || !x->armed)
        return FRUGL_OK;
    a = x->all;
    x->armed = 0;
    k = x->batches;
    /* A step that stopped before it sent all its sums keeps its own status. */
    failed = failed || m->err != FRUGL_OK || (x->me < k && x->sent != x->count);
    if (failed)
        __atomic_store_n(&a->failed, x->round, __ATOMIC_RELEASE);
    __atomic_store_n(&a->arrived[x->me], x->round, __ATOMIC_RELEASE);
    for (j = 0; j < a->devices; j++)
        frugl_cuda_await(x, j);
    if (__atomic_load_n(&a->failed, __ATOMIC_ACQUIRE) == x->round) {
        if (m->err == FRUGL_OK && !(failed && frugl_cuda_status(m) != FRUGL_OK))
            m->err = FRUGL_ERR_CROSS;
        return m->err;
    }
    /* From here on adds may run. */
    x->owed = 1;
    for (s = 0; s < x->count; s++) {
        int i = x->me < k ? x->order[s] : s;
        size_t off, n;
        if (k == 1 && x->me == 0)
            break;
        for (off = 0, p = x->piece[i]; off < x->floats[i]; off += n, p++) {
            frugl_cuda_sums from;
            n = x->floats[i] - off < FRUGL_CUDA_PIECE ? x->floats[i] - off : FRUGL_CUDA_PIECE;
            memset(&from, 0, sizeof from);
            for (j = 0; j < k; j++)
                from.at[j] = a->slot[j] + x->first[i] + off;
#if !defined(FRUGL_CUDA_EMULATE)
            {
                cudaError_t e = cudaSuccess;
                for (j = 0; j < k && e == cudaSuccess; j++)
                    e = cudaStreamWaitEvent(x->in, a->ready[j][p], 0);
                if (e != cudaSuccess)
                    return frugl_cuda_fail(m, "cannot add the sums of the gradients",
                                           cudaGetErrorString(e));
                FRUGL_LAUNCH_ON(m, x->in, frugl_cuda_gather_k,
                                (unsigned)(n < 80 * 256 ? (n + 255) / 256 : 80), 256,
                                ((float *)(m->dev + x->at[i]) + off, from, k,
                                 x->me < k ? x->me : -1, (long)n));
            }
#else
            {
                frugl_cuda_op op;
                memset(&op, 0, sizeof op);
                op.kind = FRUGL_OP_WAIT;
                for (j = 0; j < k; j++) {
                    op.event = j * a->pieces + p;
                    frugl_cuda_queue_op(m, op, 2);
                }
                op.kind = FRUGL_OP_ADD;
                op.to = (float *)(m->dev + x->at[i]) + off;
                op.sums = from;
                op.k = k;
                op.me = x->me < k ? x->me : -1;
                op.n = n;
                frugl_cuda_queue_op(m, op, 2);
            }
#endif
        }
    }
#if !defined(FRUGL_CUDA_EMULATE)
    {
        cudaError_t e = cudaEventRecord(a->added[x->me], x->in);
        if (e != cudaSuccess)
            return frugl_cuda_fail(m, "cannot add the sums of the gradients",
                                   cudaGetErrorString(e));
    }
#else
    {
        frugl_cuda_op op;
        memset(&op, 0, sizeof op);
        op.kind = FRUGL_OP_RECORD;
        op.event = a->devices * a->pieces + x->me;
        frugl_cuda_queue_op(m, op, 2);
    }
#endif
    /* The params change, so the next step makes their f16 copies again. */
    m->changed = 1;
    return m->err;
}

/* Makes the kernels that come next on the device wait for the adds of the
 * last round, if they may still run, and with `host` the host too. Every
 * model calls it before it starts on the arena, and the host before it
 * reads a tensor of the arena or frees it. Returns FRUGL_OK or
 * FRUGL_ERR_GPU. */
static int frugl_cuda_settle(frugl_cuda_model *m, int host)
{
    frugl_cuda_exchange *x = m->x;
    if (!x || !x->owed)
        return FRUGL_OK;
    x->owed = 0;
#if !defined(FRUGL_CUDA_EMULATE)
    {
        cudaError_t e = cudaStreamWaitEvent(0, x->all->added[x->me], 0);
        if (e == cudaSuccess && host)
            e = cudaEventSynchronize(x->all->added[x->me]);
        if (e != cudaSuccess)
            return frugl_cuda_fail(m, "cannot add the sums of the gradients",
                                   cudaGetErrorString(e));
    }
#else
    {
        /* The kernels run on the host, so the host always waits. */
        frugl_cuda_shared *a = x->all;
        int done = a->devices * a->pieces + x->me, target;
        (void)host;
        frugl_cuda_lock(a);
        target = a->issued[done];
        while (a->reached[done] < target)
            if (!frugl_cuda_run_one(a)) {
                frugl_cuda_unlock(a);
                frugl_cuda_lock(a);
            }
        frugl_cuda_unlock(a);
        if (__atomic_load_n(&a->stale, __ATOMIC_ACQUIRE))
            return frugl_cuda_fail(m, "a sum of the gradients changed after it was sent",
                                   "internal error");
    }
#endif
    return FRUGL_OK;
}

/* Arms the exchange of the arena H for round `round`, in which the first
 * `batches` devices run a batch. */
static inline int frugl_cuda_round(uint8_t *H, int round, int batches)
{
    frugl_cuda_model *m = FRUGL_CUDA_SLOT(H);
    if (!m || !m->x)
        return FRUGL_ERR_GPU;
    m->x->round = round;
    m->x->batches = batches;
    m->x->armed = 1;
    m->x->sent = 0;
    return FRUGL_OK;
}

/* Fails the round that the device of the arena H is armed for and has not
 * ended, without waiting for the other devices. */
static inline void frugl_cuda_leave(uint8_t *H)
{
    frugl_cuda_model *m = FRUGL_CUDA_SLOT(H);
    frugl_cuda_exchange *x = m ? m->x : NULL;
    if (!x || !x->armed)
        return;
    x->armed = 0;
    __atomic_store_n(&x->all->failed, x->round, __ATOMIC_RELEASE);
    __atomic_store_n(&x->all->arrived[x->me], x->round, __ATOMIC_RELEASE);
}

/* Frees what the exchange of m holds and, for the last device, what the
 * devices share. */
static void frugl_cuda_unshare(frugl_cuda_model *m)
{
    frugl_cuda_exchange *x = m->x;
    frugl_cuda_shared *a;
    if (!x)
        return;
    a = x->all;
#if !defined(FRUGL_CUDA_EMULATE)
    {
        int i;
        if (x->final)
            for (i = 0; i < x->count; i++)
                if (x->final[i])
                    cudaEventDestroy(x->final[i]);
        if (a->ready[x->me])
            for (i = 0; i < a->pieces; i++)
                if (a->ready[x->me][i])
                    cudaEventDestroy(a->ready[x->me][i]);
        free(a->ready[x->me]);
        free(x->final);
        if (a->added[x->me])
            cudaEventDestroy(a->added[x->me]);
        if (x->out)
            cudaStreamDestroy(x->out);
        if (x->in)
            cudaStreamDestroy(x->in);
        if (a->slot[x->me])
            cudaFreeHost(a->slot[x->me]);
    }
#else
    free(a->slot[x->me]);
#endif
    free(x->at);
    free(x->floats);
    free(x->first);
    free(x->piece);
    free(x->order);
    free(x);
    m->x = NULL;
    if (__atomic_sub_fetch(&a->users, 1, __ATOMIC_ACQ_REL) == 0) {
#if defined(FRUGL_CUDA_EMULATE)
        free(a->ops);
        free(a->issued);
        free(a->reached);
#endif
        free(a);
    }
}

/* Makes the exchange of the arena H, `bytes` long, for device `me` of
 * `devices`, whose sums are the `count` persistent tensors at `sends`, of
 * those at `offset` with `info`. The first device makes what the devices
 * share and passes NULL as `shared`. The others pass what it returned.
 * Returns NULL after a failure. */
static inline frugl_cuda_shared *frugl_cuda_exchange_new(uint8_t *H, size_t bytes, void *shared,
                                                         int me, int devices, int count,
                                                         const int *sends, const size_t *offset,
                                                         const frugl_tensor_info *info)
{
    frugl_cuda_model *m = frugl_cuda_arena(H, bytes);
    frugl_cuda_exchange *x;
    frugl_cuda_shared *a = (frugl_cuda_shared *)shared;
    size_t floats = 0;
    int i, pieces = 0, ok;
    if (!m || m->x || devices > FRUGL_CUDA_DEVICES || me >= devices)
        return NULL;
    x = (frugl_cuda_exchange *)calloc(1, sizeof *x);
    if (!x)
        return NULL;
    x->me = me;
    x->count = count;
    x->at = (size_t *)calloc(count + 1, sizeof(size_t));
    x->floats = (size_t *)calloc(count + 1, sizeof(size_t));
    x->first = (size_t *)calloc(count + 1, sizeof(size_t));
    x->piece = (int *)calloc(count + 1, sizeof(int));
    x->order = (int *)calloc(count + 1, sizeof(int));
    ok = x->at && x->floats && x->first && x->piece && x->order;
    for (i = 0; ok && i < count; i++) {
        x->at[i] = offset[sends[i]];
        x->floats[i] = info[sends[i]].bytes / sizeof(float);
        x->first[i] = floats;
        x->piece[i] = pieces;
        floats += x->floats[i];
        pieces += (int)((x->floats[i] + FRUGL_CUDA_PIECE - 1) / FRUGL_CUDA_PIECE);
    }
    if (ok && !a) {
        a = (frugl_cuda_shared *)calloc(1, sizeof *a);
        ok = a != NULL;
        if (ok) {
            a->devices = devices;
            a->pieces = pieces;
#if defined(FRUGL_CUDA_EMULATE)
            {
                a->seed = 3;
                a->issued = (int *)calloc(devices * (pieces + 1), sizeof(int));
                a->reached = (int *)calloc(devices * (pieces + 1), sizeof(int));
                ok = a->issued && a->reached;
            }
#endif
        }
    }
    if (!ok || a->pieces != pieces || a->devices != devices) {
        free(x->at);
        free(x->floats);
        free(x->first);
        free(x->piece);
        free(x->order);
        free(x);
        if (a && !shared)
            free(a);
        return NULL;
    }
    __atomic_add_fetch(&a->users, 1, __ATOMIC_ACQ_REL);
    x->all = a;
    m->x = x;
#if defined(FRUGL_CUDA_EMULATE)
    a->slot[me] = (float *)calloc(floats + 1, sizeof(float));
    ok = a->slot[me] != NULL;
#else
    {
        void *slot = NULL;
        cudaError_t e = cudaHostAlloc(&slot, (floats + 1) * sizeof(float),
                                      cudaHostAllocPortable | cudaHostAllocMapped);
        a->slot[me] = (float *)slot;
        x->final = (cudaEvent_t *)calloc(count + 1, sizeof(cudaEvent_t));
        a->ready[me] = (cudaEvent_t *)calloc(pieces + 1, sizeof(cudaEvent_t));
        if (e == cudaSuccess && (!x->final || !a->ready[me]))
            e = cudaErrorMemoryAllocation;
        if (e == cudaSuccess)
            e = cudaStreamCreateWithFlags(&x->out, cudaStreamNonBlocking);
        if (e == cudaSuccess)
            e = cudaStreamCreateWithFlags(&x->in, cudaStreamNonBlocking);
        if (e == cudaSuccess)
            e = cudaEventCreateWithFlags(&a->added[me], cudaEventDisableTiming);
        for (i = 0; e == cudaSuccess && i < count; i++)
            e = cudaEventCreateWithFlags(&x->final[i], cudaEventDisableTiming);
        for (i = 0; e == cudaSuccess && i < pieces; i++)
            e = cudaEventCreateWithFlags(&a->ready[me][i], cudaEventDisableTiming);
        if (e != cudaSuccess)
            fprintf(stderr, "frugl: cannot make the exchange of the gradients: %s\n",
                    cudaGetErrorString(e));
        ok = e == cudaSuccess;
    }
#endif
    if (!ok) {
        frugl_cuda_unshare(m);
        return NULL;
    }
    return a;
}

#endif

#if defined(FRUGL_CUDA_OWN_KERNELS)
#undef FRUGL_CUDA_KERNEL
#define FRUGL_CUDA_KERNEL extern "C" __global__
#endif

#endif
