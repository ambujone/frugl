/* frugl CUDA host for generated training steps.
 *
 * A generated <model>.cu holds the kernels and the API of <model>.h. It
 * builds in three ways:
 *
 *   nvcc -shared -Xcompiler -fPIC --fmad=false <model>.cu -lcublas
 *       The kernels run on the GPU and the GEMMs in cuBLAS.
 *   nvcc -fatbin -DFRUGL_CUDA_KERNELS --fmad=false <model>.cu
 *   nvcc -x c++ -c -DFRUGL_CUDA_HOST=<name> <model>.cu
 *       The same in two halves that compile next to each other, where the
 *       command above takes one after the other. The first gives the
 *       kernels. The second gives the host code, which loads them from the
 *       bytes at the symbol <name> with the NVIDIA driver.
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
 *
 * A model whose step takes nothing from the host and only launches kernels
 * also has <model>_queue and <model>_finish, for a caller that queues a
 * step before the one before it is done (see frugl_cuda_queue).
 */
#ifndef FRUGL_CUDA_H
#define FRUGL_CUDA_H

#if defined(FRUGL_CUDA_EMULATE)
#define FRUGL_FN static inline
#else
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#if defined(FRUGL_CUDA_HOST)
#include <dlfcn.h>
#endif
#define FRUGL_FN __host__ __device__ static inline
#endif

/* The thread pool is for kernels that run on the CPU. */
#define FRUGL_NO_THREADS
#include "frugl_rt.h"

/* A failed call, and a value too large for a matmul in f16. */
enum { FRUGL_ERR_GPU = 2, FRUGL_ERR_F16 = 3 };

/* Threads per block of the kernels that run one thread per element or per
 * outer iteration. */
#define FRUGL_CUDA_BLOCK 256

/* The most values of B that a GEMM widens at a time, unless one row of B
 * has more: 16 MiB in f32 and 8 MiB in f16. */
#define FRUGL_CUDA_WIDE (1 << 22)

/* The most steps that are queued at once, and the most i32 states of one
 * element that a queued step reports to the host. */
#define FRUGL_CUDA_AHEAD 8
#define FRUGL_CUDA_REPORT 7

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
#define FRUGL_SHARED static
#define FRUGL_PHASE(n) if (frugl_cuda_phase == (n))
#define FRUGL_SYNC
#define FRUGL_UNROLL_ALL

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

/* The kernels are in the other half. Here they only give the types of
 * their arguments, so what they call needs to compile and never runs. */
#define FRUGL_CUDA_KERNEL static inline
#define FRUGL_SHARED static
#define FRUGL_SYNC
#define FRUGL_UNROLL_ALL
static dim3 blockIdx, threadIdx, blockDim, gridDim;
static inline void atomicMax(unsigned *p, unsigned v)
{
    *p = v > *p ? v : *p;
}

#define FRUGL_LAUNCH(m, f, grid, block, phases, args)                                        \
    do {                                                                                     \
        static void *k_;                                                                     \
        if (k_ || frugl_cuda_kernel(m, #f, &k_))                                             \
            frugl_cuda_launch(m, k_, (decltype(&f))0, grid, block, FRUGL_ARGS args);         \
    } while (0)

#else

#if defined(FRUGL_CUDA_KERNELS)
#define FRUGL_CUDA_KERNEL extern "C" __global__
#else
#define FRUGL_CUDA_KERNEL __global__ static
#endif
#define FRUGL_SHARED __shared__
#define FRUGL_SYNC __syncthreads()
/* Unrolls the loop after it, so that its arrays can be registers. */
#define FRUGL_UNROLL_ALL _Pragma("unroll")
#define FRUGL_LAUNCH(m, f, grid, block, phases, args)                                        \
    frugl_cuda_launch(m, NULL, f, grid, block, FRUGL_ARGS args)

#endif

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

/* The f16 value with the bits h in f32, as frugl_f16_load gives it, which
 * a GPU has an instruction for. */
FRUGL_FN float frugl_cuda_f16(uint16_t h)
{
#if defined(FRUGL_CUDA_EMULATE)
    return frugl_f16_load(h);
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
#if defined(FRUGL_CUDA_EMULATE)
    return frugl_f16_store(x);
#else
    __half v = __float2half_rn(x);
    uint16_t h;
    memcpy(&h, &v, sizeof h);
    return h;
#endif
}

/* The bits of x in f16. A finite x that f16 rounds to infinity, one of
 * 65520 or more, sets *status. */
FRUGL_FN uint16_t frugl_cuda_fit_f16(int *status, float x)
{
    uint32_t size = frugl_bits(x) & 0x7fffffffu;
    if (size >= 0x477FF000u && size < 0x7F800000u)
        *status = FRUGL_ERR_F16;
    return frugl_cuda_to_f16(x);
}

/* Attention (see attention.rs). Its kernels keep tiles of matrices in
 * shared memory, with a multiple of 4 rows and of 4 columns. Thread t of a
 * block has the rows 4 * g to 4 * g + 3 of a tile of queries, and as lane l
 * of the `lanes` threads that share these rows, the keys or columns 4 * l to
 * 4 * l + 3, those `lanes` * 4 further on and so on: `groups` times 4. All
 * sizes are constants of a kernel, so its loops over them unroll. */

/* A register of a kernel with waits, which the emulation keeps in memory so
 * that it outlives a phase. The remainder shows the C compiler that the
 * thread is within the array, or GCC warns that it may not be. */
#if defined(FRUGL_CUDA_EMULATE)
#define FRUGL_KEEP(type, name, n)                                                            \
    static type name##_kept[FRUGL_CUDA_BLOCK][n];                                            \
    type *name = name##_kept[threadIdx.x % FRUGL_CUDA_BLOCK]
#define FRUGL_WHOLE
#else
#define FRUGL_KEEP(type, name, n) type name[n]
#define FRUGL_WHOLE _Pragma("unroll")
#endif

/* Element i of p, which holds f16 if `half` is set and else f32. */
FRUGL_FN float frugl_cuda_get(const void *p, int half, long i)
{
    return half ? frugl_cuda_f16(((const uint16_t *)p)[i]) : ((const float *)p)[i];
}

FRUGL_FN void frugl_cuda_put(void *p, int half, long i, float v)
{
    if (half) {
#if defined(FRUGL_CUDA_EMULATE)
        ((uint16_t *)p)[i] = frugl_f16_store(v);
#else
        ((__half *)p)[i] = __float2half_rn(v);
#endif
    } else
        ((float *)p)[i] = v;
}

FRUGL_FN void frugl_axpy4(frugl_f4 *y, float a, frugl_f4 x)
{
    y->x = fmaf(a, x.x, y->x);
    y->y = fmaf(a, x.y, y->y);
    y->z = fmaf(a, x.z, y->z);
    y->w = fmaf(a, x.w, y->w);
}

/* Where the columns 4 * e to 4 * e + 3 of row r of a tile are, in 4s of
 * floats. Shared memory has 32 banks that each give one float at a time.
 * Threads that read the same columns of rows 4 apart find them next to each
 * other, and for those that read columns next to each other in one row every
 * step also moves on by one, so neither wait for a bank. */
FRUGL_FN int frugl_tile_at(int rows, int w, int r, int e)
{
    return (r % 4 * (w / 4) + e) * (rows / 4) + (r / 4 + e) % (rows / 4);
}

/* Thread t of n copies its part of `rows` rows of p, `ld` elements apart,
 * from row `first` on, to the tile `to`. Elements past the `m` rows and `d`
 * columns of p are zeros. A thread starts 16 loads before it waits for the
 * first. Rows of f32 that start on 16 bytes and have whole 4s of columns
 * come in 4 at a time, so a tile takes a quarter of the waits. */
FRUGL_FN void frugl_tile(frugl_f4 *to, int rows, int w, const void *p, int half, int first, long ld,
                         int m, int d, int t, int n)
{
    int i, j;
    if (!half && ld % 4 == 0 && d % 4 == 0 && (uintptr_t)p % 16 == 0) {
        for (i = t; i < rows * w / 4; i += 16 * n) {
            frugl_f4 x[16];
            FRUGL_WHOLE for (j = 0; j < 16; j++) {
                int u = i + j * n, r = first + u / (w / 4), c = 4 * (u % (w / 4));
                if (u < rows * w / 4 && r < m && c < d)
                    x[j] = frugl_load_f4((const float *)p + (long)r * ld + c);
                else
                    x[j].x = x[j].y = x[j].z = x[j].w = 0.0f;
            }
            FRUGL_WHOLE for (j = 0; j < 16; j++) {
                int u = i + j * n;
                if (u < rows * w / 4)
                    to[frugl_tile_at(rows, w, u / (w / 4), u % (w / 4))] = x[j];
            }
        }
        return;
    }
    for (i = t; i < rows * w; i += 16 * n) {
        float x[16];
        FRUGL_WHOLE for (j = 0; j < 16; j++) {
            int u = i + j * n, r = first + u / w, c = u % w;
            x[j] = u < rows * w && r < m && c < d ? frugl_cuda_get(p, half, (long)r * ld + c) : 0.0f;
        }
        FRUGL_WHOLE for (j = 0; j < 16; j++) {
            int u = i + j * n, c = u % w;
            if (u < rows * w)
                ((float *)&to[frugl_tile_at(rows, w, u / w, c / 4)])[c % 4] = x[j];
        }
    }
}

/* x = A B^T for the rows of A and the rows of B that the thread has, 16
 * values for each group of 4 rows of B. Those of a group after row `last` of
 * B are zeros. */
FRUGL_FN void frugl_tile_scores(float *x, const frugl_f4 *a, const frugl_f4 *b, int rows, int keys,
                                int w, int last, int g, int l, int lanes, int groups)
{
    int e, i, j, n;
    FRUGL_WHOLE for (i = 0; i < groups * 16; i++)
        x[i] = 0.0f;
    for (e = 0; e < w / 4; e++) {
        frugl_f4 p[4], q[4];
        FRUGL_WHOLE for (i = 0; i < 4; i++)
            p[i] = a[frugl_tile_at(rows, w, 4 * g + i, e)];
        FRUGL_WHOLE for (n = 0; n < groups; n++) {
            if ((l + n * lanes) * 4 > last)
                continue;
            FRUGL_WHOLE for (i = 0; i < 4; i++)
                q[i] = b[frugl_tile_at(keys, w, 4 * (l + n * lanes) + i, e)];
            FRUGL_WHOLE for (i = 0; i < 4; i++)
                FRUGL_WHOLE for (j = 0; j < 4; j++) {
                    float *s = &x[n * 16 + i * 4 + j];
                    *s = fmaf(p[i].x, q[j].x, *s);
                    *s = fmaf(p[i].y, q[j].y, *s);
                    *s = fmaf(p[i].z, q[j].z, *s);
                    *s = fmaf(p[i].w, q[j].w, *s);
                }
        }
    }
}

/* Stores the thread's values x of a tile of `keys` columns in it. */
FRUGL_FN void frugl_tile_store(frugl_f4 *c, const float *x, int rows, int keys, int g, int l,
                               int lanes, int groups)
{
    int i, n;
    FRUGL_WHOLE for (n = 0; n < groups; n++)
        if ((l + n * lanes) * 4 < keys)
            FRUGL_WHOLE for (i = 0; i < 4; i++) {
                const float *y = &x[n * 16 + i * 4];
                frugl_f4 v;
                v.x = y[0], v.y = y[1], v.z = y[2], v.w = y[3];
                c[frugl_tile_at(rows, keys, 4 * g + i, l + n * lanes)] = v;
            }
}

/* o += C B for the rows of C and the columns of B that the thread has. The
 * rows of C are zeros after column `last`. */
FRUGL_FN void frugl_tile_rows(frugl_f4 *o, const frugl_f4 *c, const frugl_f4 *b, int rows, int keys,
                              int last, int w, int g, int l, int lanes, int groups)
{
    int i, j, n;
    for (j = 0; 4 * j <= last; j++) {
        frugl_f4 p[4], q[4];
        FRUGL_WHOLE for (i = 0; i < 4; i++)
            p[i] = c[frugl_tile_at(rows, keys, 4 * g + i, j)];
        FRUGL_WHOLE for (n = 0; n < groups; n++) {
            if ((l + n * lanes) * 4 >= w)
                continue;
            FRUGL_WHOLE for (i = 0; i < 4; i++)
                q[i] = b[frugl_tile_at(keys, w, 4 * j + i, l + n * lanes)];
            FRUGL_WHOLE for (i = 0; i < 4; i++) {
                frugl_axpy4(&o[n * 4 + i], p[i].x, q[0]);
                frugl_axpy4(&o[n * 4 + i], p[i].y, q[1]);
                frugl_axpy4(&o[n * 4 + i], p[i].z, q[2]);
                frugl_axpy4(&o[n * 4 + i], p[i].w, q[3]);
            }
        }
    }
}

/* For each of the `count` queries from `first` on, the largest score and one
 * over the sum of its row, which the attention left in `norms`, and the sum
 * of the products of its result y and that result's gradient dy, which is
 * what the gradient of the softmax subtracts from the row. Thread t of n
 * fills three floats of `to` for every n-th query. Those past the `m`
 * queries are zeros. Every block adds up a query's products in one order, so
 * blocks that need the same query get the same bits. */
FRUGL_FN void frugl_attention_rows(float *to, const void *y, int y_half, long ys, const void *dy,
                                   int dy_half, long dys, const float *norms, int first,
                                   int count, int m, int e, int t, int n)
{
    int c, k;
    for (c = t; c < count; c += n) {
        const int i = first + c;
        float x = 0.0f;
        if (i < m)
            for (k = 0; k < e; k++)
                x = fmaf(frugl_cuda_get(dy, dy_half, (long)i * dys + k),
                         frugl_cuda_get(y, y_half, (long)i * ys + k), x);
        to[3 * c] = i < m ? norms[2 * i] : 0.0f;
        to[3 * c + 1] = i < m ? norms[2 * i + 1] : 0.0f;
        to[3 * c + 2] = x;
    }
}

/* Stores the rows that the thread has of o, which frugl_tile_rows added up
 * for rows `first` on of p, `ld` elements apart. p has `m` rows of `d`
 * elements. */
FRUGL_FN void frugl_attention_put(void *p, int half, long ld, const frugl_f4 *o, int first, int m,
                                  int d, int g, int l, int lanes, int groups)
{
    int r, n;
    FRUGL_WHOLE for (r = 0; r < 4; r++) {
        const int i = first + 4 * g + r;
        if (i < m)
            FRUGL_WHOLE for (n = 0; n < groups * 4; n++) {
                const int c = 4 * (l + n / 4 * lanes) + n % 4;
                if (c < d)
                    frugl_cuda_put(p, half, (long)i * ld + c,
                                   ((const float *)&o[n / 4 * 4 + r])[n % 4]);
            }
    }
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
    /* Whether a step has to make its f16 copies of params again: since the
     * last one a tensor was uploaded, a step failed or a step stored a param
     * that is too large for its copy, which the second int of the arena
     * says. */
    int changed;
    /* Memory outside the arena that GEMMs widen a bf16, f16, q8 or q4 B
     * into and store A in f16 in, of wide_floats f32 values. */
    float *wide;
    size_t wide_floats;
    /* The steps that are queued, oldest first from `first`, and what each
     * reports once it is done: its status and its i32 states of one
     * element, one row of `reports` for each. */
    int first, queued;
    int32_t (*reports)[FRUGL_CUDA_REPORT + 1];
#if !defined(FRUGL_CUDA_EMULATE)
    int32_t *report;                    /* the row of the last step, on the device */
    cudaEvent_t done[FRUGL_CUDA_AHEAD]; /* reached when a step's row is copied */
#endif
} frugl_cuda_model;

#define FRUGL_CUDA_SLOT(H) (*(frugl_cuda_model **)((uint8_t *)(H) + 8))

static inline int frugl_cuda_fail(frugl_cuda_model *m, const char *what, const char *why)
{
    if (m->err == FRUGL_OK)
        fprintf(stderr, "frugl: %s: %s\n", what, why);
    m->err = FRUGL_ERR_GPU;
    return FRUGL_ERR_GPU;
}

#if defined(FRUGL_CUDA_HOST)

extern "C" const unsigned char FRUGL_CUDA_HOST[] __attribute__((visibility("hidden")));

/* The kernels of this file on the GPU and the functions of the NVIDIA
 * driver that load and start them. cuda.h declares these, but a toolkit can
 * come without it. Each returns 0, or an error as the runtime numbers it. */
static struct frugl_cuda_module {
    void *kernels;
    int (*load)(void **module, const void *bytes);
    int (*unload)(void *module);
    int (*find)(void **kernel, void *module, const char *name);
    int (*launch)(void *kernel, unsigned gx, unsigned gy, unsigned gz, unsigned bx, unsigned by,
                  unsigned bz, unsigned shared, void *stream, void **args, void **extra);

    ~frugl_cuda_module()
    {
        if (kernels)
            unload(kernels);
    }
} frugl_cuda_gpu;

/* Sets *k to the kernel `name`. Returns 0 after a failure. */
static int frugl_cuda_kernel(frugl_cuda_model *m, const char *name, void **k)
{
    struct frugl_cuda_module *g = &frugl_cuda_gpu;
    int e = 0;
    if (m->err != FRUGL_OK)
        return 0;
    if (!g->kernels) {
        void *so = dlopen("libcuda.so.1", RTLD_NOW);
        if (so) {
            *(void **)&g->load = dlsym(so, "cuModuleLoadData");
            *(void **)&g->unload = dlsym(so, "cuModuleUnload");
            *(void **)&g->find = dlsym(so, "cuModuleGetFunction");
            *(void **)&g->launch = dlsym(so, "cuLaunchKernel");
        }
        if (!g->load || !g->unload || !g->find || !g->launch) {
            frugl_cuda_fail(m, "cannot load the kernels", "the NVIDIA driver is too old");
            return 0;
        }
        e = g->load(&g->kernels, FRUGL_CUDA_HOST);
    }
    if (e == 0)
        e = g->find(k, g->kernels, name);
    if (e != 0)
        frugl_cuda_fail(m, "cannot load a kernel", cudaGetErrorString((cudaError_t)e));
    return e == 0;
}

#endif

#if !defined(FRUGL_CUDA_EMULATE)
template <typename T> struct frugl_cuda_arg {
    typedef T type;
};

/* Launches the kernel f, which is k to the driver if the host code compiles
 * on its own. After a failure the step launches nothing more. A step has
 * hundreds of launches, and gcc takes seconds to compile them if each is
 * written out as f<<<grid, block>>>(args). The kernels of a step with
 * equally many arguments share one instance of this function. */
template <typename... T>
__attribute__((noinline)) static void
frugl_cuda_launch(frugl_cuda_model *m, void *k, void (*f)(T...), unsigned grid, unsigned block,
                  typename frugl_cuda_arg<T>::type... args)
{
    void *at[] = {(void *)&args...};
    if (m->err != FRUGL_OK)
        return;
#if defined(FRUGL_CUDA_HOST)
    int e = frugl_cuda_gpu.launch(k, grid, 1, 1, block, 1, 1, 0, NULL, at, NULL);
    (void)f;
    if (e != 0)
        frugl_cuda_fail(m, "a kernel failed", cudaGetErrorString((cudaError_t)e));
#else
    (void)k;
    cudaLaunchKernel(f, dim3(grid), dim3(block), at, 0, NULL);
#endif
}
#endif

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
 * and an A in f16 in, or NULL after a failure. `wide_bytes` in lib.rs
 * says how large the GEMMs of a model make it, so the GEMMs that call
 * this and it change together. */
static inline float *frugl_cuda_wide(frugl_cuda_model *m, size_t floats)
{
    if (m->err != FRUGL_OK)
        return NULL;
    if (floats > m->wide_floats) {
        void *w = NULL;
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
    return m->wide;
}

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

/* Element i of a B in bf16 (q = 0), q8 (q = 1), q4 (q = 2) or f32 (q = 3)
 * whose codes, or values, start at b and whose scales start at s. */
FRUGL_FN float frugl_cuda_narrow_at(int q, const uint8_t *b, const uint16_t *s, long i)
{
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
#if defined(FRUGL_CUDA_EMULATE)
    *most = top > *most ? top : *most;
#else
    atomicMax(most, top);
#endif
}

/* Stores the A that f->top is of in f16 at h, its rows next to each other,
 * and the factors that go with it and with B. */
FRUGL_CUDA_KERNEL void frugl_cuda_half_k(const float *a, long ld, unsigned rows, unsigned cols,
                                         float alpha, float beta, frugl_cuda_factors *f,
                                         uint16_t *h)
{
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    int up = frugl_cuda_up(f->top, 100);
    if (i == 0) {
        int up_b = frugl_cuda_up(f->top_b, FRUGL_CUDA_UP_B);
        f->alpha = alpha * frugl_cuda_pow2(-up) * frugl_cuda_pow2(-up_b);
        f->beta = beta;
        f->one = 1.0f;
    }
    if (i < rows * cols)
        h[i] = frugl_cuda_to_f16(a[frugl_cuda_at(i, cols, ld)] * frugl_cuda_pow2(up));
}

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
                                   unsigned cols, float alpha, float beta, frugl_cuda_factors *f,
                                   uint16_t *h)
{
    frugl_cuda_top(m, a, ld, rows, cols, &f->top);
    FRUGL_LAUNCH(m, frugl_cuda_half_k, (rows * cols + 255) / 256, 256, 1,
                 (a, ld, rows, cols, alpha, beta, f, h));
    frugl_cuda_check(m);
}

/* frugl_cuda_sgemm with A and B in f16, sums in f32, and alpha and beta in
 * device memory. */
#if defined(FRUGL_CUDA_EMULATE)
static inline void frugl_cuda_hgemm(frugl_cuda_model *m, int ta, int tb, int mm, int n, int k,
                                    const float *alpha, const uint16_t *a, int lda,
                                    const uint16_t *b, int ldb, const float *beta, float *c,
                                    int ldc)
{
    /* f32 holds every f16 value, so a GEMM in f32 sums the same products. */
    size_t na = (size_t)((ta ? k : mm) - 1) * (size_t)lda + (size_t)(ta ? mm : k);
    size_t nb = (size_t)((tb ? n : k) - 1) * (size_t)ldb + (size_t)(tb ? k : n), i;
    float *w = m->err == FRUGL_OK ? (float *)malloc((na + nb) * sizeof(float)) : NULL;
    if (!w) {
        frugl_cuda_fail(m, "cannot widen a matrix", "out of memory");
        return;
    }
    for (i = 0; i < na; i++)
        w[i] = frugl_cuda_f16(a[i]);
    for (i = 0; i < nb; i++)
        w[na + i] = frugl_cuda_f16(b[i]);
    frugl_sgemm(ta, tb, mm, n, k, *alpha, w, lda, w + na, ldb, *beta, c, ldc);
    free(w);
}
#else
static inline void frugl_cuda_hgemm(frugl_cuda_model *m, int ta, int tb, int mm, int n, int k,
                                    const float *alpha, const uint16_t *a, int lda,
                                    const uint16_t *b, int ldb, const float *beta, float *c,
                                    int ldc)
{
    cublasStatus_t s;
    if (!frugl_cuda_blas(m))
        return;
    s = cublasSetPointerMode(frugl_cublas, CUBLAS_POINTER_MODE_DEVICE);
    if (s == CUBLAS_STATUS_SUCCESS)
        s = cublasGemmEx(frugl_cublas, tb ? CUBLAS_OP_T : CUBLAS_OP_N,
                         ta ? CUBLAS_OP_T : CUBLAS_OP_N, n, mm, k, alpha, b, CUDA_R_16F, ldb, a,
                         CUDA_R_16F, lda, beta, c, CUDA_R_32F, ldc, CUBLAS_COMPUTE_32F,
                         CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    if (s != CUBLAS_STATUS_SUCCESS)
        frugl_cuda_fail(m, "a cuBLAS GEMM in f16 failed", cublasGetStatusString(s));
    cublasSetPointerMode(frugl_cublas, CUBLAS_POINTER_MODE_HOST);
}
#endif

/* frugl_cuda_gemm with B in bf16 (q = 0), q8 (q = 1), q4 (q = 2) or, to
 * round it to f16, f32 (q = 3), for a GEMM that no GEMV kernel takes: a C
 * of many rows, or a q8 or q4 B as stored. B's first element is at byte
 * offset b, as its value or its code, and the scale of its block at byte
 * offset s. cuBLAS has no GEMM of an f32 A and a narrow B, so B is
 * widened a slice at a time, of at most FRUGL_CUDA_WIDE values or one row,
 * into memory outside the arena, and cuBLAS multiplies each slice: the
 * columns of C that a slice of a transposed B gives, or the part of the
 * sums over k of a slice of B as stored. A batch stride of B is in values.
 *
 * B is widened to f32, or with `half` to f16 and A rounded to f16. The sums
 * stay in f32, and the tensor cores of a GPU compute them several times as
 * fast as a GEMM in f32. The 11 bits of f16 hold a bf16 value and a q4 code
 * times its scale but not a value of A, so each product is off by up to
 * 2^-12 of its size. A q8 code times its scale needs up to 15 bits and is
 * rounded too, which doubles that. With `half` 1 B keeps its scale: weights
 * of 65520 or more would overflow, which stops the step for an f32 B, and
 * those below 2^-14 keep fewer bits. With 2 an f32 B is scaled as A is, so
 * that neither overflows. */
static inline void frugl_cuda_gemm_narrow(frugl_cuda_model *m, int half, int q, int ta, int tb,
                                          long batch, int mm, int n, int k, float alpha, size_t a,
                                          int lda, long sa, size_t b, size_t s, int ldb, long sb,
                                          float beta, size_t c, int ldc, long sc)
{
    const float *pa = (const float *)(m->dev + a);
    const uint8_t *pb = m->dev + b;
    const uint16_t *ps = (const uint16_t *)(m->dev + s);
    float *pc = (float *)(m->dev + c);
    long p;
    /* Rows of B as stored and their length, and those of A. */
    int rows = tb ? n : k, cols = tb ? k : n, arows = ta ? k : mm, acols = ta ? mm : k;
    int step = FRUGL_CUDA_WIDE / cols > 0 ? FRUGL_CUDA_WIDE / cols : 1, r;
    size_t slice = (size_t)(step < rows ? step : rows) * (size_t)cols;
    /* In f16, a slice of B comes first, then A and its factors. */
    size_t bf = (slice + 7) / 8 * 4, af = ((size_t)arows * (size_t)acols + 7) / 8 * 4;
    float *w = frugl_cuda_wide(m, half ? bf + af + sizeof(frugl_cuda_factors) / 4 : slice);
    uint16_t *ha;
    frugl_cuda_factors *f;
    if (!w)
        return;
    ha = (uint16_t *)(w + bf);
    f = (frugl_cuda_factors *)(w + bf + af);
    for (p = 0; p < batch; p++) {
        if (half) {
            frugl_cuda_clear(m, f, sizeof *f);
            if (half == 2)
                frugl_cuda_top(m, (const float *)pb + p * sb, ldb, (unsigned)rows, (unsigned)cols,
                               &f->top_b);
            frugl_cuda_half(m, pa + p * sa, lda, (unsigned)arows, (unsigned)acols, alpha, beta, f,
                            ha);
        }
        for (r = 0; r < rows; r += step) {
            int nr = rows - r < step ? rows - r : step;
            unsigned threads = (unsigned)nr * (unsigned)cols;
            /* The rows of op(A) that a slice of B as stored multiplies, and
             * the columns of C that one of a transposed B gives. */
            long ra = tb ? 0 : r, rc = tb ? r : 0;
            int nn = tb ? nr : n, nk = tb ? k : nr;
            FRUGL_LAUNCH(m, frugl_cuda_widen_k, (threads + 255) / 256, 256, 1,
                         (half, q, pb, ps, p * sb + (long)r * ldb, ldb, w, nr, cols, f,
                          (int *)m->dev));
            frugl_cuda_check(m);
            if (half) {
                const uint16_t *hr = ha + (ta ? ra * acols : ra), *hb = (const uint16_t *)w;
                frugl_cuda_hgemm(m, ta, tb, mm, nn, nk, &f->alpha, hr, acols, hb, cols,
                                 ra ? &f->one : &f->beta, pc + p * sc + rc, ldc);
            } else
                frugl_cuda_sgemm(m, ta, tb, mm, nn, nk, alpha, pa + p * sa + (ta ? ra * lda : ra),
                                 lda, w, cols, ra ? 1.0f : beta, pc + p * sc + rc, ldc);
        }
    }
}

/* frugl_cuda_gemm_f16 for a B that holds weights, on the tensor cores of
 * the GPU: cuBLAS reads B where it lies, so nothing is widened. A is
 * rounded to f16 as frugl_cuda_gemm_narrow rounds it, and the sums stay in
 * f32. */
static inline void frugl_cuda_gemm_half(frugl_cuda_model *m, int ta, int tb, long batch, int mm,
                                        int n, int k, float alpha, size_t a, int lda, long sa,
                                        size_t b, int ldb, long sb, float beta, size_t c, int ldc,
                                        long sc)
{
    const float *pa = (const float *)(m->dev + a);
    const uint16_t *pb = (const uint16_t *)(m->dev + b);
    float *pc = (float *)(m->dev + c);
    int arows = ta ? k : mm, acols = ta ? mm : k;
    size_t af = ((size_t)arows * (size_t)acols + 7) / 8 * 4;
    float *w = frugl_cuda_wide(m, af + sizeof(frugl_cuda_factors) / 4);
    uint16_t *ha = (uint16_t *)w;
    frugl_cuda_factors *f;
    long p;
    if (!w)
        return;
    f = (frugl_cuda_factors *)(w + af);
    for (p = 0; p < batch; p++) {
        frugl_cuda_clear(m, f, sizeof *f);
        frugl_cuda_half(m, pa + p * sa, lda, (unsigned)arows, (unsigned)acols, alpha, beta, f, ha);
        frugl_cuda_hgemm(m, ta, tb, mm, n, k, &f->alpha, ha, acols, pb + p * sb, ldb, &f->beta,
                         pc + p * sc, ldc);
    }
}

/* A GEMM of two f16 operands that kernels of the step stored, with f32
 * sums. Byte offset f of the arena holds alpha and beta, where alpha makes
 * up for the scales that the operands were stored times. */
static inline void frugl_cuda_gemm_halves(frugl_cuda_model *m, int ta, int tb, int mm, int n, int k,
                                          size_t f, size_t a, int lda, size_t b, int ldb, size_t c,
                                          int ldc)
{
    const float *factors = (const float *)(m->dev + f);
    frugl_cuda_hgemm(m, ta, tb, mm, n, k, factors, (const uint16_t *)(m->dev + a), lda,
                     (const uint16_t *)(m->dev + b), ldb, factors + 1, (float *)(m->dev + c), ldc);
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
    int i, zero[2] = {FRUGL_OK, FRUGL_OK};
    if (!m)
        return NULL;
    frugl_cuda_upload(m, 0, zero, sizeof zero);
    for (i = 0; i < m->written.len; i++) {
        frugl_cuda_range r = m->written.at[i];
        m->changed = 1;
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
                m->changed = 1;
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
    int status = frugl_cuda_status(m);
    if (status == FRUGL_OK && loss)
        frugl_cuda_download(m, &v, loss, sizeof v);
    if (m->err != FRUGL_OK)
        status = m->err;
    if (status != FRUGL_OK)
        m->changed = 1;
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

/* Queued steps, for a caller that generates text and must not keep the GPU
 * waiting between tokens. <model>_queue starts a step and returns, and
 * <model>_finish waits for the oldest step queued. The i32 states of one
 * element are how the host and such a model talk: the caller sets them in
 * the host arena before the first step of a run, such as the token and the
 * position it starts from, and finds them there after <model>_finish as
 * that step left them, though later steps may have run. With a step
 * queued, the caller must not write to the arena or call anything else on
 * it. */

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
                                                 const frugl_tensor_info *info,
                                                 const size_t *set, int n)
{
    frugl_cuda_model *m = FRUGL_CUDA_SLOT(H);
    int i;
    if (m && m->queued > 0)
        return m->err == FRUGL_OK && m->queued < FRUGL_CUDA_AHEAD ? m : NULL;
    m = frugl_cuda_begin(H, bytes, count, offset, info);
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
#endif
    frugl_cuda_free(m->dev);
    frugl_cuda_free((uint8_t *)m->wide);
    free(m->on_dev.at);
    free(m->written.at);
    free(m);
    FRUGL_CUDA_SLOT(H) = NULL;
}

#endif
