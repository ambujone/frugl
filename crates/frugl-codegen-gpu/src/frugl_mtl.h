/* frugl Metal host for generated training steps.
 *
 * A generated <model>_metal.m embeds the Metal source of the kernels that
 * run on the GPU and defines <model>_external, which the step in
 * <model>.c calls for each sequence of them. Build with -fobjc-arc
 * -framework Metal -framework Foundation -framework
 * MetalPerformanceShaders, and the macOS 15 SDK or later.
 *
 * The first call compiles the kernels in safe math mode. Kernels receive
 * the arena offsets of their buffers as arguments, so identical kernels
 * share one function and pipeline. The first call on an arena wraps its
 * memory pages in one shared MTLBuffer without copying, which later calls
 * reuse until <model>_release frees it. Each call encodes its kernels in
 * order in one concurrent compute encoder, with a barrier before each
 * kernel that touches memory a kernel since the last barrier writes, or
 * writes memory one of them reads, and waits for them. Kernels between
 * barriers touch no common memory that any of them writes, so they give
 * the same bits in any order. A GEMM of the program's GEMM table runs in
 * Metal Performance Shaders (MPS) on the same buffer: the encoder ends, MPS
 * encodes the GEMM in the command buffer, and the kernels after it get a
 * new encoder. After every FRUGL_MTL_GEMMS such GEMMs the call commits the
 * command buffer and goes on in a new one. It returns when the last
 * command buffer is done. The C kernels between calls then see the
 * results. A failed setup or command buffer sets the step status to
 * FRUGL_ERR_GPU and prints why.
 */
#ifndef FRUGL_MTL_H
#define FRUGL_MTL_H

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#include <os/lock.h>
#include <unistd.h>

/* Threads per threadgroup and per simdgroup. They are fixed, so that a
 * kernel never runs with a different grouping, and so a different order of
 * additions, on another device. */
#define FRUGL_MTL_GROUP 256
#define FRUGL_MTL_SIMD 32

enum { FRUGL_ERR_GPU = 2 };

/* MPS GEMMs per command buffer. Encoding a GEMM with MPS takes the CPU
 * tens of microseconds, so a step with more of them goes to the GPU in
 * parts, and the GPU runs one part while the CPU encodes the next. */
#define FRUGL_MTL_GEMMS 8

/* How the step runs a kernel: Metal function `fn`, or -1 for a kernel
 * that runs in C, with `count` byte offsets of its buffers in the arena
 * from offsets[first] on, in `groups` threadgroups, after a barrier if
 * `wait` is 1. A `fn` below -1 is GEMM -2 - fn of the GEMM table, with the
 * offsets of A, B and C. */
typedef struct {
    int fn;
    int first;
    int count;
    unsigned long groups;
    int wait;
} frugl_mtl_kernel;

/* A GEMM that MPS runs: C = alpha * op(A) * op(B) + beta * C for each of
 * `batch` batches, where op(A) is m by k and op(B) is k by n, and A or B
 * is stored transposed with `ta` or `tb`. ld[j] is the row length in
 * floats of A, B and C, and stride[j] the floats from one batch to the
 * next, 0 for an operand that every batch shares. MPS steps from one batch
 * to the next by the stored rows times the row length, whatever the
 * descriptor's matrixBytes say. So `calls` is 1 if every operand lies that
 * way, and else `batch`, with one call of MPS for each batch. */
typedef struct {
    unsigned long batch, m, n, k;
    int ta, tb;
    float alpha, beta;
    unsigned long ld[3];
    unsigned long stride[3];
    unsigned long calls;
} frugl_mtl_gemm;

/* A generated step: the Metal source of functions f0 to f<fns - 1>, the
 * kernels, the offsets they refer to and the GEMMs that MPS runs. */
typedef struct {
    const char *src;
    int fns;
    const frugl_mtl_kernel *kernels;
    const long *offsets;
    const frugl_mtl_gemm *gemms;
    int ngemms;
} frugl_mtl_program;

typedef struct {
    dispatch_once_t once;
    int status;
    id<MTLCommandQueue> queue;
    NSArray *pipes; /* one per function */
    NSArray *mps; /* one MPSMatrixMultiplication per GEMM of the table */
    os_unfair_lock lock; /* guards bufs */
    NSMutableDictionary *bufs; /* the MTLBuffer of each arena, by address */
    os_unfair_lock mps_lock; /* one thread at a time encodes with mps */
} frugl_mtl;

static int frugl_mtl_fail(const char *what, NSError *err)
{
    fprintf(stderr, "frugl: %s%s%s\n", what, err ? ": " : "",
            err ? err.localizedDescription.UTF8String : "");
    return FRUGL_ERR_GPU;
}

/* Compiles the functions of `p` and makes the MPS kernels of its GEMMs. */
static int frugl_mtl_init(frugl_mtl *m, const frugl_mtl_program *p)
{
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    MTLCompileOptions *opts = [MTLCompileOptions new];
    NSMutableArray *pipes = [NSMutableArray arrayWithCapacity:p->fns];
    NSMutableArray *mps = [NSMutableArray arrayWithCapacity:p->ngemms];
    NSError *err = nil;
    id<MTLLibrary> lib;
    int i;
    if (!dev)
        return frugl_mtl_fail("no Metal device", nil);
    opts.mathMode = MTLMathModeSafe;
    lib = [dev newLibraryWithSource:@(p->src) options:opts error:&err];
    if (!lib)
        return frugl_mtl_fail("compiling the Metal kernels failed", err);
    for (i = 0; i < p->fns; i++) {
        id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithFormat:@"f%d", i]];
        id<MTLComputePipelineState> pipe = [dev newComputePipelineStateWithFunction:fn error:&err];
        if (!pipe)
            return frugl_mtl_fail("creating a Metal pipeline failed", err);
        if (pipe.maxTotalThreadsPerThreadgroup < FRUGL_MTL_GROUP)
            return frugl_mtl_fail("a Metal kernel cannot run 256 threads per group", nil);
        if (pipe.threadExecutionWidth != FRUGL_MTL_SIMD)
            return frugl_mtl_fail("the GPU does not run 32 threads per simdgroup", nil);
        [pipes addObject:pipe];
    }
    if (p->ngemms && !MPSSupportsMTLDevice(dev))
        return frugl_mtl_fail("the GPU does not run Metal Performance Shaders", nil);
    for (i = 0; i < p->ngemms; i++) {
        const frugl_mtl_gemm *g = &p->gemms[i];
        MPSMatrixMultiplication *mm = [[MPSMatrixMultiplication alloc] initWithDevice:dev
                                                                        transposeLeft:g->ta
                                                                       transposeRight:g->tb
                                                                           resultRows:g->m
                                                                        resultColumns:g->n
                                                                      interiorColumns:g->k
                                                                                alpha:g->alpha
                                                                                 beta:g->beta];
        if (!mm)
            return frugl_mtl_fail("creating an MPS matrix multiplication failed", nil);
        mm.batchSize = g->batch / g->calls;
        [mps addObject:mm];
    }
    m->queue = [dev newCommandQueue];
    m->pipes = pipes;
    m->mps = mps;
    return FRUGL_OK;
}

/* The MTLBuffer that holds the memory pages of the arena A of `bytes`
 * bytes, made on the first call for A. Wrapping the pages costs time in
 * proportion to their number, so it is done once per arena. */
static id<MTLBuffer> frugl_mtl_buffer(frugl_mtl *m, uint8_t *A, size_t bytes)
{
    uintptr_t page = (uintptr_t)getpagesize();
    uintptr_t lo = (uintptr_t)A & ~(page - 1);
    uintptr_t hi = ((uintptr_t)A + bytes + page - 1) & ~(page - 1);
    NSNumber *key = @((uintptr_t)A);
    id<MTLBuffer> buf;
    os_unfair_lock_lock(&m->lock);
    if (!m->bufs)
        m->bufs = [NSMutableDictionary new];
    buf = m->bufs[key];
    if (!buf) {
        buf = [m->queue.device newBufferWithBytesNoCopy:(void *)lo
                                                 length:hi - lo
                                                options:MTLResourceStorageModeShared
                                            deallocator:nil];
        if (buf)
            m->bufs[key] = buf;
    }
    os_unfair_lock_unlock(&m->lock);
    return buf;
}

/* Frees the MTLBuffer of the arena A, if a call made one. The caller must
 * call it before it frees or reuses an arena that ran a step, since the
 * buffer holds the arena's pages. */
static void frugl_mtl_release(frugl_mtl *m, uint8_t *A)
{
    os_unfair_lock_lock(&m->lock);
    [m->bufs removeObjectForKey:@((uintptr_t)A)];
    os_unfair_lock_unlock(&m->lock);
}

/* Encodes GEMM `gi` of `p` in `cb`, with A, B and C at the byte offsets
 * o[0], o[1] and o[2] from byte `base` of `buf`. */
static void frugl_mtl_gemm_encode(frugl_mtl *m, const frugl_mtl_program *p, int gi,
                                  id<MTLCommandBuffer> cb, id<MTLBuffer> buf, size_t base,
                                  const long *o)
{
    const frugl_mtl_gemm *g = &p->gemms[gi];
    /* Rows and columns of A, B and C as stored. */
    NSUInteger rows[3] = {g->ta ? g->k : g->m, g->tb ? g->n : g->k, g->m};
    NSUInteger cols[3] = {g->ta ? g->m : g->k, g->tb ? g->k : g->n, g->n};
    NSUInteger batches = g->batch / g->calls, call;
    MPSMatrix *x[3];
    int j;
    os_unfair_lock_lock(&m->mps_lock);
    for (call = 0; call < g->calls; call++) {
        for (j = 0; j < 3; j++) {
            NSUInteger row = g->ld[j] * sizeof(float);
            MPSMatrixDescriptor *d = [MPSMatrixDescriptor matrixDescriptorWithRows:rows[j]
                                                                            columns:cols[j]
                                                                           matrices:batches
                                                                           rowBytes:row
                                                                        matrixBytes:rows[j] * row
                                                                           dataType:MPSDataTypeFloat32];
            NSUInteger at = base + o[j] + call * g->stride[j] * sizeof(float);
            x[j] = [[MPSMatrix alloc] initWithBuffer:buf offset:at descriptor:d];
        }
        [m->mps[gi] encodeToCommandBuffer:cb leftMatrix:x[0] rightMatrix:x[1] resultMatrix:x[2]];
    }
    os_unfair_lock_unlock(&m->mps_lock);
}

/* Runs kernels first to end - 1 of `p` on the arena A of `bytes` bytes. */
static void frugl_mtl_run(frugl_mtl *m, const frugl_mtl_program *p, uint8_t *A, size_t bytes,
                          int first, int end)
{
    @autoreleasepool {
        id<MTLBuffer> buf;
        id<MTLCommandBuffer> cb;
        id<MTLComputeCommandEncoder> enc = nil;
        NSMutableArray *sent = [NSMutableArray array];
        size_t base;
        int i, last = -1, gemms = 0;
        dispatch_once(&m->once, ^{
          m->status = frugl_mtl_init(m, p);
        });
        if (m->status != FRUGL_OK) {
            *(int *)A = m->status;
            return;
        }
        buf = frugl_mtl_buffer(m, A, bytes);
        if (!buf) {
            *(int *)A = frugl_mtl_fail("cannot share the arena with the GPU", nil);
            return;
        }
        base = (uintptr_t)A - (uintptr_t)buf.contents;
        cb = [m->queue commandBuffer];
        for (i = first; i < end; i++) {
            const frugl_mtl_kernel *k = &p->kernels[i];
            if (k->fn < -1) {
                /* Encoders and command buffers run in order, so the GEMM
                 * sees the results of the kernels before it, and the
                 * kernels after it see its C. */
                [enc endEncoding];
                enc = nil;
                if (gemms == FRUGL_MTL_GEMMS) {
                    [cb commit];
                    [sent addObject:cb];
                    cb = [m->queue commandBuffer];
                    gemms = 0;
                }
                frugl_mtl_gemm_encode(m, p, -2 - k->fn, cb, buf, base, p->offsets + k->first);
                gemms++;
                continue;
            }
            if (!enc) {
                enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                [enc setBuffer:buf offset:base atIndex:0];
                last = -1;
            } else if (k->wait) {
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
            if (k->fn != last)
                [enc setComputePipelineState:m->pipes[k->fn]];
            last = k->fn;
            [enc setBytes:p->offsets + k->first length:k->count * sizeof(long) atIndex:1];
            [enc dispatchThreadgroups:MTLSizeMake(k->groups, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(FRUGL_MTL_GROUP, 1, 1)];
        }
        [enc endEncoding];
        [cb commit];
        [sent addObject:cb];
        [cb waitUntilCompleted];
        for (cb in sent)
            if (cb.status != MTLCommandBufferStatusCompleted) {
                *(int *)A = frugl_mtl_fail("a Metal command buffer failed", cb.error);
                break;
            }
    }
}

#endif
