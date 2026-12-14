/* frugl Metal host for generated training steps.
 *
 * A generated <model>_metal.m embeds the Metal source of the kernels that
 * run on the GPU and defines <model>_external, which the step in
 * <model>.c calls for each sequence of them. Build with -fobjc-arc
 * -framework Metal -framework Foundation -framework
 * MetalPerformanceShaders and the macOS 15 SDK or later.
 *
 * The first call compiles the kernels in safe math mode. On macOS 26 or
 * later, if a kernel has a body for FRUGL_MTL_TENSOR, it compiles them as
 * Metal 4 with that macro, and without it if that fails or the GPU cannot
 * build a pipeline of them. Kernels receive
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
 * encodes the GEMM in the command buffer and the kernels after it get a
 * new encoder. After every FRUGL_MTL_GEMMS such GEMMs the call commits the
 * command buffer and goes on in a new one. It returns when the last
 * command buffer is done. The C kernels between calls then see the
 * results. While the GPU runs a call's kernels, the call encodes them again
 * in a new command buffer, which the next call with the same kernels on the
 * same arena commits as it is, so a step that runs again, such as each
 * token of text generation, does not wait for its kernels to be encoded.
 * Calls with MPS GEMMs do not, since encoding them may commit. A failed
 * setup or command buffer sets the step status to FRUGL_ERR_GPU and prints
 * why.
 *
 * A step that is one such call and reads nothing from the host can also
 * run ahead: <model>_queue commits it and returns, and <model>_finish
 * waits for the oldest one queued (see frugl_mtl_begin).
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

/* Threads per threadgroup of a kernel compiled with FRUGL_MTL_TENSOR, whose
 * tiles multiply with matmul2d of Metal Performance Primitives. */
#define FRUGL_MTL_TENSOR_GROUP 128

enum { FRUGL_ERR_GPU = 2 };

/* MPS GEMMs per command buffer. Encoding a GEMM with MPS takes the CPU
 * tens of microseconds, so a step with more of them goes to the GPU in
 * parts and the GPU runs one part while the CPU encodes the next. */
#define FRUGL_MTL_GEMMS 8

/* Most command buffers kept encoded for later calls, each for a range of
 * kernels on an arena. Each counts against the command queue's limit. */
#define FRUGL_MTL_NEXT 8

/* How the step runs a kernel: Metal function `fn`, or -1 for a kernel
 * that runs in C, with `count` byte offsets of its buffers in the arena
 * from offsets[first] on, in `groups` threadgroups, after a barrier if
 * `wait` is 1. A `fn` below -1 is GEMM -2 - fn of the GEMM table, with the
 * offsets of A, B and C. With `tensor`, the function has a second body
 * that the Metal compiler takes if FRUGL_MTL_TENSOR is defined, which runs
 * FRUGL_MTL_TENSOR_GROUP threads per threadgroup. */
typedef struct {
    int fn;
    int first;
    int count;
    unsigned long groups;
    int wait;
    int tensor;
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
    int nkernels;
    const frugl_mtl_kernel *kernels;
    const long *offsets;
    const frugl_mtl_gemm *gemms;
    int ngemms;
} frugl_mtl_program;

typedef struct {
    dispatch_once_t once;
    int status;
    int tensor; /* the kernels were compiled with FRUGL_MTL_TENSOR */
    id<MTLCommandQueue> queue;
    NSArray *pipes; /* one per function */
    NSArray *mps; /* one MPSMatrixMultiplication per GEMM of the table */
    os_unfair_lock lock; /* guards bufs and next */
    NSMutableDictionary *bufs; /* the MTLBuffer of each arena, by address */
    os_unfair_lock mps_lock; /* one thread at a time encodes with mps */
    /* Command buffers encoded for the next call on an arena and a range
     * of kernels, not yet committed, by frugl_mtl_key. Guarded by lock. */
    NSMutableDictionary *next;
    /* The command buffers that frugl_mtl_begin committed on each arena and
     * frugl_mtl_end has not waited for, oldest first, by address. Guarded
     * by lock. */
    NSMutableDictionary *flying;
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
    id<MTLLibrary> lib = nil;
    int i, tensor = 0;
    if (!dev)
        return frugl_mtl_fail("no Metal device", nil);
    opts.mathMode = MTLMathModeSafe;
#if defined(MAC_OS_VERSION_26_0)
    /* matmul2d needs the Metal 4 language of macOS 26. If the kernels do
     * not compile with it, they are compiled as before. */
    if (@available(macOS 26.0, *)) {
        for (i = 0; i < p->nkernels; i++)
            tensor |= p->kernels[i].fn >= 0 && p->kernels[i].tensor;
        if (tensor) {
            MTLCompileOptions *metal4 = [opts copy];
            metal4.languageVersion = MTLLanguageVersion4_0;
            metal4.preprocessorMacros = @{@"FRUGL_MTL_TENSOR" : @1};
            lib = [dev newLibraryWithSource:@(p->src) options:metal4 error:&err];
            tensor = lib != nil;
            if (!lib)
                frugl_mtl_fail("no matmul2d kernels, they did not compile", err);
        }
    }
#endif
    if (!lib)
        lib = [dev newLibraryWithSource:@(p->src) options:opts error:&err];
    if (!lib)
        return frugl_mtl_fail("compiling the Metal kernels failed", err);
    for (i = 0; i < p->fns; i++) {
        id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithFormat:@"f%d", i]];
        id<MTLComputePipelineState> pipe = [dev newComputePipelineStateWithFunction:fn error:&err];
        if (!pipe && tensor) {
            /* Some GPUs of macOS 26, a virtual machine's for one, compile
             * matmul2d and cannot build its pipeline. Start again with
             * the kernels as they were before. */
            tensor = 0;
            lib = [dev newLibraryWithSource:@(p->src) options:opts error:&err];
            if (!lib)
                return frugl_mtl_fail("compiling the Metal kernels failed", err);
            [pipes removeAllObjects];
            i = -1;
            continue;
        }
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
    m->tensor = tensor;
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
 * buffer holds the arena's pages. It first waits for the steps that
 * frugl_mtl_begin committed on A, which read and write those pages. */
static void frugl_mtl_release(frugl_mtl *m, uint8_t *A)
{
    NSArray *flying;
    os_unfair_lock_lock(&m->lock);
    flying = m->flying[@((uintptr_t)A)];
    [m->flying removeObjectForKey:@((uintptr_t)A)];
    os_unfair_lock_unlock(&m->lock);
    for (id<MTLCommandBuffer> cb in flying)
        [cb waitUntilCompleted];
    os_unfair_lock_lock(&m->lock);
    [m->bufs removeObjectForKey:@((uintptr_t)A)];
    for (NSArray *key in m->next.allKeys)
        if ([key[0] isEqual:@((uintptr_t)A)])
            [m->next removeObjectForKey:key];
    os_unfair_lock_unlock(&m->lock);
}

/* The key of kernels first to end - 1 on the arena A in frugl_mtl.next. */
static NSArray *frugl_mtl_key(uint8_t *A, int first, int end)
{
    return @[ @((uintptr_t)A), @(first), @(end) ];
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

/* Encodes kernels first to end - 1 of `p` in `cb`, on `buf` from byte
 * `base`. A GEMM of the GEMM table may make the call commit `cb`, add it
 * to `sent` and go on in a new command buffer, which it returns. */
static id<MTLCommandBuffer> frugl_mtl_encode(frugl_mtl *m, const frugl_mtl_program *p,
                                             id<MTLCommandBuffer> cb, id<MTLBuffer> buf,
                                             size_t base, int first, int end, NSMutableArray *sent)
{
    id<MTLComputeCommandEncoder> enc = nil;
    int i, last = -1, gemms = 0;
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
            threadsPerThreadgroup:MTLSizeMake(k->tensor && m->tensor ? FRUGL_MTL_TENSOR_GROUP
                                                                     : FRUGL_MTL_GROUP,
                                              1, 1)];
    }
    [enc endEncoding];
    return cb;
}

/* Runs kernels first to end - 1 of `p` on the arena A of `bytes` bytes,
 * from the command buffer that the last such call encoded, if there is
 * one. While the GPU runs them, it encodes them again for the next such
 * call, unless they hold a GEMM of the GEMM table or FRUGL_MTL_NEXT
 * command buffers wait already. The kernels read the arena only when the
 * next call commits them. */
static void frugl_mtl_run(frugl_mtl *m, const frugl_mtl_program *p, uint8_t *A, size_t bytes,
                          int first, int end)
{
    @autoreleasepool {
        id<MTLBuffer> buf;
        id<MTLCommandBuffer> cb = nil;
        NSMutableArray *sent = [NSMutableArray array];
        NSArray *key;
        size_t base;
        int i, again = 1;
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
        for (i = first; i < end; i++)
            if (p->kernels[i].fn < -1)
                again = 0;
        key = frugl_mtl_key(A, first, end);
        os_unfair_lock_lock(&m->lock);
        cb = m->next[key];
        [m->next removeObjectForKey:key];
        os_unfair_lock_unlock(&m->lock);
        if (!cb)
            cb = frugl_mtl_encode(m, p, [m->queue commandBuffer], buf, base, first, end, sent);
        [cb commit];
        [sent addObject:cb];
        os_unfair_lock_lock(&m->lock);
        again = again && m->next.count < FRUGL_MTL_NEXT;
        os_unfair_lock_unlock(&m->lock);
        if (again) {
            id<MTLCommandBuffer> next =
                frugl_mtl_encode(m, p, [m->queue commandBuffer], buf, base, first, end, nil);
            os_unfair_lock_lock(&m->lock);
            if (!m->next)
                m->next = [NSMutableDictionary new];
            m->next[key] = next;
            os_unfair_lock_unlock(&m->lock);
        }
        [cb waitUntilCompleted];
        for (cb in sent)
            if (cb.status != MTLCommandBufferStatusCompleted) {
                *(int *)A = frugl_mtl_fail("a Metal command buffer failed", cb.error);
                break;
            }
    }
}

/* Commits kernels 0 to end - 1 of `p`, a whole step, on the arena A and
 * returns without waiting for them, so that the caller can queue the next
 * step while the GPU runs this one. The command queue runs command buffers
 * in the order of their commits, so a step sees what the steps before it
 * wrote to the arena. Until frugl_mtl_end has waited for every step, the
 * caller must not write to the arena and must not run it any other way.
 * Like frugl_mtl_run it uses the command buffer encoded before, if there is
 * one, and encodes the next. Returns FRUGL_OK, or FRUGL_ERR_GPU if nothing
 * was committed. It leaves the step status to the kernels. Only a model
 * with <model>_queue uses it and frugl_mtl_end, so they are inline. */
static inline int frugl_mtl_begin(frugl_mtl *m, const frugl_mtl_program *p, uint8_t *A,
                                  size_t bytes, int end)
{
    @autoreleasepool {
        NSNumber *arena = @((uintptr_t)A);
        NSArray *key = frugl_mtl_key(A, 0, end);
        id<MTLBuffer> buf;
        id<MTLCommandBuffer> cb, next;
        size_t base;
        int again;
        dispatch_once(&m->once, ^{
          m->status = frugl_mtl_init(m, p);
        });
        if (m->status != FRUGL_OK)
            return m->status;
        buf = frugl_mtl_buffer(m, A, bytes);
        if (!buf)
            return frugl_mtl_fail("cannot share the arena with the GPU", nil);
        base = (uintptr_t)A - (uintptr_t)buf.contents;
        os_unfair_lock_lock(&m->lock);
        cb = m->next[key];
        [m->next removeObjectForKey:key];
        os_unfair_lock_unlock(&m->lock);
        if (!cb)
            cb = frugl_mtl_encode(m, p, [m->queue commandBuffer], buf, base, 0, end, nil);
        [cb commit];
        os_unfair_lock_lock(&m->lock);
        if (!m->flying)
            m->flying = [NSMutableDictionary new];
        if (!m->flying[arena])
            m->flying[arena] = [NSMutableArray array];
        [m->flying[arena] addObject:cb];
        again = m->next.count < FRUGL_MTL_NEXT;
        os_unfair_lock_unlock(&m->lock);
        if (again) {
            next = frugl_mtl_encode(m, p, [m->queue commandBuffer], buf, base, 0, end, nil);
            os_unfair_lock_lock(&m->lock);
            if (!m->next)
                m->next = [NSMutableDictionary new];
            m->next[key] = next;
            os_unfair_lock_unlock(&m->lock);
        }
        return FRUGL_OK;
    }
}

/* Waits for the oldest step that frugl_mtl_begin committed on the arena A
 * and frugl_mtl_end has not waited for. Returns FRUGL_OK if it ran, or if
 * there is none, and FRUGL_ERR_GPU if its command buffer failed. The step
 * status says whether its kernels failed, or those of a later step that
 * already runs. */
static inline int frugl_mtl_end(frugl_mtl *m, uint8_t *A)
{
    @autoreleasepool {
        NSMutableArray *flying;
        id<MTLCommandBuffer> cb;
        os_unfair_lock_lock(&m->lock);
        flying = m->flying[@((uintptr_t)A)];
        cb = flying.firstObject;
        if (cb)
            [flying removeObjectAtIndex:0];
        os_unfair_lock_unlock(&m->lock);
        if (!cb)
            return FRUGL_OK;
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted)
            return frugl_mtl_fail("a Metal command buffer failed", cb.error);
        return FRUGL_OK;
    }
}

#endif
