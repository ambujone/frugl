/* frugl Metal host for generated training steps.
 *
 * A generated <model>_metal.m embeds the Metal source of the kernels that
 * run on the GPU and defines <model>_external, which the step in
 * <model>.c calls for each sequence of them. Build with -fobjc-arc
 * -framework Metal -framework Foundation, and the macOS 15 SDK or later.
 *
 * The first call compiles the kernels in safe math mode. Kernels receive
 * the arena offsets of their buffers as arguments, so identical kernels
 * share one function and pipeline. Each call wraps the memory pages of the
 * arena in one shared MTLBuffer without copying, encodes its kernels in
 * order in a serial compute encoder, so that each one finishes before the
 * next starts, and waits for them. The C kernels
 * between calls then see their results. A failed setup or command buffer
 * sets the step status to FRUGL_ERR_GPU and prints why.
 */
#ifndef FRUGL_MTL_H
#define FRUGL_MTL_H

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <unistd.h>

/* Threads per threadgroup and per simdgroup. They are fixed, so that a
 * kernel never runs with a different grouping, and so a different order of
 * additions, on another device. */
#define FRUGL_MTL_GROUP 256
#define FRUGL_MTL_SIMD 32

enum { FRUGL_ERR_GPU = 2 };

/* How the step runs a kernel: Metal function `fn`, or -1 for a kernel
 * that runs in C, with `count` byte offsets of its buffers in the arena
 * from offsets[first] on, in `groups` threadgroups. */
typedef struct {
    int fn;
    int first;
    int count;
    unsigned long groups;
} frugl_mtl_kernel;

typedef struct {
    dispatch_once_t once;
    int status;
    id<MTLCommandQueue> queue;
    NSArray *pipes; /* one per function */
} frugl_mtl;

static int frugl_mtl_fail(const char *what, NSError *err)
{
    fprintf(stderr, "frugl: %s%s%s\n", what, err ? ": " : "",
            err ? err.localizedDescription.UTF8String : "");
    return FRUGL_ERR_GPU;
}

/* Compiles the source `src`, which defines functions f0 to f<fns - 1>. */
static int frugl_mtl_init(frugl_mtl *m, const char *src, int fns)
{
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    MTLCompileOptions *opts = [MTLCompileOptions new];
    NSMutableArray *pipes = [NSMutableArray arrayWithCapacity:fns];
    NSError *err = nil;
    id<MTLLibrary> lib;
    int i;
    if (!dev)
        return frugl_mtl_fail("no Metal device", nil);
    opts.mathMode = MTLMathModeSafe;
    lib = [dev newLibraryWithSource:@(src) options:opts error:&err];
    if (!lib)
        return frugl_mtl_fail("compiling the Metal kernels failed", err);
    for (i = 0; i < fns; i++) {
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
    m->queue = [dev newCommandQueue];
    m->pipes = pipes;
    return FRUGL_OK;
}

/* Runs kernels first to end - 1 of `ks` on the arena A of `bytes` bytes. */
static void frugl_mtl_run(frugl_mtl *m, const char *src, int fns, const frugl_mtl_kernel *ks,
                          const long *offsets, uint8_t *A, size_t bytes, int first, int end)
{
    @autoreleasepool {
        uintptr_t page = (uintptr_t)getpagesize();
        uintptr_t lo = (uintptr_t)A & ~(page - 1);
        uintptr_t hi = ((uintptr_t)A + bytes + page - 1) & ~(page - 1);
        id<MTLBuffer> buf;
        id<MTLCommandBuffer> cb;
        id<MTLComputeCommandEncoder> enc;
        int i, last = -1;
        dispatch_once(&m->once, ^{
          m->status = frugl_mtl_init(m, src, fns);
        });
        if (m->status != FRUGL_OK) {
            *(int *)A = m->status;
            return;
        }
        buf = [m->queue.device newBufferWithBytesNoCopy:(void *)lo
                                                 length:hi - lo
                                                options:MTLResourceStorageModeShared
                                            deallocator:nil];
        if (!buf) {
            *(int *)A = frugl_mtl_fail("cannot share the arena with the GPU", nil);
            return;
        }
        cb = [m->queue commandBuffer];
        enc = [cb computeCommandEncoder];
        [enc setBuffer:buf offset:(uintptr_t)A - lo atIndex:0];
        for (i = first; i < end; i++) {
            const frugl_mtl_kernel *k = &ks[i];
            if (k->fn != last)
                [enc setComputePipelineState:m->pipes[k->fn]];
            last = k->fn;
            [enc setBytes:offsets + k->first length:k->count * sizeof(long) atIndex:1];
            [enc dispatchThreadgroups:MTLSizeMake(k->groups, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(FRUGL_MTL_GROUP, 1, 1)];
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted)
            *(int *)A = frugl_mtl_fail("a Metal command buffer failed", cb.error);
    }
}

#endif
