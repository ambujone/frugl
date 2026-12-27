/* The part of the CUDA runtime and of cuBLAS that frugl_cuda.h uses, for
 * host code that a C++ compiler builds without the CUDA toolkit
 * (FRUGL_CUDA_DRIVER). The functions of the runtime call the NVIDIA driver,
 * which is loaded at run time, and return its error or 0. cuBLAS is only
 * declared here, and linked.
 *
 * The first call makes GPU 0 ready, which CUDA_VISIBLE_DEVICES picks, and
 * each thread works in the primary context of that GPU, or of the one that
 * cudaSetDevice picks for it. cuBLAS works there too, so its GEMMs and the
 * kernels run in order on the default stream.
 */
#ifndef FRUGL_DRIVER_H
#define FRUGL_DRIVER_H

#include <dlfcn.h>
#include <stddef.h>
#include <string.h>

#define __host__
#define __device__

/* What the kernels need to compile. In this half they never run. */
struct dim3 {
    unsigned x, y, z;
};
struct alignas(16) float4 {
    float x, y, z, w;
};
struct alignas(16) uint4 {
    unsigned x, y, z, w;
};

typedef int cudaError_t;
typedef void *cudaEvent_t;
typedef void *cudaStream_t;
enum {
    cudaSuccess = 0,
    cudaErrorMemoryAllocation = 2,
    cudaErrorSymbolNotFound = 500,
    cudaEventDisableTiming = 2,
    cudaStreamNonBlocking = 1,
    cudaHostAllocPortable = 1,
    cudaHostAllocMapped = 2
};
/* Only with weights in host memory: */
enum { cudaHostRegisterDefault = 0 };
/* Always: */
enum cudaMemcpyKind { cudaMemcpyHostToDevice, cudaMemcpyDeviceToHost, cudaMemcpyDeviceToDevice };

/* The driver's functions, each with its name and its arguments as cuda.h
 * declares them: a CUdevice is an int, a CUdeviceptr an unsigned long long
 * and a context, stream or event a pointer. */
#define FRUGL_DRIVER_CALLS(X)                                                                \
    X(init, cuInit, (unsigned flags))                                                        \
    X(device, cuDeviceGet, (int *dev, int i))                                                \
    X(retain, cuDevicePrimaryCtxRetain, (void **context, int dev))                           \
    X(use, cuCtxSetCurrent, (void *context))                                                 \
    X(used, cuCtxGetCurrent, (void **context))                                               \
    X(wait, cuCtxSynchronize, (void))                                                        \
    X(alloc, cuMemAlloc_v2, (unsigned long long *p, size_t bytes))                           \
    X(release, cuMemFree_v2, (unsigned long long p))                                         \
    X(alloc_host, cuMemAllocHost_v2, (void **p, size_t bytes))                               \
    X(release_host, cuMemFreeHost, (void *p))                                                \
    X(alloc_mapped, cuMemHostAlloc, (void **p, size_t bytes, unsigned flags))                \
    X(fill, cuMemsetD8Async, (unsigned long long p, unsigned char v, size_t n, void *stream)) \
    X(to_device, cuMemcpyHtoD_v2, (unsigned long long to, const void *from, size_t bytes))   \
    X(to_host, cuMemcpyDtoH_v2, (void *to, unsigned long long from, size_t bytes))           \
    X(on_device, cuMemcpyDtoD_v2,                                                            \
      (unsigned long long to, unsigned long long from, size_t bytes))                        \
    X(to_host_async, cuMemcpyDtoHAsync_v2,                                                   \
      (void *to, unsigned long long from, size_t bytes, void *stream))                       \
    /* Only with weights in host memory: */                                                  \
    X(pin, cuMemHostRegister_v2, (void *p, size_t bytes, unsigned flags))                    \
    X(unpin, cuMemHostUnregister, (void *p))                                                 \
    X(to_device_async, cuMemcpyHtoDAsync_v2,                                                 \
      (unsigned long long to, const void *from, size_t bytes, void *stream))                 \
    /* Always: */                                                                            \
    X(event, cuEventCreate, (void **event, unsigned flags))                                  \
    X(event_free, cuEventDestroy_v2, (void *event))                                          \
    X(event_record, cuEventRecord, (void *event, void *stream))                              \
    X(event_wait, cuEventSynchronize, (void *event))                                         \
    X(stream, cuStreamCreate, (void **stream, unsigned flags))                               \
    X(stream_free, cuStreamDestroy_v2, (void *stream))                                       \
    X(stream_wait, cuStreamWaitEvent, (void *stream, void *event, unsigned flags))           \
    X(text, cuGetErrorString, (int error, const char **text))

static struct {
#define FRUGL_DRIVER_MEMBER(member, name, args) int(*member) args;
    FRUGL_DRIVER_CALLS(FRUGL_DRIVER_MEMBER)
#undef FRUGL_DRIVER_MEMBER
} frugl_driver;

/* The error of a driver that lacks one of these functions, or that is not
 * installed: CUDA's number for a shared object that lacks a symbol. */
enum { FRUGL_DRIVER_OLD = 302 };

/* Loads the driver and gets the context of the first GPU. */
static inline int frugl_driver_open(void **context)
{
    void *so = dlopen("libcuda.so.1", RTLD_NOW), *f;
    int dev = 0, e;
#define FRUGL_DRIVER_FIND(member, name, args)                                                \
    if (!(f = so ? dlsym(so, #name) : NULL))                                                 \
        return FRUGL_DRIVER_OLD;                                                             \
    memcpy(&frugl_driver.member, &f, sizeof f);
    FRUGL_DRIVER_CALLS(FRUGL_DRIVER_FIND)
#undef FRUGL_DRIVER_FIND
    e = frugl_driver.init(0);
    if (e == 0)
        e = frugl_driver.device(&dev, 0);
    if (e == 0)
        e = frugl_driver.retain(context, dev);
    return e;
}

/* Makes the driver ready for a call from this thread. */
static inline int frugl_driver_ready(void)
{
    static void *context;
    static int error = frugl_driver_open(&context);
    static thread_local int ready;
    int e = error;
    if (e == 0 && !ready) {
        /* Each .cu file of a library has a `ready` of its own. Another one
         * may have picked the GPU of this thread. */
        void *used = NULL;
        e = frugl_driver.used(&used);
        if (e == 0 && !used)
            e = frugl_driver.use(context);
        ready = e == 0;
    }
    return e;
}

/* Makes GPU `gpu` the one that this thread's calls run on. A library that
 * trains on another GPU than the first is a copy of its own, so it keeps
 * the context of one GPU. */
static inline int cudaSetDevice(int gpu)
{
    static void *context;
    static int held = -1;
    int dev = 0, e = frugl_driver_ready();
    if (e == 0 && held != gpu) {
        e = frugl_driver.device(&dev, gpu);
        if (e == 0)
            e = frugl_driver.retain(&context, dev);
        held = e == 0 ? gpu : -1;
    }
    return e ? e : frugl_driver.use(context);
}

#define FRUGL_DRIVER(call)                                                                   \
    do {                                                                                     \
        int e_ = frugl_driver_ready();                                                       \
        return e_ ? e_ : frugl_driver.call;                                                  \
    } while (0)

static inline const char *cudaGetErrorString(int e)
{
    const char *s = NULL;
    if (frugl_driver.text && frugl_driver.text(e, &s) == 0 && s)
        return s;
    return "the NVIDIA driver is missing or too old";
}

/* The driver returns each error at the call it belongs to. */
static inline int cudaGetLastError(void)
{
    return cudaSuccess;
}

static inline int cudaMalloc(void **p, size_t bytes)
{
    FRUGL_DRIVER(alloc((unsigned long long *)p, bytes));
}

static inline int cudaFree(void *p)
{
    if (!p)
        return cudaSuccess;
    FRUGL_DRIVER(release((unsigned long long)p));
}

static inline int cudaMallocHost(void **p, size_t bytes)
{
    FRUGL_DRIVER(alloc_host(p, bytes));
}

static inline int cudaFreeHost(void *p)
{
    FRUGL_DRIVER(release_host(p));
}

/* Only with weights in host memory: */
static inline int cudaHostRegister(void *p, size_t bytes, unsigned flags)
{
    FRUGL_DRIVER(pin(p, bytes, flags));
}

static inline int cudaHostUnregister(void *p)
{
    FRUGL_DRIVER(unpin(p));
}

static inline int frugl_driver_to_device(void *to, const void *from, size_t bytes, void *stream)
{
    FRUGL_DRIVER(to_device_async((unsigned long long)to, from, bytes, stream));
}

/* Always: */
/* The flags are those of cuMemHostAlloc. */
static inline int cudaHostAlloc(void **p, size_t bytes, unsigned flags)
{
    FRUGL_DRIVER(alloc_mapped(p, bytes, flags));
}

static inline int cudaStreamCreateWithFlags(cudaStream_t *stream, unsigned flags)
{
    FRUGL_DRIVER(stream(stream, flags));
}

static inline int cudaStreamDestroy(cudaStream_t stream)
{
    FRUGL_DRIVER(stream_free(stream));
}

static inline int cudaStreamWaitEvent(cudaStream_t stream, cudaEvent_t event, unsigned flags)
{
    FRUGL_DRIVER(stream_wait(stream, event, flags));
}

static inline int cudaMemsetAsync(void *p, int v, size_t bytes)
{
    FRUGL_DRIVER(fill((unsigned long long)p, (unsigned char)v, bytes, NULL));
}

/* The runtime does not wait for device memory to be set either. */
static inline int cudaMemset(void *p, int v, size_t bytes)
{
    return cudaMemsetAsync(p, v, bytes);
}

static inline int cudaMemcpy(void *to, const void *from, size_t bytes, enum cudaMemcpyKind kind)
{
    if (kind == cudaMemcpyHostToDevice)
        FRUGL_DRIVER(to_device((unsigned long long)to, from, bytes));
    if (kind == cudaMemcpyDeviceToHost)
        FRUGL_DRIVER(to_host(to, (unsigned long long)from, bytes));
    FRUGL_DRIVER(on_device((unsigned long long)to, (unsigned long long)from, bytes));
}

/* Only from the device to the host. */
static inline int cudaMemcpyAsync(void *to, const void *from, size_t bytes, enum cudaMemcpyKind,
                                  cudaStream_t stream)
{
    FRUGL_DRIVER(to_host_async(to, (unsigned long long)from, bytes, stream));
}

static inline int cudaEventCreateWithFlags(cudaEvent_t *event, unsigned flags)
{
    FRUGL_DRIVER(event(event, flags));
}

static inline int cudaEventDestroy(cudaEvent_t event)
{
    FRUGL_DRIVER(event_free(event));
}

static inline int cudaEventRecord(cudaEvent_t event, void *stream)
{
    FRUGL_DRIVER(event_record(event, stream));
}

static inline int cudaEventSynchronize(cudaEvent_t event)
{
    FRUGL_DRIVER(event_wait(event));
}

static inline int cudaDeviceSynchronize(void)
{
    FRUGL_DRIVER(wait());
}

/* cuBLAS, with the values of its enums. */
typedef void *cublasHandle_t;
typedef int cublasStatus_t;
enum {
    CUBLAS_STATUS_SUCCESS = 0,
    CUBLAS_OP_N = 0,
    CUBLAS_OP_T = 1,
    CUBLAS_POINTER_MODE_HOST = 0,
    CUBLAS_POINTER_MODE_DEVICE = 1,
    CUBLAS_COMPUTE_32F = 68,
    CUBLAS_GEMM_DEFAULT_TENSOR_OP = 99,
    CUDA_R_32F = 0,
    CUDA_R_16F = 2
};
#define cublasCreate cublasCreate_v2
#define cublasDestroy cublasDestroy_v2
#define cublasSetPointerMode cublasSetPointerMode_v2
#define cublasSgemm cublasSgemm_v2
extern "C" {
int cublasCreate(cublasHandle_t *handle);
int cublasDestroy(cublasHandle_t handle);
const char *cublasGetStatusString(int status);
int cublasSetPointerMode(cublasHandle_t handle, int mode);
int cublasSgemm(cublasHandle_t handle, int ta, int tb, int m, int n, int k, const float *alpha,
                const float *a, int lda, const float *b, int ldb, const float *beta, float *c,
                int ldc);
int cublasSgemmStridedBatched(cublasHandle_t handle, int ta, int tb, int m, int n, int k,
                              const float *alpha, const float *a, int lda, long long sa,
                              const float *b, int ldb, long long sb, const float *beta, float *c,
                              int ldc, long long sc, int batch);
int cublasGemmEx(cublasHandle_t handle, int ta, int tb, int m, int n, int k, const void *alpha,
                 const void *a, int a_type, int lda, const void *b, int b_type, int ldb,
                 const void *beta, void *c, int c_type, int ldc, int compute, int algo);
int cublasGemmStridedBatchedEx(cublasHandle_t handle, int ta, int tb, int m, int n, int k,
                               const void *alpha, const void *a, int a_type, int lda, long long sa,
                               const void *b, int b_type, int ldb, long long sb, const void *beta,
                               void *c, int c_type, int ldc, long long sc, int batch, int compute,
                               int algo);
}

#endif
