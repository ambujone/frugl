/* The NVIDIA driver, NVRTC and cuBLAS as far as `frugl train` calls them,
 * for a computer without a GPU. There are two GPUs. Kernels and GEMMs do
 * nothing. Each GPU has its own range of addresses, so a call on memory of
 * another GPU than the thread's is counted, and the end of the process
 * prints the count with the kernels that each GPU started and the memory that
 * was ever taken of GPU 0. */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

typedef unsigned long long ptr;
enum { GPUS = 2 };
static const size_t room = (size_t)1 << 30;
static char *memory;
static size_t taken[GPUS];
static long started[GPUS], wrong;
static char contexts[GPUS];
static __thread char *current, *pushed;

static int gpu(void) { return current ? (int)(current - contexts) : -1; }

/* Counts a call on memory `p` of another GPU than this thread's. */
static int on(ptr p)
{
    if (!current || (int)((p - (ptr)memory) / room) != gpu())
        __sync_fetch_and_add(&wrong, 1);
    return 0;
}

__attribute__((destructor)) static void report(void)
{
    if (started[0])
        fprintf(stderr,
                "driver: %ld and %ld kernels, %ld calls on the wrong GPU, %zu bytes on GPU 0\n",
                started[0], started[1], wrong, taken[0]);
}

int cuInit(unsigned flags)
{
    if (!memory)
        memory = mmap(NULL, GPUS * room, PROT_READ | PROT_WRITE,
                      MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    return memory == MAP_FAILED;
}
int cuDeviceGetCount(int *n) { return *n = GPUS, 0; }
int cuDriverGetVersion(int *version) { return *version = 12090, 0; }
int cuDeviceGet(int *dev, int i) { return *dev = i, i < 0 || i >= GPUS; }
/* Compute capability 7.5, and 8.9 for GPU 1 with FAKE_NEWER. */
int cuDeviceGetAttribute(int *value, int attribute, int dev)
{
    int newer = dev == 1 && getenv("FAKE_NEWER");
    return *value = attribute == 75 ? 7 + newer : 5 + 4 * newer, 0;
}
int cuDevicePrimaryCtxRetain(void **context, int dev) { return *context = contexts + dev, 0; }
int cuDevicePrimaryCtxRelease_v2(int dev) { return 0; }
int cuCtxSetCurrent(void *context) { return current = context, 0; }
int cuCtxGetCurrent(void **context) { return *context = current, 0; }
int cuCtxPushCurrent_v2(void *context) { return pushed = current, current = context, 0; }
int cuCtxPopCurrent_v2(void **context) { return *context = current, current = pushed, 0; }
int cuCtxSynchronize(void) { return !current; }
/* With FAKE_FULL another program holds the memory of GPU 1. */
int cuMemGetInfo_v2(size_t *free, size_t *total)
{
    *total = 16 * room;
    *free = gpu() == 1 && getenv("FAKE_FULL") ? 1 << 20 : 15 * room;
    return 0;
}
int cuMemAlloc_v2(ptr *p, size_t bytes)
{
    if (!current)
        return 201;
    size_t at = __sync_fetch_and_add(&taken[gpu()], (bytes + 255) / 256 * 256);
    *p = (ptr)memory + gpu() * room + at;
    return at + bytes > room ? 2 : 0;
}
int cuMemFree_v2(ptr p) { return on(p); }
int cuMemAllocHost_v2(void **p, size_t bytes) { return (*p = calloc(bytes, 1)) ? 0 : 2; }
int cuMemFreeHost(void *p) { return free(p), 0; }
int cuMemHostAlloc(void **p, size_t bytes, unsigned flags) { return cuMemAllocHost_v2(p, bytes); }
int cuMemsetD8Async(ptr p, unsigned char v, size_t n, void *s)
{
    return memset((void *)p, v, n), on(p);
}
int cuMemcpyHtoD_v2(ptr to, const void *from, size_t n)
{
    return memcpy((void *)to, from, n), on(to);
}
int cuMemcpyDtoH_v2(void *to, ptr from, size_t n)
{
    return memcpy(to, (void *)from, n), on(from);
}
int cuMemcpyDtoD_v2(ptr to, ptr from, size_t n)
{
    return memmove((void *)to, (void *)from, n), on(to), on(from);
}
int cuMemcpyDtoHAsync_v2(void *to, ptr from, size_t n, void *s)
{
    return cuMemcpyDtoH_v2(to, from, n);
}
int cuEventCreate(void **event, unsigned flags) { return *event = current, 0; }
int cuEventDestroy_v2(void *event) { return 0; }
int cuEventRecord(void *event, void *stream) { return 0; }
int cuEventSynchronize(void *event) { return 0; }
int cuStreamCreate(void **stream, unsigned flags) { return *stream = current, !current; }
int cuStreamDestroy_v2(void *stream) { return 0; }
int cuStreamWaitEvent(void *stream, void *event, unsigned flags) { return 0; }
int cuGetErrorString(int e, const char **text) { return *text = "the fake driver failed", 0; }
int cuModuleLoadData(void **module, const void *code) { return *module = current, !current; }
int cuModuleUnload(void *module) { return 0; }
int cuModuleGetFunction(void **kernel, void *module, const char *name)
{
    return *kernel = module, 0;
}
/* With FAKE_FAILS GPU 1 fails in the middle of the second step. */
int cuLaunchKernel(void *kernel, unsigned gx, unsigned gy, unsigned gz, unsigned x, unsigned y,
                   unsigned z, unsigned shared, void *stream, void **args, void **extra)
{
    long n;
    if (kernel != current)
        return __sync_fetch_and_add(&wrong, 1), 400;
    n = __sync_add_and_fetch(&started[gpu()], 1);
    return gpu() == 1 && n == 150 && getenv("FAKE_FAILS") ? 719 : 0;
}

int nvrtcVersion(int *major, int *minor) { return *major = 12, *minor = 9, 0; }
int nvrtcGetNumSupportedArchs(int *n) { return *n = 1, 0; }
int nvrtcGetSupportedArchs(int *archs) { return *archs = 75, 0; }
int nvrtcCreateProgram(void **p, const char *source, const char *name, int n,
                       const char *const *texts, const char *const *names)
{
    return *p = NULL, 0;
}
int nvrtcCompileProgram(void *p, int n, const char *const *options) { return 0; }
int nvrtcGetProgramLogSize(void *p, size_t *n) { return *n = 1, 0; }
int nvrtcGetProgramLog(void *p, char *log) { return *log = 0, 0; }
int nvrtcGetCUBINSize(void *p, size_t *n) { return *n = 4, 0; }
int nvrtcGetCUBIN(void *p, char *code) { return memcpy(code, "code", 4), 0; }
int nvrtcDestroyProgram(void **p) { return 0; }

int cublasCreate_v2(void **handle) { return *handle = contexts, 0; }
const char *cublasGetStatusString(int status) { return "fake"; }
int cublasSetPointerMode_v2(void *handle, int mode) { return 0; }
int cublasSgemm_v2(void *handle) { return 0; }
int cublasSgemmStridedBatched(void *handle) { return 0; }
int cublasGemmEx(void *handle) { return 0; }
