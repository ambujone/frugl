/* The NVIDIA driver, NVRTC and cuBLAS as far as `frugl train` calls them,
 * for a computer without a GPU. There are two GPUs. Kernels and GEMMs do
 * nothing. Each GPU has its own range of addresses, so a call on memory of
 * another GPU than the thread's is counted, and the end of the process
 * prints the count with the kernels that each GPU started.
 *
 * It also checks the copies to the arena in the middle of a step, which bring
 * a value from the other GPU. One is late if a kernel or GEMM that the step
 * started before it was given an address in the bytes that it writes. */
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
/* The addresses that the kernels of this step were given, on each GPU. */
static ptr given[GPUS][1 << 16];
static int n_given[GPUS];
static ptr arena[GPUS];
/* The first bytes and the sizes of the allocations on each GPU. */
static ptr starts[GPUS][64];
static size_t sizes[GPUS][64];
static int n_starts[GPUS];
static long copies, late;

static int gpu(void) { return current ? (int)(current - contexts) : -1; }

static void give(ptr p)
{
    int g = gpu();
    if (g >= 0 && n_given[g] < 1 << 16)
        given[g][n_given[g]++] = p;
}

/* Counts a copy of `n` bytes to `p`. The first copy of a step writes its
 * status, 8 bytes at the start of the arena that its kernels were given. */
static void copied(ptr p, size_t n)
{
    int i, g = gpu(), before = 0;
    if (g < 0)
        return;
    if (n == 8 && p == arena[g])
        n_given[g] = 0;
    for (i = 0; i < n_given[g]; i++)
        before |= given[g][i] >= p && given[g][i] < p + n;
    /* Matmuls copy what they need outside the arena. */
    for (i = 0; i < n_starts[g] && starts[g][i] != arena[g]; i++)
        ;
    if (!n_given[g] || i == n_starts[g] || p - arena[g] >= sizes[g][i])
        return;
    __sync_fetch_and_add(&copies, 1);
    __sync_fetch_and_add(&late, before);
}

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
                "driver: %ld and %ld kernels, %ld calls on the wrong GPU, %ld copies between "
                "kernels, %ld of them late\n",
                started[0], started[1], wrong, copies, late);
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
/* With FAKE_FULL another program holds the memory of GPU 1. FAKE_FREE is the
 * number of bytes that are free on each GPU. */
int cuMemGetInfo_v2(size_t *free, size_t *total)
{
    const char *bytes = getenv("FAKE_FREE");
    *total = 16 * room;
    *free = gpu() == 1 && getenv("FAKE_FULL") ? 1 << 20 : bytes ? strtoull(bytes, 0, 10) : 15 * room;
    return 0;
}
int cuMemAlloc_v2(ptr *p, size_t bytes)
{
    if (!current)
        return 201;
    size_t at = __sync_fetch_and_add(&taken[gpu()], (bytes + 255) / 256 * 256);
    *p = (ptr)memory + gpu() * room + at;
    if (n_starts[gpu()] < 64) {
        starts[gpu()][n_starts[gpu()]] = *p;
        sizes[gpu()][n_starts[gpu()]++] = bytes;
    }
    return at + bytes > room ? 2 : 0;
}
int cuMemFree_v2(ptr p) { return on(p); }
int cuMemAllocHost_v2(void **p, size_t bytes) { return (*p = calloc(bytes, 1)) ? 0 : 2; }
int cuMemFreeHost(void *p) { return free(p), 0; }
int cuMemHostRegister_v2(void *p, size_t bytes, unsigned flags) { return 0; }
int cuMemHostUnregister(void *p) { return 0; }
int cuMemsetD8Async(ptr p, unsigned char v, size_t n, void *s)
{
    return memset((void *)p, v, n), on(p);
}
int cuMemcpyHtoD_v2(ptr to, const void *from, size_t n)
{
    return copied(to, n), memcpy((void *)to, from, n), on(to);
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
int cuGetErrorString(int e, const char **text) { return *text = "the fake driver failed", 0; }
/* The code of a module is its source and headers. They give the arguments of
 * a kernel: 'A' is the arena, 'p' another address, 'o' an offset in the arena
 * and '-' a number. */
struct module { char *gpu, *source; };
struct kernel { char *gpu, args[256]; };
int cuModuleLoadData(void **module, const void *code)
{
    struct module *m = malloc(sizeof *m);
    m->gpu = current;
    m->source = strdup(code);
    return *module = m, !current;
}
int cuModuleUnload(void *module) { return 0; }
int cuModuleGetFunction(void **kernel, void *module, const char *name)
{
    struct module *m = module;
    struct kernel *k = calloc(1, sizeof *k);
    char head[128], *at;
    int n, arena = 0;
    snprintf(head, sizeof head, "void %s(", name);
    if (!(at = strstr(m->source, head)))
        return 500;
    k->gpu = m->gpu;
    for (at += strlen(head), n = 0; *at != ')' && n < 255; at += *at == ',', n++) {
        char *end = at + strcspn(at, ",)"), *star = memchr(at, '*', end - at);
        arena |= star && !strncmp(star, "*A_", 3);
        k->args[n] = star ? (arena ? 'A' : 'p') : arena ? 'o' : '-';
        at = end;
    }
    return *kernel = k, 0;
}
/* With FAKE_FAILS GPU 1 fails in the middle of the second step. */
int cuLaunchKernel(void *kernel, unsigned gx, unsigned gy, unsigned gz, unsigned x, unsigned y,
                   unsigned z, unsigned shared, void *stream, void **args, void **extra)
{
    struct kernel *k = kernel;
    long n;
    int i;
    if (k->gpu != current)
        return __sync_fetch_and_add(&wrong, 1), 400;
    n = __sync_add_and_fetch(&started[gpu()], 1);
    for (i = 0; k->args[i]; i++)
        if (k->args[i] == 'A')
            arena[gpu()] = *(ptr *)args[i];
        else if (k->args[i] == 'p')
            give(*(ptr *)args[i]);
        else if (k->args[i] == 'o')
            give(*(ptr *)args[0] + *(long *)args[i]);
    return gpu() == 1 && n == 150 && getenv("FAKE_FAILS") ? 719 : 0;
}

int nvrtcVersion(int *major, int *minor) { return *major = 12, *minor = 9, 0; }
int nvrtcGetNumSupportedArchs(int *n) { return *n = 1, 0; }
int nvrtcGetSupportedArchs(int *archs) { return *archs = 75, 0; }
int nvrtcCreateProgram(void **p, const char *source, const char *name, int n,
                       const char *const *texts, const char *const *names)
{
    char *all;
    size_t bytes = strlen(source) + 1;
    int i;
    for (i = 0; i < n; i++)
        bytes += strlen(texts[i]);
    strcpy(all = malloc(bytes), source);
    for (i = 0; i < n; i++)
        strcat(all, texts[i]);
    return *p = all, 0;
}
int nvrtcCompileProgram(void *p, int n, const char *const *options) { return 0; }
int nvrtcGetProgramLogSize(void *p, size_t *n) { return *n = 1, 0; }
int nvrtcGetProgramLog(void *p, char *log) { return *log = 0, 0; }
int nvrtcGetCUBINSize(void *p, size_t *n) { return *n = strlen(p) + 1, 0; }
int nvrtcGetCUBIN(void *p, char *code) { return strcpy(code, p), 0; }
int nvrtcDestroyProgram(void **p) { return free(*p), 0; }

int cublasCreate_v2(void **handle) { return *handle = contexts, 0; }
const char *cublasGetStatusString(int status) { return "fake"; }
int cublasSetPointerMode_v2(void *handle, int mode) { return 0; }
int cublasSgemm_v2(void *handle, int ta, int tb, int m, int n, int k, const float *alpha, ptr a,
                   int lda, ptr b, int ldb, const float *beta, ptr c, int ldc)
{
    return give(a), give(b), give(c), 0;
}
int cublasSgemmStridedBatched(void *handle, int ta, int tb, int m, int n, int k,
                              const float *alpha, ptr a, int lda, long long sa, ptr b, int ldb,
                              long long sb, const float *beta, ptr c, int ldc, long long sc,
                              int count)
{
    return give(a), give(b), give(c), 0;
}
int cublasGemmEx(void *handle, int ta, int tb, int m, int n, int k, const void *alpha, ptr a,
                 int at, int lda, ptr b, int bt, int ldb, const void *beta, ptr c, int ct, int ldc,
                 int compute, int algorithm)
{
    return give(a), give(b), give(c), 0;
}
