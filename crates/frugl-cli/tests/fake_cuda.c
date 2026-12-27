/* The NVIDIA driver, NVRTC and cuBLAS as far as `frugl train` calls them,
 * for a computer without a GPU. There are two GPUs. Kernels and GEMMs do
 * nothing. Each GPU has its own range of addresses, so a call on memory of
 * another GPU than the thread's is counted, and the end of the process
 * prints the count with the kernels that each GPU started and the memory that
 * was ever taken of GPU 0.
 *
 * It also counts races: two accesses to the same bytes, one a write, that
 * no stream, event or wait of the host puts in an order. Each stream keeps
 * a vector clock. A kernel other than frugl_cuda_gather_k and a GEMM write
 * all memory of their GPU except the ranges that a copy on another stream
 * than the null stream sent to host memory and that no gather wrote since.
 * The gather reads the host memory of each device and writes its sum.
 *
 * It also checks the copies to the arena in the middle of a step, which bring
 * a value from the other GPU. One is late if a kernel or GEMM that the step
 * started before it was given an address in the bytes that it writes.
 *
 * A copy of weights from host memory on another stream than the null stream
 * is on its way until the null stream waits for it. No kernel writes there
 * meanwhile, and one that is given an address there counts as a race. A copy
 * back is on its way as long, and may race with a later copy of the same host
 * memory. */
#define _GNU_SOURCE
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

typedef unsigned long long ptr;
enum { GPUS = 2 };
static const size_t room = (size_t)1 << 32;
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

/* Streams, their clocks and the accesses that may race with later ones. */
enum { STREAMS = 32, ACCESSES = 4096, FLIGHTS = 1024 };
typedef struct {
    unsigned at[STREAMS];
} vclock;
typedef struct {
    int id, gpu;
    vclock c;
} stream;
typedef struct {
    int gpu;
    vclock c;
} event;
typedef struct {
    ptr lo, hi;
    int write, id;
    unsigned seq;
    const char *what;
} access;
static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
static stream streams[STREAMS], *null[GPUS];
static int made;
static vclock host[GPUS];
static access accesses[ACCESSES];
static int kept;
static ptr flight_lo[FLIGHTS], flight_hi[FLIGHTS];
static int flight_gpu[FLIGHTS], flight_id[FLIGHTS], flights;
static unsigned flight_seq[FLIGHTS];
static long races, checked;
/* The copies of weights that are on their way, each with its stream and its
 * place in the clock of that. */
static struct {
    ptr lo, hi;
    int gpu, id;
    unsigned seq;
} coming[FLIGHTS];
static int comes;

static void join(vclock *to, const vclock *from)
{
    int i;
    for (i = 0; i < STREAMS; i++)
        if (from->at[i] > to->at[i])
            to->at[i] = from->at[i];
}

/* The stream of the handle s of this thread's GPU. */
static stream *of(void *s)
{
    int g = gpu() < 0 ? 0 : gpu();
    if ((char *)s >= (char *)streams && (char *)s < (char *)(streams + STREAMS))
        return (stream *)s;
    if (!null[g]) {
        null[g] = streams + made;
        null[g]->id = made++;
        null[g]->gpu = g;
    }
    return null[g];
}

/* Starts an operation on stream s: it follows what the host knows of the
 * GPU and what came before it on s. */
static stream *start(void *s)
{
    stream *t = of(s);
    join(&t->c, &host[t->gpu]);
    t->c.at[t->id]++;
    return t;
}

/* Counts the races of an access of t to [lo, hi) and keeps it. */
static void touch(stream *t, ptr lo, ptr hi, int write, const char *what)
{
    int i, j;
    if (lo >= hi)
        return;
    for (i = j = 0; i < kept; i++) {
        access *a = accesses + i;
        int ordered = t->c.at[a->id] >= a->seq;
        if (a->lo < hi && lo < a->hi && (write || a->write)) {
            checked++;
            if (!ordered && races++ < 5)
                fprintf(stderr, "driver: a race of %s and %s\n", a->what, what);
        }
        /* A later access that races with a, which this write covers,
         * races with this write too. */
        if (!(write && ordered && lo <= a->lo && a->hi <= hi))
            accesses[j++] = *a;
    }
    kept = j;
    if (kept == ACCESSES) {
        fprintf(stderr, "driver: too many accesses\n");
        abort();
    }
    accesses[kept++] = (access){lo, hi, write, t->id, t->c.at[t->id], what};
}

/* A kernel or GEMM that writes all memory of the GPU but what is in flight. */
static void everything(stream *t, const char *what)
{
    ptr lo = (ptr)memory + t->gpu * room, hi = lo + room, at = lo;
    for (;;) {
        ptr next = hi, end = hi;
        int i;
        for (i = 0; i < flights; i++)
            if (flight_gpu[i] == t->gpu && flight_lo[i] >= at && flight_lo[i] < next)
                next = flight_lo[i], end = flight_hi[i];
        for (i = 0; i < comes; i++)
            if (coming[i].gpu == t->gpu && coming[i].lo >= at && coming[i].lo < next)
                next = coming[i].lo, end = coming[i].hi;
        touch(t, at, next, 1, what);
        if (next == hi)
            return;
        at = end;
    }
}

/* What the host knows after it waited for c. */
static void waited(int g, const vclock *c)
{
    join(&host[g], c);
}

static void give(ptr p)
{
    int i, g = gpu();
    if (g >= 0 && n_given[g] < 1 << 16)
        given[g][n_given[g]++] = p;
    pthread_mutex_lock(&lock);
    for (i = 0; i < comes; i++)
        if (coming[i].lo <= p && p < coming[i].hi && races++ < 5)
            fprintf(stderr, "driver: a race of a copy of weights and a kernel\n");
    pthread_mutex_unlock(&lock);
}

/* Counts a copy of `n` bytes to `p`. The first copy of a step writes its
 * status, 8 bytes at the start of the arena that its kernels were given. */
static void crossed(ptr p, size_t n)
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
                "driver: %ld and %ld kernels, %ld calls on the wrong GPU, %ld races in %ld "
                "checks, %ld copies between kernels, %ld of them late, %zu bytes on GPU 0\n",
                started[0], started[1], wrong, races, checked, copies, late, taken[0]);
}

int cuInit(unsigned flags)
{
    if (!memory)
        memory = mmap(NULL, GPUS * room, PROT_READ | PROT_WRITE,
                      MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    return memory == MAP_FAILED;
}
int cuDeviceGetCount(int *n) { return *n = GPUS, 0; }
/* CUDA 12.9, and 13.0 with FAKE_CUDA13. */
int cuDriverGetVersion(int *version) { return *version = getenv("FAKE_CUDA13") ? 13000 : 12090, 0; }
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
int cuCtxSynchronize(void)
{
    int i;
    if (!current)
        return 1;
    pthread_mutex_lock(&lock);
    for (i = 0; i < made; i++)
        if (streams[i].gpu == gpu())
            waited(gpu(), &streams[i].c);
    pthread_mutex_unlock(&lock);
    return 0;
}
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
int cuMemHostAlloc(void **p, size_t bytes, unsigned flags) { return cuMemAllocHost_v2(p, bytes); }
/* Whether GPU 1 failed. The host cannot read it then. */
static int lost;
/* A copy on the null stream that the host waits for. */
static void copied(ptr to, ptr from, size_t n, const char *what)
{
    stream *t;
    pthread_mutex_lock(&lock);
    t = start(NULL);
    if (from)
        touch(t, from, from + n, 0, what);
    touch(t, to, to + n, 1, what);
    waited(t->gpu, &t->c);
    pthread_mutex_unlock(&lock);
}
int cuMemsetD8Async(ptr p, unsigned char v, size_t n, void *s)
{
    pthread_mutex_lock(&lock);
    touch(start(s), p, p + n, 1, "a fill");
    pthread_mutex_unlock(&lock);
    return memset((void *)p, v, n), on(p);
}
int cuMemcpyHtoD_v2(ptr to, const void *from, size_t n)
{
    crossed(to, n);
    copied(to, 0, n, "a copy to the GPU");
    return memcpy((void *)to, from, n), on(to);
}
int cuMemcpyDtoH_v2(void *to, ptr from, size_t n)
{
    if (lost && gpu() == 1)
        return 719;
    copied((ptr)to, from, n, "a copy to the host");
    return memcpy(to, (void *)from, n), on(from);
}
int cuMemcpyDtoD_v2(ptr to, ptr from, size_t n)
{
    copied(to, from, n, "a copy on the GPU");
    return memmove((void *)to, (void *)from, n), on(to), on(from);
}
/* A copy on another stream than the null stream puts its range in flight. */
int cuMemcpyDtoHAsync_v2(void *to, ptr from, size_t n, void *s)
{
    stream *t;
    pthread_mutex_lock(&lock);
    t = start(s);
    touch(t, from, from + n, 0, "a copy of a sum");
    touch(t, (ptr)to, (ptr)to + n, 1, "a copy of a sum");
    if (t != null[t->gpu]) {
        if (flights == FLIGHTS)
            abort();
        flight_id[flights] = t->id, flight_seq[flights] = t->c.at[t->id];
        flight_lo[flights] = from, flight_hi[flights] = from + n, flight_gpu[flights++] = t->gpu;
    }
    pthread_mutex_unlock(&lock);
    return memcpy(to, (void *)from, n), on(from);
}
int cuMemcpyHtoDAsync_v2(ptr to, const void *from, size_t n, void *s)
{
    stream *t;
    pthread_mutex_lock(&lock);
    t = start(s);
    touch(t, (ptr)from, (ptr)from + n, 0, "a copy of weights");
    touch(t, to, to + n, 1, "a copy of weights");
    if (t != null[t->gpu]) {
        if (comes == FLIGHTS)
            abort();
        coming[comes].lo = to, coming[comes].hi = to + n;
        coming[comes].gpu = t->gpu, coming[comes].id = t->id;
        coming[comes++].seq = t->c.at[t->id];
    }
    pthread_mutex_unlock(&lock);
    return memcpy((void *)to, from, n), on(to);
}
int cuEventCreate(void **e, unsigned flags)
{
    event *v = calloc(1, sizeof *v);
    v->gpu = gpu();
    return *e = v, !v;
}
int cuEventDestroy_v2(void *e) { return free(e), 0; }
int cuEventRecord(void *e, void *s)
{
    pthread_mutex_lock(&lock);
    ((event *)e)->c = of(s)->c;
    pthread_mutex_unlock(&lock);
    return 0;
}
int cuEventSynchronize(void *e)
{
    pthread_mutex_lock(&lock);
    waited(((event *)e)->gpu, &((event *)e)->c);
    pthread_mutex_unlock(&lock);
    return 0;
}
int cuStreamCreate(void **s, unsigned flags)
{
    pthread_mutex_lock(&lock);
    if (!current || made == STREAMS)
        abort();
    streams[made].id = made;
    streams[made].gpu = gpu();
    *s = streams + made++;
    pthread_mutex_unlock(&lock);
    return 0;
}
int cuStreamDestroy_v2(void *s) { return 0; }
int cuStreamWaitEvent(void *s, void *e, unsigned flags)
{
    stream *t;
    int i;
    pthread_mutex_lock(&lock);
    t = of(s);
    join(&t->c, &((event *)e)->c);
    for (i = 0; t == null[t->gpu] && i < comes; i++)
        if (coming[i].gpu == t->gpu && t->c.at[coming[i].id] >= coming[i].seq)
            coming[i--] = coming[--comes];
    for (i = 0; t == null[t->gpu] && i < flights; i++)
        if (flight_gpu[i] == t->gpu && t->c.at[flight_id[i]] >= flight_seq[i]) {
            flight_lo[i] = flight_lo[--flights], flight_hi[i] = flight_hi[flights];
            flight_gpu[i] = flight_gpu[flights], flight_id[i] = flight_id[flights];
            flight_seq[i] = flight_seq[flights], i--;
        }
    pthread_mutex_unlock(&lock);
    return 0;
}
int cuGetErrorString(int e, const char **text) { return *text = "the fake driver failed", 0; }
/* The code of a module is its source and headers. They give the arguments of
 * a kernel: 'A' is the arena, 'p' another address, 'o' an offset in the arena
 * and '-' a number. */
struct module { char *gpu, *source; };
struct kernel { char *gpu, args[256]; int gather; };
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
    snprintf(head, sizeof head, " %s(", name);
    if (!(at = strstr(m->source, head)))
        return 500;
    k->gpu = m->gpu;
    k->gather = !strcmp(name, "frugl_cuda_gather_k");
    for (at += strlen(head), n = 0; *at != ')' && n < 255; at += *at == ',', n++) {
        char *end = at + strcspn(at, ",)"), *star = memchr(at, '*', end - at);
        arena |= star && !strncmp(star, "*A_", 3);
        k->args[n] = star ? (arena ? 'A' : 'p') : arena ? 'o' : '-';
        at = end;
    }
    return *kernel = k, 0;
}
/* With FAKE_FAILS GPU 1 fails in the middle of the second step and the host
 * can no longer read its memory. */
int cuLaunchKernel(void *kernel, unsigned gx, unsigned gy, unsigned gz, unsigned x, unsigned y,
                   unsigned z, unsigned shared, void *on_stream, void **args, void **extra)
{
    struct kernel *k = kernel;
    stream *t;
    long n;
    int i;
    if (k->gpu != current)
        return __sync_fetch_and_add(&wrong, 1), 400;
    pthread_mutex_lock(&lock);
    t = start(on_stream);
    if (k->gather) {
        /* (float *s, frugl_cuda_sums from, int k, int me, long n) */
        ptr s = *(ptr *)args[0], *from = (ptr *)args[1];
        int devices = *(int *)args[2];
        size_t bytes = *(long *)args[4] * sizeof(float);
        for (i = 0; i < devices; i++)
            touch(t, from[i], from[i] + bytes, 0, "an add of the sums");
        touch(t, s, s + bytes, 1, "an add of the sums");
        for (i = 0; i < flights; i++)
            if (flight_lo[i] >= s && flight_hi[i] <= s + bytes)
                flight_lo[i] = flight_lo[--flights], flight_hi[i] = flight_hi[flights],
                flight_gpu[i] = flight_gpu[flights], flight_id[i] = flight_id[flights],
                flight_seq[i] = flight_seq[flights], i--;
    } else
        everything(t, "a kernel");
    pthread_mutex_unlock(&lock);
    n = __sync_add_and_fetch(&started[gpu()], 1);
    for (i = 0; k->args[i]; i++)
        if (k->args[i] == 'A')
            arena[gpu()] = *(ptr *)args[i];
        else if (k->args[i] == 'p')
            give(*(ptr *)args[i]);
        else if (k->args[i] == 'o')
            give(*(ptr *)args[0] + *(long *)args[i]);
    if (gpu() != 1 || n != 150 || !getenv("FAKE_FAILS"))
        return 0;
    return lost = 1, 719;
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
int cublasDestroy_v2(void *handle) { return 0; }
const char *cublasGetStatusString(int status) { return "fake"; }
int cublasSetPointerMode_v2(void *handle, int mode) { return 0; }
static int gemm(void)
{
    pthread_mutex_lock(&lock);
    everything(start(NULL), "a GEMM");
    pthread_mutex_unlock(&lock);
    return 0;
}
int cublasSgemm_v2(void *handle, int ta, int tb, int m, int n, int k, const float *alpha, ptr a,
                   int lda, ptr b, int ldb, const float *beta, ptr c, int ldc)
{
    return give(a), give(b), give(c), gemm();
}
int cublasSgemmStridedBatched(void *handle, int ta, int tb, int m, int n, int k,
                              const float *alpha, ptr a, int lda, long long sa, ptr b, int ldb,
                              long long sb, const float *beta, ptr c, int ldc, long long sc,
                              int count)
{
    return give(a), give(b), give(c), gemm();
}
int cublasGemmEx(void *handle, int ta, int tb, int m, int n, int k, const void *alpha, ptr a,
                 int at, int lda, ptr b, int bt, int ldb, const void *beta, ptr c, int ct, int ldc,
                 int compute, int algorithm)
{
    return give(a), give(b), give(c), gemm();
}
int cublasGemmStridedBatchedEx(void *handle, int ta, int tb, int m, int n, int k,
                               const void *alpha, ptr a, int at, int lda, long long sa, ptr b,
                               int bt, int ldb, long long sb, const void *beta, ptr c, int ct,
                               int ldc, long long sc, int count, int compute, int algorithm)
{
    return give(a), give(b), give(c), gemm();
}
