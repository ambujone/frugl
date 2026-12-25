/* Finds data races between the threads of an emulated kernel.
 *
 * With -fsanitize=thread the C compiler calls a function before each load
 * and store. These are such functions. They keep who touched each byte of
 * memory in a launch and stop the program if two threads touch the same byte,
 * one of them to write it, with no wait between them: threads of different
 * blocks never wait for each other and those of a block do between two
 * phases. They also stop it at a load of shared memory that no thread of the
 * block has stored and at a load of 16 bytes from an address that is no
 * multiple of 16, which a GPU does not allow. A model includes this at the end of frugl_cuda.h. */

#define RACES_FN __attribute__((no_sanitize("thread")))
#define RACES_SLOTS (1u << 22)

typedef struct {
    uintptr_t at;
    unsigned launch;
    /* The last store and the loads of the last phase that had one. */
    int stored, w_block, w_phase, w_thread;
    int loaded, r_block, r_phase, r_thread, r_blocks, r_threads;
} races_byte;

static races_byte *races;
static unsigned races_launch, races_used;
static int races_on;
static const char *races_kernel;
static const uint8_t *races_status;
extern char __bss_start, _end;

RACES_FN static void races_start(const char *kernel, const uint8_t *arena)
{
    if (!races)
        races = (races_byte *)calloc(RACES_SLOTS, sizeof *races);
    if (!races)
        abort();
    races_kernel = kernel;
    races_status = arena;
    races_used = 0;
    races_launch++;
}

RACES_FN static void races_stop(const char *what, const races_byte *b, uintptr_t at)
{
    fprintf(stderr,
            "race: %s in %s, launch %u, byte %ld of the arena: block %u phase %d thread %u, "
            "stored by block %d phase %d thread %d, loaded by block %d phase %d thread %d\n",
            what, races_kernel, races_launch, (long)(at - (uintptr_t)races_status), blockIdx.x,
            frugl_cuda_phase, threadIdx.x, b->stored ? b->w_block : -1, b->w_phase, b->w_thread,
            b->loaded ? b->r_block : -1, b->r_phase, b->r_thread);
    exit(3);
}

RACES_FN static void races_aligned(const void *p)
{
    if ((uintptr_t)p % 16 == 0)
        return;
    fprintf(stderr, "race: a load of 16 bytes at an odd address in %s, launch %u\n", races_kernel,
            races_launch);
    exit(3);
}

RACES_FN static void races_touch(uintptr_t at, int write)
{
    int block = (int)blockIdx.x, thread = (int)threadIdx.x, phase = frugl_cuda_phase;
    int shared = at >= (uintptr_t)&__bss_start && at < (uintptr_t)&_end;
    uintptr_t here = (uintptr_t)__builtin_frame_address(0);
    unsigned h = (unsigned)((at * 0x9E3779B97F4A7C15ull) >> 42) % RACES_SLOTS;
    races_byte *b;
    /* The stack, the place of the thread and the step status, which every
     * thread that fails sets. */
    if (at + (1 << 23) > here && at < here + (1 << 23))
        return;
    if ((at >= (uintptr_t)&blockIdx && at < (uintptr_t)(&blockIdx + 1)) ||
        (at >= (uintptr_t)&threadIdx && at < (uintptr_t)(&threadIdx + 1)) ||
        (at >= (uintptr_t)&gridDim && at < (uintptr_t)(&gridDim + 1)) ||
        (at >= (uintptr_t)&blockDim && at < (uintptr_t)(&blockDim + 1)) ||
        (at >= (uintptr_t)&frugl_cuda_phase && at < (uintptr_t)(&frugl_cuda_phase + 1)))
        return;
    if (at - (uintptr_t)races_status < 8 || at - (uintptr_t)&races_on < sizeof races_on)
        return;
    while (races[h].launch == races_launch && races[h].at != at)
        h = (h + 1) % RACES_SLOTS;
    b = &races[h];
    if (b->launch != races_launch) {
        if (++races_used > RACES_SLOTS / 2) {
            fprintf(stderr, "races.h: a kernel touches too much memory\n");
            exit(4);
        }
        memset(b, 0, sizeof *b);
        b->at = at;
        b->launch = races_launch;
    }
    if (shared && (b->stored ? b->w_block : b->loaded ? b->r_block : block) != block)
        b->stored = b->loaded = 0;
    if (shared && !write && !b->stored)
        races_stop("a load of shared memory that is not set", b, at);
    if (b->stored && (b->w_block != block || (b->w_phase == phase && b->w_thread != thread)))
        races_stop(write ? "two stores" : "a load after a store", b, at);
    if (write) {
        if (b->loaded && (b->r_blocks || b->r_block != block ||
                          (b->r_phase == phase && (b->r_threads || b->r_thread != thread))))
            races_stop("a store after a load", b, at);
        b->stored = 1;
        b->w_block = block;
        b->w_phase = phase;
        b->w_thread = thread;
    } else {
        if (b->loaded && b->r_block != block)
            b->r_blocks = 1;
        if (!b->loaded || b->r_phase != phase || b->r_block != block)
            b->r_threads = 0;
        else if (b->r_thread != thread)
            b->r_threads = 1;
        b->loaded = 1;
        b->r_block = block;
        b->r_phase = phase;
        b->r_thread = thread;
    }
}

RACES_FN static void races_range(const void *p, size_t n, int write)
{
    size_t i;
    for (i = 0; races_on && i < n; i++)
        races_touch((uintptr_t)p + i, write);
}

#define RACES_SIZE(n)                                                                        \
    RACES_FN void __tsan_read##n(void *p) { races_range(p, n, 0); }                          \
    RACES_FN void __tsan_write##n(void *p) { races_range(p, n, 1); }                         \
    RACES_FN void __tsan_unaligned_read##n(void *p) { races_range(p, n, 0); }                \
    RACES_FN void __tsan_unaligned_write##n(void *p) { races_range(p, n, 1); }
RACES_SIZE(1)
RACES_SIZE(2)
RACES_SIZE(4)
RACES_SIZE(8)
RACES_SIZE(16)
RACES_FN void __tsan_read_range(void *p, size_t n) { races_range(p, n, 0); }
RACES_FN void __tsan_write_range(void *p, size_t n) { races_range(p, n, 1); }
RACES_FN void __tsan_init(void) {}
RACES_FN void __tsan_func_entry(void *p) { (void)p; }
RACES_FN void __tsan_func_exit(void) {}

/* The threads that drive several GPUs wait for each other with these. */
RACES_FN unsigned __tsan_atomic32_load(const volatile void *p, int order)
{
    (void)order;
    return __atomic_load_n((const volatile unsigned *)p, __ATOMIC_SEQ_CST);
}
RACES_FN void __tsan_atomic32_store(volatile void *p, unsigned v, int order)
{
    (void)order;
    __atomic_store_n((volatile unsigned *)p, v, __ATOMIC_SEQ_CST);
}
#define RACES_ATOMIC(name, op)                                                               \
    RACES_FN unsigned __tsan_atomic32_##name(volatile void *p, unsigned v, int order)        \
    {                                                                                        \
        (void)order;                                                                         \
        return op((volatile unsigned *)p, v, __ATOMIC_SEQ_CST);                              \
    }
RACES_ATOMIC(exchange, __atomic_exchange_n)
RACES_ATOMIC(fetch_add, __atomic_fetch_add)
RACES_ATOMIC(fetch_sub, __atomic_fetch_sub)
