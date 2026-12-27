/* Finds loads and stores of a step that its kernels do not make.
 *
 * With -fsanitize=thread the C compiler calls a function before each load and
 * store. These are such functions. They stop the program if a kernel loads or
 * stores a byte of the arena that the Kernel IR does not say, or is done
 * without one that it does say. touches.bin has the bytes of each kernel (see
 * touches.rs). The compiler reads this file before the C of the step. */

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define TOUCHES_FN __attribute__((no_sanitize("thread"), noinline))
/* Bytes before and after the arena that no kernel may touch either. */
#define TOUCHES_ZONE (1 << 20)

enum { MAY_LOAD = 1, MAY_STORE = 2, MUST_LOAD = 4, MUST_STORE = 8, LOADED = 16, STORED = 32 };

typedef struct {
    uint64_t lo, hi, bits;
} touches_range;

static uint8_t *touches_at, *touches_bits;
static size_t touches_size;
static uint64_t *touches_file, *touches_next;
/* The kernel that runs and its bytes. */
static int touches_kernel = -1;
static uint64_t touches_count;
static const touches_range *touches_ranges;

void m_watch(void (*watch)(void *on, int done), void *on);

TOUCHES_FN static void touches_stop(const char *what, ptrdiff_t at)
{
    fprintf(stderr, "touches: k%d %s byte %ld of the arena\n", touches_kernel, what, (long)at);
    exit(3);
}

TOUCHES_FN static void touches_range_of(const void *p, size_t n, int store)
{
    ptrdiff_t at = (ptrdiff_t)((uintptr_t)p - (uintptr_t)touches_at);
    if (touches_kernel < 0 || at < -TOUCHES_ZONE || at >= (ptrdiff_t)touches_size + TOUCHES_ZONE)
        return;
    for (; n > 0; n--, at++) {
        /* The status of the step. */
        if (at >= 0 && at < (ptrdiff_t)sizeof(int))
            continue;
        if (at < 0 || at >= (ptrdiff_t)touches_size ||
            !(touches_bits[at] & (store ? MAY_STORE : MAY_LOAD | STORED)))
            touches_stop(store ? "may not store" : "may not load", at);
        touches_bits[at] |= store ? STORED : LOADED;
    }
}

/* Ends kernel `done` - 1 and starts kernel `done`. */
TOUCHES_FN static void touches_watch(void *on, int done)
{
    uint64_t i, at;
    (void)on;
    for (i = 0; touches_kernel >= 0 && i < touches_count; i++) {
        touches_range r = touches_ranges[i];
        for (at = r.lo; at < r.hi; at++) {
            uint8_t b = touches_bits[at];
            if ((b & MUST_LOAD && !(b & LOADED)) || (b & MUST_STORE && !(b & STORED)))
                touches_stop(b & MUST_STORE && !(b & STORED) ? "did not store" : "did not load",
                             (ptrdiff_t)at);
        }
        memset(touches_bits + r.lo, 0, r.hi - r.lo);
    }
    if (done == 0)
        touches_next = touches_file;
    touches_count = *touches_next++;
    touches_ranges = (const touches_range *)touches_next;
    touches_next += 3 * touches_count;
    touches_kernel = touches_count ? done : -1;
    for (i = 0; i < touches_count; i++)
        memset(touches_bits + touches_ranges[i].lo, (int)touches_ranges[i].bits,
               touches_ranges[i].hi - touches_ranges[i].lo);
}

/* The arena of the driver, `size` bytes with a zone around them. */
TOUCHES_FN void *touches_arena(size_t size)
{
    FILE *f = fopen("touches.bin", "rb");
    long bytes;
    if (!f || fseek(f, 0, SEEK_END) || (bytes = ftell(f)) < 0 || fseek(f, 0, SEEK_SET))
        abort();
    touches_size = size;
    touches_bits = (uint8_t *)calloc(1, size);
    touches_file = (uint64_t *)malloc((size_t)bytes);
    touches_at = (uint8_t *)malloc(size + 2 * TOUCHES_ZONE);
    if (!touches_bits || !touches_file || !touches_at ||
        fread(touches_file, 1, (size_t)bytes, f) != (size_t)bytes)
        abort();
    fclose(f);
    touches_at += TOUCHES_ZONE;
    m_watch(touches_watch, NULL);
    return touches_at;
}

TOUCHES_FN static void *touches_copy(void *to, const void *from, size_t n)
{
    touches_range_of(from, n, 0);
    touches_range_of(to, n, 1);
    return memcpy(to, from, n);
}

TOUCHES_FN static void *touches_set(void *to, int v, size_t n)
{
    touches_range_of(to, n, 1);
    return memset(to, v, n);
}

#define TOUCHES_SIZE(n)                                                                      \
    TOUCHES_FN void __tsan_read##n(void *p) { touches_range_of(p, n, 0); }                   \
    TOUCHES_FN void __tsan_write##n(void *p) { touches_range_of(p, n, 1); }                  \
    TOUCHES_FN void __tsan_unaligned_read##n(void *p) { touches_range_of(p, n, 0); }         \
    TOUCHES_FN void __tsan_unaligned_write##n(void *p) { touches_range_of(p, n, 1); }
TOUCHES_SIZE(1)
TOUCHES_SIZE(2)
TOUCHES_SIZE(4)
TOUCHES_SIZE(8)
TOUCHES_SIZE(16)
TOUCHES_FN void __tsan_read_range(void *p, size_t n) { touches_range_of(p, n, 0); }
TOUCHES_FN void __tsan_write_range(void *p, size_t n) { touches_range_of(p, n, 1); }
TOUCHES_FN void __tsan_init(void) {}
TOUCHES_FN void __tsan_func_entry(void *p) { (void)p; }
TOUCHES_FN void __tsan_func_exit(void) {}

/* A convolution takes its room for a thread with these. The step runs on one
 * thread, so they need no atomics, which clang would turn into calls of
 * themselves. */
TOUCHES_FN uint64_t __tsan_atomic64_load(const volatile void *p, int order)
{
    (void)order;
    return *(const volatile uint64_t *)p;
}
TOUCHES_FN uint64_t __tsan_atomic64_fetch_and(volatile void *p, uint64_t v, int order)
{
    uint64_t old = *(volatile uint64_t *)p;
    (void)order;
    *(volatile uint64_t *)p = old & v;
    return old;
}
/* gcc calls the first and clang the second. */
TOUCHES_FN int __tsan_atomic64_compare_exchange_strong(volatile void *p, void *old, uint64_t v,
                                                       int order, int failed)
{
    uint64_t is = *(volatile uint64_t *)p, want = *(uint64_t *)old;
    (void)order, (void)failed;
    *(uint64_t *)old = is;
    if (is == want)
        *(volatile uint64_t *)p = v;
    return is == want;
}
TOUCHES_FN uint64_t __tsan_atomic64_compare_exchange_val(volatile void *p, uint64_t old, uint64_t v,
                                                         int order, int failed)
{
    __tsan_atomic64_compare_exchange_strong(p, &old, v, order, failed);
    return old;
}

/* clang calls these for the copies that it makes itself. */
TOUCHES_FN void *__tsan_memcpy(void *to, const void *from, size_t n)
{
    return touches_copy(to, from, n);
}
TOUCHES_FN void *__tsan_memset(void *to, int v, size_t n)
{
    return touches_set(to, v, n);
}

/* gcc calls nothing before a copy with these. */
#undef memcpy
#undef memset
#define memcpy(to, from, n) touches_copy(to, from, n)
#define memset(to, v, n) touches_set(to, v, n)
