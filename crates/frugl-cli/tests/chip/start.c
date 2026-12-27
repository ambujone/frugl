/* Starts a program without an operating system on a Cortex-M33 in QEMU. What
 * it prints and its end go to QEMU by semihosting. */
#include <stdint.h>

extern uint32_t data_from, data_start, data_end, bss_start, bss_end, stack_top;
int main(void);

static int host(int call, const void *with)
{
    register int r0 __asm__("r0") = call;
    register const void *r1 __asm__("r1") = with;
    __asm__ volatile("bkpt 0xab" : "+r"(r0) : "r"(r1) : "memory");
    return r0;
}

void print(const char *text)
{
    host(4, text);
}

static void stop(int code)
{
    uint32_t with[2] = {0x20026, (uint32_t)code};
    host(0x20, with);
    for (;;) {
    }
}

static void fault(void)
{
    print("the processor stopped at a fault\n");
    stop(1);
}

#define PAINT 0xA5A5A5A5u
static uint32_t *lowest;

/* Fills the free stack below the caller, so that `deepest` can tell how much
 * of it calls used since. */
void paint(void)
{
    uint32_t *sp, *p;
    __asm__ volatile("mov %0, sp" : "=r"(sp));
    lowest = sp - 16384;
    for (p = lowest; p < sp - 16; p++)
        *p = PAINT;
}

uint32_t deepest(void)
{
    uint32_t *sp, *p = lowest;
    __asm__ volatile("mov %0, sp" : "=r"(sp));
    while (*p == PAINT)
        p++;
    return (uint32_t)(sp - p) * 4;
}

void reset(void)
{
    uint32_t *from = &data_from, *to;
    /* The FPU is off after a reset. */
    *(volatile uint32_t *)0xE000ED88 |= 0xFu << 20;
    __asm__ volatile("dsb\nisb");
    for (to = &data_start; to < &data_end;)
        *to++ = *from++;
    for (to = &bss_start; to < &bss_end;)
        *to++ = 0;
    stop(main());
}

__attribute__((section(".vectors"), used)) const void *const vectors[16] = {
    &stack_top, reset, fault, fault, fault, fault, fault, fault, 0, 0, 0, fault, fault, 0, fault, fault,
};
