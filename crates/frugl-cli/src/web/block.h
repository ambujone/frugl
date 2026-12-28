/* Room for one packed block of each operand of the portable GEMM. Only one
 * caller has it at a time: a convolution may run a GEMM on what it holds. */
static int taken;

void *malloc(size_t bytes)
{
    static _Alignas(16) uint8_t block[sizeof(float) * (FRUGL_MC + FRUGL_COLS) * FRUGL_KC + 64];
    if (taken || bytes > sizeof block)
        return NULL;
    taken = 1;
    return block;
}

void free(void *p)
{
    if (p)
        taken = 0;
}
