    "kernel void f0(device uint8_t *A_ [[buffer(0)]], constant long *o_ [[buffer(1)]], uint t_ [[thread_position_in_grid]])\n"
    "{\n"
    "    if (t_ >= 32u)\n"
    "        return;\n"
    "    long i0 = t_ / 8u;\n"
    "    long i1 = t_ % 8u;\n"
    "    device float *b0 = (device float *)(A_ + o_[0]);\n"
    "    device const float *b1 = (device const float *)(A_ + o_[1]);\n"
    "    device const float *b2 = (device const float *)(A_ + o_[2]);\n"
    "    device float *b3 = (device float *)(A_ + o_[3]);\n"
    "    device const float *b4 = (device const float *)(A_ + o_[4]);\n"
    "    device float *b5 = (device float *)(A_ + o_[5]);\n"
    "    device const float *b6 = (device const float *)(A_ + o_[6]);\n"
    "    device float *b7 = (device float *)(A_ + o_[7]);\n"
    "    {\n"
    "        float r0 = b0[i0 * 8 + i1];\n"
    "        float r1 = b1[0];\n"
    "        float r2 = r0 * r1;\n"
    "        float r3 = b2[i0 * 8 + i1];\n"
    "        float r4 = r2 + r3;\n"
    "        b0[i0 * 8 + i1] = r4;\n"
    "    }\n"
    "    {\n"
    "        float r5 = b3[i0 * 8 + i1];\n"
    "        float r6 = b1[0];\n"
    "        float r7 = r5 * r6;\n"
    "        float r8 = b4[i0 * 8 + i1];\n"
    "        float r9 = r7 + r8;\n"
    "        b3[i0 * 8 + i1] = r9;\n"
    "    }\n"
    "    {\n"
    "        float r10 = b5[i0 * 8 + i1];\n"
    "        float r11 = b0[i0 * 8 + i1];\n"
    "        float r12 = b6[0];\n"
    "        float r13 = r11 * r12;\n"
    "        float r14 = r10 - r13;\n"
    "        b5[i0 * 8 + i1] = r14;\n"
    "    }\n"
    "    {\n"
    "        float r15 = b7[i0 * 8 + i1];\n"
    "        float r16 = b3[i0 * 8 + i1];\n"
    "        float r17 = b6[0];\n"
    "        float r18 = r16 * r17;\n"
    "        float r19 = r15 - r18;\n"
    "        b7[i0 * 8 + i1] = r19;\n"
    "    }\n"
    "}\n"
    ;

static const long offsets_[8] = {
    320, 896, 576, 448, 704, 64, 832, 192,
};

/* Function, first offset, offset count and threadgroups of each
   kernel, function -1 for kernels that run in C and -2 - g for GEMM g of
   gemms_, 1 if it must wait for the kernels before it and 1 if it has a
   body for FRUGL_MTL_TENSOR. */
static const frugl_mtl_kernel kernels_[1] = {
    {0, 0, 8, 1, 0, 0},
};

/* The GEMMs that run in Metal Performance Shaders. */
static const frugl_mtl_gemm gemms_[1] = {
};

static const frugl_mtl_program program_ = {msl_, 1, 1, kernels_, offsets_, gemms_, 0};
static frugl_mtl mtl_;

void momentum_external(uint8_t *A_, int first, int end)
{
    frugl_mtl_run(&mtl_, &program_, A_, MOMENTUM_ARENA_BYTES, first, end);
}

/* Frees what the GPU holds of the arena A_. Call it before freeing or
   reusing an arena that ran a step. */
void momentum_release(uint8_t *A_)
{
    frugl_mtl_release(&mtl_, A_);
}
