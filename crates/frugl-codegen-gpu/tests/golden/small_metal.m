    "kernel void f0(device uint8_t *A_ [[buffer(0)]], constant long *o_ [[buffer(1)]],\n"
    "    uint g_ [[threadgroup_position_in_grid]], uint s_ [[simdgroup_index_in_threadgroup]],\n"
    "    uint l_ [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    threadgroup float red_[8];\n"
    "    uint row_ = g_;\n"
    "    uint j_ = s_ % 8u * 32u + l_;\n"
    "    uint q_ = s_ - s_ % 8u;\n"
    "    device float *b0 = (device float *)(A_ + o_[0]);\n"
    "    device const float *b1 = (device const float *)(A_ + o_[1]);\n"
    "    device float *b2 = (device float *)(A_ + o_[2]);\n"
    "    device float *b3 = (device float *)(A_ + o_[3]);\n"
    "    device float *b4 = (device float *)(A_ + o_[4]);\n"
    "    device const float *b5 = (device const float *)(A_ + o_[5]);\n"
    "    device const float *b6 = (device const float *)(A_ + o_[6]);\n"
    "    device const float *b7 = (device const float *)(A_ + o_[7]);\n"
    "    device float *b8 = (device float *)(A_ + o_[8]);\n"
    "    device float *b9 = (device float *)(A_ + o_[9]);\n"
    "    /* pass 0 */\n"
    "    for (uint n0_ = j_; n0_ < 600u; n0_ += 256u) {\n"
    "        long i0 = 0;\n"
    "        long i1 = 0;\n"
    "        long i2 = n0_ % 600u;\n"
    "        float r0 = b0[i0 * 600 + i1 * 600 + i2];\n"
    "        float r1 = b1[i0 * 600 + i1 * 600 + i2];\n"
    "        float r2 = r0 + r1;\n"
    "        b2[i0 * 600 + i1 * 600 + i2] = r2;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "    /* pass 1 */\n"
    "    float r6 = 0.0f;\n"
    "    for (uint n1_ = j_; n1_ < 600u; n1_ += 256u) {\n"
    "        long i0 = 0;\n"
    "        long i1 = 0;\n"
    "        long i2 = n1_ % 600u;\n"
    "        float r3 = b2[i0 * 600 + i1 * 600 + i2];\n"
    "        float r4 = b2[i0 * 600 + i1 * 600 + i2];\n"
    "        float r5 = r3 * r4;\n"
    "        r6 = r6 + r5;\n"
    "    }\n"
    "    r6 = frugl_simd_sum(r6);\n"
    "    if (l_ == 0) {\n"
    "        red_[0 + s_] = r6;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "    r6 = red_[0 + q_];\n"
    "    r6 = r6 + red_[0 + q_ + 1];\n"
    "    r6 = r6 + red_[0 + q_ + 2];\n"
    "    r6 = r6 + red_[0 + q_ + 3];\n"
    "    r6 = r6 + red_[0 + q_ + 4];\n"
    "    r6 = r6 + red_[0 + q_ + 5];\n"
    "    r6 = r6 + red_[0 + q_ + 6];\n"
    "    r6 = r6 + red_[0 + q_ + 7];\n"
    "    /* pass 2 */\n"
    "    for (uint n2_ = j_; n2_ < 1u; n2_ += 256u) {\n"
    "        long i0 = 0;\n"
    "        long i1 = 0;\n"
    "        b3[i0 + i1] = r6;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "    /* pass 3 */\n"
    "    for (uint n3_ = j_; n3_ < 1u; n3_ += 256u) {\n"
    "        long i0 = 0;\n"
    "        long i1 = 0;\n"
    "        long i2 = 0;\n"
    "        float r7 = b3[i0 + i1 + i2];\n"
    "        float r8 = 600.0f;\n"
    "        float r9 = r7 / r8;\n"
    "        float r10 = 1e-6f;\n"
    "        float r11 = r9 + r10;\n"
    "        float r12 = 1.0f / sqrtf(r11);\n"
    "        b4[i0 + i1 + i2] = r12;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "    /* pass 4 */\n"
    "    for (uint n4_ = j_; n4_ < 600u; n4_ += 256u) {\n"
    "        long i0 = 0;\n"
    "        long i1 = 0;\n"
    "        long i2 = n4_ % 600u;\n"
    "        float r13 = b2[i0 * 600 + i1 * 600 + i2];\n"
    "        float r14 = b4[i0 + i1];\n"
    "        float r15 = r13 * r14;\n"
    "        b0[i0 * 600 + i1 * 600 + i2] = r15;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "    /* pass 5 */\n"
    "    for (uint n5_ = j_; n5_ < 300u; n5_ += 256u) {\n"
    "        long i0 = 0;\n"
    "        long i1 = 0;\n"
    "        long i2 = n5_ % 300u;\n"
    "        float r16 = b0[i0 * 600 + i1 * 600 + i2];\n"
    "        float r17 = b5[i0 * 300 + i1 * 300 + i2];\n"
    "        float r18 = r16 * r17;\n"
    "        float r19 = b6[i0 * 600 + i1 * 600 + i2];\n"
    "        float r20 = b7[i0 * 300 + i1 * 300 + i2];\n"
    "        float r21 = r19 * r20;\n"
    "        float r22 = r18 - r21;\n"
    "        b8[i0 * 300 + i1 * 300 + i2] = r22;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "    /* pass 6 */\n"
    "    for (uint n6_ = j_; n6_ < 300u; n6_ += 256u) {\n"
    "        long i0 = 0;\n"
    "        long i1 = 0;\n"
    "        long i2 = n6_ % 300u;\n"
    "        float r23 = b0[i0 * 600 + i1 * 600 + i2];\n"
    "        float r24 = b7[i0 * 300 + i1 * 300 + i2];\n"
    "        float r25 = r23 * r24;\n"
    "        float r26 = b6[i0 * 600 + i1 * 600 + i2];\n"
    "        float r27 = b5[i0 * 300 + i1 * 300 + i2];\n"
    "        float r28 = r26 * r27;\n"
    "        float r29 = r25 + r28;\n"
    "        b9[i0 * 300 + i1 * 300 + i2] = r29;\n"
    "    }\n"
    "}\n"
    ;

static const long offsets_[10] = {
    64, 2496, 4928, 12224, 12224, 7360, 1264, 8576,
    9792, 11008,
};

/* Function, first offset, offset count and threadgroups of each
   kernel, function -1 for kernels that run in C and -2 - g for GEMM g of
   gemms_, 1 if it must wait for the kernels before it and 1 if it has a
   body for FRUGL_MTL_TENSOR. */
static const frugl_mtl_kernel kernels_[1] = {
    {0, 0, 10, 1, 0, 0},
};

/* The GEMMs that run in Metal Performance Shaders. */
static const frugl_mtl_gemm gemms_[1] = {
};

static const frugl_mtl_program program_ = {msl_, 1, 1, kernels_, offsets_, gemms_, 0};
static frugl_mtl mtl_;

void small_external(uint8_t *A_, int first, int end)
{
    frugl_mtl_run(&mtl_, &program_, A_, SMALL_ARENA_BYTES, first, end);
}

/* Frees what the GPU holds of the arena A_. Call it before freeing or
   reusing an arena that ran a step. */
void small_release(uint8_t *A_)
{
    frugl_mtl_release(&mtl_, A_);
}
