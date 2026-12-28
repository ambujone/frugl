FRUGL_CUDA_KERNEL void frugl_c0ed9e2b2c8f159e(uint8_t *A_, long o0, long o1, long o2, long o3, long o4)
{
    FRUGL_SHARED float acc_[1];
    FRUGL_SHARED float pf_[64];
    unsigned row_ = blockIdx.x, j_ = threadIdx.x;
    long i0 = (long)(row_ / 6u);
    long i1 = (long)(row_ % 6u);
    const float *b0 = (const float *)(A_ + o0);
    float *b1 = (float *)(A_ + o1);
    float *b2 = (float *)(A_ + o2);
    const float *b3 = (const float *)(A_ + o3);
    float *b4 = (float *)(A_ + o4);
    FRUGL_PHASE(0) {
        /* pass 0 */
        float r3 = 0.0f;
        unsigned n_ = j_;
        for (; n_ < 40u; n_ += 64u) {
            long i2 = (long)(n_);
            float r0 = b0[i0 * 240 + i1 * 40 + i2];
            float r2 = r0 * r0;
            r3 = r3 + r2;
        }
        pf_[0 + j_] = r3;
    }
    FRUGL_SYNC;
    FRUGL_PHASE(1) {
        if (j_ < 4u) {
            float v0_ = pf_[0 + j_ * 16u];
            for (unsigned q_ = 1; q_ < 16u; q_++) {
                v0_ = v0_ + pf_[0 + j_ * 16u + q_];
            }
            pf_[0 + j_ * 16u] = v0_;
        }
    }
    FRUGL_SYNC;
    FRUGL_PHASE(2) {
        if (j_ == 0) {
            float v0_ = pf_[0];
            for (unsigned q_ = 1; q_ < 4u; q_++) {
                v0_ = v0_ + pf_[0 + q_ * 16u];
            }
            acc_[0] = v0_;
        }
    }
    FRUGL_SYNC;
    FRUGL_PHASE(3) {
        /* pass 1 */
        float r3 = acc_[0];
        unsigned n_ = j_;
        for (; n_ < 1u; n_ += 64u) {
            float r5 = 40.0f;
            float r6 = r3 / r5;
            float r7 = 1e-6f;
            float r8 = r6 + r7;
            float r10 = 1.0f / sqrtf(r8);
            b1[i0 * 6 + i1] = r8;
            b2[i0 * 6 + i1] = r10;
        }
    }
    FRUGL_SYNC;
    FRUGL_PHASE(4) {
        /* pass 2 */
        float r3 = acc_[0];
        unsigned n_ = j_;
        for (; n_ < 40u; n_ += 64u) {
            long i2 = (long)(n_);
            float r11 = b0[i0 * 240 + i1 * 40 + i2];
            float r12 = b2[i0 * 6 + i1];
            float r13 = r11 * r12;
            float r14 = b3[i2];
            float r15 = r13 * r14;
            b4[i0 * 240 + i1 * 40 + i2] = r15;
        }
    }
}

FRUGL_CUDA_KERNEL void frugl_8e34586308382c98(uint8_t *A_, long o0, long o1, long o2, long o3, long o4, long o5, long o6, long o7)
{
    FRUGL_SHARED float acc_[1];
    FRUGL_SHARED float pf_[64];
    unsigned row_ = blockIdx.x, j_ = threadIdx.x;
    long i0 = (long)(row_ / 6u);
    long i1 = (long)(row_ % 6u);
    const float *b0 = (const float *)(A_ + o0);
    const float *b1 = (const float *)(A_ + o1);
    const float *b2 = (const float *)(A_ + o2);
    float *b3 = (float *)(A_ + o3);
    const float *b4 = (const float *)(A_ + o4);
    const float *b5 = (const float *)(A_ + o5);
    float *b6 = (float *)(A_ + o6);
    float *b7 = (float *)(A_ + o7);
    FRUGL_PHASE(0) {
        /* pass 0 */
        float r6 = 0.0f;
        unsigned n_ = j_;
        for (; n_ < 40u; n_ += 64u) {
            long i2 = (long)(n_);
            float r0 = b0[i0 * 240 + i1 * 40 + i2];
            float r1 = b1[i2];
            float r2 = r0 * r1;
            float r4 = b2[i0 * 240 + i1 * 40 + i2];
            float r5 = r2 * r4;
            r6 = r6 + r5;
            b3[i0 * 240 + i1 * 40 + i2] = r2;
        }
        pf_[0 + j_] = r6;
    }
    FRUGL_SYNC;
    FRUGL_PHASE(1) {
        if (j_ < 4u) {
            float v0_ = pf_[0 + j_ * 16u];
            for (unsigned q_ = 1; q_ < 16u; q_++) {
                v0_ = v0_ + pf_[0 + j_ * 16u + q_];
            }
            pf_[0 + j_ * 16u] = v0_;
        }
    }
    FRUGL_SYNC;
    FRUGL_PHASE(2) {
        if (j_ == 0) {
            float v0_ = pf_[0];
            for (unsigned q_ = 1; q_ < 4u; q_++) {
                v0_ = v0_ + pf_[0 + q_ * 16u];
            }
            acc_[0] = v0_;
        }
    }
    FRUGL_SYNC;
    FRUGL_PHASE(3) {
        /* pass 1 */
        float r6 = acc_[0];
        unsigned n_ = j_;
        for (; n_ < 1u; n_ += 64u) {
            float r8 = b4[i0 * 6 + i1];
            float r9 = b5[i0 * 6 + i1];
            float r10 = r8 / r9;
            float r11 = -0.5f;
            float r12 = r10 * r11;
            float r13 = r6 * r12;
            float r14 = 40.0f;
            float r15 = r13 / r14;
            b6[i0 * 6 + i1] = r15;
        }
    }
    FRUGL_SYNC;
    FRUGL_PHASE(4) {
        /* pass 2 */
        float r6 = acc_[0];
        unsigned n_ = j_;
        for (; n_ < 40u; n_ += 64u) {
            long i2 = (long)(n_);
            float r16 = b3[i0 * 240 + i1 * 40 + i2];
            float r17 = b4[i0 * 6 + i1];
            float r18 = r16 * r17;
            float r19 = b6[i0 * 6 + i1];
            float r20 = b2[i0 * 240 + i1 * 40 + i2];
            float r21 = r19 * r20;
            float r22 = r18 + r21;
            float r26 = r22 + r21;
            b7[i0 * 240 + i1 * 40 + i2] = r26;
        }
    }
}

float norm_step_v(norm_model *model, const void *const *inputs, const float *scalars)
{
    uint8_t *H_ = (uint8_t *)model;
    frugl_cuda_model *m_ = frugl_cuda_begin(H_, NORM_ARENA_BYTES, NORM_NUM_PERSISTENT,
                                            persistent_offset, norm_persistent, 0);
    uint8_t *A_;
    (void)scalars;
    if (!m_)
        return NAN;
    A_ = m_->dev;
    (void)A_;
    frugl_cuda_upload(m_, 1536, inputs[0], 3840);
    frugl_cuda_upload(m_, 5376, inputs[1], 3840);
    /* k0: reduce_sum f32[4,6,1] + div+add f32[4,6,1] + rsqrt f32[4,6,1] + mul+mul f32[4,6,40] */
    FRUGL_LAUNCH(m_, frugl_c0ed9e2b2c8f159e, 24, 64, 5, (A_, 1536L, 17664L, 17792L, 64L, 9216L));
    /* k1: matmul f32[24,8] */
    frugl_cuda_gemm(m_, 0, 0, 1, 24, 8, 40, 1.0f, 9216, 40, 0, 256, 8, 0, 0.0f, 16896, 8, 192);
    /* k2: mul f32[4,6,40] + reduce_sum f32[4,6] + div+mul+mul+div f32[4,6,1] + mul+mul+add+mul+add f32[4,6,40] */
    FRUGL_LAUNCH(m_, frugl_8e34586308382c98, 24, 64, 5, (A_, 5376L, 64L, 1536L, 13056L, 17792L, 17664L, 17920L, 13056L));
    return frugl_cuda_end(m_, H_, 0);
}

int norm_error(const norm_model *model)
{
    return *(const int *)model;
}

const void *norm_output(const norm_model *model, int i)
{
    if (i < 0 || i >= NORM_NUM_OUTPUTS)
        return NULL;
    return frugl_cuda_output((uint8_t *)model, output_offset[i], norm_outputs[i].bytes);
}

void *norm_persistent_data(norm_model *model, int i)
{
    if (i < 0 || i >= NORM_NUM_PERSISTENT)
        return NULL;
    return frugl_cuda_persistent((uint8_t *)model, persistent_offset[i],
                                 norm_persistent[i].bytes, 1);
}

const void *norm_persistent_read(norm_model *model, int i)
{
    if (i < 0 || i >= NORM_NUM_PERSISTENT)
        return NULL;
    return frugl_cuda_persistent((uint8_t *)model, persistent_offset[i],
                                 norm_persistent[i].bytes, 0);
}

int norm_move(norm_model *model, int i, size_t to, size_t from, size_t bytes)
{
    return frugl_cuda_move((uint8_t *)model, persistent_offset[i], to, from, bytes);
}

int norm_save(const norm_model *model, const char *path)
{
    const uint8_t *data[NORM_NUM_PERSISTENT + 1];
    int i;
    for (i = 0; i < NORM_NUM_PERSISTENT; i++) {
        data[i] = (const uint8_t *)frugl_cuda_persistent((uint8_t *)model, persistent_offset[i],
                                 norm_persistent[i].bytes, 0);
        if (!data[i])
            return -1;
    }
    return frugl_save(path, norm_persistent, NORM_NUM_PERSISTENT, data);
}

int norm_load(norm_model *model, const char *path)
{
    uint8_t *data[NORM_NUM_PERSISTENT + 1];
    int i;
    for (i = 0; i < NORM_NUM_PERSISTENT; i++) {
        data[i] = (uint8_t *)frugl_cuda_persistent((uint8_t *)model, persistent_offset[i],
                                 norm_persistent[i].bytes, 1);
        if (!data[i])
            return -1;
    }
    return frugl_load(path, norm_persistent, NORM_NUM_PERSISTENT, data);
}

int norm_reserve(void *arena, size_t bytes)
{
    return frugl_cuda_arena((uint8_t *)arena, bytes) ? FRUGL_OK : FRUGL_ERR_GPU;
}

void norm_release(void *arena)
{
    frugl_cuda_release((uint8_t *)arena);
}

int norm_device(int gpu)
{
    return frugl_cuda_device(gpu);
}
