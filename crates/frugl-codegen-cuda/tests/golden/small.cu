__global__ void small_f0(uint8_t *A_, long o0, long o1, long o2, long o3, long o4, long o5, long o6, long o7, long o8, long o9)
{
    FRUGL_SHARED float acc_[1];
    FRUGL_SHARED float pf_[256];
    unsigned row_ = blockIdx.x, j_ = threadIdx.x;
    float *b0 = (float *)(A_ + o0);
    const float *b1 = (const float *)(A_ + o1);
    float *b2 = (float *)(A_ + o2);
    float *b3 = (float *)(A_ + o3);
    float *b4 = (float *)(A_ + o4);
    const float *b5 = (const float *)(A_ + o5);
    const float *b6 = (const float *)(A_ + o6);
    const float *b7 = (const float *)(A_ + o7);
    float *b8 = (float *)(A_ + o8);
    float *b9 = (float *)(A_ + o9);
    FRUGL_PHASE(0) {
        /* pass 0 */
        unsigned n_ = j_;
        for (; n_ < 600u; n_ += 256u) {
            long i0 = (long)(0);
            long i1 = (long)(0);
            long i2 = (long)(n_ % 600u);
            float r0 = b0[i0 * 600 + i1 * 600 + i2];
            float r1 = b1[i0 * 600 + i1 * 600 + i2];
            float r2 = r0 + r1;
            b2[i0 * 600 + i1 * 600 + i2] = r2;
        }
    }
    FRUGL_SYNC;
    FRUGL_PHASE(1) {
        /* pass 1 */
        float r6 = 0.0f;
        unsigned n_ = j_;
        for (; n_ < 600u; n_ += 256u) {
            long i0 = (long)(0);
            long i1 = (long)(0);
            long i2 = (long)(n_ % 600u);
            float r3 = b2[i0 * 600 + i1 * 600 + i2];
            float r4 = b2[i0 * 600 + i1 * 600 + i2];
            float r5 = r3 * r4;
            r6 = r6 + r5;
        }
        pf_[0 + j_] = r6;
    }
    FRUGL_SYNC;
    FRUGL_PHASE(2) {
        if (j_ < 16u) {
            float v0_ = pf_[0 + j_ * 16u];
            for (unsigned q_ = 1; q_ < 16u; q_++) {
                v0_ = v0_ + pf_[0 + j_ * 16u + q_];
            }
            pf_[0 + j_ * 16u] = v0_;
        }
    }
    FRUGL_SYNC;
    FRUGL_PHASE(3) {
        if (j_ == 0) {
            float v0_ = pf_[0];
            for (unsigned q_ = 1; q_ < 16u; q_++) {
                v0_ = v0_ + pf_[0 + q_ * 16u];
            }
            acc_[0] = v0_;
        }
    }
    FRUGL_SYNC;
    FRUGL_PHASE(4) {
        /* pass 2 */
        float r6 = acc_[0];
        unsigned n_ = j_;
        for (; n_ < 1u; n_ += 256u) {
            long i0 = (long)(0);
            long i1 = (long)(0);
            b3[i0 + i1] = r6;
        }
    }
    FRUGL_SYNC;
    FRUGL_PHASE(5) {
        /* pass 3 */
        float r6 = acc_[0];
        unsigned n_ = j_;
        for (; n_ < 1u; n_ += 256u) {
            long i0 = (long)(0);
            long i1 = (long)(0);
            long i2 = (long)(0);
            float r7 = b3[i0 + i1 + i2];
            float r8 = 600.0f;
            float r9 = r7 / r8;
            float r10 = 1e-6f;
            float r11 = r9 + r10;
            float r12 = 1.0f / sqrtf(r11);
            b4[i0 + i1 + i2] = r12;
        }
    }
    FRUGL_SYNC;
    FRUGL_PHASE(6) {
        /* pass 4 */
        float r6 = acc_[0];
        unsigned n_ = j_;
        for (; n_ < 600u; n_ += 256u) {
            long i0 = (long)(0);
            long i1 = (long)(0);
            long i2 = (long)(n_ % 600u);
            float r13 = b2[i0 * 600 + i1 * 600 + i2];
            float r14 = b4[i0 + i1];
            float r15 = r13 * r14;
            b0[i0 * 600 + i1 * 600 + i2] = r15;
        }
    }
    FRUGL_SYNC;
    FRUGL_PHASE(7) {
        /* pass 5 */
        float r6 = acc_[0];
        unsigned n_ = j_;
        for (; n_ < 300u; n_ += 256u) {
            long i0 = (long)(0);
            long i1 = (long)(0);
            long i2 = (long)(n_ % 300u);
            float r16 = b0[i0 * 600 + i1 * 600 + i2];
            float r17 = b5[i0 * 300 + i1 * 300 + i2];
            float r18 = r16 * r17;
            float r19 = b6[i0 * 600 + i1 * 600 + i2];
            float r20 = b7[i0 * 300 + i1 * 300 + i2];
            float r21 = r19 * r20;
            float r22 = r18 - r21;
            b8[i0 * 300 + i1 * 300 + i2] = r22;
        }
    }
    FRUGL_SYNC;
    FRUGL_PHASE(8) {
        /* pass 6 */
        float r6 = acc_[0];
        unsigned n_ = j_;
        for (; n_ < 300u; n_ += 256u) {
            long i0 = (long)(0);
            long i1 = (long)(0);
            long i2 = (long)(n_ % 300u);
            float r23 = b0[i0 * 600 + i1 * 600 + i2];
            float r24 = b7[i0 * 300 + i1 * 300 + i2];
            float r25 = r23 * r24;
            float r26 = b6[i0 * 600 + i1 * 600 + i2];
            float r27 = b5[i0 * 300 + i1 * 300 + i2];
            float r28 = r26 * r27;
            float r29 = r25 + r28;
            b9[i0 * 300 + i1 * 300 + i2] = r29;
        }
    }
}

float small_step_v(small_model *model, const void *const *inputs, const float *scalars)
{
    uint8_t *H_ = (uint8_t *)model;
    frugl_cuda_model *m_ = frugl_cuda_begin(H_, SMALL_ARENA_BYTES, SMALL_NUM_PERSISTENT,
                                            persistent_offset, small_persistent);
    uint8_t *A_;
    (void)scalars;
    if (!m_)
        return NAN;
    A_ = m_->dev;
    (void)A_;
    frugl_cuda_upload(m_, 2496, inputs[0], 2400);
    frugl_cuda_upload(m_, 7360, inputs[1], 1200);
    frugl_cuda_upload(m_, 8576, inputs[2], 1200);
    /* k0: add f32[1,1,600] + reduce_sum f32[1,1,1] + div+add+rsqrt f32[1,1,1] + mul f32[1,1,600] + mul+mul+sub f32[1,1,300] + mul+mul+add f32[1,1,300] */
    FRUGL_LAUNCH(m_, small_f0, 1, 256, 9, (A_, 64L, 2496L, 4928L, 12224L, 12224L, 7360L, 1264L, 8576L, 9792L, 11008L));
    return frugl_cuda_end(m_, H_, 0);
}

int small_error(const small_model *model)
{
    return *(const int *)model;
}

const void *small_output(const small_model *model, int i)
{
    if (i < 0 || i >= SMALL_NUM_OUTPUTS)
        return NULL;
    return frugl_cuda_output((uint8_t *)model, output_offset[i], small_outputs[i].bytes);
}

void *small_persistent_data(small_model *model, int i)
{
    if (i < 0 || i >= SMALL_NUM_PERSISTENT)
        return NULL;
    return frugl_cuda_persistent((uint8_t *)model, persistent_offset[i],
                                 small_persistent[i].bytes, 1);
}

int small_save(const small_model *model, const char *path)
{
    const uint8_t *data[SMALL_NUM_PERSISTENT + 1];
    int i;
    for (i = 0; i < SMALL_NUM_PERSISTENT; i++) {
        data[i] = (const uint8_t *)frugl_cuda_persistent((uint8_t *)model, persistent_offset[i],
                                 small_persistent[i].bytes, 0);
        if (!data[i])
            return -1;
    }
    return frugl_save(path, small_persistent, SMALL_NUM_PERSISTENT, data);
}

int small_load(small_model *model, const char *path)
{
    uint8_t *data[SMALL_NUM_PERSISTENT + 1];
    int i;
    for (i = 0; i < SMALL_NUM_PERSISTENT; i++) {
        data[i] = (uint8_t *)frugl_cuda_persistent((uint8_t *)model, persistent_offset[i],
                                 small_persistent[i].bytes, 1);
        if (!data[i])
            return -1;
    }
    return frugl_load(path, small_persistent, SMALL_NUM_PERSISTENT, data);
}

int small_reserve(void *arena, size_t bytes)
{
    return frugl_cuda_arena((uint8_t *)arena, bytes) ? FRUGL_OK : FRUGL_ERR_GPU;
}

void small_release(void *arena)
{
    frugl_cuda_release((uint8_t *)arena);
}
