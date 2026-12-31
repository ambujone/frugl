FRUGL_CUDA_KERNEL void frugl_87c267240b9a8c8d(uint8_t *A_, long o0, long o1)
{
    unsigned t_ = (unsigned)blockIdx.x * 256u + threadIdx.x;
    if (t_ >= 36u)
        return;
    long i0 = (long)(t_ / 12u);
    long i1 = (long)(t_ % 12u);
    const float *b0 = (const float *)(A_ + o0);
    float *b1 = (float *)(A_ + o1);
    float r0 = b0[i0 * 12 + i1];
    float r1 = fabsf(r0);
    float r2 = -r1;
    b1[i0 * 12 + i1] = r2;
}

FRUGL_CUDA_KERNEL void frugl_7094030bd6459df7(uint8_t *A_, long o0, long o1, long o2, long o3)
{
    unsigned t_ = (unsigned)blockIdx.x * 64u + threadIdx.x;
    if (t_ >= 24u)
        return;
    long i0 = (long)(t_ / 8u);
    long i1 = (long)(t_ % 8u);
    const float *b0 = (const float *)(A_ + o0);
    const float *b1 = (const float *)(A_ + o1);
    const float *b2 = (const float *)(A_ + o2);
    float *b3 = (float *)(A_ + o3);
    float b4[2] = {0};
    for (long i2 = 0; i2 < 12; i2++) {
        float r7 = 0.0f;
        {
            float r0 = b0[i0 * 12 + i2];
            float r1 = expf(r0);
            float r2 = 0.0f;
            float r3 = fabsf(r1);
            float r4 = 7.888609e-31f;
            int r5 = r3 < r4;
            float r6 = r5 ? r2 : r1;
            r7 = r7 + r6;
        }
        float r22 = 0.0f;
        {
            for (long i3 = 0; i3 < 2; i3++) {
                float r8 = b4[i3];
                float r9 = r8 * r7;
                int32_t r10 = (int32_t)i2;
                int32_t r11 = 0;
                int r12 = r10 == r11;
                float r13 = 0.0f;
                float r15 = fabsf(r9);
                float r16 = 7.888609e-31f;
                int r17 = r15 < r16;
                float r18 = r17 ? r13 : r9;
                float r19 = r12 ? r13 : r18;
                float r20 = b1[i0 * 24 + i2 * 2 + i3];
                float r21 = r20 * r19;
                r22 = r22 + r21;
                b4[i3] = r19;
            }
        }
        float r25 = 0.0f;
        {
            float r23 = b2[i0 * 96 + i1 + i2 * 8];
            float r24 = r23 - r22;
            r25 = r25 + r24;
            b3[i0 * 96 + i1 + i2 * 8] = r24;
        }
        {
            for (long i3 = 0; i3 < 2; i3++) {
                float r26 = b1[i0 * 24 + i2 * 2 + i3];
                float r27 = r26 * r25;
                b4[i3] = b4[i3] + r27;
            }
        }
    }
}

FRUGL_CUDA_KERNEL void frugl_c59e560d412c69dd(uint8_t *A_, long o0, long o1, long o2, long o3)
{
    unsigned t_ = (unsigned)blockIdx.x * 64u + threadIdx.x;
    if (t_ >= 24u)
        return;
    long i0 = (long)(t_ / 8u);
    long i1 = (long)(t_ % 8u);
    const float *b0 = (const float *)(A_ + o0);
    const float *b1 = (const float *)(A_ + o1);
    const float *b2 = (const float *)(A_ + o2);
    float *b3 = (float *)(A_ + o3);
    float b4[2] = {0};
    for (long i2 = 0; i2 < 12; i2++) {
        float r7 = 0.0f;
        float r9 = 0.0f;
        {
            float r0 = b0[i0 * 12 + i2];
            float r1 = expf(r0);
            float r2 = 0.0f;
            float r3 = fabsf(r1);
            float r4 = 7.888609e-31f;
            int r5 = r3 < r4;
            float r6 = r5 ? r2 : r1;
            float r8 = b1[i0 * 96 + i1 + i2 * 8];
            r7 = r7 + r6;
            r9 = r9 + r8;
        }
        float r27 = 0.0f;
        {
            for (long i3 = 0; i3 < 2; i3++) {
                float r10 = b4[i3];
                float r11 = r10 * r7;
                int32_t r12 = (int32_t)i2;
                int32_t r13 = 0;
                int r14 = r12 == r13;
                float r15 = 0.0f;
                float r17 = fabsf(r11);
                float r18 = 7.888609e-31f;
                int r19 = r17 < r18;
                float r20 = r19 ? r15 : r11;
                float r21 = r14 ? r15 : r20;
                float r22 = b2[i0 * 24 + i2 * 2 + i3];
                float r23 = r22 * r9;
                float r24 = r21 + r23;
                float r26 = r22 * r24;
                r27 = r27 + r26;
                b4[i3] = r24;
            }
        }
        {
            b3[i0 * 96 + i1 + i2 * 8] = r27;
        }
    }
}

FRUGL_CUDA_KERNEL void frugl_9626fdc60f421ac5(uint8_t *A_, long o0, long o1, long o2, long o3)
{
    unsigned t_ = (unsigned)blockIdx.x * 64u + threadIdx.x;
    if (t_ >= 24u)
        return;
    long i0 = (long)(t_ / 8u);
    long i1 = (long)(t_ % 8u);
    const float *b0 = (const float *)(A_ + o0);
    const float *b1 = (const float *)(A_ + o1);
    const float *b2 = (const float *)(A_ + o2);
    float *b3 = (float *)(A_ + o3);
    float b4[2] = {0};
    for (long i2 = 0; i2 < 12; i2++) {
        float r7 = 0.0f;
        {
            float r0 = b0[i0 * 12 + i2 * -1];
            float r1 = expf(r0);
            float r2 = 0.0f;
            float r3 = fabsf(r1);
            float r4 = 7.888609e-31f;
            int r5 = r3 < r4;
            float r6 = r5 ? r2 : r1;
            r7 = r7 + r6;
        }
        float r22 = 0.0f;
        {
            for (long i3 = 0; i3 < 2; i3++) {
                float r8 = b4[i3];
                float r9 = r8 * r7;
                int32_t r10 = (int32_t)i2;
                int32_t r11 = 0;
                int r12 = r10 == r11;
                float r13 = 0.0f;
                float r15 = fabsf(r9);
                float r16 = 7.888609e-31f;
                int r17 = r15 < r16;
                float r18 = r17 ? r13 : r9;
                float r19 = r12 ? r13 : r18;
                float r20 = b1[i0 * 24 + i2 * -2 + i3];
                float r21 = r20 * r19;
                r22 = r22 + r21;
                b4[i3] = r19;
            }
        }
        float r25 = 0.0f;
        {
            float r23 = b2[i0 * 96 + i1 + i2 * -8];
            float r24 = r23 - r22;
            r25 = r25 + r24;
            b3[i0 * 96 + i1 + i2 * -8] = r24;
        }
        {
            for (long i3 = 0; i3 < 2; i3++) {
                float r26 = b1[i0 * 24 + i2 * -2 + i3];
                float r27 = r26 * r25;
                b4[i3] = b4[i3] + r27;
            }
        }
    }
}

#endif

float short_state_step_v(short_state_model *model, const void *const *inputs, const float *scalars)
{
    uint8_t *H_ = (uint8_t *)model;
    frugl_cuda_model *m_ = frugl_cuda_begin(H_, SHORT_STATE_ARENA_BYTES, SHORT_STATE_NUM_PERSISTENT,
                                            persistent_offset, short_state_persistent, 0);
    uint8_t *A_;
    (void)scalars;
    if (!m_)
        return NAN;
    A_ = m_->dev;
    (void)A_;
    frugl_cuda_upload(m_, 4672, inputs[0], 288);
    frugl_cuda_upload(m_, 64, inputs[1], 1152);
    frugl_cuda_upload(m_, 4992, inputs[2], 144);
    /* k0: abs+neg f32[3,12] */
    FRUGL_RUN(frugl_87c267240b9a8c8d, 1, 256, 1, 4992L, 5184L);
    /* k1: decay_solve f32[3,12,8] */
    FRUGL_RUN(frugl_7094030bd6459df7, 1, 64, 1, 5184L, 4672L, 64L, 1216L);
    /* k2: decay_mul f32[3,12,8] */
    FRUGL_RUN(frugl_c59e560d412c69dd, 1, 64, 1, 5184L, 1216L, 4672L, 2368L);
    /* k3: decay_solve f32[3,12,8] */
    FRUGL_RUN(frugl_9626fdc60f421ac5, 1, 64, 1, 5228L, 4760L, 416L, 3872L);
    return frugl_cuda_end(m_, H_, 0);
}

int short_state_error(const short_state_model *model)
{
    return *(const int *)model;
}

const void *short_state_output(const short_state_model *model, int i)
{
    if (i < 0 || i >= SHORT_STATE_NUM_OUTPUTS)
        return NULL;
    return frugl_cuda_output((uint8_t *)model, output_offset[i], short_state_outputs[i].bytes);
}

void *short_state_persistent_data(short_state_model *model, int i)
{
    if (i < 0 || i >= SHORT_STATE_NUM_PERSISTENT)
        return NULL;
    return frugl_cuda_persistent((uint8_t *)model, persistent_offset[i],
                                 short_state_persistent[i].bytes, 1);
}

const void *short_state_persistent_read(short_state_model *model, int i)
{
    if (i < 0 || i >= SHORT_STATE_NUM_PERSISTENT)
        return NULL;
    return frugl_cuda_persistent((uint8_t *)model, persistent_offset[i],
                                 short_state_persistent[i].bytes, 0);
}

int short_state_move(short_state_model *model, int i, size_t to, size_t from, size_t bytes)
{
    return frugl_cuda_move((uint8_t *)model, persistent_offset[i], to, from, bytes);
}

int short_state_save(const short_state_model *model, const char *path)
{
    const uint8_t *data[SHORT_STATE_NUM_PERSISTENT + 1];
    int i;
    for (i = 0; i < SHORT_STATE_NUM_PERSISTENT; i++) {
        data[i] = (const uint8_t *)frugl_cuda_persistent((uint8_t *)model, persistent_offset[i],
                                 short_state_persistent[i].bytes, 0);
        if (!data[i])
            return -1;
    }
    return frugl_save(path, short_state_persistent, SHORT_STATE_NUM_PERSISTENT, data);
}

int short_state_load(short_state_model *model, const char *path)
{
    uint8_t *data[SHORT_STATE_NUM_PERSISTENT + 1];
    int i;
    for (i = 0; i < SHORT_STATE_NUM_PERSISTENT; i++) {
        data[i] = (uint8_t *)frugl_cuda_persistent((uint8_t *)model, persistent_offset[i],
                                 short_state_persistent[i].bytes, 1);
        if (!data[i])
            return -1;
    }
    return frugl_load(path, short_state_persistent, SHORT_STATE_NUM_PERSISTENT, data);
}

int short_state_reserve(void *arena, size_t bytes)
{
    return frugl_cuda_arena((uint8_t *)arena, bytes) ? FRUGL_OK : FRUGL_ERR_GPU;
}

void short_state_release(void *arena)
{
    frugl_cuda_release((uint8_t *)arena);
}

int short_state_device(int gpu)
{
    return frugl_cuda_device(gpu);
}
