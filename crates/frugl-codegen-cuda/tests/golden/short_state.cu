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

FRUGL_CUDA_KERNEL void frugl_7042cd9ac3a01303(uint8_t *A_, long o0, long o1, long o2, long o3)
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
        float r2 = 0.0f;
        float r4 = 0.0f;
        {
            float r0 = b0[i0 * 12 + i2];
            float r1 = expf(r0);
            float r3 = b1[i0 * 96 + i1 + i2 * 8];
            r2 = r2 + r1;
            r4 = r4 + r3;
        }
        float r14 = 0.0f;
        {
            for (long i3 = 0; i3 < 2; i3++) {
                float r5 = b4[i3];
                float r6 = r5 * r2;
                int32_t r7 = (int32_t)i2;
                int32_t r8 = 0;
                int r9 = r7 == r8;
                float r10 = 0.0f;
                float r11 = r9 ? r10 : r6;
                float r12 = b2[i0 * 24 + i2 * 2 + i3];
                float r13 = r12 * r11;
                r14 = r14 + r13;
                b4[i3] = r11;
            }
        }
        float r16 = 0.0f;
        {
            float r15 = r4 - r14;
            r16 = r16 + r15;
            b3[i0 * 96 + i1 + i2 * 8] = r15;
        }
        {
            for (long i3 = 0; i3 < 2; i3++) {
                float r17 = b2[i0 * 24 + i2 * 2 + i3];
                float r18 = r17 * r16;
                b4[i3] = b4[i3] + r18;
            }
        }
    }
}

FRUGL_CUDA_KERNEL void frugl_b2a64f7d13439168(uint8_t *A_, long o0, long o1, long o2, long o3)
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
        float r2 = 0.0f;
        float r4 = 0.0f;
        {
            float r0 = b0[i0 * 12 + i2];
            float r1 = expf(r0);
            float r3 = b1[i0 * 96 + i1 + i2 * 8];
            r2 = r2 + r1;
            r4 = r4 + r3;
        }
        float r17 = 0.0f;
        {
            for (long i3 = 0; i3 < 2; i3++) {
                float r5 = b4[i3];
                float r6 = r5 * r2;
                int32_t r7 = (int32_t)i2;
                int32_t r8 = 0;
                int r9 = r7 == r8;
                float r10 = 0.0f;
                float r11 = r9 ? r10 : r6;
                float r12 = b2[i0 * 24 + i2 * 2 + i3];
                float r13 = r12 * r4;
                float r14 = r11 + r13;
                float r16 = r12 * r14;
                r17 = r17 + r16;
                b4[i3] = r14;
            }
        }
        {
            b3[i0 * 96 + i1 + i2 * 8] = r17;
        }
    }
}

FRUGL_CUDA_KERNEL void frugl_25215f762ce008ab(uint8_t *A_, long o0, long o1, long o2, long o3)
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
        float r2 = 0.0f;
        float r4 = 0.0f;
        {
            float r0 = b0[i0 * 12 + i2 * -1];
            float r1 = expf(r0);
            float r3 = b1[i0 * 96 + i1 + i2 * -8];
            r2 = r2 + r1;
            r4 = r4 + r3;
        }
        float r14 = 0.0f;
        {
            for (long i3 = 0; i3 < 2; i3++) {
                float r5 = b4[i3];
                float r6 = r5 * r2;
                int32_t r7 = (int32_t)i2;
                int32_t r8 = 0;
                int r9 = r7 == r8;
                float r10 = 0.0f;
                float r11 = r9 ? r10 : r6;
                float r12 = b2[i0 * 24 + i2 * -2 + i3];
                float r13 = r12 * r11;
                r14 = r14 + r13;
                b4[i3] = r11;
            }
        }
        float r16 = 0.0f;
        {
            float r15 = r4 - r14;
            r16 = r16 + r15;
            b3[i0 * 96 + i1 + i2 * -8] = r15;
        }
        {
            for (long i3 = 0; i3 < 2; i3++) {
                float r17 = b2[i0 * 24 + i2 * -2 + i3];
                float r18 = r17 * r16;
                b4[i3] = b4[i3] + r18;
            }
        }
    }
}

float short_state_step_v(short_state_model *model, const void *const *inputs, const float *scalars)
{
    uint8_t *H_ = (uint8_t *)model;
    frugl_cuda_model *m_ = frugl_cuda_begin(H_, SHORT_STATE_ARENA_BYTES, SHORT_STATE_NUM_PERSISTENT,
                                            persistent_offset, short_state_persistent);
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
    FRUGL_LAUNCH(m_, frugl_87c267240b9a8c8d, 1, 256, 1, (A_, 4992L, 5184L));
    /* k1: decay_solve f32[3,12,8] */
    FRUGL_LAUNCH(m_, frugl_7042cd9ac3a01303, 1, 64, 1, (A_, 5184L, 64L, 4672L, 1216L));
    /* k2: decay_mul f32[3,12,8] */
    FRUGL_LAUNCH(m_, frugl_b2a64f7d13439168, 1, 64, 1, (A_, 5184L, 1216L, 4672L, 2368L));
    /* k3: decay_solve f32[3,12,8] */
    FRUGL_LAUNCH(m_, frugl_25215f762ce008ab, 1, 64, 1, (A_, 5228L, 416L, 4760L, 3872L));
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
