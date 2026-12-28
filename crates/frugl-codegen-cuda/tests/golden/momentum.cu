FRUGL_CUDA_KERNEL void frugl_6831ffcab5285fdb(uint8_t *A_, long o0, long o1, long o2, long o3, long o4, long o5, long o6, long o7)
{
    unsigned t_ = (unsigned)blockIdx.x * 256u + threadIdx.x;
    if (t_ >= 32u)
        return;
    long i0 = (long)(t_ / 8u);
    long i1 = (long)(t_ % 8u);
    float *b0 = (float *)(A_ + o0);
    const float *b1 = (const float *)(A_ + o1);
    const float *b2 = (const float *)(A_ + o2);
    float *b3 = (float *)(A_ + o3);
    const float *b4 = (const float *)(A_ + o4);
    float *b5 = (float *)(A_ + o5);
    const float *b6 = (const float *)(A_ + o6);
    float *b7 = (float *)(A_ + o7);
    float r0 = b0[i0 * 8 + i1];
    float r1 = b1[0];
    float r2 = r0 * r1;
    float r3 = b2[i0 * 8 + i1];
    float r4 = r2 + r3;
    float r5 = b3[i0 * 8 + i1];
    float r7 = b4[0];
    float r8 = r4 * r7;
    float r9 = r5 - r8;
    float r10 = b5[i0 * 8 + i1];
    float r12 = r10 * r1;
    float r13 = b6[i0 * 8 + i1];
    float r14 = r12 + r13;
    float r15 = b7[i0 * 8 + i1];
    float r18 = r14 * r7;
    float r19 = r15 - r18;
    b0[i0 * 8 + i1] = r4;
    b3[i0 * 8 + i1] = r9;
    b5[i0 * 8 + i1] = r14;
    b7[i0 * 8 + i1] = r19;
}

float momentum_step_v(momentum_model *model, const void *const *inputs, const float *scalars)
{
    uint8_t *H_ = (uint8_t *)model;
    frugl_cuda_model *m_ = frugl_cuda_begin(H_, MOMENTUM_ARENA_BYTES, MOMENTUM_NUM_PERSISTENT,
                                            persistent_offset, momentum_persistent, 0);
    uint8_t *A_;
    if (!m_)
        return NAN;
    A_ = m_->dev;
    (void)A_;
    frugl_cuda_upload(m_, 576, inputs[0], 128);
    frugl_cuda_upload(m_, 704, inputs[1], 128);
    frugl_cuda_upload(m_, 832, &scalars[0], sizeof(float));
    frugl_cuda_upload(m_, 896, &scalars[1], sizeof(float));
    /* k0: mul+add f32[4,8] + mul+sub f32[4,8] + mul+add f32[4,8] + mul+sub f32[4,8] */
    FRUGL_LAUNCH(m_, frugl_6831ffcab5285fdb, 1, 256, 1, (A_, 320L, 896L, 576L, 64L, 832L, 448L, 704L, 192L));
    return frugl_cuda_end(m_, H_, 0);
}

int momentum_error(const momentum_model *model)
{
    return *(const int *)model;
}

const void *momentum_output(const momentum_model *model, int i)
{
    if (i < 0 || i >= MOMENTUM_NUM_OUTPUTS)
        return NULL;
    return frugl_cuda_output((uint8_t *)model, output_offset[i], momentum_outputs[i].bytes);
}

void *momentum_persistent_data(momentum_model *model, int i)
{
    if (i < 0 || i >= MOMENTUM_NUM_PERSISTENT)
        return NULL;
    return frugl_cuda_persistent((uint8_t *)model, persistent_offset[i],
                                 momentum_persistent[i].bytes, 1);
}

const void *momentum_persistent_read(momentum_model *model, int i)
{
    if (i < 0 || i >= MOMENTUM_NUM_PERSISTENT)
        return NULL;
    return frugl_cuda_persistent((uint8_t *)model, persistent_offset[i],
                                 momentum_persistent[i].bytes, 0);
}

int momentum_move(momentum_model *model, int i, size_t to, size_t from, size_t bytes)
{
    return frugl_cuda_move((uint8_t *)model, persistent_offset[i], to, from, bytes);
}

int momentum_save(const momentum_model *model, const char *path)
{
    const uint8_t *data[MOMENTUM_NUM_PERSISTENT + 1];
    int i;
    for (i = 0; i < MOMENTUM_NUM_PERSISTENT; i++) {
        data[i] = (const uint8_t *)frugl_cuda_persistent((uint8_t *)model, persistent_offset[i],
                                 momentum_persistent[i].bytes, 0);
        if (!data[i])
            return -1;
    }
    return frugl_save(path, momentum_persistent, MOMENTUM_NUM_PERSISTENT, data);
}

int momentum_load(momentum_model *model, const char *path)
{
    uint8_t *data[MOMENTUM_NUM_PERSISTENT + 1];
    int i;
    for (i = 0; i < MOMENTUM_NUM_PERSISTENT; i++) {
        data[i] = (uint8_t *)frugl_cuda_persistent((uint8_t *)model, persistent_offset[i],
                                 momentum_persistent[i].bytes, 1);
        if (!data[i])
            return -1;
    }
    return frugl_load(path, momentum_persistent, MOMENTUM_NUM_PERSISTENT, data);
}

int momentum_reserve(void *arena, size_t bytes)
{
    return frugl_cuda_arena((uint8_t *)arena, bytes) ? FRUGL_OK : FRUGL_ERR_GPU;
}

void momentum_release(void *arena)
{
    frugl_cuda_release((uint8_t *)arena);
}

int momentum_device(int gpu)
{
    return frugl_cuda_device(gpu);
}
