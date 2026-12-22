    /* Queries r0 to r0 + R of one head. Thread t has rows 4 * g to 4 * g + 3
     * of them, with lane l of the L threads that share these rows. The keys
     * and the values of a tile come in at once. */
    FRUGL_SHARED frugl_f4 a[R * DW / 4], b[K * DW / 4], bv[K * EW / 4], c_[R * K / 4];
    /* Each lane's part of the largest score and of the sum of each row. */
    FRUGL_SHARED float tops[R * L], sums[R * L];
    int t = (int)threadIdx.x, g = t / L, l = t % L, ph = 0, r, i, j, k0, m, n;
    /* The scores and then their exponentials, the rows of the result, and
     * the largest score and the sum of the exponentials of each row. */
    FRUGL_KEEP(float, s, KG * 16);
    FRUGL_KEEP(frugl_f4, o, EG * 4);
    FRUGL_KEEP(float, top, 4);
    FRUGL_KEEP(float, sum, 4);
    for (k0 = 0; k0 < T && k0 < r0 + R; k0 += K) {
        /* The last key of the tile that a row of the thread sees. */
        const int last = r0 + 4 * g + 3 - k0 < K ? r0 + 4 * g + 3 - k0 : K - 1;
        FRUGL_SYNC;
        FRUGL_PHASE(ph++) {
            if (k0 == 0) {
                frugl_tile(a, R, DW, q, Q_F16, r0, QS, T, D, t, N);
                FRUGL_WHOLE for (r = 0; r < 4; r++) {
                    top[r] = -INFINITY;
                    sum[r] = 0.0f;
                }
                FRUGL_WHOLE for (n = 0; n < EG * 4; n++)
                    o[n].x = o[n].y = o[n].z = o[n].w = 0.0f;
            }
            frugl_tile(b, K, DW, k, K_F16, k0, KS, T, D, t, N);
            frugl_tile(bv, K, EW, v, V_F16, k0, VS, T, E, t, N);
        }
        FRUGL_SYNC;
        FRUGL_PHASE(ph++) {
            /* A part of the largest score of each row. */
            frugl_tile_scores(s, a, b, R, K, DW, last, g, l, L, KG);
            FRUGL_WHOLE for (r = 0; r < 4; r++) {
                float x = -INFINITY;
                FRUGL_WHOLE for (n = 0; n < KG * 4; n++) {
                    float *v_ = &s[n / 4 * 16 + r * 4 + n % 4];
                    i = r0 + 4 * g + r;
                    j = k0 + 4 * (l + n / 4 * L) + n % 4;
                    *v_ = j <= i && j < k0 + K ? *v_ * SCALE : -INFINITY;
                    x = frugl_maxf(x, *v_);
                }
                tops[(4 * g + r) * L + l] = x;
            }
        }
        FRUGL_SYNC;
        FRUGL_PHASE(ph++) {
            FRUGL_WHOLE for (r = 0; r < 4; r++) {
                float x = top[r], w, y_ = 0.0f;
                FRUGL_WHOLE for (m = 0; m < L; m++)
                    x = frugl_maxf(x, tops[(4 * g + r) * L + m]);
                /* What the keys before gave was relative to the old top. */
                w = k0 > 0 ? expf(top[r] - x) : 0.0f;
                top[r] = x;
                sum[r] = sum[r] * w;
                FRUGL_WHOLE for (n = 0; n < EG; n++) {
                    frugl_f4 *v_ = &o[n * 4 + r];
                    v_->x *= w, v_->y *= w, v_->z *= w, v_->w *= w;
                }
                FRUGL_WHOLE for (n = 0; n < KG * 4; n++) {
                    float *v_ = &s[n / 4 * 16 + r * 4 + n % 4];
                    *v_ = expf(*v_ - x);
                    y_ += *v_;
                }
                sums[(4 * g + r) * L + l] = y_;
            }
            frugl_tile_store(c_, s, R, K, g, l, L, KG);
        }
        FRUGL_SYNC;
        FRUGL_PHASE(ph++) {
            FRUGL_WHOLE for (r = 0; r < 4; r++)
                FRUGL_WHOLE for (m = 0; m < L; m++)
                    sum[r] += sums[(4 * g + r) * L + m];
            frugl_tile_rows(o, c_, bv, R, K, last, EW, g, l, L, EG);
        }
    }
    FRUGL_PHASE(ph++) {
        FRUGL_WHOLE for (r = 0; r < 4; r++) {
            i = r0 + 4 * g + r;
            if (i < T) {
                float w = 1.0f / sum[r];
                FRUGL_WHOLE for (n = 0; n < EG * 4; n++) {
                    j = 4 * (l + n / 4 * L) + n % 4;
                    if (j < E)
                        frugl_cuda_put(y, Y_F16, (long)i * YS + j,
                                       ((const float *)&o[n / 4 * 4 + r])[n % 4] * w);
                }
                if (norms && l == 0) {
                    norms[i * 2] = top[r];
                    norms[i * 2 + 1] = w;
                }
            }
        }
    }
