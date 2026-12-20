    /* All queries of one head, a tile of R rows and K keys at a time. Thread
     * t has rows 4 * g to 4 * g + 3 of a tile, with lane l of the L threads
     * that share these rows. No other block writes the head's gradients. */
    FRUGL_SHARED frugl_f4 a[R * (DW > EW ? DW : EW) / 4], b[K * (DW > EW ? DW : EW) / 4];
    FRUGL_SHARED frugl_f4 c_[R * K / 4];
    float *c = (float *)c_;
    int t = (int)threadIdx.x, g = t / L, l = t % L, ph = 0, r, i, j, r0, k0, m, n;
    /* The probabilities, the gradients of the scores, those of the queries
     * and what each row of the softmax's gradient subtracts. */
    FRUGL_KEEP(float, s, KG * 16);
    FRUGL_KEEP(float, ds, KG * 16);
    FRUGL_KEEP(frugl_f4, o, DG * 4);
    FRUGL_KEEP(float, dot, 4);
    for (r0 = 0; r0 < T; r0 += R) {
        FRUGL_SYNC;
        FRUGL_PHASE(ph++) {
            FRUGL_WHOLE for (r = 0; r < 4; r++) {
                float x = 0.0f, u[EG * 4], w[EG * 4];
                i = r0 + 4 * g + r;
                FRUGL_WHOLE for (n = 0; n < EG * 4; n++) {
                    const int in = i < T && l + n * L < E;
                    u[n] = in ? frugl_cuda_get(dy, DY_F16, (long)i * DYS + l + n * L) : 0.0f;
                    w[n] = in ? frugl_cuda_get(y, Y_F16, (long)i * YS + l + n * L) : 0.0f;
                }
                FRUGL_WHOLE for (n = 0; n < EG * 4; n++)
                    x = fmaf(u[n], w[n], x);
                c[(4 * g + r) * L + l] = x;
            }
            FRUGL_WHOLE for (n = 0; n < DG * 4; n++)
                o[n].x = o[n].y = o[n].z = o[n].w = 0.0f;
        }
        FRUGL_SYNC;
        FRUGL_PHASE(ph++) {
            FRUGL_WHOLE for (r = 0; r < 4; r++) {
                dot[r] = 0.0f;
                FRUGL_WHOLE for (m = 0; m < L; m++)
                    dot[r] += c[(4 * g + r) * L + m];
            }
        }
        for (k0 = 0; k0 < T && k0 < r0 + R; k0 += K) {
            /* The last key of the tile that a row of the thread sees. */
            const int last = r0 + 4 * g + 3 - k0 < K ? r0 + 4 * g + 3 - k0 : K - 1;
            FRUGL_SYNC;
            FRUGL_PHASE(ph++) {
                frugl_tile(a, R, EW, dy, DY_F16, r0, DYS, T, E, t, N);
                frugl_tile(b, K, EW, v, V_F16, k0, VS, T, E, t, N);
            }
            FRUGL_SYNC;
            FRUGL_PHASE(ph++) {
                frugl_tile_scores(ds, a, b, R, K, EW, last, g, l, L, KG);
            }
            FRUGL_SYNC;
            FRUGL_PHASE(ph++) {
                frugl_tile(a, R, DW, q, Q_F16, r0, QS, T, D, t, N);
                frugl_tile(b, K, DW, k, K_F16, k0, KS, T, D, t, N);
            }
            FRUGL_SYNC;
            FRUGL_PHASE(ph++) {
                frugl_tile_scores(s, a, b, R, K, DW, last, g, l, L, KG);
                FRUGL_WHOLE for (r = 0; r < 4; r++) {
                    float top, w;
                    i = r0 + 4 * g + r;
                    top = i < T ? norms[i * 2] : 0.0f;
                    w = i < T ? norms[i * 2 + 1] : 0.0f;
                    FRUGL_WHOLE for (n = 0; n < KG * 4; n++) {
                        m = n / 4 * 16 + r * 4 + n % 4;
                        j = k0 + 4 * (l + n / 4 * L) + n % 4;
                        s[m] = j <= i && j < k0 + K ? expf(s[m] * SCALE - top) * w : 0.0f;
                        ds[m] = s[m] * (ds[m] - dot[r]) * SCALE;
                    }
                }
                frugl_tile_store(c_, ds, R, K, g, l, L, KG);
            }
            FRUGL_SYNC;
            FRUGL_PHASE(ph++) {
                frugl_tile_rows(o, c_, b, R, K, last, DW, g, l, L, DG);
                frugl_tile_columns(dk, DK_F16, DKS, r0 == k0 / R * R, c_, a, R, K, DW, r0, k0, T, D, t, N);
            }
            FRUGL_SYNC;
            FRUGL_PHASE(ph++) {
                frugl_tile(a, R, EW, dy, DY_F16, r0, DYS, T, E, t, N);
                frugl_tile_store(c_, s, R, K, g, l, L, KG);
            }
            FRUGL_SYNC;
            FRUGL_PHASE(ph++) {
                frugl_tile_columns(dv, DV_F16, DVS, r0 == k0 / R * R, c_, a, R, K, EW, r0, k0, T, E, t, N);
            }
        }
        FRUGL_SYNC;
        FRUGL_PHASE(ph++) {
            FRUGL_WHOLE for (n = 0; n < DG * 16; n++) {
                i = r0 + 4 * g + n / 4 % 4;
                j = 4 * (l + n / 16 * L) + n % 4;
                if (i < T && j < D)
                    frugl_cuda_put(dq, DQ_F16, (long)i * DQS + j, ((const float *)&o[n / 4])[n % 4]);
            }
        }
    }
