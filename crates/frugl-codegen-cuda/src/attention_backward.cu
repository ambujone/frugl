    /* Rows r0 to r0 + R of one head: keys if kv is set and else queries.
     * The blocks of keys add up the gradients of their keys and values over
     * the queries after them, and those of queries the gradients of their
     * queries over the keys before them, so no two blocks write the same
     * gradient. Thread t has rows 4 * g to 4 * g + 3, with lane l of the L
     * threads that share these rows, and goes through tiles of K of the
     * other kind. */
    FRUGL_SHARED frugl_f4 a[R * DW / 4], a2[R * EW / 4], b[K * DW / 4], b2[K * EW / 4];
    FRUGL_SHARED frugl_f4 c_[R * K / 4], c2_[R * K / 4];
    /* For each query of a tile: the largest score, one over the sum and
     * what the gradient of the softmax subtracts from its row. */
    FRUGL_SHARED float rows_[3 * (R > K ? R : K)];
    int t = (int)threadIdx.x, g = t / L, l = t % L, ph = 0, r, i, j, k0, m, n;
    /* The probabilities and the gradients of the scores, then the
     * gradients that the block adds up. */
    FRUGL_KEEP(float, s, KG * 16);
    FRUGL_KEEP(float, ds, KG * 16);
    FRUGL_KEEP(frugl_f4, o, DG * 4);
    FRUGL_KEEP(frugl_f4, ov, EG * 4);
    if (!kv) {
        FRUGL_PHASE(ph++) {
            frugl_tile(a, R, DW, q, Q_F16, r0, QS, T, D, t, N);
            frugl_tile(a2, R, EW, dy, DY_F16, r0, DYS, T, E, t, N);
            frugl_attention_rows(rows_, y, Y_F16, YS, dy, DY_F16, DYS, norms, r0, R, T, E, t, N);
            FRUGL_WHOLE for (n = 0; n < DG * 4; n++)
                o[n].x = o[n].y = o[n].z = o[n].w = 0.0f;
        }
        for (k0 = 0; k0 < T && k0 < r0 + R; k0 += K) {
            /* The last key of the tile that a row of the thread sees. */
            const int last = r0 + 4 * g + 3 - k0 < K ? r0 + 4 * g + 3 - k0 : K - 1;
            FRUGL_SYNC;
            FRUGL_PHASE(ph++) {
                frugl_tile(b, K, DW, k, K_F16, k0, KS, T, D, t, N);
                frugl_tile(b2, K, EW, v, V_F16, k0, VS, T, E, t, N);
            }
            FRUGL_SYNC;
            FRUGL_PHASE(ph++) {
                frugl_tile_scores(s, a, b, R, K, DW, last, g, l, L, KG);
                frugl_tile_scores(ds, a2, b2, R, K, EW, last, g, l, L, KG);
                FRUGL_WHOLE for (r = 0; r < 4; r++) {
                    const float *x = &rows_[3 * (4 * g + r)];
                    i = r0 + 4 * g + r;
                    FRUGL_WHOLE for (n = 0; n < KG * 4; n++) {
                        m = n / 4 * 16 + r * 4 + n % 4;
                        j = k0 + 4 * (l + n / 4 * L) + n % 4;
                        s[m] = j <= i && j < k0 + K ? expf(s[m] * SCALE - x[0]) * x[1] : 0.0f;
                        ds[m] = s[m] * (ds[m] - x[2]) * SCALE;
                    }
                }
                frugl_tile_store(c_, ds, R, K, g, l, L, KG);
            }
            FRUGL_SYNC;
            FRUGL_PHASE(ph++) {
                frugl_tile_rows(o, c_, b, R, K, last, DW, g, l, L, DG);
            }
        }
        FRUGL_PHASE(ph++) {
            frugl_attention_put(dq, DQ_F16, DQS, o, r0, T, D, g, l, L, DG);
        }
    } else {
        FRUGL_PHASE(ph++) {
            frugl_tile(a, R, DW, k, K_F16, r0, KS, T, D, t, N);
            frugl_tile(a2, R, EW, v, V_F16, r0, VS, T, E, t, N);
            FRUGL_WHOLE for (n = 0; n < DG * 4; n++)
                o[n].x = o[n].y = o[n].z = o[n].w = 0.0f;
            FRUGL_WHOLE for (n = 0; n < EG * 4; n++)
                ov[n].x = ov[n].y = ov[n].z = ov[n].w = 0.0f;
        }
        for (k0 = r0 / K * K; k0 < T; k0 += K) {
            /* The last query of the tile. */
            const int last = T - k0 < K ? T - k0 - 1 : K - 1;
            FRUGL_SYNC;
            FRUGL_PHASE(ph++) {
                frugl_tile(b, K, DW, q, Q_F16, k0, QS, T, D, t, N);
                frugl_tile(b2, K, EW, dy, DY_F16, k0, DYS, T, E, t, N);
                frugl_attention_rows(rows_, y, Y_F16, YS, dy, DY_F16, DYS, norms, k0, K, T, E, t, N);
            }
            FRUGL_SYNC;
            FRUGL_PHASE(ph++) {
                /* The scores and their gradients on their side: a row for
                 * each key and a column for each query. */
                frugl_tile_scores(s, a, b, R, K, DW, last, g, l, L, KG);
                frugl_tile_scores(ds, a2, b2, R, K, EW, last, g, l, L, KG);
                FRUGL_WHOLE for (r = 0; r < 4; r++) {
                    j = r0 + 4 * g + r;
                    FRUGL_WHOLE for (n = 0; n < KG * 4; n++) {
                        const int c = 4 * (l + n / 4 * L) + n % 4;
                        const float *x = &rows_[3 * (c < K ? c : 0)];
                        m = n / 4 * 16 + r * 4 + n % 4;
                        i = k0 + c;
                        s[m] = i >= j && c <= last ? expf(s[m] * SCALE - x[0]) * x[1] : 0.0f;
                        ds[m] = s[m] * (ds[m] - x[2]) * SCALE;
                    }
                }
                frugl_tile_store(c_, s, R, K, g, l, L, KG);
                frugl_tile_store(c2_, ds, R, K, g, l, L, KG);
            }
            FRUGL_SYNC;
            FRUGL_PHASE(ph++) {
                frugl_tile_rows(ov, c_, b2, R, K, last, EW, g, l, L, EG);
                frugl_tile_rows(o, c2_, b, R, K, last, DW, g, l, L, DG);
            }
        }
        FRUGL_PHASE(ph++) {
            frugl_attention_put(dk, DK_F16, DKS, o, r0, T, D, g, l, L, DG);
            frugl_attention_put(dv, DV_F16, DVS, ov, r0, T, E, g, l, L, EG);
        }
    }
