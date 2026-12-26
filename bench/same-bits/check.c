/* Checks that the GEMM kernel of kernels.diff for CUDA, run on the
 * processor, and the C GEMM with FRUGL_SAME_BITS give the same bits as one
 * chain of fmaf over k, on random GEMMs with 0, -0, subnormal, huge,
 * infinite and NaN values. Half of the GEMMs have no infinity and no NaN,
 * so that most values are finite. Any NaN equals any NaN. With kernels.diff
 * applied, from the root of the repository:
 *
 *   cc -x c -std=c99 -O2 -ffp-contract=off -march=native -DFRUGL_CUDA_EMULATE \
 *      -DFRUGL_SAME_BITS -Icrates/frugl-codegen-cuda/src -Icrates/frugl-codegen-c/src \
 *      bench/same-bits/check.c -o check -lm -pthread && ./check
 *
 * Add -DFRUGL_CUDA_REVERSE to run the blocks and threads from last to first. */
#include "frugl_cuda.h"

static uint32_t seed = 1;
/* Whether value() gives infinities and NaNs. */
static int nonfinite;

static uint32_t next(void)
{
    seed = seed * 1664525u + 1013904223u;
    return seed;
}

static float value(void)
{
    uint32_t u = next();
    switch (next() >> 26) {
    case 0: return 0.0f;
    case 1: return -0.0f;
    case 2: return frugl_float(u & 0x807FFFFFu);                            /* subnormal */
    case 3: return frugl_float((u & 0x80000000u) | 0x7E000000u | (u & 0xFFFF)); /* huge */
    case 4:
        if (nonfinite)
            return u & 1 ? NAN : -INFINITY;
        return 1.0f;
    default: return frugl_float((u & 0x80FFFFFFu) | 0x3E000000u);
    }
}

static int same(float x, float y)
{
    return (x != x && y != y) || frugl_bits(x) == frugl_bits(y);
}

int main(void)
{
    static frugl_cuda_model model;
    long values = 0, finite = 0, bad = 0;
    int t;
    for (t = 0; t < 300; t++) {
        int m = 1 + (int)(next() % 150), n = 1 + (int)(next() % 150), k = (int)(next() % 300);
        int ta = (int)(next() % 2), tb = (int)(next() % 2), batch = 1 + (int)(next() % 3), i, j, l;
        long sa = next() % 2 ? (long)m * k : 0, sb = (long)k * n, sc = (long)m * n, p;
        float alpha, beta;
        nonfinite = t % 2;
        alpha = next() % 3 == 0 ? 1.0f : value();
        beta = next() % 2 ? 0.0f : value();
        size_t na = (size_t)m * k * batch, nb = (size_t)k * n * batch, nc = (size_t)m * n * batch;
        float *arena = malloc(4 * (na + nb + 3 * nc + 1));
        float *a = arena, *b = a + na, *c = b + nb, *d = c + nc, *e = d + nc;
        for (i = 0; i < (int)na; i++)
            a[i] = value();
        for (i = 0; i < (int)nb; i++)
            b[i] = value();
        for (i = 0; i < (int)nc; i++)
            c[i] = d[i] = e[i] = value();
        model.dev = (uint8_t *)arena;
        frugl_cuda_gemm_same(&model, ta, tb, batch, m, n, k, alpha, 0, ta ? m : k, sa,
                             4 * (size_t)(b - a), tb ? k : n, sb, beta, 4 * (size_t)(c - a), n,
                             sc);
        for (p = 0; p < batch; p++) {
            const float *pa = a + p * sa, *pb = b + p * sb;
            frugl_sgemm(ta, tb, m, n, k, alpha, pa, ta ? m : k, pb, tb ? k : n, beta, d + p * sc, n);
            for (i = 0; i < m; i++)
                for (j = 0; j < n; j++) {
                    float *to = e + p * sc + (long)i * n + j;
                    float acc = beta == 0.0f ? 0.0f : beta * *to;
                    for (l = 0; l < k; l++) {
                        float x = ta ? pa[(long)l * m + i] : pa[(long)i * k + l];
                        acc = fmaf(alpha != 1.0f ? alpha * x : x,
                                   tb ? pb[(long)j * k + l] : pb[(long)l * n + j], acc);
                    }
                    *to = acc;
                }
        }
        for (i = 0; i < (int)nc; i++) {
            values++;
            finite += e[i] - e[i] == 0.0f;
            bad += !same(c[i], e[i]) || !same(d[i], e[i]);
        }
        free(arena);
    }
    printf("%ld values of 300 GEMMs, %ld of them finite, %ld differ\n", values, finite, bad);
    return bad != 0;
}
