/* The loop of frugl_rt.h's portable GEMM with the multiply and add of relaxed
 * SIMD, which rounds once instead of twice where the processor is faster
 * that way. It adds the products in the same order. The build without
 * relaxed SIMD uses the C loop, which clang vectorizes as well. */
#include <wasm_simd128.h>

#define FRUGL_GEMM_KERNEL web_gemm_kernel
static inline void web_gemm_kernel(int kc, const float *a, const float *b, float acc[4][8])
{
    v128_t s[4][2];
    int l, r;
    for (r = 0; r < 4; r++) {
        s[r][0] = wasm_v128_load(acc[r]);
        s[r][1] = wasm_v128_load(acc[r] + 4);
    }
    for (l = 0; l < kc; l++, a += 4, b += 8) {
        v128_t y0 = wasm_v128_load(b), y1 = wasm_v128_load(b + 4);
        _Pragma("GCC unroll 4") for (r = 0; r < 4; r++) {
            v128_t x = wasm_v128_load32_splat(a + r);
            s[r][0] = wasm_f32x4_relaxed_madd(x, y0, s[r][0]);
            s[r][1] = wasm_f32x4_relaxed_madd(x, y1, s[r][1]);
        }
    }
    for (r = 0; r < 4; r++) {
        wasm_v128_store(acc[r], s[r][0]);
        wasm_v128_store(acc[r] + 4, s[r][1]);
    }
}
