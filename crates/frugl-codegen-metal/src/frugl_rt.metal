#include <metal_stdlib>
#ifdef FRUGL_MTL_TENSOR
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif
using namespace metal;

/* Metal versions of the frugl_rt.h helpers that kernels use, with the same
   results. Math is compiled in safe mode and results must not depend on
   how ops were grouped into expressions. */
#pragma METAL fp contract(off)

#define INT32_MIN (-2147483647 - 1)

static inline float fabsf(float x) { return fabs(x); }
/* The GPU's own exp, not the operations of frugl_rt.h's. */
static inline float frugl_expf(float x) { return exp(x); }
static inline float logf(float x) { return log(x); }
static inline float sqrtf(float x) { return sqrt(x); }
/* Metal's default tanh gives 0 at 44 and NaN from 45 on, even in safe
 * math mode. GPT-2's GELU reaches such inputs. */
static inline float frugl_tanhf(float x) { return precise::tanh(x); }
static inline float sinf(float x) { return sin(x); }
static inline float cosf(float x) { return cos(x); }
static inline float frugl_powf(float x, float y) { return pow(x, y); }

/* As in frugl_rt.h. Metal's fmax and fmin return either zero. */
static inline float frugl_maxf(float x, float y)
{
    if (x == y)
        return signbit(x) ? y : x;
    return fmax(x, y);
}

static inline float frugl_minf(float x, float y)
{
    if (x == y)
        return signbit(x) ? x : y;
    return fmin(x, y);
}

static inline int32_t frugl_f2i(float x)
{
    if (isnan(x))
        return 0;
    if (x >= 2147483648.0f)
        return 2147483647;
    if (x <= -2147483648.0f)
        return INT32_MIN;
    return (int32_t)x;
}

/* As in frugl_rt.h. */
static inline int frugl_limit(int32_t x, int n)
{
    return x < 0 ? 0 : x >= n ? n : x + 1;
}

/* As in frugl_rt.h: Philox2x32 with 10 rounds. */
static inline int32_t frugl_random(uint seed, int32_t run, int32_t step, uint index)
{
    uint x0 = index, x1 = (uint)step, k = seed ^ (uint)run * 0x85EBCA6Bu;
    for (int r = 0; r < 10; r++) {
        uint lo = x0 * 0xD256D193u;
        x0 = mulhi(x0, 0xD256D193u) ^ k ^ x1;
        x1 = lo;
        k += 0x9E3779B9u;
    }
    return (int32_t)(x0 >> 8);
}

static inline int8_t frugl_i8_store(float x)
{
    if (isnan(x))
        return 0;
    if (x >= 127.0f)
        return 127;
    if (x <= -128.0f)
        return -128;
    return (int8_t)x;
}

static inline float frugl_bf16_load(uint16_t h)
{
    return as_type<float>((uint)h << 16);
}

// isnan rather than x != x: with safe math, the paravirtual Metal device on
// GitHub's macOS runners stored the low half of the rounded value for every x.
static inline uint16_t frugl_bf16_store(float x)
{
    uint u = as_type<uint>(x);
    if (isnan(x))
        return (uint16_t)((u >> 16) | 0x40);
    return (uint16_t)((u + 0x7FFF + ((u >> 16) & 1)) >> 16);
}

/* Four consecutive elements as f32, from an address aligned to the
   element only. */
static inline float4 frugl_load4(device const float *p)
{
    return float4(*(device const packed_float4 *)p);
}

static inline float4 frugl_bf16_load4(device const uint16_t *p)
{
    return as_type<float4>(uint4(*(device const packed_ushort4 *)p) << 16);
}

/* As in frugl_rt.h: q8 and q4 weights in blocks of 32 values with a bf16
   scale each. Element i of a tensor whose codes start at c and scales at
   s. The index is a long or, where it fits, a uint, which is faster. */
template <typename I>
static inline float frugl_q8_at(device const uint8_t *c, device const uint16_t *s, I i)
{
    return (float)(int8_t)c[i] * frugl_bf16_load(s[i / 32]);
}

template <typename I>
static inline float frugl_q4_at(device const uint8_t *c, device const uint16_t *s, I i)
{
    uint8_t b = c[i / 32 * 16 + i % 16];
    int q = (i % 32 < 16 ? b & 15 : b >> 4) - 8;
    return (float)q * frugl_bf16_load(s[i / 32]);
}

/* Element i of the tensor at p, whose scales start `scales` bytes after
   it. */
static inline float frugl_q8_load(device const uint8_t *p, long scales, long i)
{
    return frugl_q8_at(p, (device const uint16_t *)(p + scales), i);
}

static inline float frugl_q4_load(device const uint8_t *p, long scales, long i)
{
    return frugl_q4_at(p, (device const uint16_t *)(p + scales), i);
}

/* Elements i to i + 3, for i a multiple of 4, which share a block. */
template <typename I>
static inline float4 frugl_q8_load4(device const uint8_t *c, device const uint16_t *s, I i)
{
    return float4(*(device const char4 *)(c + i)) * frugl_bf16_load(s[i / 32]);
}

template <typename I>
static inline float4 frugl_q4_load4(device const uint8_t *c, device const uint16_t *s, I i)
{
    uint4 b = uint4(*(device const uchar4 *)(c + i / 32 * 16 + i % 16));
    int4 q = int4(i % 32 < 16 ? b & 15u : b >> 4) - 8;
    return float4(q) * frugl_bf16_load(s[i / 32]);
}

static inline float frugl_f16_load(uint16_t h)
{
    uint s = (uint)(h & 0x8000) << 16, e = (h >> 10) & 0x1F, m = h & 0x3FF;
    if (e == 0x1F)
        return as_type<float>(s | 0x7F800000 | (m << 13));
    if (e == 0) {
        float v = (float)m * 5.9604644775390625e-8f;
        return s ? -v : v;
    }
    return as_type<float>(s | ((e + 112) << 23) | (m << 13));
}

/* Four f16 values from any 2-byte aligned address. A half widens to a
   float exactly, as frugl_f16_load does. */
static inline float4 frugl_f16_load4(device const uint16_t *p)
{
    return float4(*(device const packed_half4 *)p);
}

static inline uint16_t frugl_f16_store(float x)
{
    uint u = as_type<uint>(x), s = (u >> 16) & 0x8000, a = u & 0x7FFFFFFF;
    if (a > 0x7F800000)
        return (uint16_t)(s | 0x7E00 | ((a >> 13) & 0x3FF));
    if (a >= 0x477FF000)
        return (uint16_t)(s | 0x7C00);
    if (a >= 0x38800000) {
        a -= 112u << 23;
        return (uint16_t)(s | (a + 0xFFF + ((a >> 13) & 1)) >> 13);
    }
    if (a <= 0x33000000)
        return (uint16_t)s;
    uint m = (a & 0x7FFFFF) | 0x800000, sh = 126 - (a >> 23);
    uint q = m >> sh, rem = m & ((1u << sh) - 1), mid = 1u << (sh - 1);
    if (rem > mid || (rem == mid && (q & 1)))
        q++;
    return (uint16_t)(s | q);
}

#define FRUGL_ERR_INDEX 1

/* An index error goes to the step status in the arena header. The
   access reads element 0 instead. */
static inline long frugl_index(device int *status, int32_t i, long bound)
{
    if (i < 0 || (long)i >= bound) {
        *status = FRUGL_ERR_INDEX;
        return 0;
    }
    return (long)i;
}

/* Reductions over a simdgroup with an xor butterfly. Lanes i and i ^ m
   add the same two values, so every lane ends with the same bits. */
static inline float frugl_simd_sum(float v)
{
    for (ushort m = 16; m > 0; m >>= 1)
        v = v + simd_shuffle_xor(v, m);
    return v;
}

/* The same sum of the values that one thread holds for the lanes. */
static inline float frugl_tree_sum(thread float *v)
{
    for (ushort m = 16; m > 0; m >>= 1)
        for (ushort l = 0; l < m; l++)
            v[l] = v[l] + v[l + m];
    return v[0];
}

static inline float frugl_simd_max(float v)
{
    for (ushort m = 16; m > 0; m >>= 1)
        v = frugl_maxf(v, simd_shuffle_xor(v, m));
    return v;
}

/* Wide sums, close to the C backend's f64 sums: a compensated (Neumaier)
   sum s + c. Each step adds the exact rounding error of s to c, so joining
   two sums gives the same bits in either order. */
static inline void frugl_wide_add(thread float &s, thread float &c, float v)
{
    float t = s + v;
    c = c + (fabs(s) >= fabs(v) ? (s - t) + v : (v - t) + s);
    s = t;
}

static inline void frugl_wide_join(thread float &s, thread float &c, float s2, float c2)
{
    float t = s + s2;
    float e = fabs(s) >= fabs(s2) ? (s - t) + s2 : (s2 - t) + s;
    c = (c + c2) + e;
    s = t;
}

static inline void frugl_simd_wide(thread float &s, thread float &c)
{
    for (ushort m = 16; m > 0; m >>= 1) {
        float s2 = simd_shuffle_xor(s, m), c2 = simd_shuffle_xor(c, m);
        frugl_wide_join(s, c, s2, c2);
    }
}

static inline float frugl_wide_value(float s, float c)
{
    return isfinite(s) ? s + c : s;
}
