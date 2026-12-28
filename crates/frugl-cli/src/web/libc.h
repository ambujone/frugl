/* The part of the C library that frugl's generated C needs, for a wasm32
 * without a libc. They have no branches, so loops that call them vectorize.
 * The polynomials are Taylor series cut where the next term is below the
 * rounding.
 *
 * expf, which a softmax and a loss call for every element, computes in
 * floats, four at a time with SIMD and not two as doubles would. It is
 * within 0.66 units in the last place. The other functions compute in
 * double precision and round once, so nearly every result is the float
 * closest to the exact one. */
#ifndef FRUGL_WEB_LIBC_H
#define FRUGL_WEB_LIBC_H

#include <stddef.h>
#include <stdint.h>

#define NAN __builtin_nanf("")
#define INFINITY __builtin_inff()
#define signbit __builtin_signbit
#define fabsf __builtin_fabsf
#define sqrtf __builtin_sqrtf
#define sqrt __builtin_sqrt
#define memcpy __builtin_memcpy
#define memset __builtin_memset

/* One block at a time, which is all that the GEMMs ask for. They compute
 * without it if it is too small or taken. */
void *malloc(size_t bytes);
void free(void *p);

/* Declared for the functions that save and load files. Nothing calls them
 * here, so the linker drops them. */
typedef struct FILE FILE;
FILE *fopen(const char *path, const char *mode);
int fclose(FILE *f);
size_t fread(void *p, size_t size, size_t n, FILE *f);
size_t fwrite(const void *p, size_t size, size_t n, FILE *f);
int remove(const char *path);
int rename(const char *from, const char *to);
size_t strlen(const char *s);
int memcmp(const void *a, const void *b, size_t n);

static inline double web_double(uint64_t u)
{
    double x;
    memcpy(&x, &u, 8);
    return x;
}

static inline uint64_t web_bits(double x)
{
    uint64_t u;
    memcpy(&u, &x, 8);
    return u;
}

/* For x from -700 to 700, e^x is s + s * p where s is a power of 2 and p is
 * e^r - 1 with r between -ln(2)/2 and ln(2)/2. Returns p. */
static inline double web_exp_parts(double x, double *s)
{
    double t = x * 1.4426950408889634 + 0x1.8p52; /* k is in the low bits */
    double k = t - 0x1.8p52, r = x - k * 0.6931471805599453;
    double p = 1.0 / 39916800;
    *s = web_double((web_bits(t) + 1023) << 52);
    p = p * r + 1.0 / 3628800;
    p = p * r + 1.0 / 362880;
    p = p * r + 1.0 / 40320;
    p = p * r + 1.0 / 5040;
    p = p * r + 1.0 / 720;
    p = p * r + 1.0 / 120;
    p = p * r + 1.0 / 24;
    p = p * r + 1.0 / 6;
    p = p * r + 0.5;
    return p * r * r + r;
}

/* e^x as a float for powf, infinite above 89 and 0 below -104. */
static inline float web_exp(double x)
{
    double s, p;
    x = x < -104.0 ? -104.0 : x > 89.0 ? 89.0 : x;
    p = web_exp_parts(x, &s);
    return (float)(s * p + s);
}

static inline float web_float(uint32_t u)
{
    float x;
    memcpy(&x, &u, 4);
    return x;
}

static inline uint32_t web_bits32(float x)
{
    uint32_t u;
    memcpy(&u, &x, 4);
    return u;
}

/* For x from -104 to 89, e^x is 2^k * e^(r + lo) with r + lo between
 * -ln(2)/2 and ln(2)/2. Returns r and sets y to e^(r + lo) - 1 - (r + lo).
 *
 * ln(2) comes off x in three parts. The first two have 9 bits each, so
 * their products with k and both differences are exact and r has no error.
 * lo, the product with the rest, is below 3e-7. */
static inline float web_expf_parts(float x, int32_t *k, float *lo, float *y)
{
    float t = x * 1.44269504f + 0x1.8p23f; /* k is in the low bits */
    float n = t - 0x1.8p23f, r = x - n * 0.693359375f;
    float q, z, p = 1.0f / 40320;
    r = r - n * -0x1.bdp-13f;
    *lo = n * 1.904654323e-9f;
    *k = (int32_t)(web_bits32(t) - 0x4B400000u);
    q = r + *lo;
    z = q * q;
    p = p * q + 1.0f / 5040;
    p = p * q + 1.0f / 720;
    p = p * q + 1.0f / 120;
    p = p * q + 1.0f / 24;
    p = p * q + 1.0f / 6;
    *y = z * 0.5f + z * q * p;
    return r;
}

/* Infinite above 89 and 0 below -104. 1 + r is split into the float hi and
 * what the sum lost, which is exact, so only the last sum rounds a value
 * that matters. Two powers of 2 reach the smallest results. */
static inline float expf(float x)
{
    int32_t k, h;
    float lo, y, r, hi, e;
    /* A product that underflows takes many times as long, so what a mask left
     * out does not get that far. */
    int none = x < -104.0f;
    x = none ? 0.0f : x > 89.0f ? 89.0f : x;
    r = web_expf_parts(x, &k, &lo, &y);
    hi = 1.0f + r;
    e = (1.0f - hi) + r;
    h = k >> 1;
    e = (hi + (e + lo + y)) * web_float((uint32_t)(h + 127) << 23) *
        web_float((uint32_t)(k - h + 127) << 23);
    return none ? 0.0f : e;
}

/* x is 2^k * m with m between sqrt(1/2) and sqrt(2), and ln(m) is
 * 2 * atanh(s) with s = (m - 1) / (m + 1). No subnormal double comes here. */
static inline double log(double x)
{
    uint64_t u = web_bits(x) - 0x3FE6A09E667F3BCDu;
    int32_t k = (int32_t)((int64_t)u >> 52);
    double m = web_double((u & 0xFFFFFFFFFFFFFu) + 0x3FE6A09E667F3BCDu);
    double s = (m - 1.0) / (m + 1.0), z = s * s, p = 1.0 / 21;
    p = p * z + 1.0 / 19;
    p = p * z + 1.0 / 17;
    p = p * z + 1.0 / 15;
    p = p * z + 1.0 / 13;
    p = p * z + 1.0 / 11;
    p = p * z + 1.0 / 9;
    p = p * z + 1.0 / 7;
    p = p * z + 1.0 / 5;
    p = p * z + 1.0 / 3;
    p = 2.0 * s + 2.0 * s * z * p + (double)k * 0.6931471805599453;
    p = x == (double)INFINITY ? x : p;
    p = x == 0.0 ? -(double)INFINITY : p;
    return x >= 0.0 ? p : (double)NAN;
}

static inline float logf(float x)
{
    return (float)log(x);
}

/* The sine of x + q * pi / 2. Takes a multiple of pi / 2 off x in three
 * parts. The first two have 33 bits, so their products are exact for x up
 * to about a million. Far above that the result loses its precision. */
static inline double web_sin(double x, int q)
{
    double t = x * 0.6366197723675814 + 0x1.8p52;
    double k = t - 0x1.8p52;
    double r = x - k * 0x1.921fb544p0 - k * 0x1.0b4611a6p-34 - k * 0x1.3198a2e037073p-69;
    double z = r * r, s, c;
    int n = (int)web_bits(t) + q;
    s = -1.0 / 1307674368000;
    s = s * z + 1.0 / 6227020800;
    s = s * z - 1.0 / 39916800;
    s = s * z + 1.0 / 362880;
    s = s * z - 1.0 / 5040;
    s = s * z + 1.0 / 120;
    s = s * z - 1.0 / 6;
    s = s * z * r + r;
    c = 1.0 / 20922789888000;
    c = c * z - 1.0 / 87178291200;
    c = c * z + 1.0 / 479001600;
    c = c * z - 1.0 / 3628800;
    c = c * z + 1.0 / 40320;
    c = c * z - 1.0 / 720;
    c = c * z + 1.0 / 24;
    c = c * z - 0.5;
    c = c * z + 1.0;
    s = n & 1 ? c : s;
    return n & 2 ? -s : s;
}

static inline double cos(double x)
{
    return web_sin(x, 1);
}

static inline float cosf(float x)
{
    return (float)web_sin(x, 1);
}

static inline float sinf(float x)
{
    return (float)web_sin(x, 0);
}

static inline float powf(float x, float y)
{
    int whole = __builtin_truncf(y) == y;
    int odd = whole && __builtin_truncf(y * 0.5f) != y * 0.5f;
    float p = web_exp((double)y * log(fabsf(x)));
    p = fabsf(x) == 1.0f ? 1.0f : p;
    p = signbit(x) && odd ? -p : p;
    p = x < 0.0f && x != -INFINITY && !whole ? NAN : p;
    return x == 1.0f || y == 0.0f ? 1.0f : x != x || y != y ? NAN : p;
}

static inline float fmaxf(float x, float y)
{
    return x != x ? y : y != y ? x : x > y ? x : y;
}

static inline float fminf(float x, float y)
{
    return x != x ? y : y != y ? x : x < y ? x : y;
}

/* Halves go away from 0. A double holds the sum exactly. */
static inline float roundf(float x)
{
    return __builtin_copysignf((float)__builtin_floor((double)fabsf(x) + 0.5), x);
}

#endif
