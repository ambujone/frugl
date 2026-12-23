/* Compares the expf of src/web/libc.h with the C library's exp in double
 * precision, for web.rs. libc.c beside it is compiled without the C library
 * and gives this file the function under another name. Prints the worst
 * error in units in the last place and how many results are not the closest
 * float. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

float web_expf(float x);

static float of_bits(uint32_t u)
{
    float x;
    memcpy(&x, &u, 4);
    return x;
}

/* How far `got` is from `want`, in steps between floats at `want`. */
static double ulps(float got, double want)
{
    float w = (float)want, next = nextafterf(w, got > w ? INFINITY : -INFINITY);
    return got == w ? 0.0 : fabs((double)got - want) / fabs((double)next - (double)w);
}

static uint32_t seed = 1;
static double uniform(void)
{
    seed = seed * 1664525u + 1013904223u;
    return (seed >> 8) / 16777216.0;
}

int main(void)
{
    double worst = 0.0;
    long i, n = 4000000, far = 0;
    uint32_t u;
    int ok = 1;
    for (i = 0; i < n; i++) {
        /* All the results that are normal floats. */
        float x = (float)(uniform() * 175.0 - 87.0);
        double e = ulps(web_expf(x), exp((double)x));
        far += e != 0.0;
        worst = e > worst ? e : worst;
    }
    /* Every size of x, down to the smallest. */
    for (u = 1; u < 0x7F800000u; u += 4099) {
        float x = of_bits(u);
        ok &= x > 88.0f || ulps(web_expf(x), exp((double)x)) < 1.0;
        ok &= ulps(web_expf(-x), exp(-(double)x)) < 1.0 || x > 87.0f;
    }
    /* Below the normal floats it rounds twice, so one step is allowed. */
    for (i = 0; i < 1000; i++) {
        float x = -87.0f - 17.0f * (float)i / 1000.0f;
        ok &= fabs((double)web_expf(x) - exp((double)x)) <= 1.5e-45;
    }
    ok &= web_expf(0.0f) == 1.0f && web_expf(-0.0f) == 1.0f && web_expf(INFINITY) == INFINITY;
    ok &= web_expf(89.0f) == INFINITY && web_expf(-INFINITY) == 0.0f && web_expf(-104.0f) == 0.0f;
    ok &= isnan(web_expf(NAN));
    printf("exp %.3f %.3f %s\n", worst, 100.0 * far / n, ok ? "ok" : "wrong");
    return 0;
}
