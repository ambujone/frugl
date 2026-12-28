/* The part of the C library that frugl's generated C needs, for a wasm32
 * without a libc. frugl_rt.h has its own exp, log, sin, cos and pow. */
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
#define fabs __builtin_fabs
#define floor __builtin_floor
#define truncf __builtin_truncf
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
