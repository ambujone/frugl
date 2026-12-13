/* Counts what the code under test does at run time: its allocations and
 * frees, and its calls that copy, set or measure memory. The reward compiles
 * each task with -include std_testcase.h -include track.h, so these macros
 * apply after the system headers have declared the real functions. A call
 * in dead code is not counted, so a fix cannot keep a copy around just to
 * pass a check.
 */
#ifndef MEMSAFE_TRACK_H
#define MEMSAFE_TRACK_H

/* Declare the real functions before the macros below rename them. */
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <wchar.h>

enum { MEMSAFE_COPY, MEMSAFE_SET, MEMSAFE_LEN, MEMSAFE_KINDS };

void *memsafe_malloc(size_t n);
void *memsafe_calloc(size_t count, size_t n);
void *memsafe_realloc(void *p, size_t n);
void memsafe_free(void *p);
int memsafe_note(int kind);
void memsafe_track_start(void);
void memsafe_track_stop(void);

#define malloc(n) memsafe_malloc(n)
#define calloc(c, n) memsafe_calloc(c, n)
#define realloc(p, n) memsafe_realloc(p, n)
#define free(p) memsafe_free(p)

/* A macro does not expand inside itself, so the inner call reaches the
 * real function, which AddressSanitizer checks. */
#undef memcpy
#undef memmove
#undef memset
#undef strcpy
#undef strncpy
#undef strcat
#undef strncat
#undef snprintf
#define memcpy(...) (memsafe_note(MEMSAFE_COPY), memcpy(__VA_ARGS__))
#define memmove(...) (memsafe_note(MEMSAFE_COPY), memmove(__VA_ARGS__))
#define wmemcpy(...) (memsafe_note(MEMSAFE_COPY), wmemcpy(__VA_ARGS__))
#define wmemmove(...) (memsafe_note(MEMSAFE_COPY), wmemmove(__VA_ARGS__))
#define strcpy(...) (memsafe_note(MEMSAFE_COPY), strcpy(__VA_ARGS__))
#define strncpy(...) (memsafe_note(MEMSAFE_COPY), strncpy(__VA_ARGS__))
#define strcat(...) (memsafe_note(MEMSAFE_COPY), strcat(__VA_ARGS__))
#define strncat(...) (memsafe_note(MEMSAFE_COPY), strncat(__VA_ARGS__))
#define wcscpy(...) (memsafe_note(MEMSAFE_COPY), wcscpy(__VA_ARGS__))
#define wcsncpy(...) (memsafe_note(MEMSAFE_COPY), wcsncpy(__VA_ARGS__))
#define wcscat(...) (memsafe_note(MEMSAFE_COPY), wcscat(__VA_ARGS__))
#define wcsncat(...) (memsafe_note(MEMSAFE_COPY), wcsncat(__VA_ARGS__))
#define snprintf(...) (memsafe_note(MEMSAFE_COPY), snprintf(__VA_ARGS__))
#define swprintf(...) (memsafe_note(MEMSAFE_COPY), swprintf(__VA_ARGS__))
#define memset(...) (memsafe_note(MEMSAFE_SET), memset(__VA_ARGS__))
#define wmemset(...) (memsafe_note(MEMSAFE_SET), wmemset(__VA_ARGS__))
#define strlen(...) (memsafe_note(MEMSAFE_LEN), strlen(__VA_ARGS__))
#define wcslen(...) (memsafe_note(MEMSAFE_LEN), wcslen(__VA_ARGS__))

#endif
