/* The other half of track.h. It is compiled without the macros, so the
 * calls below reach the real allocator, which AddressSanitizer replaces.
 */
#include <stdio.h>
#include <stdlib.h>

#define MAX_LIVE 4096

static void *live[MAX_LIVE];
static int tracking;
static long allocs, frees, overflow;
static long notes[3];

static void remember(void *p)
{
    int i;
    if (!tracking || p == NULL)
        return;
    allocs++;
    for (i = 0; i < MAX_LIVE; i++) {
        if (live[i] == NULL) {
            live[i] = p;
            return;
        }
    }
    overflow++;
}

static void forget(void *p)
{
    int i;
    if (!tracking || p == NULL)
        return;
    for (i = 0; i < MAX_LIVE; i++) {
        if (live[i] == p) {
            live[i] = NULL;
            frees++;
            return;
        }
    }
}

void *memsafe_malloc(size_t n)
{
    void *p = malloc(n);
    remember(p);
    return p;
}

void *memsafe_calloc(size_t count, size_t n)
{
    void *p = calloc(count, n);
    remember(p);
    return p;
}

void *memsafe_realloc(void *p, size_t n)
{
    void *q;
    forget(p);
    q = realloc(p, n);
    remember(q);
    return q;
}

void memsafe_free(void *p)
{
    forget(p);
    free(p);
}

int memsafe_note(int kind)
{
    if (tracking && kind >= 0 && kind < 3)
        notes[kind]++;
    return 0;
}

void memsafe_track_start(void)
{
    tracking = 1;
}

void memsafe_track_stop(void)
{
    const char *nonce = getenv("MEMSAFE_NONCE");
    int i;
    long left = overflow;
    tracking = 0;
    for (i = 0; i < MAX_LIVE; i++)
        if (live[i] != NULL)
            left++;
    fflush(stdout);
    fprintf(stderr,
            "MEMSAFE_TRACK %s allocs=%ld frees=%ld live=%ld copy=%ld set=%ld "
            "len=%ld\n", nonce ? nonce : "-", allocs, frees, left, notes[0],
            notes[1], notes[2]);
}
