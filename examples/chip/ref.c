/* The integer definition of the chip, in the order of the math and not of
   the hardware. chip.v must give the same numbers.

     ref loss TEXT        the loss of the model on TEXT, in nats a character
     ref trace TEXT N     read N characters of TEXT, then write N more, and
                          print every number of each step; also write the
                          characters read to in.hex for the testbench
     ref write N          write N characters after a new line

   cc -O2 -I OUT ref.c -lm -o ref, where OUT holds the model.h of chip.py. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "model.h"

enum { V = 64, C = 64, H = 96, L = 2, WINDOW = 128 };

static int32_t x[C], h[L][H], logit[V];
static uint32_t seed = 0x2545f491u;

/* round(clamp(v, -lim, lim) * 127 / 2^sh), halves away from zero. */
static int32_t act(int32_t v, int sh, int32_t lim) {
  int64_t c = v > lim ? lim : v < -lim ? -lim : v;
  int64_t m = c * 127, u = m < 0 ? -m : m;
  int64_t r = (u + ((int64_t)1 << (sh - 1))) >> sh;
  return (int32_t)(m < 0 ? -r : r);
}

static int32_t gate(int32_t p) {
  if (p > 2032) return 255;
  if (p < -2032) return 1;
  return (p + 2056) / 16; /* p + 2056 > 0 here */
}

/* Floor division by 2^8, also of a negative number. */
static int32_t shift8(int32_t e) { return e >= 0 ? e / 256 : -((-e + 255) / 256); }

static int32_t remember(int32_t h, int32_t z, int32_t c) {
  return h + shift8(z * (c * 256 - h) + 128);
}

static uint32_t xorshift(uint32_t s) {
  s ^= s << 13;
  s ^= s >> 17;
  return s ^ (s << 5);
}

/* One character: the logits of the next one and, with sampling, its token. */
static int step(int tok) {
  for (int i = 0; i < C; i++) x[i] = EMB[tok * C + i] * 128;
  for (int l = 0; l < L; l++) {
    int32_t u[C];
    for (int i = 0; i < C; i++) u[i] = act(x[i], 10, 1024);
    for (int j = 0; j < H; j++) {
      int32_t az = 0, ac = 0;
      for (int i = 0; i < C; i++) {
        az += u[i] * WZ[(l * C + i) * H + j];
        ac += u[i] * WC[(l * C + i) * H + j];
      }
      int32_t z = gate(az + 4 * BZ[l * H + j]);
      int32_t c = act(ac + 4 * BC[l * H + j], 10, 1024);
      h[l][j] = remember(h[l][j], z, c);
    }
    for (int k = 0; k < C; k++) {
      int32_t a = 0;
      for (int j = 0; j < H; j++) a += act(h[l][j], 15, 32767) * WO[(l * H + j) * C + k];
      x[k] += a;
    }
  }
  int best = 0;
  int32_t top = 0;
  for (int v = 0; v < V; v++) {
    int32_t a = 0;
    for (int i = 0; i < C; i++) a += act(x[i], 10, 1024) * HEAD[i * V + v];
    logit[v] = a;
    seed = xorshift(seed);
    int32_t score = a + GUMBEL[seed >> 24];
    if (v == 0 || score > top) top = score, best = v;
  }
  return best;
}

static int token(int c) {
  for (int t = 0; t < V; t++)
    if (CHARS[t] == c) return t;
  return 0;
}

static char *slurp(const char *path, long *n) {
  FILE *f = fopen(path, "rb");
  if (!f) {
    perror(path);
    exit(1);
  }
  fseek(f, 0, SEEK_END);
  *n = ftell(f);
  rewind(f);
  char *s = malloc(*n + 1);
  if (fread(s, 1, *n, f) != (size_t)*n) exit(1);
  fclose(f);
  return s;
}

static void print(FILE *f, int in, int out) {
  fprintf(f, "%d %d", in, out);
  for (int i = 0; i < C; i++) fprintf(f, " %d", x[i]);
  for (int l = 0; l < L; l++)
    for (int j = 0; j < H; j++) fprintf(f, " %d", h[l][j]);
  for (int v = 0; v < V; v++) fprintf(f, " %d", logit[v]);
  fprintf(f, " %u\n", seed);
}

int main(int argc, char **argv) {
  if (argc == 3 && !strcmp(argv[1], "loss")) {
    long n;
    char *s = slurp(argv[2], &n);
    double sum = 0;
    long count = 0;
    for (long w = 0; w + WINDOW < n; w += WINDOW) {
      memset(h, 0, sizeof h);
      for (int t = 0; t < WINDOW; t++) {
        step(token(s[w + t]));
        double m = -1e300, z = 0;
        for (int v = 0; v < V; v++) m = fmax(m, logit[v] / 1024.0);
        for (int v = 0; v < V; v++) z += exp(logit[v] / 1024.0 - m);
        sum += m + log(z) - logit[token(s[w + t + 1])] / 1024.0;
        count++;
      }
    }
    printf("%.4f nats a character on %ld characters\n", sum / count, count);
    return 0;
  }
  if (argc == 4 && !strcmp(argv[1], "trace")) {
    long n, read = atol(argv[3]);
    char *s = slurp(argv[2], &n);
    if (read > n) read = n;
    FILE *in = fopen("in.hex", "w");
    int out = 0;
    for (long i = 0; i < read; i++) {
      if (i % WINDOW == 0) memset(h, 0, sizeof h);
      fprintf(in, "%03x\n", (i % WINDOW == 0) << 8 | s[i]);
      out = step(token(s[i]));
      print(stdout, token(s[i]), out);
    }
    fprintf(in, "fff\n");
    fclose(in);
    for (long i = 0; i < read; i++) {
      int t = out;
      out = step(i == 0 ? token(CHARS[t]) : t);
      print(stdout, i == 0 ? token(CHARS[t]) : t, out);
    }
    return 0;
  }
  if (argc == 3 && !strcmp(argv[1], "write")) {
    int t = token('\n');
    for (long i = atol(argv[2]); i > 0; i--) putchar(CHARS[t = step(t)]);
    putchar('\n');
    return 0;
  }
  fprintf(stderr, "usage: ref loss TEXT | ref trace TEXT N | ref write N\n");
  return 2;
}
