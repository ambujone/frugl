/* Tarn T24 instruction-level simulator. C11, libc/libm only. */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <stdarg.h>
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC optimize("O3", "fp-contract=off")
#endif

typedef uint32_t u32; typedef int32_t i32; typedef uint64_t u64; typedef int64_t i64; typedef uint8_t u8;

#define LANES 24
#define TRAY_ROWS 768
#define TRAY_WORDS (TRAY_ROWS * LANES)
#define DEEP_WORDS (1u << 27)
#define REEL_WORDS (1u << 21)
#define STACK 12
#define CANON 0x7FC00000u

enum { ILL = 0, STOP = 0x01, SKIP, LOOP, LOOPX, LEAVE, CALL, RET, LIDX, IDLE,
  ALU = 0x10, CMP, UN, LDHI, PUT, PUTK, FLAG,
  PSET = 0x20, PGET, TGET, TPUT, FETCH, RECV, POST,
  XSET = 0x28, XGO, XWAIT,
  VLD = 0x30, VST, VALU, VCMP, VUN, VMAC, QSET, QGET, SLOW, COLL, VFILL, VIOTA, VSLIP, VPERM, VLANE, VRED,
  DRAW = 0x40, STREW, MLOG, MFIRST, MBITS, MGET, OP_BANK };

typedef struct { u8 op, fn, a, b, c, kind, guard, k; i32 imm; u32 len; } Ins;

static const char *N_ALU[64] = {"mov","add","sub","rsub","mul","umulh","and","or","xor","shl","shr","sar","min","max","sel",0,
  "fadd","fsub","frsub","fmul","fmin","fmax"};
static const char *N_CMP[64] = {"feq","fne","flt","fle","fgt","fge",0,0,"ieq","ine","ilt","ile","igt","ige","ult","uge"};
static const char *N_UN[64] = {"mov","fneg","fabs","i2f","u2f","f2iz","f2in","ffloor","fceil","ftrunc","fnear","clz"};
static const char *N_VALU[64] = {"fadd","fsub","frsub","fmul","fmin","fmax",0,0,"iadd","isub","irsub","imul","imin","imax",
  "and","or","xor","shl","shr","sar"};
static const char *N_MAC[64] = {"fmac","fmacn","imac"};
static const char *N_SLOW[64] = {"fdiv","fsqrt","frcp"};
static const char *N_RED[64] = {"fsum","fmin","fmax","isum","imin","imax","ior"};
static const char *N_MLOG[64] = {"and","or","xor","andn","not"};
static const char *N_FIELD[8] = {"deep","tray","count","lines","dstep","tstep"};
static const char *N_COND[4] = {"", ".t", ".f"};

static u64 *raw; static Ins *prog; static u32 nprog;
static u32 *deep, *tray;
static u32 cell[128];
#define W (cell + 124)
static u32 v[16][LANES] __attribute__((aligned(64)));
static u32 q[4][LANES] __attribute__((aligned(64)));
static u32 z[LANES];
static u32 m[4];
static i32 prow[8], pstep[8];
static int T;

/* ---------- decode ---------- */
#define F(hi, lo) ((u32)((w >> (lo)) & ((1ull << ((hi) - (lo) + 1)) - 1)))
static i32 sx(u32 x, int bits) { return (i32)(x << (32 - bits)) >> (32 - bits); }

static int bank_bad(int a, int b) { return a != b && ((a ^ b) & 1) == 0; }

static Ins decode(u64 w) {
  Ins d; memset(&d, 0, sizeof d);
  u32 used = 0; int ok = 1, bank = 0;
#define U(hi, lo) (used |= (u32)(((1ull << ((hi) - (lo) + 1)) - 1) << (lo)), F(hi, lo))
  d.op = (u8)F(39, 32);
#define OPERAND16(kbit) do { d.k = (u8)U(kbit, kbit); if (d.k) d.imm = sx(U(15, 0), 16); else d.imm = (i32)U(6, 0); } while (0)
#define GUARD() do { d.guard = (u8)U(23, 20); if (d.guard && d.guard < 8) ok = 0; } while (0)
#define SRCB() do { d.kind = (u8)U(19, 18); if (d.kind == 0) d.b = (u8)U(3, 0); \
    else if (d.kind == 1) { d.b = (u8)U(3, 0); d.c = (u8)U(8, 4); if (d.c >= LANES) ok = 0; } \
    else if (d.kind == 2) d.imm = (i32)U(6, 0); else ok = 0; } while (0)
#define FN(tab, hi, lo) do { d.fn = (u8)U(hi, lo); if (!tab[d.fn]) ok = 0; } while (0)
  switch (d.op) {
  case STOP: d.imm = (i32)U(7, 0); break;
  case SKIP: d.fn = (u8)U(31, 30); if (d.fn == 3) ok = 0; d.len = U(20, 0); break;
  case LOOP: d.k = (u8)U(31, 31); d.imm = d.k ? (i32)U(30, 20) : (i32)U(26, 20); d.len = U(19, 0); if (!d.len) ok = 0; break;
  case LOOPX: d.len = U(19, 0); if (!d.len) ok = 0; break;
  case LEAVE: d.fn = (u8)U(31, 30); if (d.fn == 3) ok = 0; break;
  case CALL: d.len = U(20, 0); break;
  case RET: case IDLE: break;
  case LIDX: d.a = (u8)U(31, 30); d.imm = (i32)U(3, 0); break;
  case ALU: d.a = (u8)U(31, 30); d.b = (u8)U(29, 28); OPERAND16(27); FN(N_ALU, 26, 21);
    if (d.fn == 0 && d.b) ok = 0;
    if (d.k && d.fn >= 16) d.imm = (i32)((u32)d.imm << 16);
    break;
  case CMP: d.b = (u8)U(29, 28); OPERAND16(27); FN(N_CMP, 26, 21);
    if (d.k && d.fn < 8) d.imm = (i32)((u32)d.imm << 16);
    break;
  case UN: d.a = (u8)U(31, 30); d.b = (u8)U(29, 28); FN(N_UN, 26, 21); break;
  case LDHI: d.a = (u8)U(31, 30); d.imm = (i32)U(15, 0); break;
  case PUT: d.a = (u8)U(6, 0); d.b = (u8)U(29, 28); if (d.a >= 124) ok = 0; break;
  case PUTK: d.a = (u8)U(31, 25); if (d.a >= 124) ok = 0; d.k = (u8)U(24, 24);
    d.imm = d.k ? (i32)(U(23, 0) << 8) : sx(U(23, 0), 24); break;
  case FLAG: d.a = (u8)U(31, 30); break;
  case PSET: d.a = (u8)U(31, 29); d.fn = (u8)U(28, 27); if (d.fn == 3) ok = 0; OPERAND16(16); break;
  case PGET: d.a = (u8)U(31, 30); d.b = (u8)U(29, 27); break;
  case TGET: case TPUT: case POST: d.a = (u8)U(31, 30); /* fallthrough */
  case FETCH: d.k = (u8)U(22, 22); if (!d.k) d.b = (u8)U(29, 23); d.imm = sx(U(15, 0), 16); break;
  case RECV: d.a = (u8)U(31, 30); break;
  case XSET: d.a = (u8)U(31, 31); d.fn = (u8)U(30, 28); if (d.fn > 5) ok = 0; OPERAND16(27); break;
  case XGO: d.a = (u8)U(31, 31); d.fn = (u8)U(30, 30); break;
  case XWAIT: d.a = (u8)U(31, 31); break;
  case VLD: d.a = (u8)U(31, 28); d.b = (u8)U(27, 25); d.k = (u8)U(24, 24); d.imm = sx(U(7, 0), 8); break;
  case VST: d.a = (u8)U(31, 28); d.b = (u8)U(27, 25); d.k = (u8)U(24, 24); GUARD(); d.imm = sx(U(7, 0), 8); break;
  case VALU: d.a = (u8)U(31, 28); d.len = U(27, 24); GUARD(); SRCB(); FN(N_VALU, 17, 12); bank = d.kind < 2; break;
  case VCMP: d.a = (u8)U(29, 28); d.len = U(27, 24); GUARD(); SRCB(); FN(N_CMP, 17, 12); bank = d.kind < 2; break;
  case VUN: d.a = (u8)U(31, 28); d.len = U(27, 24); GUARD(); FN(N_UN, 17, 12); break;
  case VMAC: d.a = (u8)U(29, 28); d.len = U(27, 24); GUARD(); SRCB(); FN(N_MAC, 17, 12); bank = d.kind < 2; break;
  case QSET: d.a = (u8)U(29, 28); d.k = (u8)U(12, 12); if (d.k) d.len = U(27, 24); break;
  case QGET: d.a = (u8)U(31, 28); d.b = (u8)U(25, 24); break;
  case SLOW: d.len = U(27, 24); FN(N_SLOW, 17, 12); if (d.fn == 0) { SRCB(); bank = d.kind < 2; } break;
  case COLL: d.a = (u8)U(31, 28); GUARD(); break;
  case VFILL: case VIOTA: d.a = (u8)U(31, 28); GUARD(); OPERAND16(16); break;
  case VSLIP: d.a = (u8)U(31, 28); d.len = U(27, 24); d.b = (u8)U(23, 20); OPERAND16(16); bank = 1; break;
  case VPERM: d.a = (u8)U(31, 28); d.len = U(27, 24); d.b = (u8)U(23, 20); bank = 1; break;
  case VLANE: d.a = (u8)U(31, 30); d.len = U(27, 24); OPERAND16(16); break;
  case VRED: d.a = (u8)U(31, 30); d.len = U(27, 24); GUARD(); FN(N_RED, 17, 12); break;
  case DRAW: d.a = (u8)U(31, 28); d.b = (u8)U(27, 24); GUARD(); d.imm = (i32)U(6, 0); break;
  case STREW: d.len = U(31, 28); d.b = (u8)U(27, 24); GUARD(); d.imm = (i32)U(6, 0); bank = 1; break;
  case MLOG: d.a = (u8)U(29, 28); d.b = (u8)U(27, 26); FN(N_MLOG, 17, 12); if (d.fn != 4) d.c = (u8)U(25, 24); break;
  case MFIRST: case MBITS: d.a = (u8)U(29, 28); OPERAND16(16); break;
  case MGET: d.a = (u8)U(31, 30); d.b = (u8)U(29, 28); d.fn = (u8)U(12, 12); break;
  default: ok = 0;
  }
  if ((u32)w & ~used) ok = 0;
  if (!ok) { d.op = ILL; d.fn = 0; }
  else if (bank && bank_bad((int)d.len, d.b)) { d.fn = d.op; d.op = OP_BANK; }
  return d;
}

/* ---------- disassembly ---------- */
static char *opnd(char *b, const Ins *d) { if (d->k) sprintf(b, "#%d", d->imm); else sprintf(b, "c%d", d->imm); return b; }
static char *srcb(char *b, const Ins *d) {
  if (d->kind == 0) sprintf(b, "v%d", d->b); else if (d->kind == 1) sprintf(b, "v%d[%d]", d->b, d->c); else sprintf(b, "c%d", d->imm);
  return b;
}
static const char *grd(char *b, const Ins *d) {
  if (!d->guard) return "";
  sprintf(b, " ?%sm%d", (d->guard & 4) ? "!" : "", d->guard & 3); return b;
}
static char *addr(char *b, const Ins *d) {
  if (d->k) sprintf(b, "[#%d]", d->imm); else sprintf(b, "[c%d%+d]", d->b, d->imm); return b;
}
static void disasm(char *s, u64 w, Ins d) {
  char x[40], g[12];
  int op = d.op; if (op == OP_BANK) op = d.fn, d.fn = (u8)((w >> 12) & 63);
  switch (op) {
  case STOP: sprintf(s, "stop #%d", d.imm); break;
  case SKIP: sprintf(s, "skip%s %u", N_COND[d.fn], d.len); break;
  case LOOP: sprintf(s, "loop %s, %u", opnd(x, &d), d.len); break;
  case LOOPX: sprintf(s, "loopx %u", d.len); break;
  case LEAVE: sprintf(s, "leave%s", N_COND[d.fn]); break;
  case CALL: sprintf(s, "call %u", d.len); break;
  case RET: strcpy(s, "ret"); break;
  case IDLE: strcpy(s, "idle"); break;
  case LIDX: sprintf(s, "lidx w%d, %d", d.a, d.imm); break;
  case ALU: case CMP:
    if (d.k && (op == ALU ? d.fn >= 16 : d.fn < 8)) { float f; memcpy(&f, &d.imm, 4); sprintf(x, "#0x%08x(%g)", (u32)d.imm, (double)f); } else opnd(x, &d);
    if (op == CMP) sprintf(s, "cmp.%s w%d, %s", N_CMP[d.fn], d.b, x);
    else if (d.fn == 0) sprintf(s, "mov w%d, %s", d.a, x);
    else sprintf(s, "%s w%d, w%d, %s", N_ALU[d.fn], d.a, d.b, x);
    break;
  case UN: sprintf(s, "u.%s w%d, w%d", N_UN[d.fn], d.a, d.b); break;
  case LDHI: sprintf(s, "ldhi w%d, #0x%04x", d.a, (u32)d.imm); break;
  case PUT: sprintf(s, "put c%d, w%d", d.a, d.b); break;
  case PUTK: if (d.k) sprintf(s, "putk.hi c%d, #0x%08x", d.a, (u32)d.imm); else sprintf(s, "putk c%d, #%d", d.a, d.imm); break;
  case FLAG: sprintf(s, "flag w%d", d.a); break;
  case PSET: sprintf(s, "p%s p%d, %s", d.fn == 0 ? "set" : d.fn == 1 ? "step" : "add", d.a, opnd(x, &d)); break;
  case PGET: sprintf(s, "pget w%d, p%d", d.a, d.b); break;
  case TGET: sprintf(s, "tget w%d, %s", d.a, addr(x, &d)); break;
  case TPUT: sprintf(s, "tput w%d, %s", d.a, addr(x, &d)); break;
  case FETCH: sprintf(s, "fetch %s", addr(x, &d)); break;
  case RECV: sprintf(s, "recv w%d", d.a); break;
  case POST: sprintf(s, "post w%d, %s", d.a, addr(x, &d)); break;
  case XSET: sprintf(s, "xset x%d.%s, %s", d.a, N_FIELD[d.fn], opnd(x, &d)); break;
  case XGO: sprintf(s, "x%s x%d", d.fn ? "out" : "in", d.a); break;
  case XWAIT: sprintf(s, "xwait x%d", d.a); break;
  case VLD: sprintf(s, "v.ld v%d, [p%d%+d]%s", d.a, d.b, d.imm, d.k ? "+" : ""); break;
  case VST: sprintf(s, "v.st v%d, [p%d%+d]%s%s", d.a, d.b, d.imm, d.k ? "+" : "", grd(g, &d)); break;
  case VALU: sprintf(s, "v.%s v%d, v%u, %s%s", N_VALU[d.fn], d.a, d.len, srcb(x, &d), grd(g, &d)); break;
  case VCMP: sprintf(s, "v.cmp.%s m%d, v%u, %s%s", N_CMP[d.fn], d.a, d.len, srcb(x, &d), grd(g, &d)); break;
  case VUN: sprintf(s, "v.%s v%d, v%u%s", N_UN[d.fn], d.a, d.len, grd(g, &d)); break;
  case VMAC: sprintf(s, "v.%s q%d, v%u, %s%s", N_MAC[d.fn], d.a, d.len, srcb(x, &d), grd(g, &d)); break;
  case QSET: if (d.k) sprintf(s, "qset q%d, v%u", d.a, d.len); else sprintf(s, "qclr q%d", d.a); break;
  case QGET: sprintf(s, "qget v%d, q%d", d.a, d.b); break;
  case SLOW: if (d.fn == 0) sprintf(s, "slow.fdiv v%u, %s", d.len, srcb(x, &d)); else sprintf(s, "slow.%s v%u", N_SLOW[d.fn], d.len); break;
  case COLL: sprintf(s, "collect v%d%s", d.a, grd(g, &d)); break;
  case VFILL: sprintf(s, "v.fill v%d, %s%s", d.a, opnd(x, &d), grd(g, &d)); break;
  case VIOTA: sprintf(s, "v.iota v%d, %s%s", d.a, opnd(x, &d), grd(g, &d)); break;
  case VSLIP: sprintf(s, "v.slip v%d, v%u, v%d, %s", d.a, d.len, d.b, opnd(x, &d)); break;
  case VPERM: sprintf(s, "v.perm v%d, v%u, v%d", d.a, d.len, d.b); break;
  case VLANE: sprintf(s, "v.lane w%d, v%u, %s", d.a, d.len, opnd(x, &d)); break;
  case VRED: sprintf(s, "v.red.%s w%d, v%u%s", N_RED[d.fn], d.a, d.len, grd(g, &d)); break;
  case DRAW: sprintf(s, "draw v%d, [c%d+v%d]%s", d.a, d.imm, d.b, grd(g, &d)); break;
  case STREW: sprintf(s, "strew v%u, [c%d+v%d]%s", d.len, d.imm, d.b, grd(g, &d)); break;
  case MLOG: if (d.fn == 4) sprintf(s, "m.not m%d, m%d", d.a, d.b); else sprintf(s, "m.%s m%d, m%d, m%d", N_MLOG[d.fn], d.a, d.b, d.c); break;
  case MFIRST: sprintf(s, "m.first m%d, %s", d.a, opnd(x, &d)); break;
  case MBITS: sprintf(s, "m.bits m%d, %s", d.a, opnd(x, &d)); break;
  case MGET: sprintf(s, "m.%s w%d, m%d", d.fn ? "count" : "get", d.a, d.b); break;
  default: sprintf(s, ".word 0x%010llx", (unsigned long long)w);
  }
}

/* ---------- faults ---------- */
static u32 cur_pc;
static _Noreturn void fault(const char *code, const char *fmt, ...) {
  char s[120]; va_list ap;
  fflush(stdout);
  if (cur_pc < nprog) disasm(s, raw[cur_pc], prog[cur_pc]); else strcpy(s, "no instruction");
  fprintf(stderr, "fault: pc=%u [%s] %s: ", cur_pc, s, code);
  va_start(ap, fmt); vfprintf(stderr, fmt, ap); va_end(ap);
  fputc('\n', stderr); exit(3);
}

/* ---------- arithmetic ---------- */
static inline float f_(u32 x) { float f; memcpy(&f, &x, 4); return f; }
static inline u32 b_(float f) { u32 x; memcpy(&x, &f, 4); return x; }
static inline u32 canon(u32 r) { return (i32)(r & 0x7fffffff) > 0x7f800000 ? CANON : r; }
static inline int isn(u32 r) { return (i32)(r & 0x7fffffff) > 0x7f800000; }
static inline i32 key(u32 x) { return (i32)(x ^ ((u32)((i32)x >> 31) >> 1)); }
static inline u32 fmin_(u32 a, u32 b) { u32 r = key(a) < key(b) ? a : b; return (isn(a) | isn(b)) ? CANON : r; }
static inline u32 fmax_(u32 a, u32 b) { u32 r = key(a) > key(b) ? a : b; return (isn(a) | isn(b)) ? CANON : r; }
static inline u32 fadd_(u32 a, u32 b) { return canon(b_(f_(a) + f_(b))); }
static inline u32 fsub_(u32 a, u32 b) { return canon(b_(f_(a) - f_(b))); }
static inline u32 fmul_(u32 a, u32 b) { return canon(b_(f_(a) * f_(b))); }
static inline u32 shl_(u32 a, u32 b) { return a << (b & 31); }
static inline u32 shr_(u32 a, u32 b) { return a >> (b & 31); }
static inline u32 sar_(u32 a, u32 b) { return (u32)((i32)a >> (b & 31)); }
static u32 toi(float f) { if (f != f) return 0; if (f >= 2147483648.0f) return 0x7fffffff; if (f < -2147483648.0f) return 0x80000000u; return (u32)(i32)f; }
/* Rounding to integral values without libm. mode: 0 floor, 1 ceil, 2 trunc, 3 nearest even. The sign of zero is kept. */
static u32 rnd(u32 x, int mode) {
  u32 sg = x & 0x80000000u, ax = x & 0x7fffffffu;
  if (ax >= 0x4b000000u) return canon(x); /* |x| >= 2^23, inf, NaN */
  float a = f_(ax), t = (float)(i32)a, d = a - t;
  if (mode == 3) { if (d > 0.5f || (d == 0.5f && ((i32)t & 1))) t += 1.0f; }
  else if (d > 0 && ((mode == 0 && sg) || (mode == 1 && !sg))) t += 1.0f;
  return b_(t) | sg;
}
/* Correctly rounded square root in integer arithmetic. */
static u32 fsqrt_(u32 x) {
  if (isn(x)) return CANON;
  if (!(x << 1) || x == 0x7f800000u) return x;
  if (x >> 31) return CANON;
  int e = (int)(x >> 23); u32 f = x & 0x7fffffu;
  if (e) f |= 0x800000u; else { e = 1; while (!(f & 0x800000u)) { f <<= 1; e--; } }
  e -= 150;                       /* x = f * 2^e, 2^23 <= f < 2^24 */
  u64 g = (u64)f << 25; e -= 25;  /* g in [2^48, 2^49) */
  if (e & 1) { g <<= 1; e--; }
  u64 s = 0;                      /* s = floor(sqrt(g)), 25 bits */
  for (u64 b = 1u << 24; b; b >>= 1) if ((s + b) * (s + b) <= g) s += b;
  u32 r = (u32)(s >> 1) + (u32)(s & 1); /* a tie cannot occur */
  return b_((float)r) + ((u32)(e / 2 + 1) << 23);
}
static u32 unary(int fn, u32 a) {
  switch (fn) {
  case 0: return a;
  case 1: return a ^ 0x80000000u;
  case 2: return a & 0x7fffffffu;
  case 3: return b_((float)(i32)a);
  case 4: return b_((float)a);
  case 5: return toi(f_(a));
  case 6: return toi(f_(rnd(a, 3)));
  case 7: return rnd(a, 0);
  case 8: return rnd(a, 1);
  case 9: return rnd(a, 2);
  case 10: return rnd(a, 3);
  default: return a ? (u32)__builtin_clz(a) : 32;
  }
}
static inline int cmp1(int fn, u32 a, u32 b) {
  switch (fn) {
  case 0: return f_(a) == f_(b); case 1: return f_(a) != f_(b); case 2: return f_(a) < f_(b);
  case 3: return f_(a) <= f_(b); case 4: return f_(a) > f_(b); case 5: return f_(a) >= f_(b);
  case 8: return a == b; case 9: return a != b; case 10: return (i32)a < (i32)b; case 11: return (i32)a <= (i32)b;
  case 12: return (i32)a > (i32)b; case 13: return (i32)a >= (i32)b; case 14: return a < b; default: return a >= b;
  }
}
#define EACH for (int i = 0; i < LANES; i++)
static inline u32 gbits(int g) { return !g ? 0xffffffu : (g & 4) ? ~m[g & 3] & 0xffffffu : m[g & 3]; }
static inline void commit(u32 *restrict d, const u32 *restrict r, int g) {
  if (!g) { memcpy(d, r, LANES * 4); return; }
  u32 bits = gbits(g);
  EACH { u32 on = -((bits >> i) & 1); d[i] = (r[i] & on) | (d[i] & ~on); }
}
static inline const u32 *getb(const Ins *d, u32 *tmp) {
  if (d->kind == 0) return v[d->b];
  u32 x = d->kind == 1 ? v[d->b][d->c] : cell[d->imm];
  EACH tmp[i] = x;
  return tmp;
}
static void valu(int fn, u32 *restrict r, const u32 *a, const u32 *b) {
  switch (fn) {
  case 0: EACH r[i] = fadd_(a[i], b[i]); break;
  case 1: EACH r[i] = fsub_(a[i], b[i]); break;
  case 2: EACH r[i] = fsub_(b[i], a[i]); break;
  case 3: EACH r[i] = fmul_(a[i], b[i]); break;
  case 4: EACH r[i] = fmin_(a[i], b[i]); break;
  case 5: EACH r[i] = fmax_(a[i], b[i]); break;
  case 8: EACH r[i] = a[i] + b[i]; break;
  case 9: EACH r[i] = a[i] - b[i]; break;
  case 10: EACH r[i] = b[i] - a[i]; break;
  case 11: EACH r[i] = a[i] * b[i]; break;
  case 12: EACH r[i] = (i32)a[i] < (i32)b[i] ? a[i] : b[i]; break;
  case 13: EACH r[i] = (i32)a[i] > (i32)b[i] ? a[i] : b[i]; break;
  case 14: EACH r[i] = a[i] & b[i]; break;
  case 15: EACH r[i] = a[i] | b[i]; break;
  case 16: EACH r[i] = a[i] ^ b[i]; break;
  case 17: EACH r[i] = shl_(a[i], b[i]); break;
  case 18: EACH r[i] = shr_(a[i], b[i]); break;
  case 19: EACH r[i] = sar_(a[i], b[i]); break;
  }
}
static u32 vcmp(int fn, const u32 *a, const u32 *b) {
  u32 r = 0;
#define C(n) case n: EACH r |= (u32)cmp1(n, a[i], b[i]) << i; break;
  switch (fn) { C(0) C(1) C(2) C(3) C(4) C(5) C(8) C(9) C(10) C(11) C(12) C(13) C(14) C(15) }
  return r;
}

/* ---------- transfer channels ---------- */
typedef struct { u32 f[6]; int busy, out; i64 tlo, thi, dlo, dhi; u64 done; } Chan;
static Chan ch[2];
static u64 port_free, words_in, words_out;
static int any_busy;

static void tray_guard(i64 lo, i64 hi, int write) {
  for (int k = 0; k < 2; k++) if (ch[k].busy && (write || !ch[k].out) && lo < ch[k].thi && hi > ch[k].tlo)
    fault("E-BUSY", "tray words %lld..%lld are held by the outstanding transfer on x%d", (long long)lo, (long long)hi - 1, k);
}
static void deep_guard(i64 lo, i64 hi, int write) {
  for (int k = 0; k < 2; k++) if (ch[k].busy && (write || ch[k].out) && lo < ch[k].dhi && hi > ch[k].dlo)
    fault("E-BUSY", "deep words %lld..%lld are held by the outstanding transfer on x%d", (long long)lo, (long long)hi - 1, k);
}
static void xgo(int k, int out, u64 now) {
  Chan *c = &ch[k];
  if (c->busy) fault("E-CHAN", "x%d still has an outstanding transfer; xwait first", k);
  i64 de = c->f[0], tr = c->f[1], n = c->f[2], l = c->f[3], ds = (i32)c->f[4], ts = (i32)c->f[5];
  u64 dur = 30;
  if (n > TRAY_WORDS || l > 4096) fault("E-SIZE", "count %lld (max 18432) or lines %lld (max 4096) too large", (long long)n, (long long)l);
  c->out = out; c->tlo = c->thi = c->dlo = c->dhi = 0;
  if (n && l) {
    if (tr & 3 || ts & 3) fault("E-ALIGN", "tray address %lld and tstep %lld must be multiples of 4", (long long)tr, (long long)ts);
    i64 d1 = de + (l - 1) * ds, t1 = tr + (l - 1) * ts;
    i64 dlo = d1 < de ? d1 : de, dhi = (d1 > de ? d1 : de) + n, tlo = t1 < tr ? t1 : tr, thi = (t1 > tr ? t1 : tr) + n;
    if (dlo < 0 || dhi > (i64)DEEP_WORDS) fault("E-DEEP", "transfer covers deep words %lld..%lld", (long long)dlo, (long long)dhi - 1);
    if (tlo < 0 || thi > TRAY_WORDS) fault("E-TRAY", "transfer covers tray words %lld..%lld", (long long)tlo, (long long)thi - 1);
    tray_guard(tlo, thi, !out); deep_guard(dlo, dhi, out);
    c->tlo = tlo; c->thi = thi; c->dlo = dlo; c->dhi = dhi;
    for (i64 j = 0; j < l; j++) {
      u32 *dp = deep + de + j * ds, *tp = tray + tr + j * ts;
      if (out) memcpy(dp, tp, (size_t)n * 4); else memcpy(tp, dp, (size_t)n * 4);
      i64 e = de + j * ds;
      dur += 4 + 2 * (u64)((e + n - 1) / 16 - e / 16 + 1);
    }
    if (out) words_out += (u64)(n * l); else words_in += (u64)(n * l);
  }
  u64 st = now + 2 > port_free ? now + 2 : port_free;
  c->done = port_free = st + dur;
  c->busy = 1; any_busy = 1;
}

/* ---------- trace ---------- */
static void pw(const char *nm, int n, u32 x) { printf("  %s%d=0x%08x (%d, %.9g)", nm, n, x, (i32)x, (double)f_(x)); }
static void pv(const char *nm, int n, const u32 *x) { printf("  %s%d={", nm, n); EACH printf("%s%08x", i ? " " : "", x[i]); printf("}"); }
static void trace_result(const Ins *d) {
  switch (d->op) {
  case ALU: case UN: case LDHI: case FLAG: case PGET: case TGET: case RECV: case LIDX: case VLANE: case VRED: case MGET: pw("w", d->a, W[d->a]); break;
  case CMP: printf("  T=%d", T); break;
  case PUT: case PUTK: pw("c", d->a, cell[d->a]); break;
  case PSET: printf("  p%d.row=%d p%d.step=%d", d->a, prow[d->a], d->a, pstep[d->a]); break;
  case XSET: printf("  x%d.%s=%d", d->a, N_FIELD[d->fn], (i32)ch[d->a].f[d->fn]); break;
  case VLD: pv("v", d->a, v[d->a]); if (d->k) printf(" p%d.row=%d", d->b, prow[d->b]); break;
  case VST: if (d->k) printf("  p%d.row=%d", d->b, prow[d->b]); break;
  case VALU: case VUN: case QGET: case COLL: case VFILL: case VIOTA: case VSLIP: case VPERM: case DRAW: pv("v", d->a, v[d->a]); break;
  case VMAC: case QSET: pv("q", d->a, q[d->a]); break;
  case VCMP: case MLOG: case MFIRST: case MBITS: printf("  m%d=0x%06x", d->a, m[d->a]); break;
  case SLOW: pv("z", 0, z); break;
  }
}

/* ---------- main ---------- */
static _Noreturn void host(const char *msg, const char *what) { fflush(stdout); fprintf(stderr, "chipsim: %s%s\n", msg, what); exit(1); }
static u8 *slurp(const char *fn, size_t *n, size_t max) {
  FILE *f = fopen(fn, "rb"); if (!f) host("cannot open ", fn);
  size_t cap = 1 << 16, len = 0; u8 *b = malloc(cap); if (!b) host("out of memory", "");
  for (;;) {
    size_t r = fread(b + len, 1, cap - len, f); len += r;
    if (len > max) host("file too large: ", fn);
    if (len < cap) break;
    b = realloc(b, cap *= 2); if (!b) host("out of memory", "");
  }
  fclose(f); *n = len; return b;
}
static u64 num(const char *s) { char *e; if (!s) host("option needs a number", ""); u64 x = strtoull(s, &e, 0); if (!*s || *e || *s == '-') host("bad number ", s); return x; }

typedef struct { u32 start, end, idx, count; u8 kind; } Frame; /* kind 0 call, 1 counted loop, 2 endless loop */

int main(int argc, char **argv) {
  const char *pos[3] = {0}; int np = 0, stats = 0, dis = 0; u64 limit = UINT64_MAX, trace = 0, tfrom = 0;
  for (int i = 1; i < argc; i++) {
    if (!strcmp(argv[i], "--stats")) stats = 1;
    else if (!strcmp(argv[i], "--disasm")) dis = 1;
    else if (!strcmp(argv[i], "--trace")) trace = num(argv[++i]);
    else if (!strcmp(argv[i], "--trace-from")) tfrom = num(argv[++i]);
    else if (!strcmp(argv[i], "--limit")) limit = num(argv[++i]);
    else if (argv[i][0] == '-' && argv[i][1]) host("unknown option ", argv[i]);
    else if (np < 3) pos[np++] = argv[i]; else host("too many arguments: ", argv[i]);
  }
  if (np != 3 && !(dis && np >= 1)) host("usage: chipsim PROGRAM MEMORY_IN MEMORY_OUT [--stats] [--trace N] [--trace-from K] [--limit N] [--disasm]", "");
  size_t pn; u8 *pb = slurp(pos[0], &pn, (size_t)REEL_WORDS * 5);
  if (pn % 5) host("program length is not a multiple of 5 bytes: ", pos[0]);
  nprog = (u32)(pn / 5);
  raw = malloc((nprog + 1) * sizeof *raw); prog = malloc((nprog + 1) * sizeof *prog);
  if (!raw || !prog) host("out of memory", "");
  for (u32 i = 0; i < nprog; i++) {
    u64 w = 0; for (int k = 0; k < 5; k++) w |= (u64)pb[i * 5 + k] << (8 * k);
    raw[i] = w; prog[i] = decode(w);
  }
  if (dis) {
    char s[120];
    for (u32 i = 0; i < nprog; i++) { disasm(s, raw[i], prog[i]);
      printf("%7u  %010llx  %s%s\n", i, (unsigned long long)raw[i], s, prog[i].op == ILL ? "  ; illegal" : prog[i].op == OP_BANK ? "  ; bank conflict" : ""); }
    return 0;
  }
  deep = calloc(DEEP_WORDS, 4); tray = calloc(TRAY_WORDS, 4);
  if (!deep || !tray) host("out of memory", "");
  size_t mn = 0;
  { FILE *f = fopen(pos[1], "rb"); if (!f) host("cannot open ", pos[1]);
    size_t r; while (mn < (size_t)DEEP_WORDS * 4 && (r = fread((u8 *)deep + mn, 1, (size_t)DEEP_WORDS * 4 - mn, f)) > 0) mn += r;
    if (mn == (size_t)DEEP_WORDS * 4 && fgetc(f) != EOF) host("memory image larger than deep memory: ", pos[1]);
    fclose(f); }

  static Frame st[STACK]; int sp = 0; u32 lend = UINT32_MAX;
  u32 fifo[4]; u64 fifo_t[4]; int fh = 0, fc = 0;
  u64 zt = 0; int zbusy = 0;
  u64 vr[16] = {0}, qr[4] = {0};
  u64 t = 0, n = 0, stall = 0, cls[5] = {0};
  u32 pc = 0; u32 code = 0;
  u32 tmp[LANES] __attribute__((aligned(64))), r[LANES] __attribute__((aligned(64)));
#define RELEND() (lend = (sp && st[sp - 1].kind) ? st[sp - 1].end : UINT32_MAX)
#define WAITFOR(x) do { u64 _x = (x); if (_x > t) { stall += _x - t; t = _x; } } while (0)
#define OPN() (d->k ? (u32)d->imm : cell[d->imm])
#define WAITB() do { WAITFOR(vr[d->len]); if (d->kind < 2) WAITFOR(vr[d->b]); } while (0)
#define OLD() do { if (d->guard) WAITFOR(vr[d->a]); } while (0)
  for (;;) {
    cur_pc = pc;
    if (pc >= nprog) fault("E-PC", "execution ran past the last instruction of the program (%u words)", nprog);
    if (n >= limit) fault("E-LIMIT", "instruction limit %llu reached", (unsigned long long)limit);
    const Ins *d = &prog[pc];
    u32 next = pc + 1; u64 t0 = t;
    n++; cls[d->op < 0x10 ? 0 : d->op < 0x22 || d->op >= 0x42 ? 1 : d->op < 0x28 ? 2 : d->op < 0x30 ? 3 : 4]++;
    switch (d->op) {
    case ILL: fault("E-ILLEGAL", "undefined opcode, function code or register, or a reserved bit is set");
    case OP_BANK: fault("E-BANK", "v%u and v%d are in the same register bank", d->len, d->b);
    case STOP:
      if (d->imm == 0 && any_busy && (ch[0].busy || ch[1].busy)) fault("E-OPEN", "stop #0 with an outstanding transfer on x%d", ch[0].busy ? 0 : 1);
      t += 1; code = (u32)d->imm; goto done;
    case SKIP:
      if (d->fn == 0 || (d->fn == 1) == T) {
        next = pc + 1 + d->len; t += 3;
        if (next > lend) fault("E-SEQ", "skip target %u is beyond the end %u of the innermost loop", next, lend);
      } else t += 1;
      break;
    case LOOP: case LOOPX: {
      u32 end = pc + 1 + d->len; i32 c = d->op == LOOP ? (i32)OPN() : 1;
      if (end > lend) fault("E-SEQ", "loop end %u is beyond the end %u of the enclosing loop", end, lend);
      t += 2;
      if (c <= 0) { next = end; break; }
      if (sp == STACK) fault("E-SEQ", "sequencer stack overflow (12 frames)");
      st[sp++] = (Frame){pc + 1, end, 0, (u32)c, d->op == LOOP ? 1 : 2}; lend = end; break; }
    case LEAVE:
      if (!sp || !st[sp - 1].kind) fault("E-SEQ", "leave outside a loop");
      if (d->fn == 0 || (d->fn == 1) == T) { next = st[--sp].end; RELEND(); t += 3; } else t += 1;
      break;
    case CALL:
      if (sp == STACK) fault("E-SEQ", "sequencer stack overflow (12 frames)");
      st[sp++] = (Frame){pc + 1, 0, 0, 0, 0}; lend = UINT32_MAX; next = d->len; t += 3; break;
    case RET:
      if (!sp || st[sp - 1].kind) fault("E-SEQ", sp ? "ret inside an open loop" : "ret without call");
      next = st[--sp].start; RELEND(); t += 3; break;
    case LIDX: {
      for (int k = 0; k <= d->imm; k++) if (sp - 1 - k < 0 || !st[sp - 1 - k].kind) fault("E-SEQ", "no loop at depth %d in this routine", d->imm);
      W[d->a] = st[sp - 1 - d->imm].idx; t += 1; break; }
    case IDLE: t += 1; break;

    case ALU: {
      u32 a = W[d->b], b = OPN(), x; int c = 1;
      switch (d->fn) {
      case 0: x = b; break; case 1: x = a + b; break; case 2: x = a - b; break; case 3: x = b - a; break;
      case 4: x = a * b; c = 2; break; case 5: x = (u32)(((u64)a * b) >> 32); c = 2; break;
      case 6: x = a & b; break; case 7: x = a | b; break; case 8: x = a ^ b; break;
      case 9: x = shl_(a, b); break; case 10: x = shr_(a, b); break; case 11: x = sar_(a, b); break;
      case 12: x = (i32)a < (i32)b ? a : b; break; case 13: x = (i32)a > (i32)b ? a : b; break;
      case 14: x = T ? a : b; break;
      case 16: x = fadd_(a, b); c = 3; break; case 17: x = fsub_(a, b); c = 3; break; case 18: x = fsub_(b, a); c = 3; break;
      case 19: x = fmul_(a, b); c = 3; break; case 20: x = fmin_(a, b); c = 3; break; default: x = fmax_(a, b); c = 3;
      }
      W[d->a] = x; t += (u64)c; break; }
    case CMP: T = cmp1(d->fn, W[d->b], OPN()); t += 1; break;
    case UN: W[d->a] = unary(d->fn, W[d->b]); t += (d->fn < 3 || d->fn == 11) ? 1 : 3; break;
    case LDHI: W[d->a] = (W[d->a] & 0xffff) | (u32)d->imm << 16; t += 1; break;
    case PUT: cell[d->a] = W[d->b]; t += 1; break;
    case PUTK: cell[d->a] = (u32)d->imm; t += 1; break;
    case FLAG: W[d->a] = (u32)T; t += 1; break;
    case PSET: { u32 x = OPN(); if (d->fn == 0) prow[d->a] = (i32)x; else if (d->fn == 1) pstep[d->a] = (i32)x; else prow[d->a] = (i32)((u32)prow[d->a] + x); t += 1; break; }
    case PGET: W[d->a] = (u32)prow[d->b]; t += 1; break;

#define ADDR() ((d->k ? 0 : cell[d->b]) + (u32)d->imm)
    case TGET: case TPUT: {
      u32 a = ADDR(); if (a >= TRAY_WORDS) fault("E-TRAY", "tray word address %u is not below 18432", a);
      if (any_busy) tray_guard(a, (i64)a + 1, d->op == TPUT);
      if (d->op == TGET) { W[d->a] = tray[a]; t += 2; } else { tray[a] = W[d->a]; t += 1; }
      break; }
    case FETCH: case POST: {
      u32 a = ADDR(); if (a >= DEEP_WORDS) fault("E-DEEP", "deep word address %u is not below 134217728", a);
      if (any_busy) deep_guard(a, (i64)a + 1, d->op == POST);
      if (d->op == POST) { deep[a] = W[d->a]; t += 4; break; }
      if (fc == 4) fault("E-FIFO", "fetch with four uncollected responses");
      int k = (fh + fc++) & 3; fifo[k] = deep[a]; fifo_t[k] = t + 40; t += 1; break; }
    case RECV:
      if (!fc) fault("E-FIFO", "recv with no fetch outstanding");
      WAITFOR(fifo_t[fh]); W[d->a] = fifo[fh]; fh = (fh + 1) & 3; fc--; t += 1; break;

    case XSET: ch[d->a].f[d->fn] = OPN(); t += 1; break;
    case XGO: xgo(d->a, d->fn, t); t += 1; break;
    case XWAIT: if (ch[d->a].busy) { WAITFOR(ch[d->a].done); ch[d->a].busy = 0; any_busy = ch[0].busy | ch[1].busy; } t += 1; break;

    case VLD: case VST: {
      i64 row = (i64)prow[d->b] + d->imm;
      if (row < 0 || row >= TRAY_ROWS) fault("E-TRAY", "tray row %lld is not in 0..767", (long long)row);
      if (any_busy) tray_guard(row * LANES, row * LANES + LANES, d->op == VST);
      u32 *p = tray + row * LANES;
      if (d->op == VLD) { memcpy(v[d->a], p, LANES * 4); vr[d->a] = t + 3; }
      else { WAITFOR(vr[d->a]); commit(p, v[d->a], d->guard); }
      if (d->k) prow[d->b] = (i32)((u32)prow[d->b] + (u32)pstep[d->b]);
      t += 1; break; }
    case VALU: {
      WAITB(); OLD();
      valu(d->fn, r, v[d->len], getb(d, tmp)); commit(v[d->a], r, d->guard);
      vr[d->a] = t + ((d->fn < 8 || d->fn == 11) ? 4 : 2); t += 1; break; }
    case VCMP: WAITB(); m[d->a] = vcmp(d->fn, v[d->len], getb(d, tmp)) & gbits(d->guard); t += 2; break;
    case VUN: {
      WAITFOR(vr[d->len]); OLD();
      const u32 *a = v[d->len];
      if (d->fn == 0) memcpy(r, a, sizeof r);
      else if (d->fn == 1) EACH r[i] = a[i] ^ 0x80000000u;
      else if (d->fn == 2) EACH r[i] = a[i] & 0x7fffffffu;
      else if (d->fn == 3) EACH r[i] = b_((float)(i32)a[i]);
      else EACH r[i] = unary(d->fn, a[i]);
      commit(v[d->a], r, d->guard);
      vr[d->a] = t + ((d->fn < 3 || d->fn == 11) ? 2 : 4); t += 1; break; }
    case VMAC: {
      WAITB();
      const u32 *a = v[d->len], *b = getb(d, tmp), *c = q[d->a];
      if (d->fn == 0) EACH r[i] = fadd_(c[i], fmul_(a[i], b[i]));
      else if (d->fn == 1) EACH r[i] = fsub_(c[i], fmul_(a[i], b[i]));
      else EACH r[i] = c[i] + a[i] * b[i];
      commit(q[d->a], r, d->guard); qr[d->a] = t + 5; t += 1; break; }
    case QSET: if (d->k) { WAITFOR(vr[d->len]); memcpy(q[d->a], v[d->len], LANES * 4); } else memset(q[d->a], 0, LANES * 4);
      qr[d->a] = t + 1; t += 1; break;
    case QGET: WAITFOR(qr[d->b]); memcpy(v[d->a], q[d->b], LANES * 4); vr[d->a] = t + 1; t += 1; break;
    case SLOW: {
      if (zbusy) fault("E-SLOW", "the slow unit holds an uncollected result");
      WAITFOR(vr[d->len]); const u32 *a = v[d->len];
      if (d->fn == 0) { if (d->kind < 2) WAITFOR(vr[d->b]); const u32 *b = getb(d, tmp); EACH z[i] = canon(b_(f_(a[i]) / f_(b[i]))); zt = t + 22; }
      else if (d->fn == 1) { EACH z[i] = fsqrt_(a[i]); zt = t + 26; }
      else { EACH z[i] = canon(b_(1.0f / f_(a[i]))); zt = t + 14; }
      zbusy = 1; t += 1; break; }
    case COLL:
      if (!zbusy) fault("E-SLOW", "collect with nothing started in the slow unit");
      WAITFOR(zt); OLD(); commit(v[d->a], z, d->guard); zbusy = 0; vr[d->a] = t + 1; t += 1; break;
    case VFILL: case VIOTA: {
      u32 x = OPN(); OLD();
      if (d->op == VFILL) EACH r[i] = x; else EACH r[i] = x + (u32)i;
      commit(v[d->a], r, d->guard); vr[d->a] = t + 2; t += 1; break; }
    case VSLIP: {
      u32 k = OPN(); if (k > LANES) fault("E-LANE", "slip distance %d is not in 0..24", (i32)k);
      WAITFOR(vr[d->len]); WAITFOR(vr[d->b]);
      u32 two[2 * LANES]; memcpy(two, v[d->len], LANES * 4); memcpy(two + LANES, v[d->b], LANES * 4);
      memcpy(v[d->a], two + k, LANES * 4); vr[d->a] = t + 3; t += 1; break; }
    case VPERM: {
      WAITFOR(vr[d->len]); WAITFOR(vr[d->b]);
      EACH { u32 k = v[d->b][i]; r[i] = k < LANES ? v[d->len][k] : 0; }
      memcpy(v[d->a], r, LANES * 4); vr[d->a] = t + 3; t += 1; break; }
    case VLANE: {
      u32 k = OPN(); if (k >= LANES) fault("E-LANE", "lane number %d is not in 0..23", (i32)k);
      WAITFOR(vr[d->len]); W[d->a] = v[d->len][k]; t += 2; break; }
    case VRED: {
      static const u32 ident[7] = {0x80000000u, 0x7f800000u, 0xff800000u, 0, 0x7fffffffu, 0x80000000u, 0};
      WAITFOR(vr[d->len]);
      EACH r[i] = ident[d->fn];
      commit(r, v[d->len], d->guard);
      u32 x = r[0];
      switch (d->fn) {
      case 0: for (int i = 0; i < 12; i++) r[i] = fadd_(r[i], r[i + 12]);
        for (int i = 0; i < 6; i++) r[i] = fadd_(r[i], r[i + 6]);
        for (int i = 0; i < 3; i++) r[i] = fadd_(r[i], r[i + 3]);
        x = fadd_(fadd_(r[0], r[1]), r[2]); break;
      case 1: EACH x = fmin_(x, r[i]); break;
      case 2: EACH x = fmax_(x, r[i]); break;
      case 3: x = 0; EACH x += r[i]; break;
      case 4: EACH x = (i32)x < (i32)r[i] ? x : r[i]; break;
      case 5: EACH x = (i32)x > (i32)r[i] ? x : r[i]; break;
      default: x = 0; EACH x |= r[i];
      }
      W[d->a] = x; t += 8; break; }
    case DRAW: case STREW: {
      u32 base = cell[d->imm], on = gbits(d->guard); int k = 0;
      WAITFOR(vr[d->b]);
      if (d->op == DRAW) OLD(); else WAITFOR(vr[d->len]);
      memcpy(tmp, v[d->b], sizeof tmp);
      EACH if (on >> i & 1) {
        u32 a = base + tmp[i]; k++;
        if (a >= DEEP_WORDS) fault("E-DEEP", "lane %d: deep word address %u is not below 134217728", i, a);
        if (any_busy) deep_guard(a, (i64)a + 1, d->op == STREW);
        if (d->op == DRAW) v[d->a][i] = deep[a]; else deep[a] = v[d->len][i];
      }
      if (d->op == DRAW) { t += 40 + 2 * (u64)k; vr[d->a] = t; } else t += 4 + 4 * (u64)k;
      break; }
    case MLOG: { u32 a = m[d->b], b = m[d->c];
      m[d->a] = (d->fn == 0 ? a & b : d->fn == 1 ? a | b : d->fn == 2 ? a ^ b : d->fn == 3 ? a & ~b : ~a) & 0xffffffu; t += 1; break; }
    case MFIRST: { i32 k = (i32)OPN(); m[d->a] = k <= 0 ? 0 : k >= LANES ? 0xffffffu : (1u << k) - 1; t += 1; break; }
    case MBITS: m[d->a] = OPN() & 0xffffffu; t += 1; break;
    case MGET: W[d->a] = d->fn ? (u32)__builtin_popcount(m[d->b]) : m[d->b]; t += 1; break;
    }
    if (trace && n > tfrom) {
      char s[120]; disasm(s, raw[pc], *d);
      printf("%llu clk=%llu pc=%u  %s", (unsigned long long)(n - 1), (unsigned long long)t0, pc, s); trace_result(d); putchar('\n'); trace--;
    }
    while (next == lend) {
      Frame *f = &st[sp - 1];
      f->idx++;
      if (f->kind == 2 || f->idx < f->count) { next = f->start; break; }
      sp--; RELEND();
    }
    pc = next;
  }
done:
  if (trace && n > tfrom) { printf("%llu clk=%llu pc=%u  stop #%u\n", (unsigned long long)(n - 1), (unsigned long long)t - 1, pc, code); }
  if (stats) {
    printf("clocks        %llu\ninstructions  %llu\nstall clocks  %llu\n", (unsigned long long)t, (unsigned long long)n, (unsigned long long)stall);
    printf("sequencer     %llu\nscalar        %llu\nscalar memory %llu\ntransfer      %llu\nvector        %llu\n", (unsigned long long)cls[0],
      (unsigned long long)cls[1], (unsigned long long)cls[2], (unsigned long long)cls[3], (unsigned long long)cls[4]);
    printf("words in      %llu\nwords out     %llu\n", (unsigned long long)words_in, (unsigned long long)words_out);
  }
  if (code) { fflush(stdout); fprintf(stderr, "stopped: pc=%u code=%u\n", pc, code); return 2; }
  { FILE *f = fopen(pos[2], "wb"); if (!f) host("cannot write ", pos[2]);
    if (fwrite(deep, 1, mn, f) != mn || fclose(f)) host("cannot write ", pos[2]); }
  return 0;
}
