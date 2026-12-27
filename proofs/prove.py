#!/usr/bin/env python3
"""Checks models of 82 of the 140 rewrites of frugl with Z3.

    pip install z3-solver==5.5.0
    cargo build --release
    python3 proofs/prove.py

Only this script needs the solver. frugl and its build do not.

`rules.txt` lists every rewrite and where its code is. Here `@bits` rules
promise the same bits: floats are IEEE f32 with NaN, infinities, -0 and
rounding, or an op is a function that nothing is known about, so that only the
same ops on the same values in the same order are equal. `@real` rules are
gradients, which hold in real numbers. Each gives claims, and Z3 looks for a
size or a number that breaks one. A claim that it cannot decide is not proved.

A size is a free variable. A loop is an induction over its length. A tensor of
any rank is handled one axis at a time, since an address is a sum over axes.

The rules are models of the code, written by hand, except for the gradients,
which are read from what `frugl grad` prints. `@wrong` plants mistakes that Z3
has to refuse with a counterexample.
"""

import math
import multiprocessing
import os
import re
import subprocess
import sys
import tempfile
import time

from z3 import *

HERE = os.path.dirname(os.path.abspath(__file__))
FRUGL = os.environ.get("FRUGL", os.path.join(HERE, "../target/release/frugl"))
STEPS = 100000000  # of Z3 for a question. The longest takes 2 million
SLOW = 5  # seconds

RULES, WRONG = {}, []


def rule(kind, name):
    def add(f):
        assert name not in RULES, name
        RULES[name] = (kind, f)
        return f

    return add


def bits(name):
    return rule("bits", name)


def real(name):
    return rule("real", name)


def wrong(name, what, **change):
    """Rule `name` with a mistake: `change` goes to its function."""
    WRONG.append((name, what, change))


# A claim is (what, assumptions, conclusion).

F = Float32()
RM = RNE()
INF, NINF, ZERO, NZERO = (
    fpPlusInfinity(F),
    fpMinusInfinity(F),
    fpPlusZero(F),
    fpMinusZero(F),
)
Value = DeclareSort("Value")  # the bits of a number, with ops nobody knows
add = Function("add", Value, Value, Value)
mul = Function("mul", Value, Value, Value)
sub = Function("sub", Value, Value, Value)
div = Function("div", Value, Value, Value)
exp = Function("exp", Value, Value)
load = Function("load", IntSort(), IntSort(), Value)  # buffer, address
zero, one = Consts("zero one", Value)


def ints(names):
    return Ints(names)


def within(*pairs):
    return [And(0 <= i, i < n) for i, n in pairs]


def fold(what, assume, k, lengths, terms, starts=(zero, zero)):
    """Two sums that add up in order: they have the same bits if they start
    alike, are as long and add the same term at each place `k`. The induction
    over the length adds equal terms to equal sums."""
    n, m = lengths
    s, t = terms
    return [
        (what + ": start", assume, starts[0] == starts[1]),
        (what + ": length", assume, n == m),
        (what + ": term", assume + [0 <= k, k < n], s == t),
    ]


# ---------------------------------------------------------------- numbers


def ir_max(x, y):
    """`Float::max` of the interpreter."""
    other = If(fpIsNaN(x), y, If(fpIsNaN(y), x, If(fpGT(x, y), x, y)))
    return If(fpEQ(x, y), If(fpIsNegative(x), y, x), other)


def ir_min(x, y):
    other = If(fpIsNaN(x), y, If(fpIsNaN(y), x, If(fpLT(x, y), x, y)))
    return If(fpEQ(x, y), If(fpIsNegative(x), x, y), other)


@bits("max-in-c")
def _(zeros=True):
    x, y = FPs("x y", F)
    tie = And(fpEQ(x, y), Not(fpIsNegative(x))) if zeros else False
    c = If(Or(fpGT(x, y), fpNEQ(y, y), tie), x, y)
    # fmaxf may give either zero, but then the branch before it is taken.
    top = If(fpEQ(x, y), If(fpIsNegative(x), y, x), ir_max(x, y))
    return [("frugl_maxf", [], c == ir_max(x, y)), ("frugl_topf", [], top == ir_max(x, y))]


wrong("max-in-c", "a max by a comparison, which loses the sign of 0", zeros=False)


@bits("min-in-c")
def _():
    x, y = FPs("x y", F)
    c = If(Or(fpLT(x, y), fpNEQ(y, y), And(fpEQ(x, y), fpIsNegative(x))), x, y)
    return [("frugl_minf", [], c == ir_min(x, y))]


@bits("min-as-max")
def _():
    a, x, m = FPs("a x m", F)
    return [
        ("start", [], fpNeg(NINF) == INF),
        ("step", [m == fpNeg(a)], fpNeg(ir_max(m, fpNeg(x))) == ir_min(a, x)),
    ]


@bits("max-in-lanes")
def _(start=NINF):
    s, t, x = FPs("s t x", F)
    number = [Not(fpIsNaN(s)), Not(fpIsNaN(t))]
    return [
        ("a maximum is never NaN", number[:1], Not(fpIsNaN(ir_max(s, x)))),
        ("a lane of one", number[:1], ir_max(s, ir_max(start, x)) == ir_max(s, x)),
        ("a lane goes on", number, ir_max(s, ir_max(t, x)) == ir_max(ir_max(s, t), x)),
        ("any order", number, ir_max(s, t) == ir_max(t, s)),
    ]


wrong("max-in-lanes", "lanes that start from 0", start=ZERO)


@bits("sum-skips-zeros")
def _(sums_start=True):
    s, x, z = FPs("s x z", F)
    a, b, c = FPs("a b c", F)
    zeros = [fpIsZero(a), fpIsZero(b)]  # of any sign
    # The same number, or two zeros of any sign.
    like = lambda x, y: Or(x == y, And(fpIsZero(x), fpIsZero(y)))
    # A sum that starts from +0 is never -0, so adding a zero keeps it.
    never = [s != NZERO] if sums_start else []
    return [
        ("a sum starts", [], Not(ZERO == NZERO)),
        ("a sum goes on", [s != NZERO], fpAdd(RM, s, x) != NZERO),
        ("a zero more", never + [fpIsZero(z)], fpAdd(RM, s, z) == s),
        ("0 before it", never, fpAdd(RM, ZERO, s) == s),
        # The terms of tests/rewrites in frugl-train rely on these too.
        ("a zero of the other sign", never + zeros, fpAdd(RM, s, a) == fpAdd(RM, s, b)),
        ("one in a sum", zeros, like(fpAdd(RM, a, c), fpAdd(RM, b, c))),
        ("one in a product", zeros, like(fpMul(RM, a, c), fpMul(RM, b, c))),
    ]


wrong("sum-skips-zeros", "a sum that may be -0", sums_start=False)


@bits("logits-that-count")
def _(finite=True):
    s, loss = FPs("s loss", F)
    small = [Not(fpIsNaN(loss)), Not(fpIsInf(loss))] if finite else []
    old, new = fpMul(RM, loss, ZERO), fpMul(RM, ZERO, ZERO)
    return [
        ("a loss that the mask drops", small, fpIsZero(old)),
        ("the sum", small + [s != NZERO], fpAdd(RM, s, old) == fpAdd(RM, s, new)),
    ]


wrong("logits-that-count", "a loss of inf where the mask is 0", finite=False)


@bits("matmul-up-to-a-position")
def _(finite=True):
    # The weights past the filled positions of a KV cache are +0.
    s, b = FPs("s b", F)
    small = [Not(fpIsNaN(b)), Not(fpIsInf(b))] if finite else []
    past = fpAdd(RM, s, fpMul(RM, ZERO, b))
    i, p, n = ints("i p n")
    limit = If(p < 0, 0, If(p >= n, n, p + 1))
    return [
        ("the products past it add nothing", small + [s != NZERO], past == s),
        ("frugl_limit", within((i, n)), (i < limit) == (i <= p)),
    ]


wrong("matmul-up-to-a-position", "an infinity in the cache past it", finite=False)


@bits("softmax-up-to-a-position")
def _():
    m, s = FPs("m s", F)
    d = Float64()
    e, w = fpSub(RM, NINF, m), FP("w", d)
    row = [Not(fpIsNaN(m)), Not(fpIsInf(m))]
    ends = [fpGT(s, ZERO), Not(fpIsInf(s))]
    return [
        ("the max", row, ir_max(m, NINF) == m),
        ("exp is of -inf, so 0", row, e == NINF),
        ("the sum in f64", [w != fpMinusZero(d)], fpAdd(RM, w, fpToFP(RM, ZERO, d)) == w),
        ("the quotient", ends, fpDiv(RM, ZERO, s) == ZERO),
    ]


@bits("where-up-to-a-position")
def _():
    i, p, n = ints("i p n")
    x, fill, junk = Consts("x fill junk", Value)
    limit = If(p < 0, 0, If(p >= n, n, p + 1))
    stored = If(i < limit, x, junk)
    return [("a masked place reads the fill", within((i, n)), If(i <= p, stored, fill) == If(i <= p, x, fill))]


@bits("i32-constants")
def _(through_f32=False):
    i = BitVec("i", 32)
    d = Float64()
    v = fpToFP(RM, i, d)  # the f64 of the IR
    if through_f32:
        v = fpToFP(RM, fpToFP(RM, v, F), d)
        # Rust saturates at 2^31.
        top = fpGEQ(v, FPVal(2.0**31, d))
        return [("the literal", [Not(top)], fpToSBV(RTZ(), v, BitVecSort(32)) == i)]
    return [("the literal", [], fpToSBV(RTZ(), v, BitVecSort(32)) == i)]


wrong("i32-constants", "through f32, as frugl 0.5.14 did", through_f32=True)


# ---------------------------------------------------------------- loops


@bits("sum-in-blocks")
def _(restart=False):
    # The portable GEMM adds FRUGL_KC products, stores the sums and goes on
    # from them. So does a chunk of a reduction.
    block, size, j, n, k = ints("block size j n k")
    t = Function("t", IntSort(), Value)
    whole = Function("whole", IntSort(), Value)  # the sum of the first k terms
    unroll = whole(k + 1) == add(whole(k), t(k))
    c = Const("c", Value)
    first = c if not restart else zero
    return [
        ("a block goes on", [whole(k) == c, unroll], add(first, t(k)) == whole(k + 1)),
        (
            "its terms follow the last block",
            [0 <= block, size > 0, 0 <= j, j < size],
            And(block * size + j >= block * size, (block + 1) * size == block * size + size),
        ),
        (
            "every term is in one block",
            [size > 0, 0 <= k, k < n],
            And(0 <= k % size, k % size < size, (k / size) * size + k % size == k),
        ),
    ]


wrong("sum-in-blocks", "a block that starts again from 0 and is added", restart=True)


def interchange(swapped):
    """`out[j]` over a nest of `i` and `j` in either order. After `i` rounds
    each place holds the first `i` terms of its own sum."""
    i, j, at, n, m = ints("i j at n m")
    t = Function("t", IntSort(), IntSort(), Value)
    s = Function("s", IntSort(), IntSort(), Value)  # place, number of terms
    now = Function("now", IntSort(), Value)
    old = [now(j) == s(j, i), s(j, i + 1) == add(s(j, i), t(i, j))]
    # In round `i` the loop is at `at`: places before it are done.
    inv = lambda q, a: now(q) == If(q < a, s(q, i + 1), s(q, i))
    term = t(at, i) if swapped else t(i, at)
    after = lambda q: If(q == at, add(now(at), term), now(q))
    q = Int("q")
    steps = [s(at, i + 1) == add(s(at, i), t(i, at))]
    rng = within((at, m), (i, n), (q, m))
    return [
        ("a round adds one term to a place", old, add(now(j), t(i, j)) == s(j, i + 1)),
        (
            "a step keeps the other places",
            rng + steps + [inv(q, at), inv(at, at)],
            after(q) == If(q < at + 1, s(q, i + 1), s(q, i)),
        ),
    ]


@bits("sum-in-memory-order")
def _(swapped=False):
    return interchange(swapped)


wrong("sum-in-memory-order", "the axes of the terms swapped", swapped=True)


@bits("matmul-loops")
def _(order=False):
    # C[i,j] gets its products in the order of k whatever loop is outer.
    i, j, k, m, n, l = ints("i j k m n l")
    A = lambda i, k: load(0, i * l + k)
    B = lambda k, j: load(1, k * n + j)
    ir = mul(A(i, k), B(k, j))
    c = mul(A(i, k if not order else l - 1 - k), B(k if not order else l - 1 - k, j))
    return fold("C[i,j]", within((i, m), (j, n)), k, (l, l), (ir, c)) + interchange(False)


wrong("matmul-loops", "the products added from the last to the first", order=True)


@bits("matmul-pieces")
def _(shift=0):
    # The sum over the rows of tokens goes on from piece to piece.
    frm, r, rows, w, i, j, a, step = ints("frm r rows w i j a step")
    A = lambda r, i: load(0, r * a + i)
    B = lambda r, j: load(1, r * w + j)
    piece = lambda r: mul(load(0, (frm + shift) * a + r * a + i), load(1, frm * w + r * w + j))
    whole = Function("whole", IntSort(), Value)
    c = Const("c", Value)
    unroll = whole(frm + r + 1) == add(whole(frm + r), mul(A(frm + r, i), B(frm + r, j)))
    return [
        ("the next product", [c == whole(frm + r), unroll], add(c, piece(r)) == whole(frm + r + 1)),
        (
            "pieces follow each other",
            [step > 0, 0 <= frm, frm < rows],
            And(If(frm + step < rows, frm + step, rows) > frm, If(frm + step < rows, frm + step, rows) <= rows),
        ),
    ]


wrong("matmul-pieces", "a piece that is off by a row", shift=1)


@bits("rows-in-pieces")
def _():
    # A row of the logits, a loss or a gradient of the hidden states.
    frm, r, rows, i, j, k, w, l = ints("frm r rows i j k w l")
    whole = mul(load(0, (frm + r) * l + k), load(1, k * w + j))
    piece = mul(load(0, frm * l + r * l + k), load(1, k * w + j))
    f = Function("f", Value, Value)
    x = load(2, (frm + r) * w + j)
    return fold("a row of a product", within((r, rows)), k, (l, l), (whole, piece)) + [
        ("an elementwise op", [], f(x) == f(load(2, frm * w + r * w + j))),
        ("the rows joined", [], (frm + r) * w + j == frm * w + (r * w + j)),
    ]


@bits("short-sums")
def _(back=False):
    # `terms` in the order of the reduced axes a and b, for two of them.
    a, b, na, nb, sa, sb, o, i = ints("a b na nb sa sb o i")
    x, y = (i / nb % na, i % nb) if not back else (i % na, i / na % nb)
    ok = within((a, na), (b, nb)) + [i == a * nb + b]
    u, v = ints("u v")
    # Z3 finds the row at once. With it the places take no time. Both in one
    # question took more than a minute on some machines.
    row = i / nb == a
    return [
        ("the row", ok, row),
        ("the place on the first axis", ok + [row], x == a),
        ("the place on the second axis", ok + [row], y == b),
        ("the element", [u == a, v == b], o + (u * sa + v * sb) == o + a * sa + b * sb),
    ]


wrong("short-sums", "the terms in the order of the other axis", back=True)


# ---------------------------------------------------------------- views


@bits("view-permute")
def _(forward=False):
    # Axis k of the result is axis p[k] of the value. The interpreter reads
    # x at the strides of the axes in the new order.
    k = Int("k")
    p, stride, index = (Function(n, IntSort(), IntSort()) for n in ("p", "stride", "index"))
    inv = Function("inv", IntSort(), IntSort())
    there = [inv(p(k)) == k, p(inv(k)) == k]
    take = stride(p(k)) if not forward else stride(inv(k))
    return [("axis k", there, index(k) * take == index(inv(p(k))) * stride(p(k)))]


wrong("view-permute", "the inverse order of the axes", forward=True)


@bits("view-broadcast")
def _(always=False):
    i, d, out, s = ints("i d out s")
    ok = [Or(d == out, d == 1), d >= 1] + within((i, out))
    view = i * If(d == out, s, 0) if not always else i * s
    return [("an axis", ok, view == If(d == 1, 0, i) * s)]


wrong("view-broadcast", "an axis of size 1 that keeps its stride", always=True)


@bits("view-slice")
def _(off=0):
    i, start, s, rest, more = ints("i start s rest more")
    return [
        ("an axis", [], (rest + (start + off) * s) + (more + i * s) == rest + more + (start + i) * s)
    ]


wrong("view-slice", "a slice that is off by one", off=1)


@bits("view-reshape-by-runs")
def _(check=True):
    # Joining one more axis to a run whose elements lie `s` apart.
    i, d, r, n, s, outer = ints("i d r n s outer")
    ok = [outer == s * n] if check else []
    return [
        ("one more axis", ok + within((i, d), (r, n)), i * outer + r * s == (i * n + r) * s),
        ("its place in the run", within((i, d), (r, n)), And(0 <= i * n + r, i * n + r < d * n)),
    ]


wrong("view-reshape-by-runs", "a transpose that is reshaped as if in order", check=False)


@bits("batch-with-one-stride")
def _():
    # `batch_stride`: batch b of the dims [d, n] lies b * s further on.
    i, r, d, n, s, outer = ints("i r d n s outer")
    rng = within((i, d), (r, n))
    return [("two dims", rng + [outer == s * n], i * outer + r * s == (i * n + r) * s)]


@bits("batch-into-rows")
def _(gaps=False):
    b, i, k, m, ld, stride, batch, j = ints("b i k m ld stride batch j")
    row = b * m + i
    ok = within((b, batch), (i, m)) + ([] if gaps else [stride == m * ld])
    shared = Int("shared")
    return [
        ("A and C", ok, b * stride + i * ld + k == row * ld + k),
        ("B", ok + [shared == 0], b * shared + k * ld + j == k * ld + j),
        ("a row of the batch", ok, And(0 <= row, row < batch * m)),
        ("and only one", ok, And(row / m == b, row % m == i)),
    ]


wrong("batch-into-rows", "batches with gaps between them", gaps=True)


@bits("groups-into-rows")
def _(shared=True):
    # Query heads g share the key head: B has stride 0 over them.
    g, i, m, s, outer, groups, bs, rest = ints("g i m s outer groups bs rest")
    ok = within((g, groups), (i, m)) + [outer == s * m] + ([bs == 0] if shared else [])
    return [
        ("A", ok, g * outer + i * s == (g * m + i) * s),
        ("B", ok, g * bs + rest == rest),
    ]


wrong("groups-into-rows", "groups that do not share B", shared=False)


@bits("matrices-from-a-table")
def _():
    # B[b] = table[idx[b]] read where it lies.
    b, k, j, rows, cols, e = ints("b k j rows cols e")
    idx = Function("idx", IntSort(), IntSort())
    B = Function("B", IntSort(), Value)
    rng = within((k, rows), (j, cols), (idx(b), e))
    copied = B((b * rows + k) * cols + j) == load(0, (idx(b) * rows + k) * cols + j)
    return [
        ("an element of B", rng + [copied], B((b * rows + k) * cols + j) == load(0, idx(b) * (rows * cols) + k * cols + j))
    ]


@bits("layers-of-a-param")
def _(swap=False):
    layer, i, n, layers = ints("layer i n layers")
    at = layer * n + i if not swap else (layers - 1 - layer) * n + i
    return [("an element", within((layer, layers), (i, n)), load(0, at) == load(0, n * layer + i))]


wrong("layers-of-a-param", "the layers the other way round", swap=True)


@bits("pad-in-boxes")
def _(cuts=True):
    # On one axis, a box between two cuts next to each other is inside or
    # outside of the pad, whose ends are cuts too.
    lo, hi, start, end, i = ints("lo hi start end i")
    x = Function("x", IntSort(), Value)
    apart = [lo < hi, start < end, lo <= i, i < hi]
    if cuts:
        apart += [Or(start <= lo, start >= hi), Or(end <= lo, end >= hi)]
    inside = And(start <= lo, hi <= end)
    ir = If(And(start <= i, i < end), x(i - start), zero)
    return [("an element", apart, If(inside, x(i - start), zero) == ir)]


wrong("pad-in-boxes", "a box across the edge of a pad", cuts=False)


@bits("concat-in-parts")
def _():
    i, a, b, x, inner, d, outer, p = ints("i a b x inner d outer p")
    # Element (p, i, x) of [a, b] along an axis with `inner` after it.
    k = p * (a + b) * inner + i * inner + x
    second = (p * (a + b) + a) * inner + (i - a) * inner + x
    return [("a part goes to its own place", within((i, a + b), (x, inner)) + [i >= a], k == second)]


@bits("causal-mask")
def _(window=True):
    i, j, t, w = ints("i j t w")
    x, fill = Consts("x fill", Value)
    ir = If(Or(j > i, i - j >= w), fill, x)
    near = If(i - j < w, x, fill) if window else x
    return [
        ("with a window", within((i, t), (j, t)) + [w >= 1], If(j <= i, near, fill) == ir),
        ("without", within((i, t), (j, t)) + [w == t], If(j <= i, x, fill) == ir),
    ]


wrong("causal-mask", "a mask that forgets its window", window=False)


# ---------------------------------------------------------------- fusion


# ------------------------------------------------- kernels and their memory


def kernels(reads, writes, late=False):
    """Two kernels as functions on memory. Kernel k writes the places W_k, each
    a function of the place and of what it reads, R_k. If they read a memory
    that differs, then at some place of R_k."""
    A = IntSort()
    R = [Function(f"R{k}", A, BoolSort()) for k in (1, 2)]
    W = [Function(f"W{k}", A, BoolSort()) for k in (1, 2)]
    v = [Function(f"v{k}", A, IntSort(), Value) for k in (1, 2)]
    m = Function("m", A, Value)
    a, d1, d2, s1, s2, t1, t2 = ints("a d1 d2 s1 s2 t1 t2")
    run = lambda mem, k, s: (lambda q: If(W[k](q), v[k](q, s), mem(q)))
    one_first = run(m, 0, s1)
    ab = run(one_first, 1, t2)
    two_first = run(m, 1, s2)
    ba = run(two_first, 0, t1)
    differ = [
        Or(s1 == t1, And(R[0](d1), m(d1) != two_first(d1))),
        Or(s2 == t2, And(R[1](d2), m(d2) != one_first(d2))),
    ]
    apart = []
    for q in (a, d1, d2):
        if writes:
            apart.append(Not(And(W[0](q), W[1](q))))
        if reads:
            apart += [Not(And(W[0](q), R[1](q))), Not(And(W[1](q), R[0](q)))]
    return [("either may run first", differ + apart, ab(a) == ba(a))]


@bits("move-a-kernel")
def _(reads=True, writes=True):
    return kernels(reads, writes)


wrong("move-a-kernel", "past a kernel that makes what it reads", reads=False)
wrong("move-a-kernel", "past a kernel that writes the same place", writes=False)


@bits("merge-kernels")
def _(same=True):
    # Iteration i of the second kernel now runs before iteration j > i of the
    # first. They may touch the same place only if both reach it on the same
    # iteration, and no two iterations of a kernel store to one place.
    i, j = ints("i j")
    a, b = (Function(n, IntSort(), IntSort()) for n in "ab")
    ok = [i != j, Implies(a(i) == a(j), i == j)]
    if same:
        ok += [b(i) == a(i), b(j) == a(j)]
    return [("iterations apart", ok, b(i) != a(j))] + kernels(True, True)


wrong("merge-kernels", "two kernels that reach a place on other iterations", same=False)


@bits("one-place-an-iteration")
def _(gap=True):
    # `one_to_one`, one axis more: its stride `s` is larger than `span`, how
    # far apart two places on the axes before it are at most.
    i, j, x, y, s, span, e = ints("i j x y s span e")
    ok = within((i, e), (j, e)) + [0 <= x, x <= span, 0 <= y, y <= span, i != j]
    ok += [s > span] if gap else [s > 0]
    return [
        ("other places", ok, i * s + x != j * s + y),
        ("how far apart", ok, i * s + x <= span + s * (e - 1)),
    ]


wrong("one-place-an-iteration", "a stride that is too small", gap=False)


@bits("rows-in-one-kernel")
def _():
    # As `merge-kernels` with a row in place of an iteration: what row r may
    # touch lies in its own `span` bytes.
    r, q, x, y, span = ints("r q x y span")
    ok = [r != q, r >= 0, q >= 0] + within((x, span), (y, span))
    return [("rows apart", ok, r * span + x != q * span + y)] + kernels(True, True)


@bits("attention-in-parts")
def _(inside=True):
    # `Reach`: a part starts at 0, ends before `size` and the next lies
    # `size` further on.
    p, q, first, last, size, x, y, batch, n, parts = ints("p q first last size x y batch n parts")
    ok = [first >= 0, p != q, p >= 0, q >= 0, first <= x, x <= last, first <= y, y <= last]
    ok += [last < size] if inside else [size >= 1]
    b, stride, off = ints("b stride off")
    far1, a1, d1, d2, step, part = ints("far1 a1 d1 d2 step part")
    return [
        ("parts are apart", ok, p * size + x != q * size + y),
        (
            # Loops that divide into d1 and d2 parts: `Reach::of` looks at how
            # far apart the parts of each loop are, `step` for the last one.
            "parts are equally far apart",
            [far1 == a1 * step, part == d1 * a1 + d2],
            d1 * far1 + d2 * step == part * step,
        ),
        ("a batch of a part", [n >= 1] + within((b, n)), off + (p * n) * stride + b * stride == off + (p * n + b) * stride),
        (
            "every batch is in one part",
            [n >= 1, batch == n * parts, parts >= 2] + within((x, batch)),
            And(0 <= x / n, x / n < parts, x / n * n + x % n == x),
        ),
    ] + kernels(True, True)


wrong("attention-in-parts", "a part that reaches into the next", inside=False)


@bits("store-in-the-order-of-a-copy")
def _(carry=False):
    # `Order::apply` for two digits: element h * n + l goes to h * th + l * tl.
    n, th, tl = ints("n th tl")
    h, l, dh, dl, i, m = ints("h l dh dl i m")
    e = (h * n + l) + i * (dh * n + dl)
    digits = [n >= 1, h >= 0, dh >= 0, dl >= 0, l >= 0, 0 <= i, i < m]
    if not carry:
        digits.append(l + dl * (m - 1) < n)
    low, high = l + i * dl, h + i * dh
    # Any element with the digits x and y. With `high` and `low` written out
    # Z3 can take more than a minute.
    q, x, y = ints("q x y")
    number = [n >= 1, q == x * n + y, 0 <= y, y < n]
    return [
        ("no carry", digits, And(0 <= low, low < n)),
        ("the element", [], e == high * n + low),
        ("the high digit", number, q / n == x),
        ("the low digit", number + [q / n == x], q % n == y),
        ("where it goes", [], (h * th + l * tl) + i * (dh * th + dl * tl) == high * th + low * tl),
    ]


wrong("store-in-the-order-of-a-copy", "a loop that carries into the next digit", carry=True)


@bits("update-in-place")
def _(same=True, first=True):
    # The kernel reads the old value of a place only in the iteration that
    # writes it. `now` is the param in the middle of the loop, at iteration i.
    f = Function("f", Value, Value, Value)
    i, q, n = ints("i q n")
    old, now, g = (Function(x, IntSort(), Value) for x in ("old", "now", "g"))
    inv = lambda q, a: now(q) == If(And(0 <= q, q < a), f(old(q), g(q)), old(q))
    read = i if same else i - 1
    after = If(q == i, f(now(read), g(i)), now(q))
    rng = [0 <= i, i < n, 0 <= q, q < n]
    want = If(q < i + 1, f(old(q), g(q)), old(q))
    # A pass before this one stored `z` at some places. Then none may read.
    stored, by = Bool("stored"), Function("by", IntSort(), BoolSort())
    z = Function("z", IntSort(), Value)
    passes = [Implies(by(i), stored)] + ([Not(stored)] if first else [])
    return [
        ("an iteration", rng + [inv(q, i), inv(i, i), inv(i - 1, i)], after == want),
        ("a later pass", rng + passes, f(If(by(i), z(i), old(i)), g(i)) == f(old(i), g(i))),
    ]


wrong("update-in-place", "a read of the place written before", same=False)
wrong("update-in-place", "a read after a pass that stored", first=False)


# ---------------------------------------------------------------- gradients

SIZES = {"N": 7, "M": 11, "K": 13, "L": 17}


def printed(params, inputs, nodes, ty, more=()):
    """The gradients that `frugl grad` gives each of `params` of the sum of
    `%y * c`: node texts by name, and the node of each gradient."""
    number = lambda d: d if isinstance(d, int) else math.prod(SIZES[n] for n in d)
    size = lambda s: "[" + ",".join(str(number(d)) for d in s) + "]"
    src = [f"param {p}: f32{size(s)} = ones" for p, s in params.items()]
    src += [f"input {i}: {t}{size(s)}" for i, (t, s) in inputs.items()]
    src += [f"input c: f32{size(ty)}"]
    src += [f"%{p} = param({p}) : f32{size(s)}" for p, s in params.items()]
    src += [f"%{i} = input({i}) : {t}{size(s)}" for i, (t, s) in inputs.items()]
    src += [f"%c = input(c) : f32{size(ty)}"]
    for d in ["NM", *SIZES]:
        nodes = [re.sub(rf"\b{d}\b", str(number(d)), n) for n in nodes]
    src += nodes + [f"%l = mul(%y, %c) : f32{size(ty)}"]
    axes = ",".join(str(k) for k in range(len(ty)))
    src += [f"%loss = reduce_sum(%l, axes=[{axes}]) : f32[]" if ty else "%loss = reshape(%l) : f32[]"]
    src += ["output loss = %loss"]
    with tempfile.NamedTemporaryFile("w", suffix=".fgir") as f:
        f.write("\n".join(src) + "\n")
        f.flush()
        run = subprocess.run([FRUGL, "grad", f.name, "--opt", "sgd"], capture_output=True, text=True)
    if run.returncode:
        raise SystemExit(run.stderr + "\n".join(src))
    out, grads = {}, {}
    for line in run.stdout.splitlines():
        m = re.match(r"%(\w+) = (\w+)\((.*?)\) : (\w+)\[([\d,]*)\]", line)
        if m:
            args = re.findall(r"%(\w+)", m[3])
            shape = [int(d) for d in m[5].split(",") if d]
            out[m[1]] = (m[2], args, m[3], m[4], shape)
        if m := re.match(r"update (\w+) = %(\w+)", line):
            op, args, *_ = out[m[2]]
            assert op == "sub", line
            step, factors, *_ = out[args[1]]
            assert step == "mul", line
            grads[m[1]] = factors[1]
    return out, grads


def scalar(out, node, env, funcs):
    """The value of a printed node of one element in real numbers."""
    op, args, text, *_ = out[node]
    a = lambda k: scalar(out, args[k], env, funcs)
    if op in ("param", "input"):
        return env[text]
    if op == "const":
        if "inf" in text:
            return "inf"
        return RealVal(text)
    if op in ("reshape", "broadcast"):
        return a(0)
    if op == "cast":
        x = a(0)
        return If(x, RealVal(1), RealVal(0)) if is_bool(x) else x
    if op == "where":
        c, x, y = a(0), a(1), a(2)
        if isinstance(x, str):  # inf, which only a division reads
            return (c, x, y)
        return If(c, x, y)
    if op == "div":
        x, y = a(0), a(1)
        if isinstance(y, tuple):  # x / inf is 0
            return If(y[0], RealVal(0), x / y[2])
        return x / y
    two = {
        "add": lambda x, y: x + y,
        "sub": lambda x, y: x - y,
        "mul": lambda x, y: x * y,
        "gt": lambda x, y: x > y,
        "lt": lambda x, y: x < y,
        "ge": lambda x, y: x >= y,
        "eq": lambda x, y: x == y,
        "max": lambda x, y: If(x > y, x, y),
        "min": lambda x, y: If(x < y, x, y),
    }
    if op in two:
        return two[op](a(0), a(1))
    if op == "neg":
        return -a(0)
    if op == "abs":
        return If(a(0) < 0, -a(0), a(0))
    if op == "recip":
        return 1 / a(0)
    f = funcs[op]
    return f(*[a(k) for k in range(len(args))])


def slope(name, op, args, want, assume=(), planted=None):
    """A rule that the gradient of `op` by its arguments is `c * want`, where
    the functions of real numbers are only what `assume` says."""
    names = ["x", "z"][:args]

    def claims(change=None):
        params = {n: [] for n in names}
        body = ", ".join("%" + n for n in names)
        out, grads = printed(params, {}, [f"%y = {op}({body}) : f32[]"], [])
        x, z, c = Reals("x z c")
        env = {"x": x, "z": z, "c": c}
        R = RealSort()
        # Z3 has its own `sin`, which is not wanted here.
        funcs = {f: Function("f_" + f, R, R) for f in "exp log sqrt rsqrt tanh sin cos".split()}
        funcs["pow"] = Function("f_pow", R, R, R)
        fs = type("fs", (), funcs)
        known = list(assume(x, z, fs)) if assume else []
        wants = (change or want)(x, z, fs)
        got = [scalar(out, grads[n], env, funcs) for n in names]
        return [(f"by {n}", known, g == c * w) for n, g, w in zip(names, got, wants)]

    RULES[name] = ("real", claims)
    if planted:
        WRONG.append((name, planted[0], {"change": planted[1]}))


half = lambda p, a, b: If(p, a, b)
slope("d-neg", "neg", 1, lambda x, z, f: [-1])
slope("d-abs", "abs", 1, lambda x, z, f: [If(x > 0, 1, If(x < 0, RealVal(-1), 0))])
slope("d-exp", "exp", 1, lambda x, z, f: [f.exp(x)])
slope("d-log", "log", 1, lambda x, z, f: [1 / x], lambda x, z, f: [x > 0])
# y * y = x, so 2 y y' = 1. At 0 the rule takes 0.
slope(
    "d-sqrt",
    "sqrt",
    1,
    lambda x, z, f: [If(x == 0, 0, 1 / (2 * f.sqrt(x)))],
    lambda x, z, f: [x >= 0, f.sqrt(x) >= 0, f.sqrt(x) * f.sqrt(x) == x],
    ("no case for 0", lambda x, z, f: [1 / (2 * f.sqrt(x))]),
)
# y * y * x = 1, so 2 y y' x + y * y = 0.
y_ = Real("slope")
slope(
    "d-rsqrt",
    "rsqrt",
    1,
    lambda x, z, f: [y_],
    lambda x, z, f: [x > 0, f.rsqrt(x) > 0, f.rsqrt(x) ** 2 * x == 1, 2 * f.rsqrt(x) * y_ * x + f.rsqrt(x) ** 2 == 0],
)
slope("d-recip", "recip", 1, lambda x, z, f: [-1 / (x * x)], lambda x, z, f: [x != 0])
# tanh = (e - 1/e) / (e + 1/e) with e' = e, so tanh' = 4 / (e + 1/e)^2.
e_ = Real("e")
slope(
    "d-tanh",
    "tanh",
    1,
    lambda x, z, f: [4 / ((e_ + 1 / e_) * (e_ + 1 / e_))],
    lambda x, z, f: [e_ > 0, f.tanh(x) == (e_ - 1 / e_) / (e_ + 1 / e_)],
    ("1 - y for 1 - y * y", lambda x, z, f: [1 - f.tanh(x)]),
)
slope("d-sin", "sin", 1, lambda x, z, f: [f.cos(x)])
slope("d-cos", "cos", 1, lambda x, z, f: [-f.sin(x)], None, ("a lost sign", lambda x, z, f: [f.sin(x)]))
slope("d-add", "add", 2, lambda x, z, f: [1, 1])
slope("d-sub", "sub", 2, lambda x, z, f: [1, -1], None, ("the operands the other way round", lambda x, z, f: [-1, 1]))
slope("d-mul", "mul", 2, lambda x, z, f: [z, x])
slope("d-div", "div", 2, lambda x, z, f: [1 / z, -x / (z * z)], lambda x, z, f: [z != 0])
tie = lambda a, b: If(a > b, RealVal(1), If(a == b, RealVal(1) / 2, RealVal(0)))
slope("d-max", "max", 2, lambda x, z, f: [tie(x, z), tie(z, x)])
slope("d-min", "min", 2, lambda x, z, f: [tie(z, x), tie(x, z)])
# x^z = exp(z log x) with its laws for x > 0.
slope(
    "d-pow",
    "pow",
    2,
    lambda x, z, f: [z * f.pow(x, z) / x, f.pow(x, z) * f.log(x)],
    lambda x, z, f: [x > 0, f.pow(x, z - 1) * x == f.pow(x, z)],
)


# A tensor is a function of its indices. A sum is kept as its index and its
# size with what is under it, and two sums are equal if the sizes are and what
# is under them is for each index. Sizes are symbols: the sizes in the printed
# graph are different primes, so each one names its symbol.


class Sum:
    def __init__(self, over, body):
        self.over, self.body = over, body


def symbol(d):
    """The symbolic size of a printed one, which may be a product."""
    out = IntVal(1)
    for name, p in SIZES.items():
        while d % p == 0:
            out, d = simplify(out * Int(name)), d // p
    assert d == 1, d
    return out


def length(d):
    """The symbolic size with the name `d`, where `NM` is N * M."""
    return IntVal(d) if isinstance(d, int) else Product([Int(n) for n in d])


fresh = [0]


def tensor(out, node, index, env):
    """The element of a printed node at `index`: its sums and what is under
    them."""
    op, args, text, _, shape = out[node]
    at = lambda k, i: tensor(out, args[k], i, env)
    dims = lambda k: out[args[k]][4]
    flag = lambda f: re.search(rf"\b{f}\b", text.split("%")[-1]) is not None
    listed = lambda key: [int(v) for v in re.search(key + r"=\[([\d,]*)\]", text)[1].split(",") if v]
    if op in ("param", "input"):
        return Sum([], env[text](*index))
    if op == "const":
        return Sum([], RealVal(text))
    if op == "mul":
        a, b = at(0, index), at(1, index)
        return Sum(a.over + b.over, a.body * b.body)
    if op == "broadcast":
        d = dims(0)
        return at(0, [IntVal(0) if n == 1 else i for n, i in zip(d, index[len(index) - len(d):])] if d else [])
    if op == "permute":
        perm = listed("perm")
        return at(0, [index[perm.index(k)] for k in range(len(perm))])
    if op == "slice":
        return at(0, [i + s for i, s in zip(index, listed("start"))])
    if op == "pad":
        start, d = listed("start"), dims(0)
        inner = at(0, [i - s for i, s in zip(index, start)])
        ok = And(*[And(s <= i, i < s + symbol(n)) for i, s, n in zip(index, start, d)])
        return Sum(inner.over, If(ok, inner.body, RealVal(0)))
    if op == "reshape":
        frm = dims(0)
        long = lambda s: [d for d in s if d != 1]
        if long(frm) == long(shape):  # only axes of size 1 come or go
            rest = [i for i, d in zip(index, shape) if d != 1]
            return at(0, [IntVal(0) if d == 1 else rest.pop(0) for d in frm])
        flat = IntVal(0)
        for i, d in zip(index, shape):
            flat = flat * symbol(d) + i
        # Only `[N, M, ..]` to `[N * M, ..]` and back come up here.
        inner = []
        for d in reversed(frm):
            inner.append(flat % symbol(d))
            flat = flat / symbol(d)
        return at(0, inner[::-1])
    if op == "reduce_sum":
        axes, keep = listed("axes"), "keep" in text
        rest, i, over = list(index), [], []
        for k, d in enumerate(dims(0)):
            if k in axes:
                fresh[0] += 1
                v = Int(f"s{fresh[0]}")
                over.append((v, symbol(d) if d != 1 else IntVal(1)))
                i.append(v)
                if keep:
                    rest.pop(0)
            else:
                i.append(rest.pop(0))
        inner = at(0, i)
        return Sum(over + inner.over, inner.body)
    if op == "matmul":
        ta, tb = flag("ta"), flag("tb")
        fresh[0] += 1
        k = Int(f"s{fresh[0]}")
        *b, i, j = index
        ab, bb = b[: len(dims(0)) - 2], b[: len(dims(1)) - 2]
        x = at(0, ab + ([k, i] if ta else [i, k]))
        y = at(1, bb + ([j, k] if tb else [k, j]))
        n = dims(0)[-2 if ta else -1]
        return Sum([(k, symbol(n))] + x.over + y.over, x.body * y.body)
    if op == "gather":
        axis = int(re.search(r"axis=(\d+)", text)[1])
        assert axis == 0 and len(dims(1)) == 1
        i = tensor(out, args[1], index[:1], env)
        return at(0, [i.body] + index[1:])
    if op == "scatter_add":
        fresh[0] += 1
        j = Int(f"s{fresh[0]}")
        i = tensor(out, args[1], [j], env)
        x = at(0, [j] + index[1:])
        return Sum([(j, symbol(dims(1)[0]))] + x.over, If(i.body == index[0], x.body, RealVal(0)))
    raise SystemExit(f"prove.py does not know {op}")


def adjoint(name, params, inputs, node, ty, planted=None):
    """A rule for an op that is linear in each param. The loss is the sum over
    `t` of `y[t] * c[t]`, so the gradient at `i` is the sum over `t` of `c[t]`
    times the factor that `y[t]` has for the element `i`.

    `node` gives the printed node and `wants`, for each param the sizes of the
    sums, where `NM` is N * M, and the summand of its gradient, from the
    definition of the op."""

    def claims(change=None):
        text, wants = node(change)
        out, grads = printed(params, inputs, [text], ty)
        env, R, I = {}, RealSort(), IntSort()
        for n, s in list(params.items()) + [("c", ty)]:
            env[n] = Function(n, *[I] * len(s), R)
        for n, (t, s) in inputs.items():
            env[n] = Function(n, *[I] * len(s), I if t == "i32" else R)
        result = []
        for p, want in wants.items():
            index = [Int(f"i{k}") for k in range(len(params[p]))]
            inside = [And(0 <= i, i < length(d)) for i, d in zip(index, params[p])]
            over = [(Int(f"t{k}"), length(d)) for k, d in enumerate(want[0])]
            body = want[1](env, index, [v for v, _ in over])
            got = tensor(out, grads[p], index, env)
            sizes = [Int(n) >= 1 for n in SIZES]
            assert len(got.over) == len(over), (name, p, got.over, over)
            for (_, n), (_, m) in zip(got.over, over):
                result.append((f"by {p}: a size", sizes, n == m))
            under = substitute(got.body, *[(v, w) for (v, _), (w, _) in zip(got.over, over)])
            rng = [And(0 <= v, v < n) for v, n in over]
            result.append((f"by {p}: a summand", sizes + inside + rng, under == body))
        return result

    RULES[name] = ("real", claims)
    if planted:
        WRONG.append((name, planted, {"change": True}))


def matmul_rule(name):
    ta, tb = "-ta" in name, "-tb" in name
    shared = name.endswith("shared")
    batch = shared or name.endswith("batch")
    flags = "".join([", ta"] * ta + [", tb"] * tb)
    a = (["N"] if batch else []) + (["K", "M"] if ta else ["M", "K"])
    b = (["N"] if batch and not shared else []) + (["L", "K"] if tb else ["K", "L"])
    ty = (["N"] if batch else []) + ["M", "L"]

    def node(change):
        def by_a(e, i, t):
            *n, r, c = i
            m, k = (c, r) if ta else (r, c)
            if change:
                m, k = k, m
            B = [t[0], k] if tb else [k, t[0]]
            return e["c"](*n, m, t[0]) * e["b"](*([] if shared else n), *B)

        def by_b(e, i, t):
            *n, r, c = i
            l, k = (r, c) if tb else (c, r)
            if batch and shared and not ta:
                # The rows of all batches are one sum: t is n * M + m.
                n, m = [t[0] / Int("M")], t[0] % Int("M")
            elif batch and shared:
                n, m = [t[0]], t[1]
            else:
                m = t[0]
            A = [k, m] if ta else [m, k]
            return e["c"](*n, m, l) * e["a"](*n, *A)

        over_b = ["M"] if not (batch and shared) else (["N", "M"] if ta else ["NM"])
        return f"%y = matmul(%a, %b{flags}) : f32[{','.join(ty)}]", {"a": (["L"], by_a), "b": (over_b, by_b)}

    adjoint(name, {"a": a, "b": b}, {}, node, ty, "the axes of A swapped" if name == "d-matmul" else None)


for name in [
    "d-matmul",
    "d-matmul-ta",
    "d-matmul-tb",
    "d-matmul-ta-tb",
    "d-matmul-batch",
    "d-matmul-ta-batch",
    "d-matmul-tb-batch",
    "d-matmul-ta-tb-batch",
    "d-matmul-shared",
    "d-matmul-ta-shared",
    "d-matmul-tb-shared",
    "d-matmul-ta-tb-shared",
]:
    matmul_rule(name)

adjoint(
    "d-permute",
    {"x": ["N", "M", "K"]},
    {},
    lambda bad: (
        "%y = permute(%x, perm=[2,0,1]) : f32[K,N,M]",
        {"x": ([], lambda e, i, t: e["c"](i[2], i[0], i[1]) if not bad else e["c"](i[1], i[2], i[0]))},
    ),
    ["K", "N", "M"],
)
adjoint(
    "d-reshape",
    {"x": ["N", "M"]},
    {},
    lambda bad: (
        "%y = reshape(%x) : f32[NM]",
        {"x": ([], lambda e, i, t: e["c"](i[0] * Int("M") + i[1] if not bad else i[1] * Int("N") + i[0]))},
    ),
    ["NM"],
    "the columns one after another",
)
adjoint(
    "d-broadcast",
    {"x": ["M", 1]},
    {},
    lambda bad: (
        "%y = broadcast(%x) : f32[N,M,K]",
        {"x": (["N", "K"], lambda e, i, t: e["c"](t[0], i[0], t[1]))},
    ),
    ["N", "M", "K"],
)
adjoint(
    "d-reduce-sum",
    {"x": ["N", "M", "K"]},
    {},
    lambda bad: ("%y = reduce_sum(%x, axes=[0,2]) : f32[M]", {"x": ([], lambda e, i, t: e["c"](i[1]))}),
    ["M"],
)
adjoint(
    "d-gather",
    {"x": ["N", "M"]},
    {"at": ("i32", ["K"])},
    lambda bad: (
        "%y = gather(%x, %at, axis=0) : f32[K,M]",
        {"x": (["K"], lambda e, i, t: If(e["at"](t[0]) == i[0], e["c"](t[0], i[1]), RealVal(0)))},
    ),
    ["K", "M"],
)
adjoint(
    "d-scatter-add",
    {"x": ["K", "M"]},
    {"at": ("i32", ["K"])},
    lambda bad: (
        "%y = scatter_add(%x, %at, axis=0) : f32[N,M]",
        {"x": ([], lambda e, i, t: e["c"](e["at"](i[0]), i[1]))},
    ),
    ["N", "M"],
)


# The rest is written by hand from `rules.rs`. An op with y[t] = sum(k(t, i) *
# x[i]) has the gradient sum(c[t] * k(t, i)) at i.


@real("d-cast")
def _():
    nodes = ["%h = cast(%x) : bf16[]", "%y = cast(%h) : f32[]"]
    out, grads = printed({"x": []}, {}, nodes, [])
    x, c = Reals("x c")
    return [("there and back", [], scalar(out, grads["x"], {"x": x, "c": c}, {}) == c)]


@real("d-where")
def _(swap=False):
    c, x, z = Reals("c x z")
    on = Bool("on")
    by_x, by_z = If(on, c, 0), If(on, 0, c)
    if swap:
        by_x, by_z = by_z, by_x
    return [("both", [], by_x * x + by_z * z == c * If(on, x, z))]


wrong("d-where", "the two branches the other way round", swap=True)


@real("d-slice")
def _(off=0):
    # One axis: y[t] = x[t + s] for t < n. The gradient is a pad.
    i, s, n, d, t = ints("i s n d t")
    c = Function("c", IntSort(), RealSort())
    pad = If(And(s <= i, i < s + n), c(i - s - off), 0)
    ok = [s >= 0, s + n <= d, n >= 1] + within((i, d))
    return [
        ("an element that was read", ok + within((t, n)) + [t + s == i], pad == c(t)),
        ("one that was not", ok + [Or(i < s, i >= s + n)], pad == 0),
        ("it is read once", [t + s == i], t == i - s),
    ]


wrong("d-slice", "a pad that is off by one", off=1)


def sums(what, assume, k, n, hyp, before, after):
    """An equation about sums over k, by induction on the length n."""
    return [(what + ": empty", assume, before), (what + ": one more", assume + hyp, after)]


@real("d-reduce-max")
def _(split=True):
    # As PyTorch, the elements that are the maximum share the gradient: the
    # shares add up to it and the others get 0.
    c, x, y, shares, count = Reals("c x y shares count")
    share = c / count if split else c
    hit = If(x == y, RealVal(1), RealVal(0))
    more = shares + share * hit == share * (count_so_far + hit)
    return [
        ("another element gets 0", [count >= 1, x != y], share * hit == 0),
        ("the shares so far", [count >= 1, shares == share * count_so_far], more),
        ("all shares", [count >= 1, shares == share * count], shares == c),
    ]


count_so_far = Real("count_so_far")
wrong("d-reduce-max", "every maximum gets the whole gradient", split=False)


@real("d-softmax")
def _(row=True):
    # p[i] = e[i] / S with e' = e, so p[i]' by x[k] is p[i] ([i = k] - p[k]).
    # All sums over i run to n and then go on with term n.
    n, k = ints("n k")
    p, c = Function("p", IntSort(), RealSort()), Function("c", IntSort(), RealSort())
    A, D, ei, ek, S = Reals("A D ei ek S")
    at = lambda m: If(k < m, p(k) * c(k), RealVal(0))
    term = c(n) * p(n) * (If(n == k, RealVal(1), RealVal(0)) - p(k))
    quotient = lambda same: (ei * same * S - ei * ek) / (S * S)
    dot = D if row else RealVal(0)
    return [
        ("the slope of a quotient", [S > 0], quotient(1) == ei / S * (1 - ek / S)),
        ("of another element", [S > 0], quotient(0) == ei / S * (0 - ek / S)),
        ("no terms", [k >= 0], If(k < 0, p(k) * c(k), RealVal(0)) - p(k) * 0 == 0),
        (
            "one more term",
            [n >= 0, k >= 0, A == at(n) - p(k) * D],
            A + term == at(n + 1) - p(k) * (D + p(n) * c(n)),
        ),
        ("all terms", [0 <= k, k < n, A == at(n) - p(k) * D], A == p(k) * (c(k) - dot)),
    ]


wrong("d-softmax", "the sum over the row left out", row=False)


@real("d-softmax-gradient")
def _():
    # y[i] = p[i] (d[i] - P) with P = sum(p d). For the cotangent u and
    # U = sum(u p): by p[k] u[k] (d[k] - P) - d[k] U, by d[k] p[k] (u[k] - U).
    n, k = ints("n k")
    p, d, u = (Function(f, IntSort(), RealSort()) for f in "pdu")
    A, B, U, P = Reals("A B U P")
    same = If(n == k, RealVal(1), RealVal(0))
    by_p = u(n) * (same * (d(n) - P) - p(n) * d(k))
    by_d = u(n) * p(n) * (same - p(k))
    at = lambda m, v: If(k < m, v, RealVal(0))
    vp, vd = u(k) * (d(k) - P), u(k) * p(k)
    more = U + u(n) * p(n)
    ok = [n >= 0, k >= 0]
    return [
        ("by p: one more term", ok + [A == at(n, vp) - d(k) * U], A + by_p == at(n + 1, vp) - d(k) * more),
        ("by d: one more term", ok + [B == at(n, vd) - p(k) * U], B + by_d == at(n + 1, vd) - p(k) * more),
        ("by d: the same op", [B == vd - p(k) * U], B == p(k) * (u(k) - U)),
    ]


@real("d-causal-mask")
def _():
    c, x, fill = Reals("c x fill")
    keep = Bool("keep")
    return [("an element", [], If(keep, c, 0) * x + If(keep, 0, c * fill) == c * If(keep, x, fill))]


@real("d-cross-entropy")
def _(hot=True):
    # l = m + log(S) - x[t] with S = sum(exp(x - m)), for any fixed m: its
    # value does not depend on m, so the slope of m adds up to 0.
    ek, S, c, shift = Reals("ek S c shift")
    hit = Bool("hit")
    one_hot = If(hit, RealVal(1), RealVal(0)) if hot else RealVal(0)
    return [
        ("by x[k]", [S > 0], c * (ek / S - If(hit, RealVal(1), RealVal(0))) == (ek / S - one_hot) * c),
        ("by m", [S > 0], shift * (1 - S / S) == 0),
    ]


wrong("d-cross-entropy", "the target left out", hot=False)


@real("d-cross-entropy-gradient")
def _():
    # y[i] = (p[i] - hot[i]) d. By d it is sum(u (p - hot)), by x the gradient
    # of the softmax times d.
    n = Int("n")
    u, p, hot = (Function(f, IntSort(), RealSort()) for f in ("u", "p", "hot"))
    A, B, d, g = Reals("A B d g")
    term = u(n) * (p(n) - hot(n))
    return [
        ("by d: one more term", [A == B], A + term == B + (p(n) - hot(n)) * 1 * u(n)),
        ("by x: d is a factor", [A == g * d], A + u(n) * d * p(n) == (g + u(n) * p(n)) * d),
    ]


@real("d-dropout")
def _():
    c, x, scale = Reals("c x scale")
    keep = Bool("keep")
    return [("the same mask", [], If(keep, c * scale, 0) * x == c * If(keep, x * scale, 0))]


@real("d-scan")
def _(turned=True):
    # s[t] = s[t-1] g[t] + b[t] x[t] and y[t] = a[t] s[t]. The gradient runs
    # the same scan from the end: r[t] = r[t+1] g[t+1] + a[t] c[t], and x[t]
    # gets b[t] r[t]. As y is linear in x, that is right if the sums of
    # c y and of x b r are equal. After n steps they differ by
    # s[n-1] g[n] r[n], which is 0 before the first step and after the last.
    a, b, x, c, g, s, r = (Function(f, IntSort(), RealSort()) for f in "abxcgsr")
    n = Int("n")
    X, before, after = Reals("X s r")  # s[n-1] and r[n+1]
    now = before * g(n) + b(n) * x(n)
    # The scan from the end needs the decays moved by one step.
    back = after * (g(n + 1) if turned else g(n)) + a(n) * c(n)
    Y = X - before * g(n) * back
    return [
        ("one more step", [], Y + c(n) * (a(n) * now) + now * g(n + 1) * after == X + x(n) * b(n) * back),
    ]


wrong("d-scan", "decays that were not moved for the reversed scan", turned=False)


@real("batches-together")
def _(weighted=True):
    # Each batch has the loss X / D. Its gradient G / D times D adds up to
    # that of the sum of all X, and the sum of all D divides it.
    so_far, G, D, ds = Reals("so_far G D ds")
    part = G / D * (D if weighted else 1)
    return [("one more batch", [D > 0, ds > 0], (so_far + part) / (ds + D) == (so_far + G) / (ds + D))]


wrong("batches-together", "batches that all count the same", weighted=False)


# ---------------------------------------------------------------- the check


def decide(job):
    """`proved`, `refuted` with the numbers that break it, or `unknown`. Then
    why, the seconds and the steps that Z3 took."""
    start = time.time()
    # What Z3 does depends on what its context has seen. In a new one the
    # answer does not depend on the questions that this process had before.
    s = Solver(ctx=Context())
    s.set("random_seed", 0)
    # Steps and not seconds, so that a slow computer gives the same answer.
    s.set("rlimit", STEPS)
    s.from_string(job)
    r = s.check()
    answer, why = "unknown", ""
    if r == unsat:
        answer = "proved"
    elif r == sat:
        m = s.model()
        answer = "refuted"
        why = ", ".join(f"{d} = {m[d]}" for d in sorted(m, key=str) if d.arity() == 0)
    else:
        why = s.reason_unknown()
    steps = {k: v for k, v in s.statistics()}.get("rlimit count", 0)
    return answer, why, time.time() - start, steps


def smt(assume, goal=None):
    s = Solver()
    s.add(*assume)
    if goal is not None:
        s.add(Not(goal))
    return s.to_smt2()


def main():
    start = time.time()
    only = set(sys.argv[1:])
    listed = set()
    for line in open(os.path.join(HERE, "rules.txt")):
        if m := re.match(r"(\S+) (\w+) proved$", line):
            listed.add((m[1], m[2]))
    here = {(name, kind) for name, (kind, _) in RULES.items()}
    if listed != here:
        sys.exit(f"error: rules.txt and prove.py differ in {sorted(listed ^ here)}")
    todo = []  # what is checked, its claim, the question
    for name, (kind, f) in RULES.items():
        if only and name not in only:
            continue
        for what, assume, goal in f():
            todo.append((("rule", name, what), smt(assume, goal)))
            # Assumptions that no number fulfils would prove anything.
            if assume:
                todo.append((("some", name, what), smt(assume)))
    for k, (name, what, change) in enumerate(WRONG):
        if only and name not in only:
            continue
        for claim, assume, goal in RULES[name][1](**change):
            todo.append((("wrong", k, claim), smt(assume, goal)))
    with multiprocessing.Pool() as pool:
        answers = pool.map(decide, [q for _, q in todo], chunksize=1)

    bad, failed, refused = [], set(), {}
    for ((what, name, claim), _), (answer, why, _, _) in zip(todo, answers):
        if what == "rule" and answer != "proved":
            bad.append(f"{name}: {claim}: {answer}: {why}")
            failed.add(name)
        if what == "some" and answer != "refuted":
            bad.append(f"{name}: {claim}: nothing fulfils its assumptions ({answer})")
            failed.add(name)
        if what == "wrong" and answer == "refuted":
            refused.setdefault(name, (claim, why))
    names = {n for (w, n, _), _ in todo if w == "rule"}
    for kind, says in ("bits", "give the same bits"), ("real", "hold in real numbers"):
        n = [r for r in names if RULES[r][0] == kind]
        print(f"{len([r for r in n if r not in failed])} of {len(n)} rules {says}")
    planted = [k for k, w in enumerate(WRONG) if not only or w[0] in only]
    for k in planted:
        name, what, _ = WRONG[k]
        if k in refused:
            claim, why = refused[k]
            print(f"  refused {name} with {what}: {claim}{': ' + why if why else ''}"[:150])
        else:
            bad.append(f"{name} with {what} was not refused")
    print(f"{len([k for k in planted if k in refused])} of {len(planted)} planted mistakes refused")
    print(f"{len(todo)} questions in {time.time() - start:.0f} s")
    # These are the next that Z3 may not decide.
    for ((what, name, claim), _), (_, _, seconds, steps) in zip(todo, answers):
        if seconds > SLOW:
            name = WRONG[name][0] + " with a mistake" if what == "wrong" else name
            print(f"  slow: {name}: {claim}: {seconds:.0f} s, {steps} steps")
    for b in bad:
        print("error:", b)
    sys.exit(bool(bad))


if __name__ == "__main__":
    main()
