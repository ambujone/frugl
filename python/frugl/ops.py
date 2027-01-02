"""The operations of PyTorch as operations of frugl's Graph IR."""

import functools
import math
import operator

import torch

KINDS = {
    torch.float32: "f32",
    torch.float64: "f32",
    torch.int64: "i32",
    torch.int32: "i32",
    torch.int16: "i32",
    torch.int8: "i32",
    torch.uint8: "i32",
    torch.bool: "bool",
}
INF = float("inf")


class Unsupported(Exception):
    """What frugl cannot run, without the place in the user's code."""


class Value:
    """A node of the graph: its name, shape and type (f32, i32 or bool)."""

    __slots__ = ("name", "shape", "kind", "number", "dtype")

    def __init__(self, name, shape, kind, number=None, dtype=None):
        self.name, self.shape, self.kind = name, tuple(shape), kind
        # The type in PyTorch, for what an operation has to give.
        self.dtype = dtype
        # The number that every element has, if that is known.
        self.number = number

    @property
    def size(self):
        return math.prod(self.shape)


def text(shape):
    return "[" + ",".join(map(str, shape)) + "]"


class Builder:
    """Writes the lines of a graph. Each method adds one operation."""

    def __init__(self):
        self.lines = []
        self.known = {}
        self.loc = ""

    def emit(self, op, args, shape, kind, attrs="", number=None):
        if 0 in shape:
            raise Unsupported("a tensor without elements")
        args = [a.name for a in args]
        if attrs:
            args.append(attrs)
        name = f"%{len(self.lines)}"
        self.lines.append(f"{name} = {op}({', '.join(args)}) : {kind}{text(shape)}{self.loc}")
        return Value(name, shape, kind, number)

    def const(self, x, shape=(), kind="f32"):
        x = float(x)
        key = ("const", repr(x), tuple(shape), kind)
        if key not in self.known:
            if kind != "f32" and (x != int(x) or abs(x) >= 2**31):
                raise Unsupported(f"the number {x} as {kind}")
            said = repr(x) if kind == "f32" else str(int(x))
            self.known[key] = self.emit("const", [], shape, kind, said, x)
        return self.known[key]

    def iota(self, shape, axis, kind="i32"):
        key = ("iota", tuple(shape), axis, kind)
        if key not in self.known:
            self.known[key] = self.emit("iota", [], shape, kind, f"axis={axis}")
        return self.known[key]

    def to(self, v, kind):
        if v.kind == kind:
            return v
        if v.number is not None:
            x = v.number
            x = float(x != 0) if kind == "bool" else float(int(x)) if kind == "i32" else x
            return self.const(x, v.shape, kind)
        return self.emit("cast", [v], v.shape, kind)

    def reshape(self, v, shape):
        shape = tuple(shape)
        if shape == v.shape:
            return v
        if v.number is not None:
            return self.const(v.number, shape, v.kind)
        return self.emit("reshape", [v], shape, v.kind)

    def permute(self, v, perm):
        perm = list(perm)
        if perm == list(range(len(perm))):
            return v
        if v.number is not None:
            return self.const(v.number, [v.shape[p] for p in perm], v.kind)
        attrs = "perm=" + text(perm)
        return self.emit("permute", [v], [v.shape[p] for p in perm], v.kind, attrs)

    def expand(self, v, shape):
        shape = tuple(shape)
        if shape == v.shape:
            return v
        if v.number is not None:
            return self.const(v.number, shape, v.kind)
        return self.emit("broadcast", [v], shape, v.kind)

    def unary(self, op, v):
        return self.emit(op, [v], v.shape, v.kind)

    def same(self, *vs):
        shape = torch.broadcast_shapes(*[v.shape for v in vs])
        return [self.expand(v, shape) for v in vs]

    def binary(self, op, a, b):
        """`a op b`, where either may be a number."""
        kind = a.kind if isinstance(a, Value) else b.kind
        a, b = [x if isinstance(x, Value) else self.const(x, (), kind) for x in (a, b)]
        a, b = self.same(a, b)
        out = "bool" if op in ("eq", "ne", "lt", "le", "gt", "ge") else a.kind
        return self.emit(op, [a, b], a.shape, out)

    add = functools.partialmethod(binary, "add")
    sub = functools.partialmethod(binary, "sub")
    div = functools.partialmethod(binary, "div")

    def mul(self, a, b):
        if not isinstance(b, Value) and b == 1:
            return a
        return self.binary("mul", a, b)

    def where(self, c, a, b):
        kind = a.kind if isinstance(a, Value) else b.kind
        a, b = [x if isinstance(x, Value) else self.const(x, (), kind) for x in (a, b)]
        c, a, b = self.same(c, a, b)
        return self.emit("where", [c, a, b], a.shape, a.kind)

    def slice(self, v, axis, start, end):
        if (start, end) == (0, v.shape[axis]):
            return v
        lo, hi = [0] * len(v.shape), list(v.shape)
        lo[axis], hi[axis] = start, end
        shape = [h - s for s, h in zip(lo, hi)]
        if v.number is not None:
            return self.const(v.number, shape, v.kind)
        return self.emit("slice", [v], shape, v.kind, f"start={text(lo)}, end={text(hi)}")

    def pad(self, v, start, shape):
        if tuple(shape) == v.shape:
            return v
        return self.emit("pad", [v], shape, v.kind, "start=" + text(start))

    def concat(self, vs, axis):
        vs = [v for v in vs if v is not None]
        if len(vs) == 1:
            return vs[0]
        shape = list(vs[0].shape)
        shape[axis] = sum(v.shape[axis] for v in vs)
        return self.emit("concat", vs, shape, vs[0].kind, f"axis={axis}")

    def reduce(self, op, v, axes, keep):
        axes = sorted(axes)
        if op == "sum" and v.kind == "f32" and v.number is None:
            v = self.partial_sums(v, axes)
        shape = [1 if k in axes else n for k, n in enumerate(v.shape)]
        if all(v.shape[k] == 1 for k in axes):
            out = v
        else:
            out = self.emit("reduce_" + op, [v], shape, v.kind, f"axes={text(axes)}, keep")
        return out if keep else self.reshape(out, [n for k, n in enumerate(shape) if k not in axes])

    def partial_sums(self, v, axes):
        """`v` with sums in place of many of the elements on `axes`. One sum in
        f32 loses digits with each element and stands still at 2^24 of them."""
        most = 2**16
        while math.prod(v.shape[k] for k in axes) > most:
            k = max(k for k in axes if v.shape[k] > 1)
            n = v.shape[k]
            each = n if n <= most else math.isqrt(n)
            whole, shape = n // each, list(v.shape)
            rows = self.slice(v, k, 0, whole * each)
            rows = self.reshape(rows, [*shape[:k], whole, each, *shape[k + 1 :]])
            shape[k] = whole
            rows = self.emit("reduce_sum", [rows], shape, v.kind, f"axes=[{k + 1}]")
            rest = None
            if whole * each < n:
                shape[k] = 1
                rest = self.slice(v, k, whole * each, n)
                rest = self.emit("reduce_sum", [rest], shape, v.kind, f"axes=[{k}], keep")
            v = self.concat([rows, rest], k)
        return v

    def check(self, v, bad):
        """`v`, and the step stops if one of `bad` is true."""
        bad = self.reduce("max", self.to(bad, "f32"), range(len(bad.shape)), False)
        # Only a wrong index stops a step.
        at = self.to(self.unary("neg", bad), "i32")
        zero = self.take(self.emit("const", [], (1,), "i32", "0"), at)
        return self.add(v, self.to(zero, v.kind))

    def mean(self, v, axes, keep):
        n = math.prod(v.shape[k] for k in axes)
        return self.mul(self.reduce("sum", v, axes, keep), 1 / n)

    def matmul(self, a, b, ta=False, tb=False):
        m = a.shape[-1] if ta else a.shape[-2]
        n = b.shape[-2] if tb else b.shape[-1]
        flags = ", ".join(f for f, on in (("ta", ta), ("tb", tb)) if on)
        batch = a.shape[:-2] or b.shape[:-2]
        return self.emit("matmul", [a, b], [*batch, m, n], a.kind, flags)

    def take(self, v, index, axis=0):
        shape = [*v.shape[:axis], *index.shape, *v.shape[axis + 1 :]]
        return self.emit("gather", [v, index], shape, v.kind, f"axis={axis}")

    def put_sum(self, v, index, shape, into=None):
        if v.kind != "f32":
            raise Unsupported("a sum of integers")
        args = [v, index] + ([into] if into is not None else [])
        return self.emit("scatter_add", args, shape, v.kind, "axis=0")

    def flat_index(self, shape, axis, index):
        """Where element `index` of `axis` is in the flat tensor of `shape`."""
        if math.prod(shape) >= 2**31:
            raise Unsupported("an index into a tensor of 2^31 elements or more")
        strides = [math.prod(shape[k + 1 :]) for k in range(len(shape))]
        place = index
        at = self.mul(index, strides[axis])
        for k, n in enumerate(index.shape):
            if k != axis and n > 1:
                at = self.add(at, self.mul(self.iota(index.shape, k), strides[k]))
        return self.inside(at, place, shape[axis])

    def inside(self, at, index, n):
        """`at`, or -1 where `index` is not one of `n` places, which stops the step."""
        at = self.where(self.binary("lt", index, 0), self.const(-1, (), "i32"), at)
        return self.where(self.binary("ge", index, n), self.const(-1, (), "i32"), at)

    def conv(self, op, a, b, shape, stride):
        return self.emit(op, [a, b], shape, "f32", f"stride={stride}")


LOWER = {}


def lower(*names):
    def add(f):
        for name in names:
            LOWER[name] = f
        return f

    return add


def axis_of(k, rank):
    return k % rank if rank else 0


def axes_of(dims, rank):
    if dims is None or (not isinstance(dims, int) and len(dims) == 0):
        return list(range(rank))
    dims = [dims] if isinstance(dims, int) else dims
    return sorted({axis_of(d, rank) for d in dims})


def pair(x, rank=2):
    x = [x] if isinstance(x, int) else list(x)
    return x * rank if len(x) == 1 else x


# Each function below gets the builder `g`, the arguments by the names of
# PyTorch's schema as `a` and the type of the result as `out`.


@lower("add", "sub", "rsub")
def _add(g, a, out):
    x, y = a.self, a.other
    x, y = [g.to(v, out.kind) if isinstance(v, Value) else v for v in (x, y)]
    if a.op == "rsub":
        x, y = y, x
        if a.alpha != 1:
            y = g.mul(y, a.alpha)
    elif a.alpha != 1:
        y = g.mul(y, a.alpha) if isinstance(y, Value) else y * a.alpha
    op = "add" if a.op == "add" else "sub"
    if out.kind == "bool":
        return g.binary("max", g.to(x, "f32"), g.to(y, "f32"))
    return g.binary(op, x, y)


@lower("mul")
def _mul(g, a, out):
    if out.kind == "bool":
        return _and(g, a, out)
    x, y = [g.to(v, out.kind) if isinstance(v, Value) else v for v in (a.self, a.other)]
    return g.mul(x, y)


def floor_div(g, x, n):
    """`x // n` of integers. f32 gives most of it, so the rest is small."""
    if isinstance(n, Value) and n.number is not None:
        n = int(n.number)
    if not isinstance(n, int) or n == 0:
        raise Unsupported("a division of integers by what is no fixed number")
    if n < 0:
        # -x would go wrong for the smallest integer alone.
        x, n = g.sub(0, x), -n
    q = g.const(0, x.shape, "i32")
    rest = x
    for _ in range(2):
        q = g.add(q, g.to(g.div(g.to(rest, "f32"), float(n)), "i32"))
        rest = g.sub(x, g.mul(q, n))
    return g.sub(q, g.to(g.binary("lt", rest, 0), "i32"))


@lower("remainder", "fmod")
def _remainder(g, a, out):
    given = Args(self=a.self, other=a.other, op="div", rounding_mode="trunc" if a.op == "fmod" else "floor")
    return g.sub(a.self, g.mul(_div(g, given, out), a.other))


@lower("div", "true_divide", "floor_divide")
def _div(g, a, out):
    mode = "floor" if a.op == "floor_divide" else a.get("rounding_mode")
    if out.kind == "i32" and mode and isinstance(a.self, Value) and a.self.kind == "i32":
        down = floor_div(g, a.self, a.other)
        if mode == "floor":
            return down
        up = g.sub(0, floor_div(g, g.sub(0, a.self), a.other))
        return g.where(g.binary("lt", down, 0), up, down)
    if mode is not None or out.kind != "f32":
        raise Unsupported("a division that rounds")
    x, y = [g.to(v, "f32") if isinstance(v, Value) else v for v in (a.self, a.other)]
    return g.div(x, y)


@lower("maximum", "minimum")
def _maximum(g, a, out):
    x, y = g.same(g.to(a.self, out.kind), g.to(a.other, out.kind))
    v = g.where(g.binary("gt" if a.op == "maximum" else "lt", x, y), x, y)
    # A NaN on either side is the result. The comparison keeps that of `y`.
    return g.where(g.binary("ne", x, x), x, v) if out.kind == "f32" else v


def largest(g, v, axes, keep):
    """The largest on `axes`, or NaN if one of them is, as in PyTorch."""
    top = g.reduce("max", v, axes, keep)
    if v.kind != "f32":
        return top
    nan = g.reduce("max", g.to(g.binary("ne", v, v), "f32"), axes, keep)
    return g.where(g.binary("gt", nan, 0), math.nan, top)


@lower("pow")
def _pow(g, a, out):
    x, e = a.self, a.exponent
    if isinstance(x, Value):
        x = g.to(x, "f32")
    if not isinstance(e, Value):
        if e == 2:
            return g.mul(x, x)
        if e == 3:
            return g.mul(g.mul(x, x), x)
        if e == 1:
            return x
        if e in (0.5, -0.5, -1):
            return g.unary({0.5: "sqrt", -0.5: "rsqrt", -1: "recip"}[e], x)
    else:
        e = g.to(e, "f32")
    return g.binary("pow", x, e)


@lower("eq", "ne", "lt", "le", "gt", "ge")
def _compare(g, a, out):
    x, y = a.self, a.other
    if isinstance(y, Value):
        kind = "f32" if "f32" in (x.kind, y.kind) else "i32"
        return g.binary(a.op, g.to(x, kind), g.to(y, kind))
    kind = "f32" if x.kind == "f32" or isinstance(y, float) else "i32"
    return g.binary(a.op, g.to(x, kind), float(y))


@lower("logical_and", "bitwise_and", "__and__")
def _and(g, a, out):
    return g.where(g.to(a.self, "bool"), g.to(whole(g, a.other), "bool"), g.const(0, (), "bool"))


@lower("logical_or", "bitwise_or", "__or__")
def _or(g, a, out):
    return g.where(g.to(a.self, "bool"), g.const(1, (), "bool"), g.to(whole(g, a.other), "bool"))


@lower("logical_not", "bitwise_not")
def _not(g, a, out):
    return g.where(g.to(a.self, "bool"), g.const(0, (), "bool"), g.const(1, (), "bool"))


def whole(g, x):
    if not isinstance(x, Value):
        raise Unsupported("a logical operation with a number")
    return x


def only_bool(name):
    f = LOWER[name]

    def checked(g, a, out):
        if out.kind != "bool":
            raise Unsupported("an operation on the bits of integers")
        return f(g, a, out)

    LOWER[name] = checked


for _name in ("bitwise_and", "bitwise_or", "bitwise_not", "__and__", "__or__"):
    only_bool(_name)


@lower("where")
def _where(g, a, out):
    x, y = [
        g.to(v, out.kind) if isinstance(v, Value) else g.const(v, (), out.kind) for v in (a.self, a.other)
    ]
    return g.where(g.to(a.condition, "bool"), x, y)


@lower("masked_fill")
def _masked_fill(g, a, out):
    v = g.to(a.value, out.kind) if isinstance(a.value, Value) else g.const(a.value, (), out.kind)
    return g.where(a.mask, v, a.self)


@lower("neg", "abs", "exp", "log", "sqrt", "rsqrt", "tanh", "sin", "cos", "reciprocal")
def _unary(g, a, out):
    if a.self.kind != "f32" and a.op == "neg" and out.kind == "i32":
        return g.sub(0, a.self)
    if a.op == "abs" and out.kind == "i32":
        return g.where(g.binary("lt", a.self, 0), g.sub(0, a.self), a.self)
    op = "recip" if a.op == "reciprocal" else a.op
    if out.kind != "f32":
        raise Unsupported("this operation on integers")
    return g.unary(op, g.to(a.self, "f32"))


@lower("sigmoid")
def _sigmoid(g, a, out):
    low = g.unary("exp", g.unary("neg", g.to(a.self, "f32")))
    return g.unary("recip", g.add(low, 1.0))


@lower("relu")
def _relu(g, a, out):
    return g.where(g.binary("lt", a.self, 0), 0, a.self)


@lower("leaky_relu")
def _leaky_relu(g, a, out):
    x = a.self
    return g.where(g.binary("gt", x, 0), x, g.mul(x, a.get("negative_slope", 0.01)))


@lower("isnan")
def _isnan(g, a, out):
    return g.binary("ne", a.self, a.self)


@lower("log1p")
def _log1p(g, a, out):
    # What the sum rounds away comes back with the division.
    x = g.to(a.self, "f32")
    u = g.add(x, 1.0)
    y = g.mul(x, g.div(g.unary("log", u), g.sub(u, 1.0)))
    return g.where(g.binary("eq", u, 1), x, y)


def expm1(g, x):
    # Near zero 2 tanh(x / 2) / (1 - tanh(x / 2)) keeps the digits that exp(x) - 1 loses.
    t = g.unary("tanh", g.mul(x, 0.5))
    near = g.div(g.mul(t, 2.0), g.sub(1.0, t))
    return g.where(g.binary("lt", g.unary("abs", x), 1), near, g.sub(g.unary("exp", x), 1.0))


@lower("expm1")
def _expm1(g, a, out):
    return expm1(g, g.to(a.self, "f32"))


@lower("elu")
def _elu(g, a, out):
    x = a.self
    low = g.mul(expm1(g, g.mul(x, a.get("input_scale", 1))), a.get("alpha", 1))
    return g.mul(g.where(g.binary("gt", x, 0), x, low), a.get("scale", 1))


@lower("floor", "ceil", "trunc")
def _floor(g, a, out):
    x = a.self
    if x.kind != "f32":
        return x
    y = g.to(g.to(x, "i32"), "f32")
    if a.op == "floor":
        y = g.where(g.binary("gt", y, x), g.sub(y, 1.0), y)
    if a.op == "ceil":
        y = g.where(g.binary("lt", y, x), g.add(y, 1.0), y)
    # From 2^23 on every f32 is whole.
    return g.where(g.binary("lt", g.unary("abs", x), 2**23), y, x)


@lower("round")
def _round(g, a, out):
    x = a.self
    if a.get("decimals"):
        raise Unsupported("decimals=")
    if x.kind != "f32":
        return x
    low = _floor(g, Args(self=x, op="floor"), out)
    half = g.mul(low, 0.5)
    odd = g.binary("ne", _floor(g, Args(self=half, op="floor"), out), half)
    part = g.sub(x, low)
    # A half goes to the even side.
    up = g.where(odd, g.binary("ge", part, 0.5), g.binary("gt", part, 0.5))
    return g.where(up, g.add(low, 1.0), low)


@lower("sign")
def _sign(g, a, out):
    x = a.self
    return g.where(g.binary("gt", x, 0), 1, g.where(g.binary("lt", x, 0), g.const(-1, (), x.kind), 0))


@lower("clamp", "hardtanh", "clamp_min", "clamp_max")
def _clamp(g, a, out):
    x = g.to(a.self, out.kind)
    low, high = a.get("min", a.get("min_val")), a.get("max", a.get("max_val"))
    for bound, op in ((low, "lt"), (high, "gt")):
        if bound is not None:
            bound = g.to(bound, out.kind) if isinstance(bound, Value) else g.const(bound, (), out.kind)
            x = g.where(g.binary(op, x, bound), bound, x)
    return x


def erfc_of_positive(g, z):
    """1 - erf(z) for z >= 0, to the rounding of f32."""
    u = g.unary("recip", g.add(g.mul(z, 0.34), 1.0))
    p = g.const(-0.24743988, z.shape)
    for c in (1.08993503, -1.25588525, 1.21666871, -0.289469591, 0.306200163, 0.179990816):
        p = g.add(g.mul(u, p), c)
    return g.mul(g.mul(u, p), g.unary("exp", g.unary("neg", g.mul(z, z))))


@lower("erf")
def _erf(g, a, out):
    x = a.self
    size = g.unary("abs", x)
    y = g.sub(1.0, erfc_of_positive(g, size))
    y = g.where(g.binary("lt", x, 0), g.unary("neg", y), y)
    # Near zero 1 - erfc(x) loses digits that the series keeps.
    xx = g.mul(x, x)
    near = g.const(1 / 216, x.shape)
    for c in (-1 / 42, 1 / 10, -1 / 3, 1):
        near = g.add(g.mul(near, xx), c)
    near = g.mul(g.mul(near, x), 2 / math.sqrt(math.pi))
    return g.where(g.binary("lt", size, 0.3), near, y)


@lower("gelu")
def _gelu(g, a, out):
    x = a.self
    if a.approximate == "tanh":
        inner = g.add(x, g.mul(g.mul(g.mul(x, x), x), 0.044715))
        t = g.unary("tanh", g.mul(inner, math.sqrt(2 / math.pi)))
        return g.mul(g.mul(x, 0.5), g.add(t, 1.0))
    size = g.unary("abs", x)
    low = g.mul(g.mul(size, 0.5), erfc_of_positive(g, g.mul(size, math.sqrt(0.5))))
    return g.sub(g.where(g.binary("gt", x, 0), x, 0), low)


@lower("_to_copy", "to", "clone", "detach", "alias", "lift_fresh_copy", "contiguous", "copy")
def _copy(g, a, out):
    x = a.src if a.op == "copy" else a.self
    return g.expand(g.to(x, out.kind), out.shape)


@lower(
    "full",
    "full_like",
    "new_full",
    "scalar_tensor",
    "zeros",
    "ones",
    "zeros_like",
    "ones_like",
    "new_zeros",
    "new_ones",
    "empty",
    "empty_like",
    "new_empty",
    "new_empty_strided",
)
def _full(g, a, out):
    if 0 in out.shape:
        return out
    x = a.get("fill_value", a.get("s"))
    if x is None:
        x = 1 if "ones" in a.op else 0
    return g.const(x, out.shape, out.kind)


@lower("arange")
def _arange(g, a, out):
    start, step = a.get("start", 0), a.get("step", 1)
    at = g.iota(out.shape, 0, out.kind)
    return g.add(g.mul(at, step), start) if start or step != 1 else at


@lower("view", "reshape", "_unsafe_view", "squeeze", "unsqueeze", "flatten", "view_copy")
def _view(g, a, out):
    return g.reshape(a.self, out.shape)


@lower("permute")
def _permute(g, a, out):
    return g.permute(a.self, [axis_of(d, len(a.dims)) for d in a.dims])


@lower("transpose", "t")
def _transpose(g, a, out):
    perm = list(range(len(a.self.shape)))
    i, j = axis_of(a.get("dim0", 0), len(perm)), axis_of(a.get("dim1", -1), len(perm))
    if perm:
        perm[i], perm[j] = perm[j], perm[i]
    return g.permute(a.self, perm)


@lower("expand")
def _expand(g, a, out):
    return g.expand(a.self, out.shape)


@lower("repeat")
def _repeat(g, a, out):
    lead = len(a.repeats) - len(a.self.shape)
    shape = [1] * lead + list(a.self.shape)
    apart = [n for r, s in zip(a.repeats, shape) for n in (r, s)]
    v = g.reshape(a.self, [n for s in shape for n in (1, s)])
    return g.reshape(g.expand(v, apart), out.shape)


def every(g, v, axis, start, step, count):
    """Elements `start`, `start + step`, ... of an axis."""
    if step == 1:
        return g.slice(v, axis, start, start + count)
    end = start + (count - 1) * step + 1
    v = g.slice(v, axis, start, min(v.shape[axis], start + count * step))
    if v.shape[axis] < count * step:
        last = g.slice(v, axis, end - start - 1, end - start)
        head = g.slice(v, axis, 0, (count - 1) * step) if count > 1 else None
        if head is None:
            return last
        return g.concat([every(g, head, axis, 0, step, count - 1), last], axis)
    shape = [*v.shape[:axis], count, step, *v.shape[axis + 1 :]]
    v = g.slice(g.reshape(v, shape), axis + 1, 0, 1)
    return g.reshape(v, [*shape[: axis + 1], *shape[axis + 2 :]])


@lower("slice")
def _slice(g, a, out):
    axis = axis_of(a.dim, len(a.self.shape))
    start, _, step = slice(a.start, a.end, a.step).indices(a.self.shape[axis])
    return every(g, a.self, axis, start, step, out.shape[axis])


@lower("slice_scatter")
def _slice_scatter(g, a, out):
    axis = axis_of(a.dim, len(a.self.shape))
    n = a.self.shape[axis]
    start, end, step = slice(a.start, a.end, a.step).indices(n)
    if step != 1:
        src = g.to(a.src, out.kind)
        at = g.add(g.mul(g.iota(src.shape, axis), step), start)
        return put(g, a.self, g.flat_index(out.shape, axis, at), src, False)
    before = g.slice(a.self, axis, 0, start) if start else None
    after = g.slice(a.self, axis, end, n) if end < n else None
    return g.concat([before, g.to(a.src, out.kind), after], axis)


@lower("select")
def _select(g, a, out):
    axis = axis_of(a.dim, len(a.self.shape))
    at = a.index % a.self.shape[axis]
    return g.reshape(g.slice(a.self, axis, at, at + 1), out.shape)


@lower("select_scatter")
def _select_scatter(g, a, out):
    axis, n = axis_of(a.dim, len(a.self.shape)), a.self.shape[a.dim]
    at = a.index % n
    src = g.reshape(a.src, [*out.shape[:axis], 1, *out.shape[axis + 1 :]])
    before = g.slice(a.self, axis, 0, at) if at else None
    after = g.slice(a.self, axis, at + 1, n) if at + 1 < n else None
    return g.concat([before, src, after], axis)


@lower("split_with_sizes", "split", "unbind", "chunk")
def _split(g, a, out):
    axis, at, all = axis_of(a.dim, len(a.self.shape)), 0, []
    for o in out:
        n = 1 if a.op == "unbind" else o.shape[axis]
        all.append(g.reshape(g.slice(a.self, axis, at, at + n), o.shape))
        at += n
    return all


@lower("cat", "concat")
def _cat(g, a, out):
    vs = [g.to(v, out.kind) for v in a.tensors if v.shape != (0,)]
    return g.concat(vs, axis_of(a.dim, len(out.shape)))


@lower("stack")
def _stack(g, a, out):
    axis = axis_of(a.dim, len(out.shape))
    one = [*out.shape[:axis], 1, *out.shape[axis + 1 :]]
    return g.concat([g.reshape(g.to(v, out.kind), one) for v in a.tensors], axis)


@lower("flip")
def _flip(g, a, out):
    v = a.self
    for k in axes_of(a.dims, len(v.shape)):
        n = v.shape[k]
        v = g.take(v, g.sub(n - 1, g.iota((n,), 0)), k)
    return v


@lower("roll")
def _roll(g, a, out):
    v, shifts = a.self, pair(a.shifts, 1)
    dims = pair(a.get("dims") or [], 1) if a.get("dims") else None
    if dims is None:
        v, dims = g.reshape(v, [v.size]), [0]
    for by, k in zip(shifts, dims):
        k = axis_of(k, len(v.shape))
        n = v.shape[k]
        if by % n:
            cut = n - by % n
            v = g.concat([g.slice(v, k, cut, n), g.slice(v, k, 0, cut)], k)
    return g.reshape(v, out.shape)


@lower("constant_pad_nd")
def _constant_pad(g, a, out):
    v, rank = a.self, len(a.self.shape)
    sides = [(0, 0)] * (rank - len(a.pad) // 2) + list(zip(a.pad[::2], a.pad[1::2]))[::-1]
    for k, (low, high) in enumerate(sides):
        v = g.slice(v, k, max(0, -low), v.shape[k] - max(0, -high))
    sides = [(max(0, low), max(0, high)) for low, high in sides]
    if a.get("value", 0) == 0:
        return g.pad(v, [low for low, _ in sides], out.shape)
    for k, (low, high) in enumerate(sides):
        side = lambda n: g.const(a.value, [*v.shape[:k], n, *v.shape[k + 1 :]], v.kind) if n else None
        v = g.concat([side(low), v, side(high)], k)
    return v


@lower("tril", "triu")
def _triangle(g, a, out):
    rank = len(out.shape)
    i, j = g.iota(out.shape, rank - 2), g.iota(out.shape, rank - 1)
    keep = g.binary("le" if a.op == "tril" else "ge", j, g.add(i, a.diagonal))
    return g.where(keep, a.self, g.const(0, (), out.kind))


def floats(g, v):
    """`v` in f32 for a sum, which is exact for a mask and not for integers."""
    if v.kind == "i32":
        raise Unsupported("a sum of integers")
    if v.kind == "bool" and v.size > 2**24:
        raise Unsupported("a count of more than 2^24 elements")
    return g.to(v, "f32")


@lower("sum")
def _sum(g, a, out):
    axes = axes_of(a.get("dim"), len(a.self.shape))
    return g.to(g.reduce("sum", floats(g, a.self), axes, a.get("keepdim", False)), out.kind)


@lower("mean")
def _mean(g, a, out):
    return g.mean(a.self, axes_of(a.get("dim"), len(a.self.shape)), a.get("keepdim", False))


@lower("var", "std")
def _var(g, a, out):
    axes = axes_of(a.get("dim"), len(a.self.shape))
    n = math.prod(a.self.shape[k] for k in axes)
    y = g.sub(a.self, g.mean(a.self, axes, True))
    c = a.get("correction")
    v = g.reduce("sum", g.mul(y, y), axes, a.get("keepdim", False))
    left = n - (1 if c is None else c)
    v = g.mul(v, 1 / left) if left > 0 else g.mul(v, math.nan)
    return g.unary("sqrt", v) if a.op == "std" else v


@lower("amax", "amin")
def _amax(g, a, out):
    axes = axes_of(a.get("dim"), len(a.self.shape))
    if a.op == "amin":
        v = g.unary("neg", a.self)
        return g.unary("neg", largest(g, v, axes, a.keepdim))
    return largest(g, a.self, axes, a.keepdim)


@lower("any", "all")
def _any(g, a, out):
    axes = axes_of(a.get("dim"), len(a.self.shape))
    v = g.to(g.to(a.self, "bool"), "f32")
    if a.op == "all":
        v = g.sub(1.0, v)
    v = g.to(g.reduce("max", v, axes, a.get("keepdim", False)), "bool")
    return _not(g, Args(self=v), out) if a.op == "all" else v


@lower("max", "min", "argmax", "argmin")
def _max(g, a, out):
    v, rank = a.self, len(a.self.shape)
    if a.op in ("min", "argmin"):
        v = g.unary("neg", v)
    many = isinstance(out, list)
    if a.get("other") is not None:
        return _maximum(g, Args(self=a.self, other=a.other, op=a.op + "imum"), out)
    if not many and a.op in ("max", "min"):
        top = largest(g, v, list(range(rank)), False)
        return g.unary("neg", top) if a.op == "min" else top
    if a.get("dim") is None:
        v, axis = g.reshape(v, [v.size]), 0
    else:
        axis = axis_of(a.dim, rank)
    n = v.shape[axis]
    if n > 2**24:
        raise Unsupported("the place of the largest of more than 2^24 elements")
    top = largest(g, v, [axis], True)
    if v.kind == "f32":
        # A NaN is the largest.
        v = g.where(g.binary("ne", v, v), INF, v)
    highest = g.reduce("max", v, [axis], True)
    # The first of them wins, as it has the most elements from it to the end.
    left = g.sub(float(n), g.iota(v.shape, axis, "f32"))
    left = g.where(g.binary("eq", v, highest), left, 0)
    at = g.to(g.sub(float(n), g.reduce("max", left, [axis], True)), "i32")
    if not many:
        return g.reshape(at, out.shape)
    top = g.unary("neg", top) if a.op == "min" else top
    return [g.reshape(top, out[0].shape), g.reshape(at, out[1].shape)]


@lower("topk")
def _topk(g, a, out):
    v, axis = a.self, axis_of(a.get("dim", -1), len(a.self.shape))
    if a.k > 32 or v.kind != "f32" or not v.shape:
        raise Unsupported("the largest 33 or more, or those of integers")
    n = v.shape[axis]
    if n > 2**24:
        raise Unsupported("the place of the largest of more than 2^24 elements")
    each = g.iota(v.shape, axis)
    # A NaN counts as the largest. Each place has a turn, also one with -inf.
    rest = g.where(g.binary("ne", v, v), INF, v if a.largest else g.unary("neg", v))
    free = g.const(1, v.shape)
    tops, ats = [], []
    for _ in range(a.k):
        left = g.where(g.binary("gt", free, 0), rest, -INF)
        best = g.binary("eq", left, g.reduce("max", left, [axis], True))
        # The first of them has the most elements from it to the end.
        score = g.mul(g.where(best, g.sub(float(n), g.to(each, "f32")), 0), free)
        at = g.to(g.sub(float(n), g.reduce("max", score, [axis], True)), "i32")
        ats.append(at)
        free = g.where(g.binary("eq", each, at), 0, free)
    at = g.concat(ats, axis)
    tops = g.take(g.reshape(v, [v.size]), g.flat_index(v.shape, axis, at))
    return [tops, at]


@lower("cumsum")
def _cumsum(g, a, out):
    v = g.to(a.self, out.kind)
    if not v.shape:
        return v
    axis, by = axis_of(a.dim, len(v.shape)), 1
    n = v.shape[axis]
    # Each turn doubles how many elements are in each sum.
    while by < n:
        start = [by if k == axis else 0 for k in range(len(v.shape))]
        v = g.add(v, g.pad(g.slice(v, axis, 0, n - by), start, v.shape))
        by *= 2
    return v


@lower("mm", "bmm", "matmul", "mv", "dot")
def _mm(g, a, out):
    x, y = a.self, a.get("mat2", a.get("vec", a.get("other", a.get("tensor"))))
    if len(x.shape) == 1:
        x = g.reshape(x, [1, *x.shape])
    if len(y.shape) == 1:
        y = g.reshape(y, [*y.shape, 1])
    return g.reshape(product(g, x, y), out.shape)


def product(g, x, y):
    """`x @ y` on the same batches."""
    if len(x.shape) > 2 and len(y.shape) > 2 and x.shape[:-2] != y.shape[:-2]:
        batch = torch.broadcast_shapes(x.shape[:-2], y.shape[:-2])
        x, y = [g.expand(v, [*batch, *v.shape[-2:]]) for v in (x, y)]
    return g.matmul(x, y)


@lower("addmm", "baddbmm")
def _addmm(g, a, out):
    x = product(g, a.get("mat1", a.get("batch1")), a.get("mat2", a.get("batch2")))
    return g.add(g.mul(x, a.alpha), g.mul(a.self, a.beta))


def last(g, v, axis, f):
    """`f` of `v` with `axis` as the last one."""
    axis = axis_of(axis, len(v.shape))
    if not v.shape or axis == len(v.shape) - 1:
        return f(v)
    perm = list(range(len(v.shape)))
    perm[axis], perm[-1] = perm[-1], perm[axis]
    return g.permute(f(g.permute(v, perm)), perm)


@lower("_softmax", "softmax")
def _softmax(g, a, out):
    if not a.self.shape:
        return g.const(1)
    v = g.to(a.self, "f32")
    return last(g, v, a.dim, lambda v: g.emit("softmax", [v], v.shape, "f32"))


@lower("_log_softmax", "log_softmax")
def _log_softmax(g, a, out):
    v = g.to(a.self, "f32")
    axis = axes_of(a.dim, len(v.shape))
    y = g.sub(v, g.reduce("max", v, axis, True))
    return g.sub(y, g.unary("log", g.reduce("sum", g.unary("exp", y), axis, True)))


@lower("embedding")
def _embedding(g, a, out):
    return g.take(a.weight, a.indices)


@lower("index_select")
def _index_select(g, a, out):
    return g.take(a.self, a.index, axis_of(a.dim, len(a.self.shape)))


@lower("gather")
def _gather(g, a, out):
    axis = axis_of(a.dim, len(a.self.shape))
    at = g.flat_index(a.self.shape, axis, a.index)
    return g.take(g.reshape(a.self, [a.self.size]), at)


@lower("scatter", "scatter_add")
def _scatter(g, a, out):
    axis = axis_of(a.dim, len(out.shape))
    src = a.src if a.get("src") is not None else a.value
    if a.get("reduce") not in (None, "add"):
        raise Unsupported(f"reduce={a.reduce!r}")
    if not isinstance(src, Value):
        src = g.const(src, a.index.shape, out.kind)
    at = g.flat_index(out.shape, axis, a.index)
    src = g.to(src, out.kind)
    for k, n in enumerate(a.index.shape):
        src = g.slice(src, k, 0, n)
    return put(g, a.self, at, src, a.op == "scatter_add" or a.get("reduce") == "add")


def put(g, v, at, src, add):
    """`v` with `src` at the flat places `at`, or with it added there."""
    flat, at, src = g.reshape(v, [v.size]), g.reshape(at, [at.size]), g.reshape(src, [src.size])
    if add:
        out = g.put_sum(src, at, flat.shape, None if v.number == 0 else flat)
    else:
        out = g.emit("put_along_axis", [flat, at, src], flat.shape, v.kind, "axis=0")
    return g.reshape(out, v.shape)


def places(g, v, indices):
    """The flat places that `v[indices]` reads and the shape of the rest."""
    used = [k for k, i in enumerate(indices) if i is not None]
    if any(indices[k].kind == "bool" for k in used):
        raise Unsupported("a mask as an index, whose result has no fixed shape. Use torch.where")
    if used != list(range(used[0], used[-1] + 1)):
        raise Unsupported("indices on axes that are not next to each other")
    low, high = used[0], used[-1] + 1
    sizes = v.shape[low:high]
    at, parts = None, g.same(*[indices[k] for k in used])
    for n, i in zip(sizes, parts):
        i = g.where(g.binary("lt", i, 0), g.add(i, n), i)
        at = i if at is None else g.add(g.mul(at, n), i)
    for n, i in zip(sizes, parts) if len(parts) > 1 else ():
        i = g.where(g.binary("lt", i, 0), g.add(i, n), i)
        at = g.inside(at, i, n)
    return low, high, math.prod(sizes), at


@lower("index")
def _index(g, a, out):
    low, high, n, at = places(g, a.self, a.indices)
    v = g.reshape(a.self, [*a.self.shape[:low], n, *a.self.shape[high:]])
    return g.take(v, at, low)


@lower("index_put", "_unsafe_index_put")
def _index_put(g, a, out):
    low, high, n, at = places(g, a.self, a.indices)
    before, after = a.self.shape[:low], a.self.shape[high:]
    src = g.expand(g.to(a.values, out.kind), [*before, *at.shape, *after])
    # The places come first: [n, others], and the others as one axis.
    others, width = math.prod(before), math.prod(before) * math.prod(after)

    def first(v, n):
        v = g.reshape(v, [others, n, math.prod(after)])
        return g.reshape(g.permute(v, [1, 0, 2]) if low else v, [n, width])

    v, src, at = first(a.self, n), first(src, at.size), g.reshape(at, [at.size])
    if a.accumulate:
        y = g.put_sum(src, at, v.shape, None if a.self.number == 0 else v)
    else:
        at = g.expand(g.reshape(at, [at.size, 1]), src.shape)
        y = put(g, v, g.add(g.mul(at, width), g.iota(src.shape, 1)), src, False)
    if low:
        y = g.permute(g.reshape(y, [n, others, math.prod(after)]), [1, 0, 2])
    return g.reshape(y, out.shape)


@lower("embedding_dense_backward")
def _embedding_backward(g, a, out):
    v = a.grad_output
    if a.scale_grad_by_freq:
        raise Unsupported("scale_grad_by_freq=True")
    if a.padding_idx >= 0:
        keep = g.binary("ne", a.indices, a.padding_idx)
        v = g.where(g.reshape(keep, [*keep.shape, 1]), v, 0)
    return g.put_sum(v, a.indices, out.shape)


class Conv:
    """A convolution of PyTorch as one of frugl, which neither pads nor spreads its filter."""

    def __init__(self, g, a, x, w, output_padding=(0, 0)):
        rank = len(x) - 2
        if rank > 2:
            raise Unsupported("a convolution in three dimensions")
        two = lambda v, one: [one] * (2 - rank) + pair(v, rank)
        self.g, self.groups = g, a.groups
        self.x = [*x[:2], *[1] * (2 - rank), *x[2:]]
        self.w = [*w[:2], *[1] * (2 - rank), *w[2:]]
        self.padding, self.spread = two(a.padding, 0), two(a.dilation, 1)
        stride = two(a.stride, None)
        given = {s for s, n in zip(stride, self.w[2:]) if s is not None}
        if len(given) > 1:
            raise Unsupported("a convolution with two strides")
        self.stride = given.pop()
        # The filter with zeros between its rows and columns, the padded input.
        self.wide = self.w[:2] + [(n - 1) * d + 1 for n, d in zip(self.w[2:], self.spread)]
        self.padded = self.x[:2] + [n + 2 * p for n, p in zip(self.x[2:], self.padding)]
        # With a stride of 1 every `spread`-th row and column is a picture of
        # its own, so a convolution of each of them needs no zeros.
        self.apart = self.stride == 1 and self.spread != [1, 1]
        if self.apart:
            self.wide = self.w

    def pad(self, v):
        return self.g.pad(self.g.reshape(v, self.x), [0, 0, *self.padding], self.padded)

    def unpad(self, v, shape):
        for k, p in zip((2, 3), self.padding):
            v = self.g.slice(v, k, p, v.shape[k] - p)
        return self.g.reshape(v, shape)

    def split(self, v):
        """`v` as a batch of the pictures that `spread` takes apart."""
        (n, c, h, w), (a, b) = v.shape, self.spread
        h, w = -(-h // a), -(-w // b)
        v = self.g.pad(v, [0] * 4, [n, c, h * a, w * b])
        v = self.g.permute(self.g.reshape(v, [n, c, h, a, w, b]), [0, 3, 5, 1, 2, 4])
        return self.g.reshape(v, [n * a * b, c, h, w])

    def join(self, v, size):
        """The picture of `size` that `split` took apart."""
        (n, c, h, w), (a, b) = v.shape, self.spread
        v = self.g.reshape(v, [n // (a * b), a, b, c, h, w])
        v = self.g.permute(v, [0, 3, 4, 1, 5, 2])
        v = self.g.reshape(v, [n // (a * b), c, h * a, w * b])
        for k, m in zip((2, 3), size):
            v = self.g.slice(v, k, 0, m)
        return v

    def widen(self, w):
        w = self.g.reshape(w, self.w)
        if self.apart:
            return w
        for k, d in zip((2, 3), self.spread):
            if d > 1:
                one = [*w.shape[: k + 1], 1, *w.shape[k + 1 :]]
                far = [*w.shape[: k + 1], d, *w.shape[k + 1 :]]
                w = self.g.pad(self.g.reshape(w, one), [0] * 5, far)
                w = self.g.reshape(w, [*far[:k], far[k] * d, *far[k + 2 :]])
                w = self.g.slice(w, k, 0, self.wide[k])
        return w

    def narrow(self, w, shape):
        for k, d in zip((2, 3), self.spread):
            if not self.apart:
                w = every(self.g, w, k, 0, d, self.w[k])
        return self.g.reshape(w, shape)

    def each(self, f, axes, out, parts):
        """`f` of the part of each group, which `axes` cut, joined along `out`."""
        n, all = self.groups, []
        for i in range(n):
            cut = []
            for v, k in zip(parts, axes):
                size = v.shape[k] // n
                cut.append(self.g.slice(v, k, i * size, (i + 1) * size))
            all.append(f(*cut))
        return self.g.concat(all, out)

    def forward(self, x, w):
        """Of a padded `x` and a widened `w`."""
        if self.apart:
            whole = [n - (k - 1) * d for n, k, d in zip(x.shape[2:], w.shape[2:], self.spread)]
            x = self.split(x)
        size = [(n - k) // self.stride + 1 for n, k in zip(x.shape[2:], w.shape[2:])]
        f = lambda x, w: self.g.conv("conv2d", x, w, [x.shape[0], w.shape[0], *size], self.stride)
        y = self.each(f, (1, 0), 1, (x, w))
        return self.join(y, whole) if self.apart else y

    def to_input(self, dy, w, size):
        if self.apart:
            whole, dy = size, self.split(dy)
            size = [n + k - 1 for n, k in zip(dy.shape[2:], w.shape[2:])]
        f = lambda dy, w: self.g.conv(
            "conv2d_input_bwd", dy, w, [dy.shape[0], w.shape[1], *size], self.stride
        )
        x = self.each(f, (1, 0), 1, (dy, w))
        return self.join(x, whole) if self.apart else x

    def to_filter(self, dy, x):
        if self.apart:
            dy, x = self.split(dy), self.split(x)
        f = lambda dy, x: self.g.conv(
            "conv2d_weight_bwd", dy, x, [dy.shape[1], x.shape[1], *self.wide[2:]], self.stride
        )
        return self.each(f, (1, 1), 0, (dy, x))

    def four(self, v):
        return self.g.reshape(v, [*v.shape[:2], *[1] * (4 - len(v.shape)), *v.shape[2:]])


@lower("convolution")
def _convolution(g, a, out):
    x, w = a.input, a.weight
    if not a.transposed:
        c = Conv(g, a, x.shape, w.shape)
        y = g.reshape(c.forward(c.pad(x), c.widen(w)), out.shape)
    else:
        # The gradient of the convolution that would give `x` from the result.
        c = Conv(g, a, out.shape, w.shape)
        y = c.unpad(c.to_input(c.four(x), c.widen(w), c.padded[2:]), out.shape)
    if a.bias is None:
        return y
    return g.add(y, g.reshape(a.bias, [a.bias.size] + [1] * (len(out.shape) - 2)))


@lower("convolution_backward")
def _convolution_backward(g, a, out):
    dy, x, w = a.grad_output, a.input, a.weight
    to_x, to_w, to_bias = a.output_mask
    grads = [None, None, None]
    if not a.transposed:
        c = Conv(g, a, x.shape, w.shape)
        if to_x:
            full = c.to_input(c.four(dy), c.widen(w), c.padded[2:])
            grads[0] = c.unpad(full, x.shape)
        if to_w:
            grads[1] = c.narrow(c.to_filter(c.four(dy), c.pad(x)), w.shape)
    else:
        c = Conv(g, a, dy.shape, w.shape)
        wide = c.pad(dy)
        if to_x:
            grads[0] = g.reshape(c.forward(wide, c.widen(w)), x.shape)
        if to_w:
            grads[1] = c.narrow(c.to_filter(c.four(x), wide), w.shape)
    if to_bias:
        grads[2] = g.reduce("sum", dy, [0, *range(2, len(dy.shape))], False)
    return grads


class Pool:
    """The windows of a pooling layer."""

    def __init__(self, g, a, x, out):
        rank = 2
        self.g, self.x = g, x
        self.size = pair(a.kernel_size)
        self.stride = pair(a.stride) if a.get("stride") else self.size
        self.padding, self.spread = pair(a.get("padding", 0)), pair(a.get("dilation", 1))
        self.out = out[-rank:]
        # The input with room for every window.
        self.room = [
            max(n + p, (o - 1) * s + (k - 1) * d + 1)
            for n, p, o, s, k, d in zip(
                [n + p for n, p in zip(x[-2:], self.padding)],
                self.padding,
                self.out,
                self.stride,
                self.size,
                self.spread,
            )
        ]


@lower("max_pool2d_with_indices")
def _max_pool(g, a, out):
    x = a.self
    if x.size >= 2**31:
        raise Unsupported("a max pool of 2^31 elements or more")
    p = Pool(g, a, x.shape, out[0].shape)
    *lead, h, w = x.shape
    flat = g.reshape(x, [math.prod(lead), h, w])
    at = g.add(g.mul(g.iota((h, w), 0), w), g.iota((h, w), 1))

    def roomy(v, fill):
        for k, (before, n) in enumerate(zip(p.padding, p.room)):
            axis = len(v.shape) - 2 + k
            side = lambda n: g.const(fill, [*v.shape[:axis], n, *v.shape[axis + 1 :]], v.kind) if n else None
            v = g.concat([side(before), v, side(n - before - v.shape[axis])], axis)
        return v

    flat, at = roomy(flat, -INF), roomy(at, -1)
    top = where = None
    for i in range(p.size[0]):
        for j in range(p.size[1]):
            one = []
            for v in (flat, at):
                rank = len(v.shape)
                v = every(g, v, rank - 2, i * p.spread[0], p.stride[0], p.out[0])
                one.append(every(g, v, rank - 1, j * p.spread[1], p.stride[1], p.out[1]))
            value, place = one
            place = g.expand(place, value.shape)
            if top is None:
                top, where = value, place
            else:
                # So a NaN wins and stays.
                less = g.where(g.binary("ne", top, top), 1, g.to(g.binary("le", value, top), "f32"))
                less = g.binary("gt", less, 0)
                if any(p.padding):
                    # The border never wins, also if all of the window is -inf.
                    less = g.where(g.binary("lt", where, 0), g.const(0, (), "bool"), less)
                top, where = g.where(less, top, value), g.where(less, where, place)
    return [g.reshape(top, out[0].shape), g.reshape(where, out[1].shape)]


@lower("max_pool2d_with_indices_backward")
def _max_pool_backward(g, a, out):
    *lead, h, w = out.shape
    n = math.prod(lead)
    at = g.reshape(a.indices, [n, a.indices.size // n])
    at = g.add(at, g.mul(g.iota(at.shape, 0), h * w))
    v = g.put_sum(g.reshape(a.grad_output, [at.size]), g.reshape(at, [at.size]), [n * h * w])
    return g.reshape(v, out.shape)


def average(g, a, x, out):
    """The windows, the pictures, a filter of ones, the shape with room for
    every window and one over how many elements each window counts."""
    p = Pool(g, a, x, out)
    # An axis with one window has no stride.
    steps = {s for s, o in zip(p.stride, p.out) if o > 1} or {1}
    if len(steps) > 1:
        raise Unsupported("an average with two strides")
    p.stride = list(steps) * 2
    n = math.prod(x[:-2])
    one = g.const(1, [1, 1, *p.size])
    room = [n, 1, *p.room]
    counted = [k + 2 * q for k, q in zip(x[-2:], p.padding)]
    if a.get("divisor_override"):
        return p, n, one, room, 1 / a.divisor_override
    if not any(p.padding) and p.room == counted or a.count_include_pad and p.room <= counted:
        return p, n, one, room, 1 / math.prod(p.size)
    inner = counted if a.count_include_pad else x[-2:]
    start = [0, 0] if a.count_include_pad else p.padding
    inner = [min(k, r - q) for k, r, q in zip(inner, p.room, start)]
    there = g.emit(
        "pad", [g.const(1, [1, 1, *inner])], [1, 1, *p.room], "f32", "start=" + text([0, 0, *start])
    )
    return p, n, one, room, g.unary("recip", g.conv("conv2d", there, one, [1, 1, *p.out], p.stride[0]))


@lower("avg_pool2d")
def _avg_pool(g, a, out):
    x = a.self.shape
    p, n, one, room, each = average(g, a, x, out.shape)
    v = g.pad(g.reshape(a.self, [n, 1, *x[-2:]]), [0, 0, *p.padding], room)
    return g.reshape(g.mul(g.conv("conv2d", v, one, [n, 1, *p.out], p.stride[0]), each), out.shape)


@lower("avg_pool2d_backward")
def _avg_pool_backward(g, a, out):
    p, n, one, room, each = average(g, a, out.shape, a.grad_output.shape)
    dy = g.mul(g.reshape(a.grad_output, [n, 1, *p.out]), each)
    v = g.conv("conv2d_input_bwd", dy, one, room, p.stride[0])
    for k, q, size in zip((2, 3), p.padding, out.shape[-2:]):
        v = g.slice(v, k, q, q + size)
    return g.reshape(v, out.shape)


@lower("replication_pad1d_backward", "replication_pad2d_backward", "replication_pad3d_backward")
def _replication_backward(g, a, out):
    v, rank = a.grad_output, len(out.shape)
    for k in range(len(a.padding) // 2):
        axis = rank - 1 - k
        n, zero, end = out.shape[axis], g.const(0, (), "i32"), g.const(out.shape[axis] - 1, (), "i32")
        # Where each element with the border comes from.
        at = g.sub(g.iota((v.shape[axis],), 0), a.padding[2 * k])
        at = g.where(g.binary("lt", at, 0), zero, at)
        at = g.where(g.binary("gt", at, n - 1), end, at)
        perm = [axis, *(i for i in range(rank) if i != axis)]
        v = g.permute(v, perm)
        v = g.put_sum(v, at, [n, *v.shape[1:]])
        v = g.permute(v, [perm.index(i) for i in range(rank)])
    return v


@lower("_adaptive_avg_pool2d", "adaptive_avg_pool2d")
def _adaptive_pool(g, a, out):
    (h, w), (oh, ow) = a.self.shape[-2:], out.shape[-2:]
    if h % oh or w % ow:
        raise Unsupported(f"an adaptive pool of {h}x{w} to {oh}x{ow}, which does not divide it")
    lead = a.self.shape[:-2]
    v = g.reshape(a.self, [*lead, oh, h // oh, ow, w // ow])
    return g.mean(v, [len(lead) + 1, len(lead) + 3], False)


@lower("_adaptive_avg_pool2d_backward")
def _adaptive_pool_backward(g, a, out):
    (h, w), (oh, ow) = out.shape[-2:], a.grad_output.shape[-2:]
    if h % oh or w % ow:
        raise Unsupported(f"an adaptive pool of {h}x{w} to {oh}x{ow}, which does not divide it")
    lead = out.shape[:-2]
    v = g.reshape(a.grad_output, [*lead, oh, 1, ow, 1])
    v = g.expand(v, [*lead, oh, h // oh, ow, w // ow])
    return g.mul(g.reshape(v, out.shape), 1 / ((h // oh) * (w // ow)))


@lower("native_layer_norm")
def _layer_norm(g, a, out):
    x = a.input
    axes = list(range(len(x.shape) - len(a.normalized_shape), len(x.shape)))
    mean = g.mean(x, axes, True)
    y = g.sub(x, mean)
    scale = g.unary("rsqrt", g.add(g.mean(g.mul(y, y), axes, True), a.eps))
    y = g.mul(y, scale)
    if a.weight is not None:
        y = g.mul(y, a.weight)
    if a.bias is not None:
        y = g.add(y, a.bias)
    return [y, mean, scale]


@lower("native_group_norm")
def _group_norm(g, a, out):
    shape = a.input.shape
    each = [1, shape[1]] + [1] * (len(shape) - 2)
    x = g.reshape(a.input, [a.N, a.group, math.prod(shape) // (a.N * a.group)])
    mean = g.mean(x, [2], True)
    y = g.sub(x, mean)
    scale = g.unary("rsqrt", g.add(g.mean(g.mul(y, y), [2], True), a.eps))
    y = g.reshape(g.mul(y, scale), shape)
    if a.weight is not None:
        y = g.mul(y, g.reshape(a.weight, each))
    if a.bias is not None:
        y = g.add(y, g.reshape(a.bias, each))
    return [y, g.reshape(mean, out[1].shape), g.reshape(scale, out[2].shape)]


@lower(
    "_native_batch_norm_legit_functional", "_native_batch_norm_legit", "_native_batch_norm_legit_no_training"
)
def _batch_norm(g, a, out):
    x = a.input
    axes = [k for k in range(len(x.shape)) if k != 1]
    each = [1, x.shape[1]] + [1] * (len(x.shape) - 2)
    n = x.size // x.shape[1]
    news = []
    if a.get("training", False):
        mean = g.mean(x, axes, True)
        y = g.sub(x, mean)
        var = g.mean(g.mul(y, y), axes, True)
        if a.get("running_mean") is not None:
            for old, new in ((a.running_mean, mean), (a.running_var, g.mul(var, n / max(1, n - 1)))):
                new = g.mul(g.reshape(new, old.shape), a.momentum)
                news.append(g.add(new, g.mul(old, 1 - a.momentum)))
    else:
        mean, var = g.reshape(a.running_mean, each), g.reshape(a.running_var, each)
        y = g.sub(x, mean)
        news = [a.running_mean, a.running_var]
    scale = g.unary("rsqrt", g.add(var, a.eps))
    y = g.mul(y, scale)
    if a.weight is not None:
        y = g.mul(y, g.reshape(a.weight, each))
    if a.bias is not None:
        y = g.add(y, g.reshape(a.bias, each))
    small = lambda v, o: g.reshape(v, o.shape) if 0 not in o.shape else None
    return [y, small(mean, out[1]), small(scale, out[2]), *news]


def over(g, v, axis):
    return g.reduce("sum", v, [k for k in range(len(v.shape)) if k != axis], True)


@lower("_weight_norm_interface")
def _weight_norm(g, a, out):
    norm = g.unary("sqrt", over(g, g.mul(a.v, a.v), axis_of(a.dim, len(a.v.shape))))
    return [g.mul(a.v, g.div(g.reshape(a.g, norm.shape), norm)), g.reshape(norm, out[1].shape)]


@lower("_weight_norm_interface_backward")
def _weight_norm_backward(g, a, out):
    v, axis = a.saved_v, axis_of(a.dim, len(a.saved_v.shape))
    keep = [n if k == axis else 1 for k, n in enumerate(v.shape)]
    norm = g.reshape(a.saved_norms, keep)
    to_g = g.div(over(g, g.mul(a.grad_w, v), axis), norm)
    scale = g.div(g.reshape(a.saved_g, keep), norm)
    to_v = g.mul(scale, g.sub(a.grad_w, g.mul(v, g.div(to_g, norm))))
    return [to_v, g.reshape(to_g, out[1].shape)]


# Operations whose result on integers can be one that no element of them had.
COUNTS = {
    "add",
    "sub",
    "rsub",
    "mul",
    "neg",
    "pow",
    "sum",
    "cumsum",
    "div",
    "floor_divide",
    "abs",
    "remainder",
}


def check_integers(g, a, out, v):
    """`v`, which `a` gave. The step stops where an integer needs more bits than
    frugl has for it or than its type in PyTorch has."""
    if isinstance(out, list) or out.kind != "i32" or not isinstance(v, Value):
        return v
    if v.number is not None:
        most = torch.iinfo(out.dtype)
        if not most.min <= v.number <= most.max:
            raise Unsupported(f"the number {int(v.number)} in {out.dtype}")
        return v
    if a.op == "view" and a.self.dtype not in (None, out.dtype):
        raise Unsupported("the bits of one type as another")
    copied = a.op in ("_to_copy", "to") and a.self.kind != "bool" and a.self.dtype != out.dtype
    size = None
    if copied and a.self.kind == "f32":
        size = a.self
    elif out.dtype == torch.int64 and a.op in ("add", "sub", "rsub", "mul", "cumsum", "neg", "abs"):
        # The same in f32 shows if the result has more than 32 bits.
        given = {k: g.to(x, "f32") if isinstance(x, Value) else x for k, x in a.__dict__.items()}
        size = LOWER[a.op](g, Args(**given), Value("", out.shape, "f32"))
    fits = []
    if size is not None:
        fits.append(g.binary("lt", g.unary("abs", size), 2.0**31))
    if out.dtype in (torch.uint8, torch.int8, torch.int16) and (copied or a.op in COUNTS):
        most = torch.iinfo(out.dtype)
        fits += [g.binary("ge", v, most.min), g.binary("le", v, most.max)]
    no, yes = g.const(0, (), "bool"), g.const(1, (), "bool")
    bad = no
    for fit in fits:
        bad = g.where(fit, bad, yes)
    return g.check(v, bad) if fits else v


class Args:
    """The arguments of an operation by name."""

    def __init__(self, /, **given):
        self.__dict__.update(given)

    def get(self, name, default=None):
        return self.__dict__.get(name, default)


def args_of(node, value):
    """The arguments of an fx node by the names of its schema, with defaults."""
    schema = node.target._schema
    args = Args(op=schema.name.split("::")[1])
    for i, s in enumerate(schema.arguments):
        if i < len(node.args) and not s.kwarg_only:
            x = node.args[i]
        elif s.name in node.kwargs:
            x = node.kwargs[s.name]
        elif s.has_default_value():
            x = s.default_value
        else:
            continue
        setattr(args, s.name, torch.fx.map_arg(x, value))
    return args


def is_getitem(node):
    return node.target is operator.getitem
