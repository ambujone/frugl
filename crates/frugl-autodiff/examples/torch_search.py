#!/usr/bin/env python3
"""Looks for wrong numbers in frugl with PyTorch as the judge.

    python3 crates/frugl-autodiff/examples/torch_search.py [--seconds 600] [--seed 0] [--count 1]

Writes random programs, runs each in frugl and what `frugl export --torch` makes of it in PyTorch
and compares the loss and every gradient. Both compute in f64, so rounding does not hide a mistake.
A program that differs is cut down to a few lines. `--seed N --count 1` prints and runs one again.
Needs cargo and the Python package `torch`.

A line of a program is an op on earlier lines, params and numbers: any builtin, with broadcasting,
views, casts, layer loops and functions. `dropout` drops nothing, since the two draw other numbers.
The loss is the sum of lines, each times a param of its shape, so that param's gradient shows the
value of the line. A third of the programs has params of small whole numbers, which meet ties in
`max`, 0 in `sqrt` and an infinite branch of a `where`.

Where frugl differs from `torch` on purpose, the exported model follows frugl.
"""
import argparse, inspect, math, pathlib, random, subprocess, sys, time

import torch

ROOT = pathlib.Path(__file__).resolve().parents[3]
BATCH = 200


class Program:
    """Lines `(name, shape, text, function)` and the params `{name: shape}` that they read."""

    def __init__(self, seed):
        self.seed = seed
        self.r = r = random.Random(seed)
        self.corner = False
        self.b, self.t = r.randint(1, 3), r.randint(1, 4)
        self.lines, self.params = [], {"p0": (2,)}
        for _ in range(r.randint(1, 8)):
            shape, text, *fn = r.choices(OPS, WEIGHTS)[0](self)
            self.lines.append((f"v{len(self.lines)}", shape, text, *(fn or [""])))
        used = " ".join(line[2] for line in self.lines)
        self.loss = [n for n, *_ in self.lines if n not in used.split() or r.random() < 0.3]

    # What an op reads.
    def dim(self):
        return self.r.choice([1, 2, 3, 3, 4, 5])

    def shape(self, lo=0, hi=4):
        return tuple(self.dim() for _ in range(self.r.randint(lo, hi)))

    def param(self, shape):
        name = f"p{len(self.params)}"
        self.params[name] = tuple(shape)
        return f"m.{name}"

    def any(self, lo=0, fits=lambda s: True):
        """A value with at least `lo` axes and its shape."""
        old = [(n, s) for n, s, *_ in self.lines if len(s) >= lo and fits(s)]
        if old and self.r.random() < 0.75:
            return self.r.choice(old[-4:])
        while not fits(s := self.shape(lo)):
            pass
        return self.param(s), s

    def of(self, shape):
        """A value of exactly this shape."""
        old = [n for n, s, *_ in self.lines if s == tuple(shape)]
        return self.r.choice(old) if old and self.r.random() < 0.5 else self.param(shape)

    def beside(self, shape):
        """A value that broadcasts with `shape` and the shape of both."""
        if self.r.random() < 0.15:
            return self.number(), shape
        s = [1 if self.r.random() < 0.3 else d for d in shape]
        s = s[self.r.choice([0, 0, self.r.randint(0, len(s))]):]
        s = [self.dim() if d == 1 and self.r.random() < 0.3 and shape[i - len(s)] == 1 else d
             for i, d in enumerate(s)]
        if len(s) == len(shape) < 4 and self.r.random() < 0.15:
            s = [self.dim(), *s]
        return self.of(s), torch.broadcast_shapes(shape, s)

    def number(self):
        return self.r.choice(["0.0", "1.0", "0.5", "-1.5", "2.0", "sqrt(2)", "pi / 2"])

    def axis(self, rank):
        k = self.r.randrange(rank)
        return k, self.r.choice([k, k - rank])

    def ints(self, shape):
        """An i32 tensor of this shape with the numbers 0 to 2."""
        if shape == (self.b, self.t) and self.r.random() < 0.7:
            return self.r.choice(["idx", "tgt"])
        return f"(min(max({self.of(shape)}, 0.0), 2.0) as i32)"

    def cond(self, shape):
        x, op = self.of(shape), self.r.choice(["<", "<=", ">", ">=", "==", "!="])
        if self.r.random() < 0.2:
            return f"{self.ints(shape)} {op} 1", shape
        y, s = self.beside(shape)
        return f"{x} {op} {y}", s

    def source(self):
        text = f"const B = {self.b};\nconst T = {self.t};\nmodel M {{\n"
        text += "".join(f"  param {n}: {ty(s)} = ones;\n" for n, s in self.params.items())
        text += "}\n" + "".join(f + "\n" for *_, f in self.lines if f)
        text += "fn forward(m: M, idx: i32[B, T], tgt: i32[B, T], mask: f32[B, T]) -> f32 {\n"
        text += "".join(f"  let {n}: {ty(s)} = {t};\n" if "\n" not in t else
                        t.replace("OUT", n) for n, s, t, _ in self.lines)
        loss = [f"sum({n} * m.w{n})" if dict((l[0], l[1]) for l in self.lines)[n] else
                f"{n} * m.w{n}" for n in self.loss]
        text += f"  return {' + '.join(loss + ['sum(m.p0)'])};\n}}\n"
        text += "optimizer SGD(lr: f32) { step(p, g, t) { p = p - lr * g; } }\ntrain t {\n"
        text += "  model M;\n  data train = tokens(\"none.bin\", B, T);\n"
        text += "  loss forward(model, batch.idx, batch.tgt, batch.mask);\n"
        return text + "  optimizer SGD(lr = 1.0);\n}\n"

    def finish(self):
        """Leaves out the params that no line reads and adds those of the loss."""
        text = " ".join(line[2] for line in self.lines)
        words = set("".join(c if c.isalnum() else " " for c in text).split())
        self.params = {n: s for n, s in self.params.items() if n in words or n == "p0"}
        self.params |= {"w" + n: s for n, s, *_ in self.lines if n in self.loss}
        return self

    def values(self):
        out, whole = {}, self.seed % 3 == 0
        for n, s in self.params.items():
            r = random.Random(f"{self.seed} {n}")
            flat = whole and r.random() < 0.7 and n[0] != "w"
            out[n] = [float(r.choice([0, 0, 1, 1, -1, 2, -2])) if flat else r.gauss(0, 1)
                      for _ in range(math.prod(s))]
        r = random.Random(self.seed)
        for n in ["idx", "tgt", "mask"]:
            out[n] = [float(r.randrange(3)) for _ in range(self.b * self.t)]
        return out

    def cut(self):
        """The programs that are one step smaller."""
        def but(**new):
            p = object.__new__(Program)
            p.__dict__ = {**self.__dict__, **new}
            return p.finish()
        for i, (n, s, t, _) in enumerate(self.lines):
            rest = self.lines[:i] + self.lines[i + 1:]
            loss = [x for x in self.loss if x != n]
            if any(n in line[2] for line in rest):
                yield but(lines=[*self.lines[:i], *((a, b, c.replace(n, f"m.s{n}"), f) for a, b, c, f
                          in rest[i:])], loss=loss, params=self.params | {f"s{n}": s})
            else:
                yield but(lines=rest, loss=loss)
        for n in self.loss:
            yield but(loss=[x for x in self.loss if x != n])


def ty(shape):
    return f"f32[{', '.join(map(str, shape))}]" if shape else "f32"


# The ops. Each gives the shape and the text of a line and maybe a function that it calls.
def unary(p):
    x, s = p.any()
    return s, p.r.choice([
        "-{}", "abs({})", "exp(min({}, 2.0))", "log(abs({}))", "log({} * {} + 0.5)", "sqrt(abs({}))",
        "sqrt({} * {})", "tanh({})", "sin({})", "cos({})", "rsqrt(abs({}) + 0.1)", "rsqrt({})",
        "recip({})", "{} ** 2", "{} ** 3", "{} ** -1", "abs({}) ** 0.5", "abs({}) ** 1.5", "{} ** 0",
        "{} ** 1", "2.0 ** {}", "gelu({})", "dropout({}, 0.0)", "tanh({}) * {}", "exp({}) - exp({})",
    ]).replace("{}", x)


def binary(p):
    x, s = p.any()
    y, s = p.beside(s)
    f = p.r.choice(["{} + {}", "{} - {}", "{} * {}", "{} / {}", "max({}, {})", "min({}, {})",
                    "abs({}) ** {}", "{} ** {}", "{} / (abs({}) + 0.5)"])
    if y[0] not in "mv" and "{}" == f[-3:-1] or "(abs" in f:
        return s, f.format(x, y)
    return s, f.format(*(p.r.sample([x, y], 2) if "max" not in f and "min" not in f else [x, y]))


def where(p):
    x, s = p.any()
    if p.r.random() < 0.3:
        safe = p.r.choice(["where({0} > 0.0, log({0}), {0})", "where({0} != 0.0, 1.0 / {0}, 0.0)",
                           "where({0} > 0.0, sqrt({0}), 0.0)", "where({0} == 0.0, 1.0, recip({0}))",
                           "where({0} <= 0.0, 0.0, {0} ** 0.5)", "where({0} > 0.0, {0}, 0.0)"])
        return s, safe.format(x)
    c, a = p.cond(s)
    y, s = p.beside(a)
    return s, f"where({c}, {', '.join(p.r.sample([x, y], 2))})"


def reduce(p):
    x, s = p.any()
    f, keep = p.r.choice(["sum", "mean", "max", "min"]), p.r.random() < 0.5
    if not s or p.r.random() < 0.3:
        return (1,) * len(s) * keep, f"{f}({x}{', keep' * keep})"
    k, axis = p.axis(len(s))
    return s[:k] + (1,) * keep + s[k + 1:], f"{f}({x}, axis = {axis}{', keep' * keep})"


def matmul(p):
    x, s = p.any(2)
    k, n = s[-1], p.dim()
    lead = p.r.choice([(), s[:-2], tuple(1 for _ in s[:-2])])
    y, out = p.of((*lead, k, n)), (*s[:-1], n)
    if p.r.random() < 0.4:
        y = p.of((*lead, n, k)) + ".T"
    if p.r.random() < 0.3:
        return (*s[:-2], n, s[-2]), f"({x} @ {y}).T"
    if p.r.random() < 0.3:
        return (*s[:-2], s[-2], s[-2]), f"{x} @ {x}.T"
    if p.r.random() < 0.3:
        return (*s[:-2], k, k), f"{x}.T @ {x}"
    return out, f"{x} @ {y}"


def view(p):
    x, s = p.any(1)
    k = p.r.randrange(4)
    if k == 0:
        n = math.prod(s)
        dims = [1] * p.r.randint(0, 2)
        while n > 1:
            d = p.r.choice([d for d in range(2, n + 1) if n % d == 0])
            dims, n = [*dims, d], n // d
        p.r.shuffle(dims)
        return tuple(dims or [1]), f"reshape({x}, {', '.join(map(str, dims or [1]))})"
    if k == 1:
        axes = p.r.sample(range(len(s)), len(s))
        return tuple(s[a] for a in axes), f"permute({x}, {', '.join(map(str, axes))})"
    if k == 2 and len(s) > 1:
        return (*s[:-2], s[-1], s[-2]), f"{x}.T"
    parts, out = [], []
    for d in s[: p.r.randint(1, len(s))]:
        lo, hi = sorted(p.r.sample(range(d + 1), 2))
        a, b = p.r.choice([lo, lo - d]), p.r.choice([hi, hi - d]) if hi < d else p.r.choice([d, ""])
        kind = p.r.randrange(3)
        parts.append([str(a), f"{a}:{b}" if lo else f":{b}", ":"][kind])
        out += [[], [hi - lo], [d]][kind]
    return (*out, *s[len(parts):]), f"{x}[{', '.join(parts)}]"


def gather(p):
    x, s = p.any(1, lambda s: s[0] >= 3)
    i = p.r.choice([(p.b, p.t), p.shape(0, 2)])
    return (*i, *s[1:]), f"{x}[{p.ints(i)}]"


def join(p):
    x, s = p.any(1)
    k, axis = p.axis(len(s))
    if p.r.random() < 0.4:
        return s, f"shift({x}, {p.r.randint(0, 4)}, axis = {axis})"
    parts = [x] + p.r.choice([[], [x]])
    for _ in range(p.r.randint(2 - len(parts), 2)):
        parts.append((s[:k] + (p.dim(),) + s[k + 1:]))
    size = sum(s[k] if q is x else q[k] for q in parts)
    parts = [q if q is x else p.of(q) for q in parts]
    p.r.shuffle(parts)
    return s[:k] + (size,) + s[k + 1:], f"concat({', '.join(parts)}, axis = {axis})"


def softmax(p):
    if p.r.random() < 0.5:
        x, s = p.any(1)
        return s, f"softmax({x})"
    x, s = p.any(2)
    window = p.r.choice(["", f", window = {p.r.randint(1, 4)}"])
    f = p.r.choice(["softmax(causal_mask({} @ {}.T{}))", "exp(causal_mask(tanh({}) @ tanh({}).T{}))",
                    "max(causal_mask({} @ {}.T{}), axis = -1, keep)"])
    return (*s[:-1], 1 if "max(c" in f and "soft" not in f else s[-2]), f.format(x, x, window)


def topk(p):
    x, s = p.any(1)
    k = p.r.randint(1, s[-1])
    f = p.r.choice(["topk({}, {}).values", "topk({}, {}).values", "(topk({}, {}).indices as f32)"])
    return (*s[:-1], k), f.format(x, k)


def entropy(p):
    n = p.r.choice([(p.b, p.t), p.shape(0, 2)])
    v = p.r.randint(3, 5)
    classes = p.r.choice(["", f", classes = {p.r.randint(3, v)}"])
    mask = " * mask" if n == (p.b, p.t) and p.r.random() < 0.5 else ""
    return n, f"cross_entropy({p.of((*n, v))}, {p.ints(n)}{classes}){mask}"


def decay(p):
    x, s = p.any(2)
    k = p.dim()
    lead = [tuple(p.r.choice([1, d]) for d in s[:-2]) for _ in range(3)]
    a, b, g = (p.of((*l, s[-2], *e)) for l, e in zip(lead, [(k,), (k,), ()]))
    f = p.r.choice(["mul", "solve"])
    return s, f"decay_{f}({a} * 0.3, {b} * 0.3, {x}, -abs({g}))"


def conv(p):
    n, c, o, kh, kw = p.dim(), p.dim(), p.dim(), p.r.randint(1, 3), p.r.randint(1, 3)
    h, w = p.r.randint(kh, 5), p.r.randint(kw, 5)
    stride, pad = p.r.randint(1, 3), p.r.randint(0, 2)
    b = p.r.choice(["", f", {p.of((o,))}"])
    out = (n, o, (h + 2 * pad - kh) // stride + 1, (w + 2 * pad - kw) // stride + 1)
    x, f = p.of((n, c, h, w)), p.of((o, c, kh, kw))
    return out, f"conv2d({x}, {f}{b}, stride = {stride}, padding = {pad})"


def cast(p):
    x, s = p.any()
    if p.r.random() < 0.3:
        c, s = p.cond(s)
        return s, f"(({c}) as f32)"
    return s, p.r.choice(["(({} as bf16) as f32)", "(({} as f16) as f32)", "(({} * 3.0 as i32) as f32)",
                          "(({} * 90.0 as i8) as f32)", "{} * (({} as i32) as f32)"]).replace("{}", x)


def part(p):
    x, s = p.any(1)
    k = p.r.randrange(4)
    if k == 0 and len(s) > 1:
        o = p.dim()
        return (*s[:-1], o), f"linear({x}, {p.of((o, s[-1]))})"
    if k < 2:
        return s, f"norm({x}, {p.of(s[-1:])})"
    if k == 2:
        return s, p.r.choice([f"{x} * arange({s[-1]})", f"{x} / (arange({s[-1]}) + 1.0)"])
    heads, q = p.r.randint(1, 2), (p.dim(), p.dim())
    q = (*q, heads * p.r.randint(1, 3))
    return q, f"attention({p.of(q)}, {p.of(q)}, {p.of(q)}, {heads})"


def loop(p):
    """A layer loop that reads one layer of a stacked param in each round."""
    x, s = p.any()
    n, lo = p.r.randint(1, 3), p.r.randint(0, 1)
    w = p.param((n + lo, *s))
    f = p.r.choice(["tanh(OUT) * {w}[l] + {x}", "OUT + {w}[l] * {x}", "max(OUT, {w}[l])",
                    "OUT * 0.5 + sin(OUT * {w}[l])", "OUT + {w}[-1] * l", "OUT * {w}[l] / (l + 1.0)"])
    f = f.format(w=w, x=x)
    return s, f"  var OUT = {x};\n  for l in {lo}..{n + lo} {{\n    OUT = {f};\n  }}\n"


def call(p):
    """A function for any shape that reads its arguments more than once."""
    x, s = p.any(1)
    f = f"f{len(p.lines)}"
    body, y = p.r.choice([("let z = x * y; return z * x + z;", s), ("return x - mean(x, -1, keep) * y;", s),
                          ("return x / (1.0 + sum(x * x, axis = -1, keep)) + y;", s[-1:]),
                          ("let x = max(x, y); return x * x;", s[-1:])])
    head = "..N, D" if y is s else "D"
    fn = f"fn {f}[..N, D](x: f32[..N, D], y: f32[{head}]) -> f32[..N, D] {{ {body} }}"
    return s, f"{f}({x}, {p.of(y)})", fn


OPS = [unary, binary, where, reduce, matmul, view, gather, join, softmax, topk, entropy, decay, conv,
       cast, part, loop, call]
WEIGHTS = [4, 4, 3, 4, 2, 4, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1]


# The judge.
class Corners(torch.overrides.TorchFunctionMode):
    """Notes a value that lies next to a corner, or next to 0 if it divides or has a root taken. A sum
    that cancels is 0 on one side and 1e-17 on the other, so the two can take another slope there.
    `topk` can order two almost equal values either way, and a negative number has a power only if
    the exponent is whole. The Rust half looks at frugl's values."""
    TWO = ["gt", "lt", "ge", "le", "eq", "ne", "fmax", "fmin", "amax", "amin"]
    WHOLE = ["int", "char"]
    ZERO = ["abs", "div", "rdiv", "log", "rsqrt", "reciprocal", "pow"]
    close = False

    def __torch_function__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        name = func.__name__.strip("_")
        with torch.no_grad(), torch._C.DisableTorchFunction():
            if name in self.TWO + self.WHOLE + self.ZERO:
                x = torch.as_tensor(args[name == "div"])
                y = x.round() if name in self.WHOLE else args[1] if name in self.TWO else 0
                if name in ["amax", "amin"]:
                    y = func(x, y, keepdim=True)
                self.look(x, y)
            if name == "pow":
                y = torch.as_tensor(args[1])
                self.look(y, y.round())
            if name == "sort":
                self.look(out[0][..., 1:], out[0][..., :-1])
        return out

    def look(self, x, y):
        gap = (x - y).abs()
        self.close |= bool(((gap > 0) & (gap < 1e-12 * x.abs().clamp(min=1))).any())


def judge(p, code, values):
    """The loss and the gradients of the exported program in PyTorch."""
    space = {}
    exec(compile(code.replace(".float()", ".double()"), "model.py", "exec"), space)
    model = space["M"]()
    for n, s in p.params.items():
        getattr(model, n).data = torch.tensor(values[n]).reshape(s)
    batch = {n: torch.tensor(values[n]).reshape(p.b, p.t) for n in ["idx", "tgt", "mask"]}
    batch = {n: x if n == "mask" else x.int() for n, x in batch.items()}
    with Corners() as corners:
        loss = model.loss(*(batch[n] for n in inspect.signature(model.loss).parameters))
    p.rounds = corners.close
    loss.backward()
    zero = torch.zeros
    grads = {n: zero(p.params[n]) if x.grad is None else x.grad for n, x in model.named_parameters()}
    return {n: x.reshape(-1).tolist() for n, x in [("loss", loss), *grads.items()]}


def compare(p, answer, values):
    """What differs, or None. Starts with a word for the kind of failure."""
    if answer.startswith("error "):
        return "frugl: " + answer[6:]
    code, results = answer.split("\0")
    got = {}
    for line in results.strip().splitlines():
        name, _, rest = line.partition(" ")
        if name == "step":
            name, _, rest = rest.partition(" ")
            name = "step " + name
        got[name] = [float(v) for v in rest.split()]
    try:
        want = judge(p, code, values)
        # Large numbers next to each other cancel, and more so in the gradients.
        what = differs(got, want, 1e-11 * got["top"][0] * got["top"][0], "decay_" in p.source())
        if what and (got["close"][0] or p.rounds):
            p.corner, what = True, None
    except Exception as e:
        return f"PyTorch: {type(e).__name__}: {e}"
    p.close = math.isfinite(want["loss"][0]) and got["top"][0] < 1e3
    return what


def differs(got, want, bound, decays):
    """The first number that differs. Without a finite loss nothing trains, so its gradients do not
    count. If PyTorch has one that is not finite, only those that are finite on both sides count:
    frugl has 0 for the slope of `abs` at 0 even times infinity. With `decays` it is always so: their
    rules run over the whole row, so that a NaN also reaches steps that PyTorch leaves out."""
    finite = not decays and all(map(math.isfinite, sum(want.values(), [])))

    def near(a, b):
        if math.isfinite(a) and math.isfinite(b):
            return abs(a - b) <= bound
        return not finite and (n != "loss" or not (math.isfinite(a) or math.isfinite(b)))

    for n, w in want.items():
        for i, (a, b) in enumerate(zip(got[n], w, strict=True)):
            if not near(a, b):
                return f"value: {n}[{i}] is {a!r}, in PyTorch {b!r}"
        if not math.isfinite(want["loss"][0]):
            return None
        if n == "loss":
            continue
        for i, (a, b) in enumerate(zip(got["step " + n], got[n], strict=True)):
            if not near(a, b):
                return f"step: {n}[{i}] is {a!r} in the training step and {b!r} in the gradient"
    return None


def check(programs):
    values = [p.values() for p in programs]
    text = "".join(p.source() + "\0" + "".join(
        f"{n} {' '.join(map(repr, v))}\n" for n, v in vs.items()) + "\x01" for p, vs in zip(programs, values))
    out = subprocess.run([HARNESS], input=text, stdout=subprocess.PIPE, text=True, check=True).stdout
    return [compare(*case) for case in zip(programs, out.split("\x01")[:-1], values, strict=True)]


def shrink(p, what):
    kind = what.split(":")[0]
    while smaller := list(p.cut()):
        found = [(q, w) for q, w in zip(smaller, check(smaller)) if w and w.split(":")[0] == kind]
        if not found:
            break
        p, what = found[0]
    return p, what


parser = argparse.ArgumentParser()
parser.add_argument("--seconds", type=float, default=600, help="how long to search (default: 600)")
parser.add_argument("--seed", type=int, default=0, help="the first program (default: 0)")
parser.add_argument("--count", type=int, default=sys.maxsize, help="how many programs at most")
args = parser.parse_args()
torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
TARGET = ROOT / "target"
subprocess.run(["cargo", "build", "--release", "-q", "-p", "frugl-autodiff", "--example", "torch_search",
                "--target-dir", TARGET], cwd=ROOT, check=True)
HARNESS = TARGET / "release/examples/torch_search"
end, start, seed, stop = time.time() + args.seconds, args.seed, args.seed, args.seed + args.count
close = failed = corners = 0
while seed < stop and time.time() < end and failed < 10:
    batch = [Program(s).finish() for s in range(seed, min(stop, seed + BATCH))]
    if args.count == 1:
        print(batch[0].source())
    for p, what in zip(batch, check(batch)):
        if what:
            failed += 1
            small, what = shrink(p, what)
            print(f"seed {p.seed}: {what}\n{small.source()}", flush=True)
            print({n: v for n, v in small.values().items() if n in small.params}, "\n", flush=True)
        else:
            close += p.close
            corners += p.corner
    seed += len(batch)
print(f"{seed - start} programs, {failed} differ. {close} compare to 1e-5 or better, "
      f"{corners} meet a corner after rounding.")
sys.exit(failed > 0)
