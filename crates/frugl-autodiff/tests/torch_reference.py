"""Computes the graphs of tests/torch.rs and their derivatives with PyTorch.

Reads the cases that the test writes to stdin: for each one a graph in the
text format of Graph IR and the values of its inputs, of the cotangent `dy`
and of a vector `v.NAME` for each of these. Prints for each case the output
`y`, its vector-Jacobian product with `dy` (`d.NAME`) and the product of the
Hessian of `sum(dy * y)` with the vector (`h.NAME`), all in float64.

The ops are written with PyTorch's own where it has one and as the docs of
`Op` give them otherwise. PyTorch differentiates all of them, twice.
"""

import re
import sys

import torch

NODE = re.compile(r"%(\w+) = (\w+)\((.*)\) : (\w+)\[([\d,]*)\]")
DTYPES = {"f32": torch.float64, "bf16": torch.bfloat16, "f16": torch.float16, "bool": torch.bool}


def ints(s):
    return [int(x) for x in s.strip("[]").split(",") if x]


def scan(a, b, x, g, reverse, solve):
    """`decay_mul`, or `decay_solve` with `solve`, step by step."""
    if reverse:
        a, b, x, g = (t.flip(d) for t, d in [(a, -2), (b, -2), (x, -2), (g, -1)])
    s = torch.zeros(*x.shape[:-2], a.shape[-1], x.shape[-1], dtype=x.dtype)
    out = []
    for t in range(x.shape[-2]):
        if t > 0:
            s = s * g[..., t].exp()[..., None, None]
        at, bt, xt = a[..., t, None, :], b[..., t, :, None], x[..., t, None, :]
        if solve:
            out.append(xt - at @ s)
            s = s + bt @ out[-1]
        else:
            s = s + bt @ xt
            out.append(at @ s)
    out = torch.cat(out, -2)
    return out.flip(-2) if reverse else out


def dropout_mask(n, step, run, seed, p):
    """The elements that frugl keeps: 24 bits of Philox2x32 for each."""
    keep = []
    for i in range(n):
        x0, x1, k = i, step, seed ^ (run * 0x85EBCA6B & 0xFFFFFFFF)
        for _ in range(10):
            m = x0 * 0xD256D193
            x0, x1 = (m >> 32) ^ k ^ x1, m & 0xFFFFFFFF
            k = (k + 0x9E3779B9) & 0xFFFFFFFF
        keep.append(x0 >> 8 >= round(p * 2**24))
    return torch.tensor(keep)


def reduce_max(x, axes, shape):
    rest = [k for k in range(x.dim()) if k not in axes]
    x = x.permute(rest + axes)
    return x.reshape([x.shape[k] for k in range(len(rest))] + [-1]).max(-1).values.reshape(shape)


def node(op, a, at, dtype, shape):
    axis = int(at.get("axis", 0))
    match op:
        case "const":
            return torch.full(shape, float(at["value"]), dtype=DTYPES[dtype])
        case "neg" | "abs" | "exp" | "log" | "sqrt" | "rsqrt" | "tanh" | "sin" | "cos":
            return getattr(torch, op)(*a)
        case "recip":
            return a[0].reciprocal()
        case "add" | "sub" | "mul" | "div" | "pow" | "lt" | "where":
            return getattr(torch, op)(*a)
        case "softmax":
            return a[0].softmax(-1)
        case "max" | "min":
            # The first operand gets the whole gradient of a tie, where
            # PyTorch's own `fmax` and `fmin` give each of them half.
            x, z = a
            first = x >= z if op == "max" else x <= z
            return torch.where(first | z.isnan(), x, z)
        case "cast":
            return a[0].to(DTYPES[dtype])
        case "reshape":
            return a[0].reshape(shape)
        case "permute":
            return a[0].permute(ints(at["perm"]))
        case "broadcast":
            return a[0].broadcast_to(shape)
        case "slice":
            return a[0][tuple(map(slice, ints(at["start"]), ints(at["end"])))]
        case "pad":
            sides = zip(ints(at["start"]), a[0].shape, shape)
            pad = [n for s, d, o in reversed(list(sides)) for n in (s, o - s - d)]
            return torch.nn.functional.pad(a[0], pad)
        case "concat":
            return torch.cat(a, axis)
        case "reduce_sum":
            return a[0].sum(ints(at["axes"])).reshape(shape)
        case "reduce_max":
            return reduce_max(a[0], ints(at["axes"]), shape)
        case "matmul":
            x, y = (t.mT if f in at else t for t, f in zip(a, ("ta", "tb")))
            return x @ y
        case "decay_mul" | "decay_solve":
            return scan(*a, "reverse" in at, op == "decay_solve")
        case "gather":
            return a[0].index_select(axis, a[1].reshape(-1)).reshape(shape)
        case "scatter_add":
            src = a[0].reshape(shape[:axis] + [-1] + shape[axis + 1 :])
            acc = a[2] if len(a) > 2 else torch.zeros(shape, dtype=torch.float64)
            return acc.index_add(axis, a[1].reshape(-1), src)
        case "conv2d":
            return torch.nn.functional.conv2d(*a, stride=int(at["stride"]))
        case "conv2d_input_bwd":
            return torch.nn.grad.conv2d_input(shape, a[1], a[0], stride=int(at["stride"]))
        case "conv2d_weight_bwd":
            return torch.nn.grad.conv2d_weight(a[1], shape, a[0], stride=int(at["stride"]))
        case "softmax_bwd":
            return a[0] * (a[1] - (a[0] * a[1]).sum(-1, keepdim=True))
        case "causal_mask":
            t = shape[-1]
            keep = torch.ones(t, t, dtype=torch.bool).tril().triu(1 - int(at.get("window", t)))
            return a[0].masked_fill(~keep, float(at["fill"]))
        case "softmax_xent" | "softmax_xent_bwd":
            c = int(at["classes"])
            x, t = a[0][..., :c], a[1]
            if op == "softmax_xent":
                loss = torch.nn.functional.cross_entropy
                return loss(x.reshape(-1, c), t.reshape(-1), reduction="none").reshape(shape)
            g = (x.softmax(-1) - torch.nn.functional.one_hot(t, c)) * a[2][..., None]
            return torch.nn.functional.pad(g, (0, shape[-1] - c))
        case "dropout":
            p = float(at["p"])
            keep = dropout_mask(a[0].numel(), int(a[1]), int(a[2]), int(at["seed"]), p)
            return a[0] * keep.reshape(shape) / (1 - p)
    raise ValueError(f"no `{op}` here")


def run(name, graph, given):
    vals, leaves = {}, {}
    for line in graph:
        m = NODE.fullmatch(line)
        if not m:
            continue
        out, op, args, dtype, shape = m.groups()
        shape = ints(shape)
        if op == "input":
            x = torch.tensor(given[args], dtype=torch.float64).reshape(shape)
            leaves[out] = vals[out] = x.long() if dtype == "i32" else x.requires_grad_()
            continue
        parts = re.findall(r"(?:\[[^]]*\]|[^,\[])+", args)
        a = [vals[p.strip()[1:]] for p in parts if p.strip()[0] == "%"]
        at = [p.strip().partition("=") for p in parts if p.strip()[0] != "%"]
        at = {"value": args} if op == "const" else {k: v for k, _, v in at}
        vals[out] = node(op, a, at, dtype, shape)
    y = vals["y"]
    dy = torch.tensor(given["dy"], dtype=torch.float64).reshape(y.shape).requires_grad_()
    leaves = {k: x for k, x in leaves.items() if x.requires_grad} | {"dy": dy}
    xs = list(leaves.values())
    grads = torch.autograd.grad((dy * y).sum(), xs, create_graph=True, materialize_grads=True)
    vs = [torch.tensor(given["v." + k], dtype=torch.float64).reshape(x.shape) for k, x in leaves.items()]
    # A gradient that depends on nothing has no part in the second pass.
    ds, vs = zip(*[(d, v) for d, v in zip(grads, vs) if d.requires_grad])
    hvp = torch.autograd.grad(ds, xs, vs, materialize_grads=True)
    print("case", name)
    show("y", y)
    for k, d in zip(leaves, grads[:-1]):
        show("d." + k, d)
    for k, h in zip(leaves, hvp):
        show("h." + k, h)


def show(name, x):
    print(name, *(f"{v:.11g}" for v in x.reshape(-1).tolist()))


torch.set_num_threads(1)
for text in sys.stdin.read().split("case ")[1:]:
    name, *lines = text.splitlines()
    given = [line.split() for line in lines if line.startswith("set ")]
    run(name, lines, {k: [float(v) for v in vs] for _, k, *vs in given})
