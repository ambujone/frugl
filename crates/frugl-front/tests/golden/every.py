"""The model of every.frugl, written by `frugl export --torch`.

    from safetensors.torch import load_file

    model = Odd()
    model.load_state_dict(load_file("model.safetensors"))
    logits = model(idx)
    loss = model.loss_(idx, tgt, mask)
"""

# What the examples do not use: every builtin in all its forms, names that
# Python keeps for itself, names that a loop hides, numbers where a function
# takes a tensor and sizes that change with the batch. The tests of
# `frugl export --torch` read it.

import math

import torch
from torch import nn

V = 32
C = 8
T = 12
torch_ = 2
lambda_ = 0.5
HALF = torch_ ** -1
S = max(3, torch_) + min(1, 2)
EMPTY = 1
LAST = -1
maximum_ = 1.0
CUT = int(torch.tensor(3.9, device="cpu").nan_to_num(0.0).double().clamp(-(2**31), 2**31 - 1))
BIG = 16777217


def sqrt(x):
    """The square root, with the slope 0 at 0, where that of `torch.sqrt` has no end."""
    zero = x == 0
    return torch.where(zero, 0.0 * x, torch.where(zero, 1.0, x).sqrt())


def as_int(x):
    """`x` without its fraction. NaN gives 0 and what is too large for an i32 its largest."""
    x = x.float()
    whole = x.nan_to_num(0.0).clamp(-(2**31), 2**31 - 128).int()
    return torch.where(x >= 2**31, 2**31 - 1, whole)


def maximum(x, y):
    """The larger one, or the one that is not NaN. Equal ones share the gradient."""
    x, y = torch.as_tensor(x), torch.as_tensor(y)
    return torch.fmax(x, y) / 2 + torch.fmax(y, x) / 2


def minimum(x, y):
    """The smaller one, or the one that is not NaN. Equal ones share the gradient."""
    x, y = torch.as_tensor(x), torch.as_tensor(y)
    return torch.fmin(x, y) / 2 + torch.fmin(y, x) / 2


def amax(x, axis=None, keepdim=False):
    """The largest value along `axis`, or of all. It leaves out NaN."""
    axes = tuple(range(x.ndim)) if axis is None else axis
    return torch.where(x.isnan(), -math.inf, x).amax(axes, keepdim=keepdim)


def amin(x, axis=None, keepdim=False):
    """The smallest value along `axis`, or of all. It leaves out NaN."""
    axes = tuple(range(x.ndim)) if axis is None else axis
    return torch.where(x.isnan(), math.inf, x).amin(axes, keepdim=keepdim)


def topk(x, k, axis=-1):
    """The `k` largest values of the last axis and their places. Of equal ones the first is first."""
    values, places = x.sort(dim=axis, descending=True, stable=True)
    return values[..., :k], places[..., :k].int()


def causal_mask(x, window=None):
    """Hides the later places, and with `window` those `window` or more places back."""
    seen = torch.ones(x.shape[-2:], dtype=torch.bool, device=x.device).tril()
    if window is not None:
        seen = seen.triu(1 - window)
    return x.masked_fill(~seen, float("-inf"))


def cross_entropy(logits, targets, classes=None):
    """The loss of each target. With `classes` only the first `classes` logits count."""
    logits = logits[..., :classes]
    losses = nn.functional.cross_entropy(
        logits.reshape(-1, logits.shape[-1]), targets.reshape(-1).long(), reduction="none"
    )
    return losses.view(targets.shape)


def shift(x, n, axis):
    """Moves `x` by `n` places along `axis` and fills the first ones with 0."""
    size = x.shape[axis]
    n = min(n, size)
    empty = torch.zeros_like(x.narrow(axis, 0, n))
    return torch.cat((empty, x.narrow(axis, 0, size - n)), axis)


def decay_mul(a, b, x, g):
    """`a[t] @ s` for each step t, where s decays by exp(g[t]) and then gains b[t] * x[t]."""
    batch = torch.broadcast_shapes(a.shape[:-2], b.shape[:-2], x.shape[:-2], g.shape[:-1])
    s = x.new_zeros(*batch, a.shape[-1], x.shape[-1])
    out = []
    for t in range(x.shape[-2]):
        s = torch.exp(g[..., t, None, None]) * s + b[..., t, :, None] * x[..., t, None, :]
        out.append(a[..., t, None, :] @ s)
    return torch.cat(out, -2)


def decay_solve(a, b, x, g):
    """e[t] = x[t] - a[t] @ s for each step t, where s decays by exp(g[t]) and gains b[t] * e[t]."""
    batch = torch.broadcast_shapes(a.shape[:-2], b.shape[:-2], x.shape[:-2], g.shape[:-1])
    s = x.new_zeros(*batch, a.shape[-1], x.shape[-1])
    out = []
    for t in range(x.shape[-2]):
        s = torch.exp(g[..., t, None, None]) * s
        e = x[..., t, None, :] - a[..., t, None, :] @ s
        s = s + b[..., t, :, None] * e
        out.append(e)
    return torch.cat(out, -2)


def double(n):
    # n: int
    return n * 2


def count(n, device):
    # n: int -> f32[n]
    return (
        torch.arange(n, device=device).float()
        + torch.arange(double(n), device=device).float()[:n]
    )


def places(n, device):
    # n: int -> f32[n]
    return count(n, device) / n


def power(x, s, k):
    # x: f32[..N], s: f32, k: i32 -> f32[..N]
    return x * torch.exp(s) + k.float()


def one():
    # -> f32
    return torch.tensor(1.0)


def since(B, T, device):
    # B: int, T: int -> f32[T, 1]
    BT = B * T
    return torch.arange(T, device=device).float().reshape(T, 1) / BT


def later(B, T, device):
    # B: int, T: int -> f32[T, 1]
    return since(B, T, device) * 0.1


def hides(lambda__, BT):
    # lambda__: f32[C], BT: f32 -> f32[C]
    return lambda__ * lambda_ + BT * maximum_


# `T` is the rows of `x` here and `BT` still what the constants give.
def scaled(x, B, T_):
    # x: f32[T, C], B: int, T_: int -> f32[T, C]
    T = x.shape[0]
    BT = B * T_
    return x / BT + T


def spread(x, T, V, B, T_):
    # x: f32[C], T: int, V: int, B: int, T_: int -> f32[C]
    BT = B * T_
    return x / BT + T * V


def even(l):
    # l: int
    return l % 2 == 0


# What each turn builds is known before training.
def picked(x, l):
    # x: f32[B, T, C], l: int -> f32[B, T, C]
    y = x  # [B, T, C]
    k = l // 2 + -7 // 2 + math.floor(C / 3.0) + math.floor(2.5) + -7 % 4
    # One of four.
    # 0 and 2
    if even(l) and not (l == 4 or l < 0):
        x_ = x * k  # [B, T, C]
        y = y + x_  # [B, T, C]
    elif l == 1:
        x_ = torch.tanh(x)  # [B, T, C]
        y = y - x_  # [B, T, C]
    elif l > 100 or False:
        raise NotImplementedError("frugl never runs the block at line 63 of the program")
    else:
        # 3 and 4
        y = y * (0.5 + l)  # [B, T, C]
    if l > 0 and 4 % l == 0:
        if l == 4:
            y = y + 1.0  # [B, T, C]
    if True:
        pass
    else:
        raise NotImplementedError("frugl never runs the block at line 70 of the program")
    return y


# A number becomes what a tensor of the dtype holds.
def turned(x, l):
    # x: f32[B, T, C], l: int -> f32[B, T, C]
    part = (
        int(torch.tensor(l * 0.7, device="cpu").nan_to_num(0.0).double().clamp(-(2**31), 2**31 - 1))
        + int(torch.tensor(300.5, device="cpu").nan_to_num(0.0).double().clamp(-128, 127))
        + min(max(l * 100, -128), 127)
        + min(max(BIG, -(2**31)), 2**31 - 1)
        - int(
            torch.tensor(
                3000000000.0,
                device="cpu",
            ).nan_to_num(0.0).double().clamp(-(2**31), 2**31 - 1)
        )
    )
    near = (
        torch.tensor(0.1, device="cpu").bfloat16().item()
        + torch.tensor(0.1, device="cpu").half().item() * 3
        + torch.tensor(0.1, device="cpu").float().item() * 7
        + torch.tensor(BIG, device="cpu").float().item() * 1e-7
    )
    bool_ = l
    half = (
        float(l) / 2
        + int(l > 1)
        + torch.tensor(bool(bool_), device="cpu").float().item()
        + int(torch.tensor(-2.5, device="cpu").nan_to_num(0.0).double().clamp(-128, 127))
    )
    y = x * near  # [B, T, C]
    if torch.tensor(0.3, device="cpu").bool().item():
        y = y + half + part * 1e-8 + CUT  # [B, T, C]
    return y


def sized(x):
    # x: f32[N, C] -> f32[N, C]
    N = x.shape[0]
    y = x
    if N > 3:
        y = y * 2.0
    else:
        y = y + N
    return y


def noisy(x, training):
    # x: f32[..N] -> f32[..N]
    return nn.functional.dropout(x, 0.5, training)


def noisier(x, training):
    # x: f32[..N] -> f32[..N]
    return noisy(x, training) - x


def held(x):
    # x: f32[..N] -> f32[..N]
    return x.detach()


def noise(device):
    # -> f32[2, 3]
    return torch.rand(2, 3, device=device) + torch.randn(2, 3, device=device)


def extremes(x):
    # x: f32[B, T, C] -> f32[B, T, C]
    B, T = x.shape[:2]
    a = maximum(x, 0.25) + minimum(0.5, x) + maximum(x, -x) + maximum(1.0, x)  # [B, T, C]
    b = amax(x, 1, keepdim=True) + amin(x, -1, keepdim=True) + amax(x) + amin(x, keepdim=True)
    c = x.sum(1, keepdim=True) - x.sum(0) + x.mean(
        tuple(range(x.ndim)),
        keepdim=True,
    ) - x.sum() / (B * T)
    return (
        a
        - b * 0.1
        + c * 0.01
        + torch.abs(x)
        + sqrt(torch.abs(x) + 1.0)
        + 1.0 / (2.0 + torch.abs(x))
        + torch.rsqrt(1.0 + x ** 2)
        + sqrt(x - x)
    )


def chosen(x, idx):
    # x: f32[B, T, C], idx: i32[B, T] -> f32[B, T, C]
    B, T = x.shape[:2]
    odd = torch.where(idx == 3, 1.0, 0.0).reshape(B, T, 1)  # [B, T, 1]
    small = torch.where(idx < 5, idx, int(5.0))  # [B, T]
    global_ = small.float() * (1.0 / 4.0)  # [B, T]
    z = torch.where(x > 0.0, x, 1) + torch.where(x != x, HALF, torch.where(x <= 0.5, x, 0.0))
    whole = (x * 200.0).clamp(-128, 127).char().float()  # [B, T, C]
    nan = torch.log(-1.0 - 0.0 * x)  # max and min leave it out
    kept = (
        maximum(nan, x)
        + minimum(x, nan)
        + amax(torch.cat((nan, x), 1)) * 0.1
        + amin(torch.cat((x, nan), 1), 1, keepdim=True)
    )
    return (
        whole * 0.001
        + kept
        + z
        + odd
        + global_.reshape(B, T, 1)
        + x.bfloat16().float()
        + (x * 2).float()
        + as_int(nan).float()
        + as_int(x * 1000000000000.0).float() * 1e-9
        + (x.half() * 2.0).float()
    )


class Odd(nn.Module):
    def __init__(self):
        super().__init__()
        self.wte = nn.Parameter(torch.randn(V, C) * 1.0)
        self.w = nn.Parameter(torch.randn(2, C, C) * 0.3)
        self.half_ = nn.Parameter(torch.full((C,), 0.5))
        self.loss = nn.Parameter(torch.randn(1, C) * 1.0)
        self.in_ = nn.Parameter(torch.randn(C) * 0.5)
        self.class_ = nn.Parameter(torch.randn(C) * 0.5)
        self.filter = nn.Parameter(torch.randn(2, 1, 3, 3) * 0.5)
        self.scale = nn.Parameter(torch.full((), float(math.log(10.0))))
        self.p1 = nn.Parameter(torch.full((C,), float(-3)))
        self.wpe = nn.Parameter(torch.randn(T, C) * 0.1)
        self.mix = nn.Parameter(torch.randn(2, T, T) * 0.1)
        self.cold = nn.Parameter(torch.randn(C) * 0.1, requires_grad=False)
        # The last line of the model.

    def apply_(self, x):
        # x: f32[B, T, C] -> f32[B, T, C]
        B, T = x.shape[:2]
        BT = B * T
        ROWS = BT // T
        flat = (x + self.wpe[:T]).reshape(BT, C) * self.p1 + self.cold  # [BT, C]
        return flat.reshape(ROWS, T, C) + (
            self.mix[1, :T, :T] + self.mix[0, :T, 0:T] + self.mix[:, :T, :T][1, -1:]
        ) @ x * 0.1

    def placed(self, x, B, T_):
        # x: f32[T, C], B: int, T_: int -> f32[T, C]
        BT = B * T_
        ROWS = BT // T_
        return x + self.wpe[:T_][LAST] + self.wpe[:T_].sum() / ROWS

    def never(self, x):
        # x: f32[B, T, C] -> f32[B, T, C]
        for l in range(1, EMPTY):
            raise NotImplementedError("frugl never runs the block at line 43 of the program")
        for l in range(0):
            # An empty loop.
            pass
        return x

    def block(self, l, x):
        # l: int, x: f32[B, T, C] -> f32[B, T, C]
        half = x @ self.w[l].mT  # [B, T, C]
        return torch.tanh(half) * self.half_ + (x * 0.5) @ self.w[l]

    def moved(self, x):
        # x: f32[B, T, C] -> f32[B, T, C]
        B, T = x.shape[:2]
        y = (
            torch.cat((x[:, 1:], x[:, -1:]), 1)
            + shift(x, 2, 1)
            + shift(x, 0, axis=-1)
            + shift(x, 50, axis=1)
        )
        p = torch.softmax(causal_mask(x @ x.mT / math.sqrt(C), window=3), -1)  # [B, T, T]
        g = -torch.abs(x[:, :, 0]) * 0.1  # [B, T]
        r = decay_mul(x, y, x[0:1], g) + decay_solve(x * 0.1, y * 0.1, x, g[1])
        i = nn.functional.conv2d(x.reshape(B, 1, T, C), self.filter, stride=1, padding=1)
        return (
            p @ y
            + r * 0.1
            + i[:, 0]
            + i.permute(1, 0, 2, 3)[-1]
            + torch.sin(x) * torch.cos(math.pi * x)
            + torch.log(1.0 + x * x)
            + torch.stack((x, y), 0)[0] * 0.0
        )

    # Equal values are picked in the order of their places.
    def largest(self, x):
        # x: f32[B, T, C] -> f32[B, T, C]
        B, T = x.shape[:2]
        steps = torch.where(x > 0.0, 1.0, 0.0) + torch.zeros(T, 1, device=x.device)  # [B, T, C]
        near = topk(x, torch_)[0] @ self.filter[:, 0, 0, :1] * torch.ones(1, T, C, device=x.device)
        far = (
            self.wte[topk(steps, 2 + 1, axis=-1)[1]] * topk(x, 3, -1)[0].reshape(B, T, 3, 1)
        ).sum(2)
        return near + far + torch.where(
            x >= amin(topk(x, 4)[0], -1, keepdim=True),
            x,
            torch.zeros(B, 1, C, device=x.device),
        )

    def forward(self, idx):
        # idx: i32[B, T] -> f32[B, T, V]
        B, T = idx.shape
        x = self.wte[idx] * lambda_ + self.loss + self.in_ * self.class_  # [B, T, C]
        x = (
            x
            + scaled(self.half_ + self.w[0, :5], B, T)[0]
            + spread(self.half_, 2, 3, B, T)
            + self.placed(self.w[1, 1:4], B, T)[1] * 0.1
        )
        total = 0.0
        other = x  # [B, T, C]
        h = x  # read again after the loop
        for l in range(2):
            h_ = self.block(l, x)  # [B, T, C]
            h_ = h_ + turned(x, l * 2 + 1) * 0.01  # [B, T, C]
            h_ = h_ + power(h_, torch.tensor(HALF), torch.tensor(l)) * 0.01  # [B, T, C]
            # A comment in the loop.
            for x_ in range(l, double(2)):
                h_2 = h_ * x_  # [B, T, C]
                other = other + h_2 * 0.01  # [B, T, C]
            x = x + h_ * self.scale  # [B, T, C]
            total = total + l / 2.0
        other = torch.full_like(other, 0.5)
        norm_ = 0.0
        for l in range(5):
            y = picked(x, l) * 0.01  # [B, T, C]
            norm_ = norm_ + (y * y).mean()
            x = x + y  # [B, T, C]
        x = x + sized(self.half_ + self.w[0, :5])[0] + sized(self.w[1, 1:4])[0] + norm_  # [B, T, C]
        s = torch.tensor(2.0)
        x = (
            x
            + noisier(h, self.training) * 0.0
            + held(h) * 0.0
            + noise(idx.device).sum() * 0.0
            + torch.exp(s) * one()
            + places(C, idx.device)
            + total
            + other
            - S
        )
        x = x + hides(self.half_, torch.tensor(0.5)) + later(B, T, idx.device)  # [B, T, C]
        range_ = (
            self.never(self.apply_(x)) * 0.1
            + extremes(x * 0.1)
            + chosen(x * 0.1, idx)
            + self.moved(x * 0.1)
            + self.largest(x) * 0.1
        )
        return (range_ + h) @ self.wte.mT

    # The mean over what counts.
    def loss_(self, idx, tgt, mask):
        # idx: i32[B, T], tgt: i32[B, T], mask: f32[B, T]
        B, T = idx.shape[:2]
        BT = B * T
        return (cross_entropy(self(idx), tgt, classes=V - 2) * mask).sum() / BT
