"""Writes the PyTorch numbers that tests/conv2d.rs compares frugl with.

Each case is a convolution of random size, stride and padding with a bias. The
loss is the sum of the result times `g`. All inputs are small integers, so every
sum is exact and the test asks for the same numbers. A case is a line with
`N C H W O KH KW stride padding` and a line each for x, w, b, g, the result and
the gradients of x, w and b.

    python crates/frugl-autodiff/tests/conv2d_reference.py > crates/frugl-autodiff/tests/conv2d.txt
"""

import torch

torch.manual_seed(0)


def pick(lo, hi):
    return int(torch.randint(lo, hi + 1, ()))


def ints(*shape):
    return torch.randint(-4, 5, shape).double().requires_grad_()


for _ in range(16):
    n, c, o, stride, pad = pick(1, 3), pick(1, 3), pick(1, 3), pick(1, 3), pick(0, 2)
    kh, kw = pick(1, 4), pick(1, 4)
    h, w = pick(max(1, kh - 2 * pad), 7), pick(max(1, kw - 2 * pad), 7)
    x, k, b = ints(n, c, h, w), ints(o, c, kh, kw), ints(o)
    y = torch.nn.functional.conv2d(x, k, b, stride=stride, padding=pad)
    g = ints(*y.shape)
    (y * g).sum().backward()
    print(n, c, h, w, o, kh, kw, stride, pad)
    for t in (x, k, b, g, y, x.grad, k.grad, b.grad):
        print(*(int(v) for v in t.flatten()))
