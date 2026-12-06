"""Prints the PyTorch numbers that tests/clip.rs compares frugl with.

The model is the one in that test: an embedding, one tanh layer and a tied
head, with the same fixed weights and tokens. Each case runs one SGD step
with lr 1 in float64, so the new weights are the old ones minus the
gradient that the optimizer saw. The gradient is clipped with
torch.nn.utils.clip_grad_norm_, and accumulated the usual way: the loss of
each batch is divided by the number of batches before backward().

    python crates/frugl-train/tests/clip_reference.py

Paste the output over the constants in tests/clip.rs.
"""

import torch
import torch.nn.functional as F

V, VP, C, B, T = 8, 160, 32, 2, 3
SHAPES = [("wte", (VP, C)), ("w", (C, C)), ("b", (C,))]
# Two batches of B rows. The cases without accumulation train on the first.
IDX = [[[0, 3, 5], [7, 2, 2]], [[1, 6, 4], [3, 3, 0]]]
TGT = [[[3, 5, 1], [2, 2, 6]], [[6, 4, 7], [3, 0, 5]]]
CASES = [("CLIPPED", 0.05, 1), ("NOT_CLIPPED", 100.0, 1), ("ACCUMULATED", None, 2),
         ("ACCUMULATED_CLIPPED", 0.05, 2)]


def weights():
    out = []
    for k, (_, shape) in enumerate(SHAPES):
        n = 1
        for d in shape:
            n *= d
        v = [((i * 37 + k * 11) % 101 - 50) / 256.0 for i in range(n)]
        out.append(torch.tensor(v, dtype=torch.float64).reshape(shape).requires_grad_())
    return out


def loss(params, idx, tgt):
    wte, w, b = params
    h = torch.tanh(wte[torch.tensor(idx)] @ w.T + b)
    logits = (h @ wte.T)[..., :V]
    return F.cross_entropy(logits.reshape(-1, V), torch.tensor(tgt).reshape(-1))


def probes(p):
    v = p.detach().reshape(-1).tolist()
    # Only the first V rows of wte get a gradient, so probe those.
    n = min(len(v), V * C)
    at = [0, 1, n // 3, n // 2, n - 2, n - 1]
    check = sum(x * ((i * 13) % 7 - 3) for i, x in enumerate(v))
    return [v[i] for i in at] + [check]


for name, max_norm, batches in CASES:
    params = weights()
    opt = torch.optim.SGD(params, lr=1.0)
    for j in range(batches):
        (loss(params, IDX[j], TGT[j]) / batches).backward()
    norm = torch.sqrt(sum((p.grad ** 2).sum() for p in params)).item()
    if max_norm is not None:
        torch.nn.utils.clip_grad_norm_(params, max_norm)
    opt.step()
    print(f"/// The gradient norm before clipping is {norm!r}.")
    print(f"const {name}: [[f64; 7]; 3] = [")
    for p in params:
        print("    [" + ", ".join(repr(x) for x in probes(p)) + "],")
    print("];")
