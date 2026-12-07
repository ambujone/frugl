"""Prints the PyTorch numbers that tests/groups.rs compares frugl with.

The model is the one in tests/clip.rs: an embedding, one tanh layer and a
tied head, with the same fixed weights and tokens. It trains 3 AdamW steps
on the first batch in float64, with lr 0.01 and weight decay 0.5, in three
param groups as the test's optimizer clause gives them:

    optimizer AdamW(lr = 0.01, wd = 0.5) with wd = 0 for b with lr = 0.02 for wte;

    python crates/frugl-train/tests/groups_reference.py

Paste the output over the constants in tests/groups.rs.
"""

import torch
import torch.nn.functional as F

V, VP, C = 8, 160, 32
SHAPES = [("wte", (VP, C)), ("w", (C, C)), ("b", (C,))]
IDX = [[0, 3, 5], [7, 2, 2]]
TGT = [[3, 5, 1], [2, 2, 6]]


def weights():
    out = []
    for k, (_, shape) in enumerate(SHAPES):
        n = 1
        for d in shape:
            n *= d
        v = [((i * 37 + k * 11) % 101 - 50) / 256.0 for i in range(n)]
        out.append(torch.tensor(v, dtype=torch.float64).reshape(shape).requires_grad_())
    return out


def loss(params):
    wte, w, b = params
    h = torch.tanh(wte[torch.tensor(IDX)] @ w.T + b)
    logits = (h @ wte.T)[..., :V]
    return F.cross_entropy(logits.reshape(-1, V), torch.tensor(TGT).reshape(-1))


def probes(p):
    v = p.detach().reshape(-1).tolist()
    # Only the first V rows of wte get a gradient, so probe those.
    n = min(len(v), V * C)
    at = [0, 1, n // 3, n // 2, n - 2, n - 1]
    check = sum(x * ((i * 13) % 7 - 3) for i, x in enumerate(v))
    return [v[i] for i in at] + [check]


params = weights()
wte, w, b = params
groups = [{"params": [w]}, {"params": [b], "weight_decay": 0.0}, {"params": [wte], "lr": 0.02}]
opt = torch.optim.AdamW(groups, lr=0.01, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.5)
for _ in range(3):
    opt.zero_grad()
    loss(params).backward()
    opt.step()
print("const GROUPED: [[f64; 7]; 3] = [")
for p in params:
    print("    [" + ", ".join(repr(x) for x in probes(p)) + "],")
print("];")
