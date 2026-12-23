"""Prints the losses that tests/autoresearch.rs compares frugl with.

It runs the model code of autoresearch's train.py in float64, with the
changes below, from the same weights on one fixed batch. It trains it with
the optimizers of examples/autoresearch and not with the MuonAdamW of
train.py. Get autoresearch first:

    git clone https://github.com/karpathy/autoresearch
    python crates/frugl-train/tests/autoresearch_reference.py autoresearch/train.py

Paste the output over the constant in tests/autoresearch.rs. The numbers there
are from autoresearch 228791f and PyTorch 2.16.0.

train.py needs a GPU and the FA3 kernel when it is imported, so this script
takes the source of its model alone and gives it an attention with the same
causal window. The model casts its logits to f32, which would round them
here, so that line is left out.
"""

import math
import sys
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

V, C, L, H, B, T, STEPS = 32, 32, 6, 2, 2, 8, 12

source = open(sys.argv[1]).read()
start = source.index("@dataclass\nclass GPTConfig")
end = source.index("# Optimizer (MuonAdamW")
model_source = source[start:end]
cast = "        logits = logits.float()\n"
assert model_source.count(cast) == 1
model_source = model_source.replace(cast, "")


class FlashAttention:
    """flash_attn_func of FA3 on tensors [B, T, heads, head_dim]: query i sees
    the keys from i - left to i."""

    @staticmethod
    def flash_attn_func(q, k, v, causal, window_size):
        assert causal and window_size[1] == 0
        left = window_size[0]
        n = q.size(1)
        i = torch.arange(n).view(n, 1)
        j = torch.arange(n).view(1, n)
        seen = (j <= i) & (i - j <= left)
        q, k, v = (x.transpose(1, 2) for x in (q, k, v))
        scores = q @ k.transpose(-1, -2) / math.sqrt(q.size(-1))
        scores = scores.masked_fill(~seen, float("-inf"))
        return (scores.softmax(-1) @ v).transpose(1, 2)


names = {"torch": torch, "nn": nn, "F": F, "math": math, "dataclass": dataclass, "fa3": FlashAttention}
exec(model_source, names)
GPT, GPTConfig = names["GPT"], names["GPTConfig"]

torch.set_default_dtype(torch.float64)
model = GPT(GPTConfig(sequence_len=T, vocab_size=V, n_layer=L, n_head=H, n_kv_head=H, n_embd=C, window_pattern="SSSL"))
h = model.transformer.h
ve_layers = [i for i in range(L) if str(i) in model.value_embeds]
# In the order of the params of autoresearch.frugl. A param of all layers is
# one param there. Its x0 is x0_lambdas - 0.1.
params = [
    [model.transformer.wte.weight],
    [model.lm_head.weight],
    [model.resid_lambdas],
    [model.x0_lambdas],
    [model.value_embeds[str(i)].weight for i in ve_layers],
    [h[i].attn.ve_gate.weight for i in ve_layers],
    [b.attn.c_q.weight for b in h],
    [b.attn.c_k.weight for b in h],
    [b.attn.c_v.weight for b in h],
    [b.attn.c_proj.weight for b in h],
    [b.mlp.c_fc.weight for b in h],
    [b.mlp.c_proj.weight for b in h],
]
assert sum(len(p) for p in params) == len(list(model.parameters()))
with torch.no_grad():
    for k, layers in enumerate(params):
        i = 0
        for p in layers:
            n = p.numel()
            v = [((j * 37 + k * 11) % 101 - 50) / 256.0 for j in range(i, i + n)]
            p.copy_(torch.tensor(v).reshape(p.shape))
            i += n
    model.x0_lambdas += 0.1

# The groups of the optimizer clause: lr, b1 and the params.
adam = [
    (0.004 * math.sqrt(768.0 / C), 0.8, [model.lm_head.weight]),
    (0.6 * math.sqrt(768.0 / C), 0.8, params[0] + params[4]),
    (0.005, 0.8, [model.resid_lambdas]),
    (0.5, 0.96, [model.x0_lambdas]),
]
muon = [p for layers in [params[5]] + params[6:] for p in layers]
state = {p: [torch.zeros_like(p), torch.zeros_like(p)] for p in model.parameters()}


def rate(t):
    return min(1.0, 2.0 * (1.0 - (t - 1.0) / STEPS))


idx = torch.tensor([(i * 7 + 3) % V for i in range(B * T)]).reshape(B, T)
tgt = torch.tensor([(i * 5 + 1) % V for i in range(B * T)]).reshape(B, T)
losses = []
for step in range(1, STEPS + 1):
    t = float(step)
    model.zero_grad()
    loss = model(idx, tgt)
    loss.backward()
    with torch.no_grad():
        b2, eps = 0.95, 1e-10
        for lr, b1, group in adam:
            for p in group:
                m, v = state[p]
                m.copy_(b1 * m + (1.0 - b1) * p.grad)
                v.copy_(b2 * v + (1.0 - b2) * p.grad * p.grad)
                mh = m / (1.0 - b1**t)
                vh = v / (1.0 - b2**t)
                p.copy_(p - rate(t) * lr * mh / (vh.sqrt() + eps))
        lr, mu = 0.04, 0.95
        for p in muon:
            m = state[p][0]
            m.copy_(mu * m + (1.0 - mu) * p.grad)
            u = (1.0 - mu) * p.grad + mu * m
            x = u / ((u * u).sum().sqrt() + 1e-7)
            for _ in range(5):
                a = x @ x.T
                x = 3.4445 * x + (-4.7750 * a + 2.0315 * (a @ a)) @ x
            rows, cols = p.shape
            p.copy_(p - rate(t) * lr * math.sqrt(max(1.0, 1.0 * rows / cols)) * x)
    losses.append(loss.item())
print(f"const LOSSES: [f64; {STEPS}] = [")
for x in losses:
    print(f"    {x!r},")
print("];")
