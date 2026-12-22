"""Prints the losses that tests/nanogpt.rs compares frugl with.

It trains nanoGPT's own GPT in float64 at a small size on one fixed batch,
with the optimizer groups of its model.py and the clipping and the learning
rate schedule of its train.py. Get nanoGPT first:

    git clone https://github.com/karpathy/nanoGPT
    python crates/frugl-train/tests/nanogpt_reference.py nanoGPT

Paste the output over the constant in tests/nanogpt.rs. The numbers there are
from nanoGPT 3adf61e and PyTorch 2.16.0.
"""

import math
import sys

import torch

sys.path.insert(0, sys.argv[1])
from model import GPT, GPTConfig

V, C, L, HEADS, B, T, STEPS, WARMUP = 65, 16, 2, 2, 2, 8, 12, 3
LR, MIN_LR = 1e-2, 1e-4
# Below the norm of the gradients here, so that every step clips.
CLIP = 0.1

torch.set_default_dtype(torch.float64)
model = GPT(GPTConfig(block_size=T, vocab_size=V, n_layer=L, n_head=HEADS, n_embd=C, dropout=0.0, bias=False))
t = model.transformer
# In the order of the params of nanogpt.frugl. A param of all layers is one
# param there.
params = [
    [t.wte.weight],
    [t.wpe.weight],
    [b.ln_1.weight for b in t.h],
    [b.attn.c_attn.weight for b in t.h],
    [b.attn.c_proj.weight for b in t.h],
    [b.ln_2.weight for b in t.h],
    [b.mlp.c_fc.weight for b in t.h],
    [b.mlp.c_proj.weight for b in t.h],
    [t.ln_f.weight],
]
with torch.no_grad():
    for k, layers in enumerate(params):
        i = 0
        for p in layers:
            n = p.numel()
            v = [((j * 37 + k * 11) % 101 - 50) / 256.0 for j in range(i, i + n)]
            p.copy_(torch.tensor(v).reshape(p.shape))
            i += n

idx = torch.tensor([(i * 7 + 3) % V for i in range(B * T)]).reshape(B, T)
tgt = torch.tensor([(i * 5 + 1) % V for i in range(B * T)]).reshape(B, T)
opt = model.configure_optimizers(0.1, LR, (0.9, 0.99), "cpu")
losses = []
for i in range(STEPS):
    if i < WARMUP:
        rate = LR * (i + 1) / (WARMUP + 1)
    else:
        rate = MIN_LR + 0.5 * (1 + math.cos(math.pi * (i - WARMUP) / (STEPS - WARMUP))) * (LR - MIN_LR)
    for g in opt.param_groups:
        g["lr"] = rate
    opt.zero_grad()
    loss = model(idx, tgt)[1]
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP)
    opt.step()
    losses.append(loss.item())
print(f"const LOSSES: [f64; {STEPS}] = [")
for x in losses:
    print(f"    {x!r},")
print("];")
