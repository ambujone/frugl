"""Prints the losses that tests/cifar.rs compares frugl with.

    python3 crates/frugl-train/tests/cifar_reference.py

It trains the model of examples/cifar/reference.py in float64 at a small size
on one fixed batch. Paste the output over the constant in tests/cifar.rs. The
numbers there are from PyTorch 2.15.0.
"""

import pathlib
import sys

import torch

sys.path.insert(0, str(pathlib.Path(__file__).parents[3] / "examples" / "cifar"))
from reference import CNN, adamw, step

S, B, STEPS, WARMUP, LR = 8, 2, 8, 3, 1e-2

torch.set_default_dtype(torch.float64)
model = CNN(s=S, c1=4, c2=5, c3=6, h=7)
with torch.no_grad():
    for k, p in enumerate(model.parameters()):
        v = [((i * i * 7 + i * 37 + k * 11) % 101 - 50) / 256.0 for i in range(p.numel())]
        p.copy_(torch.tensor(v).reshape(p.shape))
x = torch.tensor([(i * i * 5 + i * 7 + 3) % 23 % 16 for i in range(B * 3 * S * S)]).reshape(B, 3, S, S) / 7.5 - 1
opt = adamw(model, lr=LR)
print(f"const LOSSES: [f64; {STEPS}] = [")
for i in range(STEPS):
    print(f"    {step(model, opt, i, x, torch.tensor([6, 3]), LR, STEPS, WARMUP)!r},")
print("];")
