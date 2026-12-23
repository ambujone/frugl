"""Prints the losses that tests/wine.rs compares frugl with.

    python3 crates/frugl-train/tests/wine_reference.py

It trains the model of examples/wine/reference.py in float64 at a small size
on one fixed batch. Paste the output over the constant in tests/wine.rs. The
numbers there are from PyTorch 2.16.0.
"""

import pathlib
import sys

import torch

sys.path.insert(0, str(pathlib.Path(__file__).parents[3] / "examples" / "wine"))
from reference import MLP, adamw, step

F, B, STEPS = 12, 4, 8

torch.set_default_dtype(torch.float64)
model = MLP(f=F, h=5)
with torch.no_grad():
    for k, p in enumerate(model.parameters()):
        v = [((i * i * 7 + i * 37 + k * 11) % 101 - 50) / 256.0 for i in range(p.numel())]
        p.copy_(torch.tensor(v).reshape(p.shape))
x = torch.tensor([((i * i * 5 + i * 7 + 3) % 23 - 11) / 8 for i in range(B * F)]).reshape(B, F)
y = torch.tensor([3.0, 5.0, 6.0, 8.0])
opt = adamw(model)
print(f"const LOSSES: [f64; {STEPS}] = [")
for i in range(STEPS):
    print(f"    {step(model, opt, x, y)!r},")
print("];")
