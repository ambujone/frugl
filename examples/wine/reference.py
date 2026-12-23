"""The model of wine.frugl in PyTorch, trained in the same way.

    pip install torch
    python3 examples/wine/reference.py SEED

It reads the files that wine.py writes and prints the mean squared error on
the test wines.
"""

import math
import pathlib
import sys

import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from torch import nn

B, STEPS, LR, WD = 64, 2000, 1e-3, 0.1


class MLP(nn.Module):
    """Its parameters come in the order of the params of wine.frugl."""

    def __init__(self, f=12, h=64):
        super().__init__()
        self.inp, self.mid, self.out = nn.Linear(f, h), nn.Linear(h, h), nn.Linear(h, 1)
        for layer in [self.inp, self.mid]:
            nn.init.normal_(layer.weight, std=math.sqrt(2 / layer.in_features))
            nn.init.zeros_(layer.bias)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x):
        return self.out(F.relu(self.mid(F.relu(self.inp(x))))).squeeze(1)


def adamw(model):
    return torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)


def step(model, opt, x, y):
    """Runs a step and returns the loss before it."""
    loss = F.mse_loss(model(x), y)
    opt.zero_grad()
    loss.backward()
    opt.step()
    return loss.item()


def read(part):
    columns = load_file(pathlib.Path(__file__).with_name(f"{part}.safetensors"))
    return columns["x"].float(), columns["y"].float()


def main(seed):
    torch.manual_seed(seed)
    (x, y), (test_x, test_y) = read("train"), read("test")
    model = MLP()
    opt = adamw(model)
    order = []
    for _ in range(STEPS):
        if len(order) < B:
            order = torch.randperm(len(y))
        rows, order = order[:B], order[B:]
        step(model, opt, x[rows], y[rows])
    with torch.no_grad():
        print(f"seed {seed}: test {F.mse_loss(model(test_x), test_y).item():.4f}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
