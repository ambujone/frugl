"""The model of cifar.frugl in PyTorch, trained in the same way.

    python3 examples/cifar/reference.py SEED

It reads the train.txt and test.txt that cifar.py writes and prints the test
accuracy and the training time.
"""

import math
import pathlib
import sys
import time

import torch
import torch.nn.functional as F
from torch import nn

B, STEPS, WARMUP, LR, WD = 64, 3000, 200, 2e-3, 0.05


class Norm2d(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(c))

    def forward(self, x):
        return x * (x.square().mean(1, keepdim=True) + 1e-5).rsqrt() * self.scale[:, None, None]


class CNN(nn.Module):
    """Its parameters come in the order of the params of cifar.frugl."""

    def __init__(self, s=32, c1=32, c2=32, c3=64, h=128, kinds=10):
        super().__init__()
        self.c1, self.n1 = nn.Conv2d(3, c1, 3, padding=1), Norm2d(c1)
        self.c2, self.n2 = nn.Conv2d(c1, c2, 3, stride=2, padding=1), Norm2d(c2)
        self.c3, self.n3 = nn.Conv2d(c2, c3, 3, stride=2, padding=1), Norm2d(c3)
        self.fc, self.out = nn.Linear(c3 * (s // 4) ** 2, h), nn.Linear(h, kinds)
        for layer in [self.c1, self.c2, self.c3, self.fc]:
            nn.init.normal_(layer.weight, std=math.sqrt(2 / layer.weight[0].numel()))
            nn.init.zeros_(layer.bias)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x):
        x = F.relu(self.n1(self.c1(x)))
        x = F.relu(self.n2(self.c2(x)))
        x = F.relu(self.n3(self.c3(x)))
        return self.out(F.relu(self.fc(x.flatten(1))))


def adamw(model, lr=LR, wd=WD):
    return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)


def step(model, opt, i, x, y, lr=LR, steps=STEPS, warmup=WARMUP):
    """Runs step `i`, counted from 0, and returns the loss before it."""
    for group in opt.param_groups:
        group["lr"] = lr * min((i + 1) / warmup, 1) * (0.5 + 0.5 * math.cos(math.pi * i / steps))
    loss = F.cross_entropy(model(x), y)
    opt.zero_grad()
    loss.backward()
    opt.step()
    return loss.item()


def read(part):
    text = pathlib.Path(__file__).with_name(f"{part}.txt").read_bytes()
    lines = torch.frombuffer(bytearray(text), dtype=torch.uint8).reshape(-1, 3077)
    x = (lines[:, :3072].float() - ord("A")) / 7.5 - 1
    return x.reshape(-1, 3, 32, 32), lines[:, 3075].long() - ord("0")


def main(seed):
    torch.manual_seed(seed)
    (x, y), (test_x, test_y) = read("train"), read("test")
    model = CNN()
    opt = adamw(model)
    start = time.time()
    for i in range(STEPS):
        # Every photo once before any comes again. Photos of the same pass fill
        # its last batch.
        at = i % math.ceil(len(x) / B) * B
        if at == 0:
            order = torch.randperm(len(x))
            order = torch.cat([order, order[:B]])
        rows = order[at : at + B]
        step(model, opt, i, x[rows], y[rows])
    seconds = time.time() - start
    with torch.no_grad():
        given = torch.cat([model(part).argmax(1) for part in test_x.split(500)])
    right = (given == test_y).sum().item()
    print(f"seed {seed}: {right} of {len(test_y)} right, trained in {seconds:.0f} s")


if __name__ == "__main__":
    main(int(sys.argv[1]))
