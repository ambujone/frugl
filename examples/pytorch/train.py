"""A plain PyTorch script. It trains a small GPT on the manual of Python.

    python train.py                     PyTorch alone
    python train.py --budget 1.3GiB     the same training in this much memory

Only the two lines that name frugl differ. Nothing is downloaded.
"""

import argparse
import resource
import sys
import time
from pydoc_data.topics import topics

import torch
import torch.nn.functional as F
from torch import nn

WIDTH, LAYERS, HEADS, CONTEXT, BATCH = 384, 6, 6, 256, 64


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(WIDTH), nn.LayerNorm(WIDTH)
        self.qkv, self.out = nn.Linear(WIDTH, 3 * WIDTH), nn.Linear(WIDTH, WIDTH)
        self.mlp = nn.Sequential(nn.Linear(WIDTH, 4 * WIDTH), nn.GELU(), nn.Linear(4 * WIDTH, WIDTH))

    def forward(self, x):
        b, t, c = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(b, t, 3, HEADS, c // HEADS).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.out(y.transpose(1, 2).reshape(b, t, c))
        return x + self.mlp(self.norm2(x))


class GPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.token, self.place = nn.Embedding(256, WIDTH), nn.Embedding(CONTEXT, WIDTH)
        self.blocks = nn.Sequential(*[Block() for _ in range(LAYERS)])
        self.norm, self.head = nn.LayerNorm(WIDTH), nn.Linear(WIDTH, 256)

    def forward(self, tokens):
        x = self.token(tokens) + self.place(torch.arange(tokens.shape[1]))
        return self.head(self.norm(self.blocks(x)))


args = argparse.ArgumentParser()
args.add_argument("--budget", help="the memory that the training may take, such as 1.3GiB")
args.add_argument("--steps", type=int, default=10)
args = args.parse_args()

text = "".join(topics.values()).encode()
data = torch.frombuffer(bytearray(text), dtype=torch.uint8).long()
torch.manual_seed(0)
model = GPT()
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
if args.budget:
    import frugl

    model = frugl.compile(model, budget=args.budget)

for step in range(args.steps):
    start = time.time()
    at = torch.randint(len(data) - CONTEXT, (BATCH,))
    x = torch.stack([data[i : i + CONTEXT] for i in at])
    y = torch.stack([data[i + 1 : i + CONTEXT + 1] for i in at])
    loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    print(f"step {step + 1}: loss {loss.item():.4f}, {time.time() - start:.1f} s", flush=True)

peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)
print(f"The whole program took at most {peak / 2**30:.2f} GiB of memory.")
