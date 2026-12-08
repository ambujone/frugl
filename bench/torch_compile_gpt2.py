"""Times a GPT-2 124M training step at batch 4x64, fp32, AdamW, with the
model, data and settings of bench/torch_gpt.py --config gpt2-4x64, in eager
mode or under torch.compile. Every step is timed alone with a device sync,
and the median of the steps after the warmup is reported. The first step's
time under torch.compile includes compiling."""

import argparse
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
import torch.nn.functional as F
from torch_gpt import CONFIGS, GPT, Rng, batch, DATA

ap = argparse.ArgumentParser()
ap.add_argument("--mode", default="eager")  # eager, default, max-autotune-no-cudagraphs
ap.add_argument("--fused", action="store_true", help="fused AdamW")
ap.add_argument("--steps", type=int, default=12)
ap.add_argument("--warmup", type=int, default=2)
args = ap.parse_args()

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
cfg = CONFIGS["gpt2-4x64"]
seed = 0
torch.manual_seed(seed)
V, B, T = cfg["V"], cfg["B"], cfg["T"]
texts = [open(os.path.join(DATA, f), encoding="utf-8").read() for f in ("rhymes.txt", "rhymes_val.txt")]
chars = sorted(set("".join(texts)))
train = [chars.index(c) for c in texts[0]]

model = GPT(V, cfg["Vp"], cfg["maxT"], cfg["C"], cfg["L"], cfg["NH"]).to("cuda")
opt = torch.optim.AdamW(
    model.parameters(), lr=cfg["lr"], betas=(0.9, 0.999), eps=1e-8, weight_decay=cfg["wd"], fused=args.fused or None
)
fwd = model if args.mode == "eager" else torch.compile(model, mode=None if args.mode == "default" else args.mode)


def loss_of(idx, tgt):
    return F.cross_entropy(fwd(idx).reshape(-1, V), tgt.reshape(-1))


rng = Rng(seed ^ 0x6A09E667F3BCC908)
times, losses = [], []
for k in range(1, args.steps + 1):
    idx, tgt = batch(train, T, [rng.below(len(train) - T) for _ in range(B)], "cuda")
    torch.cuda.synchronize()
    start = time.perf_counter()
    loss = loss_of(idx, tgt)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
    torch.cuda.synchronize()
    times.append(time.perf_counter() - start)
    losses.append(loss.item())

timed = [1000 * t for t in times[args.warmup :]]
name = f"torch {args.mode}{' fused-adamw' if args.fused else ''}"
print(f"{name}: steps {args.steps}, warmup {args.warmup}, torch {torch.__version__}, cuda {torch.version.cuda}")
print(f"{name}: step ms " + " ".join(f"{1000 * t:.1f}" for t in times))
print(f"{name}: losses " + " ".join(f"{l:.6f}" for l in losses))
print(
    f"RESULT {name}: median {statistics.median(timed):.3f} ms/step, mean {statistics.mean(timed):.3f}, "
    f"min {min(timed):.3f}, max {max(timed):.3f} over {len(timed)} steps; "
    f"first step {1000 * times[0]:.1f} ms, warmup total {1000 * sum(times[: args.warmup]):.1f} ms"
)
