"""The GPT-2 of examples/tiny/tiny.frugl and bench/gpt_3m.frugl in PyTorch,
trained on CPU on the same characters, windows and evaluation batches as
`frugl train`, to compare speed and memory. `--config 124m` is the model of
examples/gpt2-124m/gpt2.frugl from random weights, trained on the same
characters as tokens, and `--device cuda` trains on a GPU.

The model, AdamW settings and data match the .frugl programs. Only the
initial weights differ, since PyTorch draws them with its own generator.
Weight decay applies to every param, as in the .frugl AdamW.

    python bench/torch_gpt.py --config tiny --threads 1
    python bench/torch_gpt.py --config 3m --threads 1

and the same runs with frugl:

    frugl train examples/tiny/tiny.frugl --backend c --warmup 10 --threads 1
    frugl train bench/gpt_3m.frugl --backend c --warmup 10 --threads 1

Timing covers forward, backward and the optimizer step of each step after
the 10 warmup steps, without evaluation. Run it under `/usr/bin/time -l` for
the peak RSS. With --threads 1 also set VECLIB_MAXIMUM_THREADS=1, so that
Accelerate, which PyTorch uses for matrix products on macOS, runs on one
thread too.
"""

import argparse
import math
import os
import time

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "examples", "tiny")

# V, Vp, C, L, NH, B, T, maxT, lr, weight decay and eval batches, as in the
# .frugl programs.
CONFIGS = {
    "tiny": dict(V=30, Vp=32, C=32, L=2, NH=4, B=8, T=16, maxT=16, lr=3e-3, wd=0.1, eval_batches=4, steps=200),
    "3m": dict(V=30, Vp=32, C=256, L=4, NH=4, B=16, T=64, maxT=64, lr=1e-3, wd=0.1, eval_batches=1, steps=200),
    "124m": dict(V=50257, Vp=50304, C=768, L=12, NH=12, B=4, T=64, maxT=1024, lr=1e-4, wd=0.0, eval_batches=5, steps=40),
}


class Rng:
    """SplitMix64, as in frugl-train: picks the training windows."""

    def __init__(self, seed):
        self.s = seed

    def below(self, n):
        self.s = (self.s + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        z = self.s
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
        z ^= z >> 31
        return int((z >> 11) / 2**53 * n)


def batch(tokens, t, starts, device="cpu"):
    idx = torch.tensor([tokens[s : s + t] for s in starts], dtype=torch.long, device=device)
    tgt = torch.tensor([tokens[s + 1 : s + 1 + t] for s in starts], dtype=torch.long, device=device)
    return idx, tgt


class GPT(torch.nn.Module):
    def __init__(self, Vp, C, L, NH, maxT):
        super().__init__()
        self.NH = NH
        p = lambda *shape: torch.nn.Parameter(torch.empty(*shape))
        self.wte, self.wpe = p(Vp, C), p(maxT, C)
        self.ln1_w, self.ln1_b = p(L, C), p(L, C)
        self.qkv_w, self.qkv_b = p(L, 3 * C, C), p(L, 3 * C)
        self.attn_w, self.attn_b = p(L, C, C), p(L, C)
        self.ln2_w, self.ln2_b = p(L, C), p(L, C)
        self.fc_w, self.fc_b = p(L, 4 * C, C), p(L, 4 * C)
        self.proj_w, self.proj_b = p(L, C, 4 * C), p(L, C)
        self.lnf_w, self.lnf_b = p(C), p(C)
        with torch.no_grad():
            for w in (self.wte, self.wpe, self.qkv_w, self.fc_w):
                w.normal_(0, 0.02)
            for w in (self.attn_w, self.proj_w):
                w.normal_(0, 0.02 / math.sqrt(2 * L))
            for w in (self.ln1_w, self.ln2_w, self.lnf_w):
                w.fill_(1)
            for b in (self.ln1_b, self.qkv_b, self.attn_b, self.ln2_b, self.fc_b, self.proj_b, self.lnf_b):
                b.zero_()

    def forward(self, idx):
        B, T = idx.shape
        C = self.wte.shape[1]
        x = self.wte[idx] + self.wpe[:T]
        for l in range(self.qkv_w.shape[0]):
            h = F.layer_norm(x, (C,), self.ln1_w[l], self.ln1_b[l], 1e-5)
            q, k, v = F.linear(h, self.qkv_w[l], self.qkv_b[l]).split(C, dim=2)
            q, k, v = (z.view(B, T, self.NH, C // self.NH).transpose(1, 2) for z in (q, k, v))
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            y = y.transpose(1, 2).reshape(B, T, C)
            x = x + F.linear(y, self.attn_w[l], self.attn_b[l])
            h = F.layer_norm(x, (C,), self.ln2_w[l], self.ln2_b[l], 1e-5)
            h = F.gelu(F.linear(h, self.fc_w[l], self.fc_b[l]), approximate="tanh")
            x = x + F.linear(h, self.proj_w[l], self.proj_b[l])
        return F.layer_norm(x, (C,), self.lnf_w, self.lnf_b, 1e-5) @ self.wte.T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", choices=CONFIGS, default="tiny")
    ap.add_argument("--steps", type=int)
    ap.add_argument("--warmup", type=int, default=10, help="untimed first steps")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, help="torch.set_num_threads")
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--device", default="cpu", help="cpu or cuda")
    args = ap.parse_args()
    cfg = CONFIGS[args.config]
    steps = args.steps or cfg["steps"]
    if args.threads:
        torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)

    texts = [open(os.path.join(DATA, f), encoding="utf-8").read() for f in ("rhymes.txt", "rhymes_val.txt")]
    chars = sorted(set("".join(texts)))
    train, val = ([chars.index(c) for c in s] for s in texts)
    V, B, T = cfg["V"], cfg["B"], cfg["T"]
    assert len(chars) <= V

    dev = args.device
    model = GPT(cfg["Vp"], cfg["C"], cfg["L"], cfg["NH"], cfg["maxT"]).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], betas=(0.9, 0.999), eps=1e-8, weight_decay=cfg["wd"])
    n_params = sum(p.numel() for p in model.parameters())
    where = torch.cuda.get_device_name() if dev == "cuda" else f"{torch.get_num_threads()} threads"
    print(f"{n_params} params, batch {B}x{T}, {where}, torch {torch.__version__}")

    def loss_of(idx, tgt):
        logits = model(idx)[..., :V]
        return F.cross_entropy(logits.reshape(-1, V), tgt.reshape(-1))

    def evaluate():
        rows = cfg["eval_batches"] * B
        total = 0.0
        with torch.no_grad():
            for j in range(cfg["eval_batches"]):
                starts = [(j * B + r) * (len(val) - T - 1) // rows for r in range(B)]
                total += loss_of(*batch(val, T, starts, dev)).item()
        return total / cfg["eval_batches"]

    rng = Rng(args.seed ^ 0x6A09E667F3BCC908)
    timed = 0.0
    for k in range(1, steps + 1):
        idx, tgt = batch(train, T, [rng.below(len(train) - T) for _ in range(B)], dev)
        # loss.item() below waits for the GPU, so the time covers the step.
        start = time.perf_counter()
        loss = loss_of(idx, tgt)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        loss = loss.item()
        if k > args.warmup:
            timed += time.perf_counter() - start
        val_loss = f"  val {evaluate():.4f}" if k % args.eval_every == 0 else ""
        if k == 1 or k == steps or val_loss:
            print(f"{k:4}  {loss:.4f}{val_loss}")
    n = steps - args.warmup
    print(f"{n} timed steps in {timed:.3f} s, {1000 * timed / n:.3f} ms/step, {n * B * T / timed:.0f} tokens/s")


if __name__ == "__main__":
    main()
