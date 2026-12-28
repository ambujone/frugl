"""Writes the loss and the gradients that Open-Neon computes for one batch,
for the check in crates/frugl-train/tests/new_design.rs.

    git clone https://github.com/kyegomez/Open-Neon
    git -C Open-Neon checkout 4631a278d2552a20a7275a13d1ab6d18dc3c01d4
    python new_design_reference.py Open-Neon > new_design_golden.json
    python new_design_reference.py Open-Neon --all grads.bin

The model is that of NeonConfig.small(), in float64. Open-Neon computes its
norms, its rotary angles and two softmaxes in float32 also then, which the
script turns off. With --f32 it runs the file as it is, in float32. Value i
of a tensor is `value(name, i)` below rounded to float32, as the test has it. The batch has 2 rows of 72 tokens: token i is (i * 7 + 3) % V and its
target (i * 5 + 1) % V. For each param the JSON holds the norm of its
gradient, its largest absolute value and 16 values, evenly spaced from
the first. With --all the script writes every gradient instead, as
float64 in the order of `named_parameters`, for a check of every value.
"""

import json
import sys

import torch

B, T = 2, 72


def scale(name):
    """The base and the amplitude of the values of a tensor."""
    if "norm" in name:
        return 1.0, 0.25
    if name.endswith("query"):
        return 0.0, 0.5
    if "embed_tokens" in name:
        return 0.0, 0.1
    return 0.0, 0.05


def value(name, i):
    """Value `i` of the tensor `name`: its base plus a number in
    [-amp, amp) that 32-bit integer arithmetic gives from an FNV-1a hash
    of the name and `i`."""
    h = 2166136261
    for b in name.encode():
        h = ((h ^ b) * 16777619) & 0xFFFFFFFF
    x = (h + i * 2654435761) & 0xFFFFFFFF
    x ^= x >> 15
    x = (x * 2246822519) & 0xFFFFFFFF
    x ^= x >> 13
    base, amp = scale(name)
    return base + ((x >> 8) / 2**24 - 0.5) * 2 * amp


def values(name, n):
    """The n values of `value(name, i)` as a float64 tensor, computed at once."""
    h = 2166136261
    for b in name.encode():
        h = ((h ^ b) * 16777619) & 0xFFFFFFFF
    i = torch.arange(n, dtype=torch.int64)
    x = (h + i * 2654435761) & 0xFFFFFFFF
    x ^= x >> 15
    x = (x * 2246822519) & 0xFFFFFFFF
    x ^= x >> 13
    base, amp = scale(name)
    return base + ((x >> 8).double() / 2**24 - 0.5) * 2 * amp


def in_float64(main):
    """Makes the model of the module `main` compute in float64 throughout."""

    def norm(self, x):
        y = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return y if self.weight is None else y * self.weight

    def angles(self, positions, dtype):
        steps = torch.arange(0, self.rotary_dim, 2, dtype=torch.float64)
        freqs = positions.double()[..., None] / self.base ** (steps / self.rotary_dim)
        emb = torch.cat([freqs, freqs], dim=-1)
        return emb.cos(), emb.sin()

    main.RMSNorm.forward = norm
    main.RotaryEmbedding.forward = angles
    # The router and the attention residuals call `.float()` before a softmax.
    torch.Tensor.float = torch.Tensor.double
    torch.set_default_dtype(torch.float64)


def main():
    sys.path.insert(0, sys.argv[1])
    from open_neon import main as neon

    if "--f32" not in sys.argv:
        in_float64(neon)
    torch.manual_seed(0)
    config = neon.NeonConfig.small()
    model = neon.OpenNeon(config)
    with torch.no_grad():
        for name, p in model.named_parameters():
            v = values(name, p.numel())
            assert abs(v[5].item() - value(name, 5)) < 1e-12
            p.copy_(v.to(torch.float32).reshape(p.shape))
    V = config.vocab_size
    n = torch.arange(B * T)
    idx = ((n * 7 + 3) % V).reshape(B, T)
    tgt = ((n * 5 + 1) % V).reshape(B, T)
    out = model(idx, targets=tgt)
    out.loss.backward()
    # The first sublayer reads the embeddings alone, so its query and norm get
    # no gradient: 0.
    grads = [
        (name, (p.grad if p.grad is not None else torch.zeros_like(p)).double().flatten())
        for name, p in model.named_parameters()
    ]
    if "--all" in sys.argv:
        with open(sys.argv[sys.argv.index("--all") + 1], "wb") as f:
            for _, g in grads:
                f.write(g.numpy().tobytes())
        return
    each = {}
    for name, g in grads:
        picks = [g[k * len(g) // 16].item() for k in range(16)]
        each[name] = [g.norm().item(), g.abs().max().item()] + picks
    golden = {
        "loss": out.loss.item(),
        "lm_loss": out.lm_loss.item(),
        "aux_loss": out.aux_loss.item(),
        "mtp_loss": out.mtp_loss.item(),
        "torch": torch.__version__,
        "grads": each,
    }
    json.dump(golden, sys.stdout, indent=1)
    print()


if __name__ == "__main__":
    main()
