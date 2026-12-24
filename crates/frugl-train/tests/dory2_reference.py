"""Writes what a small Dory 2.0 computes in PyTorch, for the check in
crates/frugl-train/tests/dory2.rs.

    python dory2_reference.py > dory2_golden.json

The model is that of dory2_config.json, next to this file. Value i of a
tensor is `value(name, i)` of qwen3_moe_reference.py, rounded to float32.
Needs torch.

The model is written here in float64 with plain PyTorch. NVIDIA's own code is
in vLLM's pull request 69214 and was not run for this check. The gated delta
product runs token by token: the state decays once, takes the M keys and
values one after another and the query reads it after the last.

The JSON holds the tokens `idx` of a batch of 2 rows of 12 tokens and for
each of 1, 2 and 3 loops the `logits` of the batch, row by row. `lora` holds,
for 2 loops with a LoRA update of rank 2 and alpha 4 on every linear layer
that `frugl new --lora` adapts, the `loss` of the batch, whose targets are
the tokens (i * 5 + 1) % 64, and the gradient of each LoRA matrix: its norm
and 8 of its values, evenly spaced from the first. The LoRA matrices of the
layer `x.weight` are `x.lora_a` and `x.lora_b` and have the values of the
formula too.
"""

import json
import math
import pathlib
import struct
import sys

import torch
import torch.nn.functional as F

torch.set_default_dtype(torch.float64)
CONFIG = json.loads((pathlib.Path(__file__).parent / "dory2_config.json").read_text())
RANK, ALPHA = 2, 4.0
ADAPTED = ("q_proj", "k_proj", "v_proj", "o_proj", "z_proj", "out_proj", "up_proj", "down_proj")


def value(name, i):
    """`value` of qwen3_moe_reference.py, which needs transformers."""
    h = 2166136261
    for b in name.encode():
        h = ((h ^ b) * 16777619) & 0xFFFFFFFF
    x = (h + i * 2654435761) & 0xFFFFFFFF
    x ^= x >> 15
    x = (x * 2246822519) & 0xFFFFFFFF
    x ^= x >> 13
    base, amp = (1.0, 0.25) if "norm" in name else (0.0, 0.02) if "lora" in name else (0.0, 0.3)
    if "embed_tokens" in name:
        base, amp = 0.0, 1.0
    return base + ((x >> 8) / 2**24 - 0.5) * 2 * amp


def f32(x):
    return struct.unpack("f", struct.pack("f", x))[0]


def tensor(name, *shape):
    n = math.prod(shape)
    return torch.tensor([f32(value(name, i)) for i in range(n)]).reshape(shape)


class Weights:
    """The tensors of the model by name, and the LoRA matrices of the
    adapted ones, which train."""

    def __init__(self, lora):
        self.lora = lora
        self.trained = {}

    def linear(self, name, x, out, inp, bias=False):
        w = tensor(name + ".weight", out, inp)
        y = x @ w.T
        if bias:
            y = y + tensor(name + ".bias", out)
        if self.lora and name.split(".")[-1] in ADAPTED and ".mixer." in name:
            # Every loop reads the same matrices, so their gradient adds up.
            for part, shape in (("a", (RANK, inp)), ("b", (out, RANK))):
                key = f"{name}.lora_{part}"
                if key not in self.trained:
                    self.trained[key] = tensor(key, *shape).requires_grad_()
            a, b = self.trained[name + ".lora_a"], self.trained[name + ".lora_b"]
            y = y + (x @ a.T) @ b.T * (ALPHA / RANK)
        return y


def rmsnorm(x, w, eps):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w


def l2norm(x):
    return x / torch.sqrt((x * x).sum(-1, keepdim=True) + 1e-6)


def sinusoid(v, dim):
    half = dim // 2
    freqs = torch.exp(-math.log(100.0) * torch.arange(half) / half)
    args = v * freqs * 100.0
    return torch.cat([torch.cos(args), torch.sin(args)])


def delta_product(w, p, x, c):
    B, T, C = x.shape
    nk, hk = c["linear_num_key_heads"], c["linear_key_head_dim"]
    nv, hv = c["linear_num_value_heads"], c["linear_value_head_dim"]
    m, width = c["linear_num_householder"], c["linear_conv_kernel_dim"]
    kd, vd, gv = nk * hk, nv * hv, nv // nk
    z = w.linear(p + "z_proj", x, vd, C)
    mixed = torch.cat(
        [w.linear(p + "v_proj", x, m * vd, C), w.linear(p + "k_proj", x, m * kd, C),
         w.linear(p + "q_proj", x, kd, C)], -1)
    d = mixed.shape[-1]
    conv = tensor(p + "conv1d.weight", d, 1, width)
    mixed = F.conv1d(mixed.transpose(1, 2), conv, padding=width - 1, groups=d)[..., :T]
    mixed = F.silu(mixed.transpose(1, 2))
    b = torch.sigmoid(w.linear(p + "b_proj", x, m * nv, C)).reshape(B, T, m, nv)
    a = w.linear(p + "a_proj", x, nv, C)
    g = -tensor(p + "A_log", nv).exp() * F.softplus(a + tensor(p + "dt_bias", nv))
    v = mixed[..., : m * vd].reshape(B, T, m, nv, hv)
    k = l2norm(mixed[..., m * vd : m * (vd + kd)].reshape(B, T, m, nk, hk))
    q = l2norm(mixed[..., m * (vd + kd) :].reshape(B, T, nk, hk)) * hk**-0.5
    out = []
    s = torch.zeros(B, nv, hk, hv)
    for t in range(T):
        s = s * g[:, t].exp()[..., None, None]
        for j in range(m):
            kj = k[:, t, j].repeat_interleave(gv, 1)  # [B, nv, hk]
            e = v[:, t, j] - torch.einsum("bhk,bhkv->bhv", kj, s)
            s = s + b[:, t, j][..., None, None] * kj[..., :, None] * e[..., None, :]
        out.append(torch.einsum("bhk,bhkv->bhv", q[:, t].repeat_interleave(gv, 1), s))
    y = torch.stack(out, 1)  # [B, T, nv, hv]
    y = y.reshape(B, T, nk, gv * hv) * F.silu(z).reshape(B, T, nk, gv * hv)
    y = rmsnorm(y, 1.0, c["rms_norm_eps"]).reshape(B, T, vd) * tensor(p + "norm.weight", vd)
    return w.linear(p + "out_proj", y, C, vd)


def attention(w, p, x, c):
    B, T, C = x.shape
    nh, nkv, hs = c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]
    q = w.linear(p + "q_proj", x, nh * hs, C).reshape(B, T, nh, hs).transpose(1, 2)
    k = w.linear(p + "k_proj", x, nkv * hs, C).reshape(B, T, nkv, hs).transpose(1, 2)
    v = w.linear(p + "v_proj", x, nkv * hs, C).reshape(B, T, nkv, hs).transpose(1, 2)
    k, v = (t.repeat_interleave(nh // nkv, 1) for t in (k, v))
    y = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=hs**-0.5)
    return w.linear(p + "o_proj", y.transpose(1, 2).reshape(B, T, nh * hs), C, nh * hs)


def mlp(w, p, x, c):
    C, h = x.shape[-1], c["intermediate_size"]
    return w.linear(p + "down_proj", F.relu(w.linear(p + "up_proj", x, h, C)).square(), C, h)


MIXERS = {"linear_attention": delta_product, "full_attention": attention, "mlp": mlp}


def sublayer(w, l, x, c, cond):
    C, eps = x.shape[-1], c["rms_norm_eps"]
    p = f"model.layers.{l}."
    h = rmsnorm(x, tensor(p + "norm.weight", C), eps)
    if cond is not None:
        d, r = c["loop_conditioning_hidden_size"], c["loop_adapter_rank"]
        lc = p + "loop_conditioning."
        scale = 1 + w.linear(lc + "gamma_head", cond, C, d, bias=True)
        shift = w.linear(lc + "beta_head", cond, C, d, bias=True)
        gate = 1 + w.linear(lc + "gate_head", cond, C, d, bias=True)
        adapter = w.linear(lc + "adapter_gate", cond, r, d, bias=True)
        h = scale * h + shift
        h = h + w.linear(lc + "up_proj", adapter * w.linear(lc + "down_proj", h, r, C), C, r)
    y = MIXERS[c["layer_types"][l]](w, p + "mixer.", h, c)
    if cond is not None:
        y = y * gate
    return x + y


def forward(w, idx, c, loops):
    C, d, eps = c["hidden_size"], c["loop_conditioning_hidden_size"], c["rms_norm_eps"]
    n_in, n_rec = c["n_input_layers"], c["n_recurrent_layers"]
    kmax = c["loop_conditioning_max_loops"]
    budget = min(loops, kmax) / kmax

    def conditioner(progress):
        e = torch.cat([sinusoid(progress, d), sinusoid(budget, d)])
        hid = F.silu(w.linear("model.loop_conditioner.mlp.0", e, d, 2 * d, bias=True))
        return w.linear("model.loop_conditioner.mlp.2", hid, d, d, bias=True)

    def seam(name, cond):
        return w.linear(f"model.loop_seam.{name}", cond, C, d, bias=True)

    x = tensor("model.embed_tokens.weight", c["vocab_size"], C)[idx]
    for l in range(n_in):
        x = sublayer(w, l, x, c, None)
    h = x
    state = h
    for t in range(loops):
        cond = conditioner((t + 1) / loops)
        start = state + h
        y = start
        if t > 0:
            y = (1 + seam("entry_gamma", cond)) * rmsnorm(
                start, tensor("model.loop_seam.entry_norm.weight", C), eps
            ) + seam("entry_beta", cond)
            y = y + seam("input_mix", cond) * h
        for l in range(n_in, n_in + n_rec):
            y = sublayer(w, l, y, c, cond)
        rate = torch.sigmoid(w.linear("model.state_update.proj", start, C, C, bias=True))
        rate = rate * F.softplus(tensor("model.state_update.base_alpha_raw", C))
        moved = state + rate * (y - state)
        gate = (1.0 if t == 0 else 0.0) + seam("exit_gate", cond)
        state = state + gate * (moved - state)
    x = state
    cond = conditioner(1.0)
    for l in range(n_in + n_rec, c["num_hidden_layers"]):
        x = sublayer(w, l, x, c, cond)
    x = rmsnorm(x, tensor("model.norm_f.weight", C), eps)
    return x @ tensor("lm_head.weight", c["vocab_size"], C).T


def main():
    idx = torch.tensor([[(i * 7 + 3) % 64 for i in range(r * 12, r * 12 + 12)] for r in range(2)])
    out = {"idx": idx.flatten().tolist()}
    for loops in (1, 2, 3):
        with torch.no_grad():
            logits = forward(Weights(False), idx, CONFIG, loops)
        out[f"loops{loops}"] = [round(x, 7) for x in logits.flatten().tolist()]
    w = Weights(True)
    tgt = torch.tensor([(i * 5 + 1) % 64 for i in range(24)])
    logits = forward(w, idx, CONFIG, 2)
    loss = F.cross_entropy(logits.reshape(24, -1), tgt)
    loss.backward()
    grads = {}
    for name, p in sorted(w.trained.items()):
        g = p.grad.flatten()
        some = [g[i * len(g) // 8].item() for i in range(8)]
        grads[name] = [round(x, 15) for x in [g.norm().item()] + some]
    out["lora"] = {"loss": loss.item(), "grads": grads}
    json.dump(out, sys.stdout, indent=None)
    print()


if __name__ == "__main__":
    main()
