"""The model of tiny.frugl, written by `frugl export --torch`.

    from safetensors.torch import load_file

    model = GPT2()
    model.load_state_dict(load_file("model.safetensors"))
    logits = model(idx)
    loss = model.loss(idx, tgt)
"""

# A tiny GPT-2 that learns nursery rhymes one character at a time: 2
# layers, 32 channels and a 30-character vocabulary padded to 32. The
# program is the same as examples/gpt2-124m/gpt2.frugl, with small sizes
# and a few more settings.

import math

import torch
from torch import nn

V = 30
Vp = 32
maxT = 16
C = 32
L = 2
NH = 4
HS = C // NH


def causal_mask(x, window=None):
    """Hides the later places, and with `window` those `window` or more places back."""
    seen = torch.ones(x.shape[-2:], dtype=torch.bool, device=x.device).tril()
    if window is not None:
        seen = seen.triu(1 - window)
    return x.masked_fill(~seen, float("-inf"))


def cross_entropy(logits, targets, classes=None):
    """The loss of each target. With `classes` only the first `classes` logits count."""
    logits = logits[..., :classes]
    losses = nn.functional.cross_entropy(
        logits.reshape(-1, logits.shape[-1]), targets.reshape(-1).long(), reduction="none"
    )
    return losses.view(targets.shape)


def linear(x, w, b):
    # x: f32[..N, I], w: f32[O, I], b: f32[O] -> f32[..N, O]
    return x @ w.mT + b  # .T swaps the last two axes


def layernorm(x, w, b):
    # x: f32[..N, D], w: f32[D], b: f32[D] -> f32[..N, D]
    mu = x.mean(-1, keepdim=True)
    xc = x - mu
    var = (xc * xc).mean(-1, keepdim=True)
    return xc * torch.rsqrt(var + 1e-5) * w + b


def gelu(x):
    # x: f32[..S] -> f32[..S]
    return 0.5 * x * (1.0 + torch.tanh(0.7978845608 * (x + 0.044715 * x * x * x)))


def attention(qkv):
    # qkv: f32[B, T, 3 * C] -> f32[B, T, C]
    B, T = qkv.shape[:2]
    q = qkv[:, :, 0:C].reshape(B, T, NH, HS).permute(0, 2, 1, 3)  # [B,NH,T,HS]
    k = qkv[:, :, C:2*C].reshape(B, T, NH, HS).permute(0, 2, 1, 3)  # [B, NH, T, HS]
    v = qkv[:, :, 2*C:3*C].reshape(B, T, NH, HS).permute(0, 2, 1, 3)  # [B, NH, T, HS]
    p = torch.softmax(causal_mask(q @ k.mT * (1.0 / math.sqrt(HS))), -1)  # [B,NH,T,T]
    return (p @ v).permute(0, 2, 1, 3).reshape(B, T, C)


class GPT2(nn.Module):
    def __init__(self):
        super().__init__()
        self.wte = nn.Parameter(torch.randn(Vp, C) * 0.02)
        self.wpe = nn.Parameter(torch.randn(maxT, C) * 0.02)
        self.ln1_w = nn.Parameter(torch.ones(L, C))
        self.ln1_b = nn.Parameter(torch.zeros(L, C))
        self.qkv_w = nn.Parameter(torch.randn(L, 3 * C, C) * 0.02)
        self.qkv_b = nn.Parameter(torch.zeros(L, 3 * C))
        self.attn_w = nn.Parameter(torch.randn(L, C, C) * (0.02 / math.sqrt(2 * L)))
        self.attn_b = nn.Parameter(torch.zeros(L, C))
        self.ln2_w = nn.Parameter(torch.ones(L, C))
        self.ln2_b = nn.Parameter(torch.zeros(L, C))
        self.fc_w = nn.Parameter(torch.randn(L, 4 * C, C) * 0.02)
        self.fc_b = nn.Parameter(torch.zeros(L, 4 * C))
        self.proj_w = nn.Parameter(torch.randn(L, C, 4 * C) * (0.02 / math.sqrt(2 * L)))
        self.proj_b = nn.Parameter(torch.zeros(L, C))
        self.lnf_w = nn.Parameter(torch.ones(C))
        self.lnf_b = nn.Parameter(torch.zeros(C))

    def forward(self, idx):
        # idx: i32[B, T] -> f32[B, T, Vp]
        T = idx.shape[1]
        x = self.wte[idx] + self.wpe[0:T]  # gather + broadcast
        for l in range(L):  # static: unrolled, nodes tagged layer=l
            h = layernorm(x, self.ln1_w[l], self.ln1_b[l])  # [B, T, C]
            x = x + linear(
                attention(linear(h, self.qkv_w[l], self.qkv_b[l])),
                self.attn_w[l],
                self.attn_b[l],
            )
            h = layernorm(x, self.ln2_w[l], self.ln2_b[l])  # [B, T, C]
            x = x + linear(
                gelu(linear(h, self.fc_w[l], self.fc_b[l])),
                self.proj_w[l],
                self.proj_b[l],
            )
        return layernorm(x, self.lnf_w, self.lnf_b) @ self.wte.mT  # tied LM head

    def loss(self, idx, tgt):
        # idx: i32[B, T], tgt: i32[B, T]
        return cross_entropy(self(idx), tgt, classes=V).mean()
