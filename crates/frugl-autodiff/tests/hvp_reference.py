"""Prints the PyTorch numbers that tests/hvp.rs compares frugl with.

The models are examples/tiny at the size of the test: once as it is and once
with RMS norm and SiLU in place of layer norm and GELU. Weights, vectors and
tokens are fixed. Everything is float64 and differentiated twice by PyTorch.

    python crates/frugl-autodiff/tests/hvp_reference.py

Paste the output over the constants in tests/hvp.rs.
"""

import torch
import torch.nn.functional as F

V, VP, C, L, NH, B, T = 7, 8, 8, 2, 2, 2, 5
SHAPES = {
    "wte": (VP, C),
    "wpe": (T, C),
    "ln1_w": (L, C),
    "ln1_b": (L, C),
    "qkv_w": (L, 3 * C, C),
    "qkv_b": (L, 3 * C),
    "attn_w": (L, C, C),
    "attn_b": (L, C),
    "ln2_w": (L, C),
    "ln2_b": (L, C),
    "fc_w": (L, 4 * C, C),
    "fc_b": (L, 4 * C),
    "proj_w": (L, C, 4 * C),
    "proj_b": (L, C),
    "lnf_w": (C,),
    "lnf_b": (C,),
}
IDX = torch.tensor([(i * 3 + 1) % V for i in range(B * T)]).reshape(B, T)
TGT = torch.tensor([(i * 5 + 2) % V for i in range(B * T)]).reshape(B, T)


def fixed(a, b, m, scale):
    """One tensor for each param, with values that depend on its index k."""
    out = []
    for k, shape in enumerate(SHAPES.values()):
        n = torch.Size(shape).numel()
        v = [((i * a + k * b) % m - m // 2) / scale for i in range(n)]
        out.append(torch.tensor(v, dtype=torch.float64).reshape(shape))
    return out


def layernorm(x, w, b):
    xc = x - x.mean(-1, keepdim=True)
    return xc * ((xc * xc).mean(-1, keepdim=True) + 1e-5).rsqrt() * w + b


def rmsnorm(x, w, b):
    return x * ((x * x).mean(-1, keepdim=True) + 1e-5).rsqrt() * w + b


def gelu(x):
    return 0.5 * x * (1.0 + torch.tanh(0.7978845608 * (x + 0.044715 * x * x * x)))


def loss(params, norm, act):
    m = dict(zip(SHAPES, params))
    x = m["wte"][IDX] + m["wpe"]
    mask = torch.ones(T, T, dtype=torch.bool).triu(1)
    for l in range(L):
        h = norm(x, m["ln1_w"][l], m["ln1_b"][l])
        qkv = (h @ m["qkv_w"][l].T + m["qkv_b"][l]).split(C, -1)
        q, k, v = (t.reshape(B, T, NH, C // NH).transpose(1, 2) for t in qkv)
        att = q @ k.transpose(-1, -2) * (1.0 / (C // NH) ** 0.5)
        p = att.masked_fill(mask, -torch.inf).softmax(-1)
        a = (p @ v).transpose(1, 2).reshape(B, T, C)
        x = x + a @ m["attn_w"][l].T + m["attn_b"][l]
        h = norm(x, m["ln2_w"][l], m["ln2_b"][l])
        h = act(h @ m["fc_w"][l].T + m["fc_b"][l])
        x = x + h @ m["proj_w"][l].T + m["proj_b"][l]
    logits = (norm(x, m["lnf_w"], m["lnf_b"]) @ m["wte"].T)[..., :V]
    return F.cross_entropy(logits.reshape(-1, V), TGT.reshape(-1))


def adamw(p, g, m, v, lr, t=3, b1=0.9, b2=0.999, eps=1e-8, wd=0.1):
    m = b1 * m + (1 - b1) * g
    v = b2 * v + (1 - b2) * g * g
    return p - lr * (m / (1 - b1**t) / ((v / (1 - b2**t)).sqrt() + eps) + wd * p)


def show(name, tensors):
    print(f"const {name}: [[f64; 4]; {len(SHAPES)}] = [")
    for x in tensors:
        v = x.reshape(-1).tolist()
        check = sum(x * ((i * 13) % 7 - 3) for i, x in enumerate(v))
        print("    [" + ", ".join(repr(x) for x in [v[0], v[len(v) // 2], v[-1], check]) + "],")
    print("];")


params = [p.requires_grad_() for p in fixed(37, 11, 101, 128.0)]
vec = fixed(53, 7, 97, 64.0)
for name, norm, act in [("GPT", layernorm, gelu), ("RMS_SILU", rmsnorm, F.silu)]:
    grads = torch.autograd.grad(loss(params, norm, act), params, create_graph=True)
    show(name, torch.autograd.grad(grads, params, grad_outputs=vec, retain_graph=True))
    # The whole Hessian, one row for each value of the params.
    flat = torch.cat([g.reshape(-1) for g in grads])
    one = torch.eye(len(flat), dtype=torch.float64)
    rows = torch.autograd.grad(flat, params, one, is_grads_batched=True)
    hessian = torch.cat([x.reshape(len(flat), -1) for x in rows], 1)
    print(f"const {name}_LARGEST: f64 = {torch.linalg.eigvalsh(hessian)[-1].item()!r};")

# The gradient of sum(vec * new params) through one AdamW step, with respect
# to the params and the learning rate.
lr = torch.tensor(3e-3, dtype=torch.float64, requires_grad=True)
grads = torch.autograd.grad(loss(params, layernorm, gelu), params, create_graph=True)
states = zip(fixed(41, 5, 89, 1024.0), fixed(29, 3, 83, 65536.0))
new = [adamw(p, g, m, v.abs() + 1e-4, lr) for p, g, (m, v) in zip(params, grads, states)]
*meta, dlr = torch.autograd.grad(new, params + [lr], grad_outputs=vec)
show("ADAMW", meta)
print(f"const ADAMW_LR: f64 = {dlr.item()!r};")
