"""Measures the memory of the GPT-2 124M step of bench/torch_gpt.py --config
gpt2-124m (same model, data, AdamW and f32) with settings that lower it:
torch.compile with an activation memory budget, checkpointing, and updating
each param as soon as its gradient is complete. It runs only on macOS, since
it reads the memory footprint from macOS calls.

--region loss   compiles the model and the cross entropy as one graph
--region model  compiles the model, the loss stays eager
--region parts  compiles the layer (once, shared by all 12) and the head with
                the loss as separate graphs, so --budget 0 checkpoints each
--region none   eager

After every step it prints that step's peak footprint and the max RSS of the
process so far, so that compiling (step 1) can be told apart from training.
The lowest peak came from --region parts --budget 0 --per-layer --opt-in-backward."""

import argparse
import ctypes
import os
import resource
import time

import torch
import torch._dynamo.utils as du
import torch._functorch.config as fc
import torch.nn.functional as F
from torch_gpt import CONFIGS, GPT, Rng, batch

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--region", choices=["loss", "model", "parts", "none"], default="loss")
ap.add_argument("--budget", type=float, default=1.0)
ap.add_argument("--checkpoint", action="store_true")
ap.add_argument("--zero-first", action="store_true", help="drop the old grads before the forward pass")
ap.add_argument("--per-layer", action="store_true", help="one param per layer instead of stacked [L, ...] params")
ap.add_argument("--init",
                help="read the weights torch_gpt.py --init-out wrote, straight into the params, so no setup memory is left over")
ap.add_argument("--opt-in-backward", action="store_true", help="update each param as soon as its grad is complete")
ap.add_argument("--small", action="store_true", help="tiny model, to test the script")
ap.add_argument("--steps", type=int, default=5)
ap.add_argument("--warmup", type=int, default=1)
ap.add_argument("--threads", type=int, default=4)
a = ap.parse_args()

libc = ctypes.CDLL(None)
FIELDS = ("user sys pkg intr pageins wired resident footprint start exit cu cs cpkg cintr cpageins celapsed "
          "dread dwrite q0 q1 q2 q3 q4 q5 q6 billed serviced lwrites life_max instr cycles be se interval_max runnable").split()


class RU(ctypes.Structure):
    _fields_ = [("uuid", ctypes.c_uint8 * 16)] + [(f, ctypes.c_uint64) for f in FIELDS]


def usage():
    r = RU()
    assert libc.proc_pid_rusage(os.getpid(), 4, ctypes.byref(r)) == 0
    return r


G = 2**30
maxrss = lambda: resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / G

torch.set_num_threads(a.threads)
torch.manual_seed(0)
cfg = dict(CONFIGS["gpt2-124m"])
if a.small:
    cfg.update(C=48, B=2, T=32)
V, B, T = cfg["V"], cfg["B"], cfg["T"]
with open(a.data, "rb") as f:
    f.read(1024)
    train = torch.frombuffer(bytearray(f.read()), dtype=torch.uint16).int()
with torch.device("meta" if a.init else "cpu"):
    model = GPT(V, cfg["Vp"], cfg["maxT"], cfg["C"], cfg["L"], cfg["NH"], a.checkpoint)

STACKED = "ln1_w ln1_b qkv_w qkv_b attn_w attn_b ln2_w ln2_b fc_w fc_b proj_w proj_b".split()
L, C, NH = cfg["L"], cfg["C"], cfg["NH"]
if a.region == "parts":
    assert a.per_layer and not a.checkpoint
if a.init:
    with open(a.init, "rb") as f:
        f.seek(1024)

        def read(shape):
            t = torch.empty(tuple(shape))
            assert f.readinto(memoryview(t.numpy()).cast("B")) == t.numel() * 4
            return torch.nn.Parameter(t)

        for n, w in list(model.named_parameters()):  # the file has the params in this order
            delattr(model, n)
            one = a.per_layer and n in STACKED
            setattr(model, n, torch.nn.ParameterList([read(w.shape[1:]) for _ in range(L)]) if one else read(w.shape))
        assert not f.read(1)
if a.per_layer:
    for n in [] if a.init else STACKED:
        w = getattr(model, n).data
        delattr(model, n)
        setattr(model, n, torch.nn.ParameterList([torch.nn.Parameter(w[l].clone()) for l in range(L)]))
    w = None

    def forward(idx):  # GPT.forward, which reads L off a stacked param
        x = model.wte[idx] + model.wpe[: idx.shape[1]]
        for l in range(L):
            x = torch.utils.checkpoint.checkpoint(model.layer, x, l, use_reentrant=False) if a.checkpoint else model.layer(x, l)
        return F.layer_norm(x, (C,), model.lnf_w, model.lnf_b, 1e-5) @ model.wte[:V].T

    model.forward = forward

KW = dict(lr=cfg["lr"], betas=(0.9, 0.999), eps=1e-8, weight_decay=cfg["wd"])
if a.opt_in_backward:

    def hook_for(p):
        o = torch.optim.AdamW([p], **KW)

        def hook(p):
            o.step()
            o.zero_grad(set_to_none=True)

        return hook

    for p in model.parameters():
        p.register_post_accumulate_grad_hook(hook_for(p))
else:
    opt = torch.optim.AdamW(model.parameters(), **KW)
fc.activation_memory_budget = a.budget
print(f"torch {torch.__version__} region={a.region} budget={fc.activation_memory_budget} "
      f"checkpoint={a.checkpoint} zero_first={a.zero_first} per_layer={a.per_layer} opt_in_backward={a.opt_in_backward} small={a.small} threads={torch.get_num_threads()}")
print(f"before training: footprint {usage().footprint/G:.2f}, max RSS {maxrss():.2f} GiB", flush=True)

fwd = model
if a.region == "model":
    fwd = torch.compile(model)


def loss_of(idx, tgt):
    return F.cross_entropy(fwd(idx).reshape(-1, V), tgt.reshape(-1))


if a.region == "loss":
    loss_of = torch.compile(loss_of)
if a.region == "parts":

    @torch.compile
    def layer(x, ln1_w, ln1_b, qkv_w, qkv_b, attn_w, attn_b, ln2_w, ln2_b, fc_w, fc_b, proj_w, proj_b):  # GPT.layer
        B, T, C = x.shape
        h = F.layer_norm(x, (C,), ln1_w, ln1_b, 1e-5)
        q, k, v = F.linear(h, qkv_w, qkv_b).split(C, dim=2)
        q, k, v = (z.view(B, T, NH, C // NH).transpose(1, 2) for z in (q, k, v))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, T, C)
        x = x + F.linear(y, attn_w, attn_b)
        h = F.layer_norm(x, (C,), ln2_w, ln2_b, 1e-5)
        return x + F.linear(F.gelu(F.linear(h, fc_w, fc_b), approximate="tanh"), proj_w, proj_b)

    @torch.compile
    def head(x, w, b, wte, tgt):
        return F.cross_entropy((F.layer_norm(x, (C,), w, b, 1e-5) @ wte[:V].T).reshape(-1, V), tgt.reshape(-1))

    def loss_of(idx, tgt):
        x = model.wte[idx] + model.wpe[:T]
        for l in range(L):
            x = layer(x, *(getattr(model, n)[l] for n in STACKED))
        return head(x, model.lnf_w, model.lnf_b, model.wte, tgt)

rng = Rng(0x6A09E667F3BCC908)
times = []
for k in range(1, a.steps + 1):
    idx, tgt = batch(train, T, [rng.below(len(train) - T) for _ in range(B)])
    assert libc.proc_reset_footprint_interval(os.getpid()) == 0
    s = time.perf_counter()
    if a.zero_first and not a.opt_in_backward:
        opt.zero_grad(set_to_none=True)
    loss = loss_of(idx, tgt)
    fw = usage().interval_max / G
    if a.opt_in_backward:
        loss.backward()
    else:
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    loss = loss.item()
    times.append(time.perf_counter() - s)
    print(f"step {k}: loss {loss:.6f}  {times[-1]:.2f} s  step peak footprint {usage().interval_max/G:.2f} "
          f"(forward {fw:.2f})  max RSS so far {maxrss():.2f} GiB", flush=True)
w = times[a.warmup:]
print(f"mean of {len(w)} steps after warmup {sum(w)/len(w):.2f} s, min {min(w):.2f}; "
      f"graphs {dict(du.counters['stats'])} breaks {dict(du.counters['graph_break'])}")
print(f"self: lifetime max footprint {usage().life_max/G:.2f} GiB, max RSS {maxrss():.2f} GiB; "
      f"largest child max RSS {resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss/G:.2f} GiB")
