"""Which experts of Qwen3-30B-A3B do rows of real text use?

    python3 bench/inkling/routes.py picks.npy a.bin b.bin c.bin d.bin [--layers 48]

Each .bin holds the tokens of a text in the format of frugl's token files, made
with the tokenizer.json of the model. The first 1,025 tokens of each are a row.
The script reads the weights of one layer at a time over HTTP and keeps none, so
it needs numpy, about 12 GB of memory and half an hour on 4 cores. picks.npy has
the 8 experts of each token as [layers, rows, tokens, 8]. The loss of each row at
the end shows that the forward pass is right.
"""

import argparse
import json
import queue
import struct
import threading
import time
import urllib.request

import numpy as np

HUB = "https://huggingface.co/Qwen/Qwen3-30B-A3B/resolve/main/"
B_HEAD, HEADS, KV, HEAD, LAYERS, PICKS = 256, 32, 4, 128, 48, 8
TOKENS, SPAN = 1024, 64 << 20


def get(name, start=None, end=None):
    """The bytes from `start` to before `end` of a file, or all of it."""
    head = {} if start is None else {"Range": f"bytes={start}-{end - 1}"}
    for wait in (2, 4, 8, 16, None):
        try:
            with urllib.request.urlopen(urllib.request.Request(HUB + name, headers=head), timeout=60) as r:
                return r.read()
        except OSError:
            if wait is None:
                raise
            time.sleep(wait)


files = json.loads(get("model.safetensors.index.json"))["weight_map"]
headers = {}


def load(names):
    """The tensors `names` as bf16 bits, read in spans by 8 threads."""
    out = {}
    for file in sorted({files[n] for n in names}):
        if file not in headers:
            n = struct.unpack("<Q", get(file, 0, 8))[0]
            headers[file] = (8 + n, json.loads(get(file, 8, 8 + n)))
        base, head = headers[file]
        mine = [n for n in names if files[n] == file]
        low = min(head[n]["data_offsets"][0] for n in mine)
        size = max(head[n]["data_offsets"][1] for n in mine) - low
        buf, spans, failed = bytearray(size), list(range(0, size, SPAN)), []

        def work():
            while spans:
                try:
                    a = spans.pop()
                    b = min(a + SPAN, size)
                    buf[a:b] = get(file, base + low + a, base + low + b)
                except IndexError:
                    return
                except OSError as e:
                    failed.append(e)
                    return

        threads = [threading.Thread(target=work) for _ in range(8)]
        [t.start() for t in threads]
        [t.join() for t in threads]
        if failed:
            raise failed[0]
        for n in mine:
            a, b = head[n]["data_offsets"]
            assert head[n]["dtype"] == "BF16"
            out[n] = np.frombuffer(buf, "<u2", (b - a) // 2, a - low).reshape(head[n]["shape"])
    return out


def f32(bits):
    return (bits.astype(np.uint32) << 16).view(np.float32)


def softmax(x):
    x = np.exp(x - x.max(-1, keepdims=True))
    return x / x.sum(-1, keepdims=True)


def rms(x, w):
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-6) * w


def rope(x):
    half = HEAD // 2
    angle = np.arange(TOKENS)[:, None] * 1e6 ** (-np.arange(half) / half)
    c, s = np.cos(angle).astype("f4"), np.sin(angle).astype("f4")
    a, b = x[..., :half], x[..., half:]
    return np.concatenate([a * c - b * s, b * c + a * s], -1)


args = argparse.ArgumentParser()
args.add_argument("picks")
args.add_argument("texts", nargs="+")
args.add_argument("--layers", type=int, default=LAYERS)
args = args.parse_args()
rows = np.stack([np.fromfile(t, "<u4")[B_HEAD:][: TOKENS + 1] for t in args.texts]).astype(int)
B = len(rows)
layers = queue.Queue(maxsize=1)


def feed():
    try:
        for l in range(args.layers):
            layers.put(load([n for n in files if n.startswith(f"model.layers.{l}.")]))
    except OSError as e:
        layers.put(e)


x = f32(load(["model.embed_tokens.weight"])["model.embed_tokens.weight"][rows[:, :-1]])
threading.Thread(target=feed, daemon=True).start()
picks = np.zeros((args.layers, B, TOKENS, PICKS), np.uint8)
for l in range(args.layers):
    weights = layers.get()
    if isinstance(weights, OSError):
        raise weights
    w = lambda name: f32(weights[f"model.layers.{l}.{name}.weight"])
    h = rms(x, w("input_layernorm"))
    split = lambda name, n: (h @ w(f"self_attn.{name}_proj").T).reshape(B, TOKENS, n, HEAD)
    q = rope(rms(split("q", HEADS), w("self_attn.q_norm")).transpose(0, 2, 1, 3))
    k = rope(rms(split("k", KV), w("self_attn.k_norm")).transpose(0, 2, 1, 3)).repeat(HEADS // KV, 1)
    v = split("v", KV).transpose(0, 2, 1, 3).repeat(HEADS // KV, 1)
    scores = q @ k.transpose(0, 1, 3, 2) / HEAD**0.5 + np.triu(np.full((TOKENS, TOKENS), -1e30, "f4"), 1)
    seen = (softmax(scores) @ v).transpose(0, 2, 1, 3).reshape(B, TOKENS, -1)
    x = x + seen @ w("self_attn.o_proj").T
    h = rms(x, w("post_attention_layernorm"))
    p = softmax(h @ w("mlp.gate").T)
    idx = np.argsort(-p, -1, kind="stable")[..., :PICKS]
    picks[l] = idx
    share = np.take_along_axis(p, idx, -1)
    share /= share.sum(-1, keepdims=True)
    y = np.zeros_like(x)
    for e in np.unique(idx):
        b, t, i = np.nonzero(idx == e)
        gate = h[b, t] @ w(f"mlp.experts.{e}.gate_proj").T
        up = h[b, t] @ w(f"mlp.experts.{e}.up_proj").T
        out = (gate / (1 + np.exp(-gate.clip(-60, 60))) * up) @ w(f"mlp.experts.{e}.down_proj").T
        y[b, t] += (out * share[b, t, i][:, None]).astype("f4")
    x = x + y
    print(f"layer {l}: experts of a row of 512 {[len(np.unique(r[:512])) for r in idx]}", flush=True)
np.save(args.picks, picks)
if args.layers == LAYERS:
    end = load(["model.norm.weight", "lm_head.weight"])
    x, head = rms(x, f32(end["model.norm.weight"])), f32(end["lm_head.weight"])
    for r in range(B):
        p = softmax(x[r] @ head.T)[np.arange(TOKENS), rows[r, 1:]]
        print(f"row {r}: loss {-np.log(p).mean():.3f}")
