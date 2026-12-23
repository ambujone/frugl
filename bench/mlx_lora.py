#!/usr/bin/env python3
"""Times a LoRA step of mlx-lm and the matmuls in it, to compare with frugl's.

    pip install mlx-lm
    python3 bench/mlx_lora.py config.json

config.json is that of a Qwen3 model. The step is the one of `mlx_lm.lora`: 4-bit weights,
rank 16 on every linear layer of every block, batch 1 x 256 and AdamW, on random weights and
tokens. `cargo run --release -p frugl-train --example step_times` times frugl's.
"""
import json, statistics, sys, time
from functools import partial

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten
from mlx_lm.models import qwen3
from mlx_lm.tuner.trainer import default_loss
from mlx_lm.tuner.utils import linear_to_lora_layers

T, RANK = 256, 16


def ms(f, runs):
    """The milliseconds of each of `runs` runs of `f`."""
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        mx.eval(f())
        times.append((time.perf_counter() - t0) * 1e3)
    return times


config = json.load(open(sys.argv[1]))
model = qwen3.Model(qwen3.ModelArgs.from_dict(config))
model.set_dtype(mx.bfloat16)
nn.quantize(model, group_size=64, bits=4)
model.freeze()
layers = config["num_hidden_layers"]
linear_to_lora_layers(model, layers, {"rank": RANK, "scale": 2.0, "dropout": 0.0})
optimizer = optim.AdamW(learning_rate=1e-3)
mx.eval(model.parameters())
mx.reset_peak_memory()
state = [model.state, optimizer.state]


@partial(mx.compile, inputs=state, outputs=state)
def step(batch, lengths):
    (loss, _), grads = nn.value_and_grad(model, default_loss)(model, batch, lengths)
    optimizer.update(model, grads)
    return loss


batch = mx.random.randint(0, config["vocab_size"], (1, T + 1))
lengths = mx.array([[0, T]])
run = lambda: (step(batch, lengths), state)
ms(run, 3)
times = ms(run, 10)
trained = sum(v.size for _, v in tree_flatten(model.trainable_parameters()))
print(f"mlx-lm step: median {statistics.median(times):.1f} ms, fastest {min(times):.1f} ms, "
      f"slowest {max(times):.1f} ms, peak memory {mx.get_peak_memory() / 2**20:.0f} MiB, "
      f"{trained} params train")

# Every q4 weight of the model by its shape, and the LoRA factors.
weights = {}
for name, m in model.named_modules():
    if isinstance(m, (nn.QuantizedLinear, nn.QuantizedEmbedding)):
        out, _ = m.weight.shape
        weights.setdefault((m.scales.shape[1] * m.group_size, out), []).append(m)
factors = {}
for name, v in tree_flatten(model.trainable_parameters()):
    factors.setdefault(v.shape, []).append(v)


def product(m, x, transpose):
    return mx.quantized_matmul(x, m.weight, scales=m.scales, biases=m.biases,
                               transpose=transpose, group_size=m.group_size, bits=m.bits)


rows = []
for (k, n), ms_ in weights.items():
    for size, transpose in ((k, True), (n, False)):
        x = mx.random.normal((1, T, size)).astype(mx.bfloat16)
        mx.eval(x)
        best = min(ms(lambda: [product(m, x, transpose) for m in ms_], 4))
        rows.append((best, len(ms_), f"1x{T}x{size}x{n if transpose else k}, A B{'^T' if transpose else ''} q4"))
for (k, n), vs in factors.items():
    x = mx.random.normal((1, T, k))
    mx.eval(x)
    rows.append((min(ms(lambda: [x @ v for v in vs], 4)), len(vs), f"1x{T}x{k}x{n}, A B f32"))
print(f"{'ms':>9} {'count':>8}  matmuls alone")
for best, count, name in sorted(rows, key=lambda r: r[2]):
    print(f"{best:9.2f} {count:8}  {name}")
