"""Counts the operations of one LoRA step of Dory 2.0 4B on a long text.

Reads the model's config.json and no weights:

    python3 bench/long/count.py              # fetches it
    python3 bench/long/count.py config.json

A matmul does 2 operations for each multiply-add, as in `frugl plan`. The step has rank-16
LoRA on every linear layer that `frugl new --lora 16` adapts.
"""

import json
import sys
import urllib.request

URL = "https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16/resolve/main/config.json"
RANK = 16
LENGTHS = (8000, 16000, 32000, 50000)
# TFLOP/s of a T4. The first two were fixed in marks.md. The third is the second one counted
# again: the 5.46 s were spent on 14 TFLOP of layers and 29 TFLOP of attention, not 19 and 15.
RATES = (2.0, 6.2, 8.0)


def main():
    c = json.load(open(sys.argv[1]) if len(sys.argv) > 1 else urllib.request.urlopen(URL))
    C, V, H, R = c["hidden_size"], c["vocab_size"], c["intermediate_size"], c["loop_adapter_rank"]
    a, b = c["n_input_layers"], c["n_input_layers"] + c["n_recurrent_layers"]
    loops, M = c["n_recurrent_loops"], c["linear_num_householder"]
    heads, hs = c["num_attention_heads"], c["head_dim"]
    QC, KC = heads * hs, c["num_key_value_heads"] * hs
    NK, HK = c["linear_num_key_heads"], c["linear_key_head_dim"]
    NV, HV = c["linear_num_value_heads"], c["linear_value_head_dim"]
    KD, VD = NK * HK, NV * HV

    kinds = c["layer_types"]
    runs = {k: sum(loops if a <= l < b else 1 for l, x in enumerate(kinds) if x == k) for k in set(kinds)}
    looped = loops * (b - a) + len(kinds) - b
    # The matrices of each kind of layer, as inputs x outputs. LoRA adapts the first list.
    linear = {
        "mlp": ([(C, H), (H, C)], []),
        "full_attention": ([(C, QC), (C, KC), (C, KC), (QC, C)], []),
        "linear_attention": ([(C, KD), (C, M * KD), (C, M * VD), (VD, C), (C, VD)], [(C, M * NV), (C, NV)]),
    }
    step = {}  # multiply-adds for a token, forward
    for kind, (adapted, plain) in linear.items():
        base = sum(i * o for i, o in adapted + plain)
        step[kind] = runs[kind] * (base + sum(RANK * (i + o) for i, o in adapted))
    step["loop adapters and state"] = looped * 2 * R * C + loops * C * C
    dense = 2 * 2 * sum(step.values())  # forward and backward
    pairs = runs["full_attention"] * heads  # for each pair of tokens

    print(f"runs of each layer in a forward pass: {runs}")
    total = sum(step.values())
    for kind, n in sorted(step.items(), key=lambda x: -x[1]):
        print(f"  {100 * n / total:4.0f}% of the linear layers' work: {kind}")
    print("\nTFLOP of a step, nothing computed twice but the scores of a fused backward pass")
    print("tokens  linear   head  scores, main  scores, fused   all, main  all, fused, head on the answer only")
    rows = []
    for T in LENGTHS:
        layers, head = dense * T / 1e12, 2 * 2 * C * V * T / 1e12
        # Main makes the whole square: 2 GEMMs forward and 4 back. A fused kernel leaves out
        # the masked half and makes the scores again on the way back: 2 and 5.
        whole = pairs * T * T * 2 * hs / 1e12
        main_scores, fused = 6 * whole, 7 * whole / 2
        rows.append((T, layers, layers + head + main_scores, layers + fused))
        print(f"{T:6} {layers:7.0f} {head:6.0f} {main_scores:13.0f} {fused:14.0f} {rows[-1][2]:11.0f} {rows[-1][3]:11.0f}")
    print("\nseconds of a step on a T4 at each rate: linear layers alone, main, fused")
    print("tokens" + "".join(f"  {r:4.1f} TFLOP/s         " for r in RATES))
    for T, *work in rows:
        print(f"{T:6}" + "".join("  " + " ".join(f"{w / r:6.0f}" for w in work) for r in RATES))
    T, layers, _, fused = rows[2]
    print(f"\n90 s for {T} tokens take {fused / 90:.1f} TFLOP/s, and {layers / 90:.1f} if attention were free")


main()
