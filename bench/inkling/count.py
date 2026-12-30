"""Counts what one LoRA step of Inkling-2-Mini takes on one 16 GB GPU.

Reads config.json and the tensor headers of the checkpoint and no weights:

    python3 bench/inkling/count.py            # fetches both, 150 KB
    python3 bench/inkling/count.py DIR        # DIR holds config.json and header.json

A layer is loaded, used and dropped as a whole here. `frugl plan` on the
stand-in program checks the memory with every buffer of a step.
"""

import json
import re
import struct
import sys
import urllib.request

HUB = "https://huggingface.co/thinkingmachines/Inkling-2-Mini/resolve/main/"
GIB, MIB = 2**30, 2**20
Q4 = 18 / 32  # bytes a weight: blocks of 32 values with a bf16 scale, as frugl stores q4
CUDA = 512 * MIB + 204 * MIB  # what frugl keeps for CUDA and for matmuls outside the arena
CARD = 14.56 * GIB
# One T4 ran LoRA of rank 8 on Qwen3-30B-A3B at 1 x 1,024 tokens in 8.23 s a step
# with all weights on two GPUs that take turns (docs/use-your-graphics-card.md, Several GPUs).
MEASURED_S, MEASURED_TOKENS = 8.23, 1024
# Bytes a second from pinned host memory: the 12 GB/s of frugl's planner and half of it.
BUS = (12e9, 6e9)


def fetch(name, start=None, end=None):
    head = {} if start is None else {"Range": f"bytes={start}-{end}"}
    with urllib.request.urlopen(urllib.request.Request(HUB + name, headers=head)) as r:
        return r.read()


def read(folder):
    if folder:
        return json.load(open(f"{folder}/config.json")), json.load(open(f"{folder}/header.json"))
    file = "model-00001-of-00001.safetensors"
    size = struct.unpack("<Q", fetch(file, 0, 7))[0]
    return json.loads(fetch("config.json")), json.loads(fetch(file, 8, size + 7))


def part(name):
    if "visual" in name:
        return "vision tower (not loaded)"
    if "experts" in name:
        return "experts"
    if "embed" in name and "unembed" not in name:
        return "embedding"
    if "unembed" in name:
        return "head"
    if ".attn." in name and name.endswith(("wq_du.weight", "wk_dv.weight", "wv_dv.weight", "wo_ud.weight", "gate_attn.weight")):
        return "attention matrices"
    return "routers, gates, norms, convolutions"


def loads_belady(step, slots):
    """The fewest loads of a step in a long run, with `slots` layers in memory (Belady 1966)."""
    order, held, loads = step * 3, set(), 0
    for i, layer in enumerate(order):
        if layer in held:
            continue
        loads += len(step) <= i < 2 * len(step)
        if len(held) == slots:
            after = {h: next((j for j in range(i + 1, len(order)) if order[j] == h), len(order)) for h in held}
            held.remove(max(sorted(held), key=after.get))
        held.add(layer)
    return loads


def loads_fixed(step, stay):
    """The loads of a step when the layers `stay` never leave and one window holds the others."""
    window, loads = None, 0
    for i, layer in enumerate(step * 3):
        if layer not in stay and layer != window:
            window = layer
            loads += len(step) <= i < 2 * len(step)
    return loads


def main():
    config, header = read(sys.argv[1] if len(sys.argv) > 1 else None)
    c = config["text_config"]
    header.pop("__metadata__", None)
    C, V, L, E = c["hidden_size"], c["vocab_size"], c["num_hidden_layers"], c["n_routed_experts"]
    H, K, NH, HD = c["intermediate_size"], c["num_experts_per_tok"], c["num_attention_heads"], c["head_dim"]
    KV = c["num_key_value_heads"]
    loop = c["loop_config"]
    a, b, passes = loop["core_start"], loop["core_end"], loop["num_passes"]

    print("weights by part, in the checkpoint")
    parts = {}
    for name, t in header.items():
        n = t["data_offsets"][1] - t["data_offsets"][0]
        row = parts.setdefault(part(name), {})
        row[t["dtype"]] = row.get(t["dtype"], 0) + n
    for p, row in sorted(parts.items(), key=lambda x: -sum(x[1].values())):
        kinds = ", ".join(f"{d} {n / GIB:.3f}" for d, n in sorted(row.items(), key=lambda x: -x[1]))
        print(f"  {sum(row.values()) / GIB:7.3f} GiB  {p}: {kinds}")
    fp8 = sorted({int(re.search(r"layers\.(\d+)", n)[1]) for n, t in header.items() if n.endswith("w13_weight") and t["dtype"] == "F8_E4M3"})
    print(f"  layers with 8-bit experts: {fp8}, all outside the loop: {all(not a <= l < b for l in fp8)}")

    experts = E * 3 * H * C
    attention = C * HD * (3 * NH + 2 * KV)
    small = sum(parts["routers, gates, norms, convolutions"].values())
    layer = (experts + attention) * Q4
    table = V * C * Q4
    print("\nweights in q4 for text")
    print(f"  {layer / MIB:8.1f} MiB  a layer, of which experts {experts * Q4 / MIB:.1f}")
    print(f"  {layer * L / GIB:8.2f} GiB  {L} layers")
    print(f"  {table / MIB:8.1f} MiB  the head, and as much for the embedding, whose rows can come from the host")
    print(f"  {small / MIB:8.1f} MiB  routers, gates, norms and convolutions as they are")
    print(f"  {(layer * L + 2 * table + small) / GIB:8.2f} GiB  in all")

    order = [*range(a), *[l for _ in range(passes) for l in range(a, b)], *range(b, L)]
    step = order + order[::-1]
    uses = {l: step.count(l) for l in range(L)}
    print(f"\n{len(order)} layer applications forward. A step uses an outer layer {uses[0]} times and a looped one {uses[a]}")

    for T in (512, 1024):
        f = 4 * T
        kept = f * C * len(order)
        blocks = f * C * (L // c["n_layers_per_attn_res_block"] + passes * 3)
        scores = 4 * NH * T * T
        expert = f * K * (2 * H + H + 2 * C)
        logits = f * V
        lora = {r: r * (2 * (C + NH * HD) + 2 * (C + KV * HD)) * L for r in (8, 16)}
        print(f"\n1 x {T} tokens")
        print(f"  kept for the backward pass, each layer recomputed from its input: {kept / MIB:.0f} MiB of inputs, {blocks / MIB:.0f} MiB of block states")
        print(f"  largest buffers: logits {logits / MIB:.0f} MiB, or {logits / (T // 128) / MIB:.0f} in pieces of 128 rows, scores of attention {scores / MIB:.0f}, expert work of a layer {expert / MIB:.0f}")
        for r, n in lora.items():
            print(f"  LoRA of rank {r}: {n:,} weights, {16 * n / MIB:.0f} MiB with gradient and AdamW")
        # Scores, softmax, bias and their gradients, the expert work twice and the head in pieces.
        work = kept + blocks + 6 * scores + 2 * expert + 4 * logits / (T // 128) + 16 * lora[8]
        rest = work + CUDA + small + table
        print(f"  all of that and CUDA, the head and the small weights: {rest / GIB:.2f} GiB")

        # The time of the GPU, from the rate that Qwen3-30B-A3B ran at.
        ours = 2 * T * (len(order) * (K * 3 * H * C + attention) + C * V)
        theirs = 2 * MEASURED_TOKENS * (48 * (8 * 3 * 768 * 2048 + 2048 * 2 * (4096 + 1024)) + 2048 * 151936)
        gpu = MEASURED_S * ours / theirs
        print(f"  the GPU computes for {gpu:.1f} s at the measured rate of Qwen3-30B-A3B")
        print("    layers    GPU  copied a step         seconds a step at 12 and 6 GB/s, copies after the work")
        print("     on it    GiB  which layers stay     (copies while it works)")
        inner, outer = list(range(a, b)), [*range(a), *range(b, L)]
        for n in (24, 20, 16, 12, 8, 4, 0):
            rows = [("all", loads_fixed(step, set(range(L))))] if n == L else [
                ("last ones, no plan", loads_fixed(step, set(range(L - n, L)))),
                ("looped ones first", loads_fixed(step, set((inner + outer)[:n]))),
                ("fewest loads", loads_belady(step, n + 1)),
            ]
            for name, loads in rows:
                gib = rest + layer * (n if n == L else n + 2)  # two windows: one in use, one that fills
                copied = 0 if n == L else loads * layer
                t = [f"{gpu + copied / bus:5.1f} ({max(gpu, copied / bus):4.1f})" for bus in BUS]
                fits = "" if gib <= CARD - GIB else "  over 13.56 GiB"
                print(f"        {n:2}  {gib / GIB:5.2f}  {copied / 1e9:5.1f} GB {name:18}  {t[0]}  {t[1]}{fits}")


main()
