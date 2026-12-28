"""Counts what reading a long prompt costs with experts in the memory of the computer.

    python3 bench/coding-agent/count.py

Everything it prints is worked out and nothing is measured, but for the 88 tokens a second
of a T4 that it is held against. The sizes are those of Qwen/Qwen4-35B-A3B (created
2026-12-03) in q4. Which experts a prompt picks is drawn at random. Their popularity is
fitted to the hit rates that bench/expert-cache/MARKS.md traced on the model itself: drawn
tokens hit a cache of each of its seven sizes within 3.4 points of the trace.
"""

import random

LAYERS, EXPERTS, PICKS = 40, 256, 8
EXPERT = 3 * 2048 * 512 * 18 / 32  # bytes of an expert in q4
# What the prompt program multiplies for a token without the experts, in multiply-adds,
# and the kernels of a call. Both are from its plan.
OTHER, LAUNCHES = 1.95e9, 3642
IN_EXPERTS = LAYERS * PICKS * 3 * 2048 * 512
# Rates of a T4: its memory as in bench/expert-cache/MARKS.md, the matmuls in f16 as
# crates/frugl-plan/src/host.rs has them and a launch.
MEMORY, OPS, LAUNCH = 80e9, 8e12, 5e-6
# Rows of an expert come in few at a time, which cuBLAS multiplies more slowly. Nobody
# measured by how much, so this is a guess.
FEW_ROWS = 3e12


def popular(rng):
    """The chance of each expert of each layer."""
    layers = []
    for _ in range(LAYERS):
        w = [1 / (k + 12) ** 2.5 for k in range(EXPERTS)]
        rng.shuffle(w)
        layers.append(w)
    return layers


def picked(rng, weights, tokens):
    """The experts that `tokens` tokens pick in a layer."""
    total = sum(weights)
    # The chance that none of the tokens picks an expert.
    return [e for e, w in enumerate(weights) if rng.random() > (1 - min(1, PICKS * w / total)) ** tokens]


def loads(chunk, slots, by_pass, calls=6):
    """The experts that a call copies to the card once the cache is full, and those it
    picks. The oldest leaves or, `by_pass`, first the oldest that the last pass over the
    layers did not use and then the newest."""
    rng = random.Random(1)
    layers, order, copied, used = popular(rng), {}, [], []
    for call in range(calls):
        n = u = 0
        for l, w in enumerate(layers):
            now, clock = [(l, e) for e in picked(rng, w, chunk)], call * LAYERS + l
            u += len(now)
            miss = [e for e in now if e not in order]
            n += len(miss)
            for e in now:
                order.pop(e, None)
            newest = list(order)
            for _ in range(max(0, len(order) + len(now) - slots)):
                oldest = next(iter(order))
                stale = order[oldest] < clock - LAYERS
                order.pop(oldest if stale or not by_pass else newest.pop())
            order.update((e, clock) for e in now)
        copied.append(n)
        used.append(u)
    return copied[-1], used[-1]


def seconds(chunk, slots, bus, by_pass):
    """The seconds of a call by what they go to."""
    copied, used = loads(chunk, slots, by_pass)
    pairs = chunk * PICKS * LAYERS
    t = {"copies": copied * EXPERT / bus, "launches": LAUNCHES * LAUNCH, "others": 2 * OTHER * chunk / OPS}
    if chunk * PICKS > 8 * EXPERTS:
        # Each expert is unpacked to f16 once and multiplies all of its rows.
        values = 3 * 2048 * 512
        t["experts"] = 2 * IN_EXPERTS * chunk / FEW_ROWS + used * (EXPERT + 2 * 2 * values) / MEMORY
        t["launches"] += used * 4 * LAUNCH
    else:
        # Each token reads the matrices of its experts by itself.
        t["experts"] = pairs * EXPERT / MEMORY
    return t, copied, used


def sparse(chunk, before, context=32768):
    """The seconds that a call takes longer with a context of more than 2,051 tokens, with
    `before` tokens read: 10 layers score blocks of 4 tokens and find the best 512 of them
    in 11 rounds of 7 places each, and then read the keys in two parts."""
    rows, blocks = 10 * chunk, context / 4
    picks = rows * 4 * (11 * 7 * blocks + 9 * context) / MEMORY
    attention = 2 * rows * 2 * 8 * (before + chunk) * 256 * 3 / OPS
    return picks + attention + 1490 * LAUNCH


def session(slots, bus, first=13000, more=400):
    """The seconds to read a first prompt and then `more` tokens, as frugl reads them: in
    chunks of 2048, and an end of up to 1024 tokens in calls of 64."""

    def read(at, end):
        t = 0
        while at < end:
            chunk = 64 if end - at <= 1024 else 2048
            t += sum(seconds(chunk, slots, bus, True)[0].values()) + sparse(chunk, at)
            at += chunk
        return t

    return read(0, first), read(first, first + more)


def line(what, chunk, slots, by_pass):
    out = []
    for bus in (6e9, 12e9):
        t, copied, used = seconds(chunk, slots, bus, by_pass)
        out.append(chunk / sum(t.values()))
    t, copied, used = seconds(chunk, slots, 6e9, by_pass)
    parts = ", ".join(f"{k} {v:.2f}" for k, v in t.items())
    read = (chunk * PICKS * LAYERS if chunk * PICKS <= 8 * EXPERTS else used) * EXPERT / chunk
    print(
        f"{what:34} {chunk:5} {slots:5} {used:6} {copied:6} {copied * EXPERT / chunk / 1e6:7.1f}"
        f" {read / 1e6:7.1f} {out[0]:6.0f} {out[1]:6.0f}   {parts}"
    )
    return out


if __name__ == "__main__":
    print(
        f"{'':34} chunk slots  picks copies  MB/tok  MB/tok   tokens/s at   seconds of a call at 6 GB/s\n"
        f"{'':34} {'':5} {'':5} {'':6} {'':6} {'PCIe':>7} {'card':>7} {'6':>6} {'12 GB/s':>7}"
    )
    slow, fast = line("6.5 GiB, as measured", 256, 2974, False)
    says = "explains" if slow / 1.25 <= 88 <= fast * 1.25 else "does not explain"
    line("13 GiB, as it is", 256, 6899, False)
    line("13 GiB, by the pass", 256, 6899, True)
    for chunk, slots in [(512, 6870), (1024, 6802), (2048, 6673)]:
        line("13 GiB, the oldest leaves", chunk, slots, False)
        best = line("13 GiB, by the pass", chunk, slots, True)
    print(f"The count {says} the 88 tokens a second that were measured at 6.5 GiB.")
    print(f"13,000 tokens in chunks of 2048: {13000 / best[0]:.0f} s at 6 GB/s, {13000 / best[1]:.0f} s at 12 GB/s")
    print("With 32,768 tokens of context, 13 GiB hold 5831 experts:")
    for bus in (6e9, 12e9):
        first, more = session(5831, bus)
        print(f"  at {bus / 1e9:.0f} GB/s the first 13,000 tokens take {first:.0f} s and 400 more {more:.1f} s")
