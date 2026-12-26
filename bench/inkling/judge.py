"""Gives the marks of killtest.md. It plans nothing and picks nothing.

    python3 bench/inkling/judge.py split.txt stack.txt picks.npy

The first two files are what the example `streamed` prints for the two programs
of stand_in.py at 9.79 GiB, with the names of the expert matrices. The third is
what routes.py writes and may be missing.
"""

import sys

GIB, MIB = 2**30, 2**20
CUDA = 512 * MIB
THIRD = 128 * 1152 * 2304 * 18 // 32  # a matrix of 1152 x 2304 for each expert of a layer in q4
LOOP = [l for _ in range(3) for l in range(6, 18)]
FORWARD = [*range(6), *LOOP, *range(18, 24)]


def read(path):
    words = open(path).read().split()
    after = lambda w: int(words[words.index(w) + 1])
    return {w: after(w) for w in ("total", "stays", "windows", "bytes", "flops")}


def fewest(slots):
    """The fewest thirds of a layer that a step of a long run loads with `slots` of them in memory."""
    step = [(l, third) for l in FORWARD + FORWARD[::-1] for third in range(3)]
    order, held, loads = step * 3, set(), 0
    for i, x in enumerate(order):
        if x in held:
            continue
        loads += len(step) <= i < 2 * len(step)
        if len(held) == slots:
            rest = {h: next((j for j in range(i + 1, len(order)) if order[j] == h), len(order)) for h in held}
            held.remove(max(sorted(held), key=rest.get))
        held.add(x)
    return loads


split, stack = read(sys.argv[1]), read(sys.argv[2])
total = split["total"] + CUDA
print(f"1. {total / GIB:.2f} GiB with all that CUDA takes, at most 10.29: {total <= 10.29 * GIB}")
part = split["bytes"] / stack["bytes"]
print(f"2. {split['bytes'] / GIB:.2f} GiB copied against {stack['bytes'] / GIB:.2f}, {part:.2f} of it, at most 0.67: {part <= 2 / 3}")
memory = split["stays"] + split["windows"]
least = fewest(memory // THIRD) * THIRD
print(f"3. {memory / MIB:.0f} MiB for experts at the most. No schedule copies less than {least / GIB:.2f} GiB in that, so {split['bytes'] / least:.2f} times the least, at most 1.10: {split['bytes'] <= 1.1 * least}")
only = fewest((split["stays"] + 3 * THIRD) // THIRD) * THIRD
print(f"   With one layer beside those that stay the least is {only / GIB:.2f} GiB")

if len(sys.argv) > 3:
    import numpy as np

    picks = np.load(sys.argv[3])  # [layers, rows, tokens, picks of a token]
    layers, rows, tokens, _ = picks.shape
    used = lambda x: len(np.unique(x))
    print(f"second idea, Qwen3-30B-A3B, {layers} layers, {rows} rows")
    for t in (512, tokens):
        n = np.array([[used(picks[l, r, :t]) for r in range(rows)] for l in range(layers)])
        out = 1 - n / 128
        print(f"  a row of {t}: {n.mean():.1f} of 128 experts, {out.mean():.1%} left out, by row {[f'{x:.1%}' for x in out.mean(0)]}, by layer {out.mean(1).min():.0%} to {out.mean(1).max():.0%}")
        if t == 512:
            print(f"  pays with 25% left out: {out.mean() >= 0.25}")
    n = np.mean([used(picks[l, :, :512]) for l in range(layers)])
    print(f"  four rows of 512 together: {n:.1f} of 128")
    hit, waste = [], []
    for l in range(layers):
        for r in range(rows):
            guess, real = set(picks[l, r, :512].flat), set(picks[l, r, 512:].flat)
            hit.append(len(guess & real) / len(real))
            waste.append(len(guess - real) / len(guess))
    print(f"  a guess by the 512 tokens before: finds {np.mean(hit):.1%} of the experts, {np.mean(waste):.1%} of its copies are wasted")
