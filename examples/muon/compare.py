#!/usr/bin/env python3
"""Trains the nanoGPT of ../nanogpt with AdamW and with Muon and prints the
tables of README.md.

Run ../shakespeare/fetch.sh first. From the folder that holds `examples`:

    python3 examples/muon/compare.py

It makes 17 runs of 2,000 steps: a sweep of the learning rate of each
optimizer on seed 100, then both tuned optimizers on seeds 0, 1 and 2. It
keeps the log of each run in --logs and reuses a log that is complete, so a
second call only prints the tables. It also prints the time per step that
the runs took on this machine.
"""

import argparse
import os
import re
import subprocess
import sys
from decimal import ROUND_HALF_UP, Decimal

HERE = os.path.dirname(os.path.abspath(__file__))
EXAMPLES = os.path.dirname(HERE)
ADAMW_SWEEP = ["5e-4", "1e-3", "2e-3", "4e-3", "8e-3", "1.6e-2"]
MUON_SWEEP = ["0.005", "0.01", "0.02", "0.04", "0.08"]
TUNING_SEED = 100
SEEDS = [0, 1, 2]
STEPS = [200, 500, 1000, 1500, 2000]
TARGETS = ["2.2", "2.0", "1.9", "1.8"]


def replace_once(src, old, new):
    assert src.count(old) == 1, f"expected `{old}` once"
    return src.replace(old, new)


def tenth(lr):
    return f"{float(lr) / 10:g}"


def program(adamw_lr, muon_lr):
    """The source of one run, with the data paths made absolute."""
    if muon_lr is None:
        with open(os.path.join(EXAMPLES, "nanogpt", "nanogpt.frugl")) as f:
            src = f.read()
        src = replace_once(src, "eval      every 250", "eval      every 100")
        src = replace_once(
            src,
            "AdamW(lr = 1e-3, min_lr = 1e-4,",
            f"AdamW(lr = {adamw_lr}, min_lr = {tenth(adamw_lr)},",
        )
    else:
        with open(os.path.join(HERE, "nanogpt.frugl")) as f:
            src = f.read()
        src = replace_once(
            src,
            "AdamW(lr = 4e-3, min_lr = 4e-4,",
            f"AdamW(lr = {adamw_lr}, min_lr = {tenth(adamw_lr)},",
        )
        src = replace_once(
            src,
            "Muon(lr = 0.01, min_lr = 1e-3)",
            f"Muon(lr = {muon_lr}, min_lr = {tenth(muon_lr)})",
        )
    text = os.path.join(EXAMPLES, "shakespeare") + os.sep
    return src.replace('"../shakespeare/', '"' + text)


def run(args, seed, adamw_lr, muon_lr=None):
    """Validation loss by step and seconds per training step of one run."""
    name = f"adamw{adamw_lr}" + (f"_muon{muon_lr}" if muon_lr else "") + f"_seed{seed}"
    log = os.path.join(args.logs, name + ".txt")
    if not (os.path.exists(log) and "steps in" in open(log).read()):
        path = os.path.join(args.logs, name + ".frugl")
        with open(path, "w") as f:
            f.write(program(adamw_lr, muon_lr))
        print(f"training {name}", file=sys.stderr)
        with open(log, "w") as out:
            subprocess.run(
                [args.frugl, "train", path, "--seed", str(seed)],
                stdout=out, stderr=subprocess.STDOUT, check=True,
            )
    val, per_step = {}, None
    for line in open(log):
        m = re.match(r"\s*(\d+)\s+[\d.]+\s+val ([\d.]+)", line)
        if m:
            val[int(m.group(1))] = Decimal(m.group(2))
        m = re.match(r"(\d+) steps in ([\d.]+) s", line)
        if m:
            per_step = float(m.group(2)) / int(m.group(1))
    return val, per_step


def r3(x):
    return str(Decimal(x).quantize(Decimal("0.001"), ROUND_HALF_UP))


def best(runs):
    return min(runs, key=lambda lr: runs[lr][0][2000])


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--frugl", default="frugl", help="the frugl command")
    p.add_argument("--logs", default="muon-logs", help="folder for the logs")
    args = p.parse_args()
    os.makedirs(args.logs, exist_ok=True)

    adamw = {lr: run(args, TUNING_SEED, lr) for lr in ADAMW_SWEEP}
    a = best(adamw)
    muon = {lr: run(args, TUNING_SEED, a, lr) for lr in MUON_SWEEP}
    m = best(muon)

    print(f"| AdamW lr | {' | '.join(ADAMW_SWEEP)} |")
    print("|---" * (len(ADAMW_SWEEP) + 1) + "|")
    print(f"| Validation | {' | '.join(r3(adamw[lr][0][2000]) for lr in ADAMW_SWEEP)} |")
    print()
    print(f"| Muon lr, with AdamW at {a} | {' | '.join(MUON_SWEEP)} |")
    print("|---" * (len(MUON_SWEEP) + 1) + "|")
    print(f"| Validation | {' | '.join(r3(muon[lr][0][2000]) for lr in MUON_SWEEP)} |")
    print()

    sides = {
        "AdamW": [run(args, s, a) for s in SEEDS],
        "Muon": [run(args, s, a, m) for s in SEEDS],
    }
    print("| Step | AdamW | Muon |")
    print("|---|---|---|")
    for step in STEPS:
        cells = []
        for runs in sides.values():
            xs = [val[step] for val, _ in runs]
            cells.append(f"{r3(sum(xs) / len(xs))} ({r3(min(xs))} to {r3(max(xs))})")
        print(f"| {step} | {' | '.join(cells)} |")
    print()
    print("| Target | AdamW | Muon |")
    print("|---|---|---|")
    for target in TARGETS:
        cells = []
        for runs in sides.values():
            first = [
                min((s for s, x in val.items() if x <= Decimal(target)), default="-")
                for val, _ in runs
            ]
            cells.append(", ".join(map(str, first)))
        print(f"| {target} | {' | '.join(cells)} |")
    print()
    for side, runs in sides.items():
        mean = sum(t for _, t in runs) / len(runs)
        print(f"{side}: {mean * 1000:.1f} ms per training step on this machine")


if __name__ == "__main__":
    main()
