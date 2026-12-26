"""Scores the replies in JOB/data against the sealed rows and says if the job passed. It reads no model.

Run with: python3 score.py JOB            the 500 sealed rows and the marks in JOB/marks.json
          python3 score.py JOB --set dev  the rows of the early check
"""
import argparse
import json
import os
import random
import sys

from lib import HERE, rows

NAMES = {"taught": "after the training", "four": "untrained, 4 examples", "near": "untrained, the 4 most similar",
         "plain": "counting words"}


def f1(counts):
    given, right, wanted = (sum(c[i] for c in counts) for i in range(3))
    return 200 * right / (given + wanted) if given + wanted else 0.0


def main():
    args = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    args.add_argument("job", choices=("injuries", "side-effects"))
    args.add_argument("--set", default="test", choices=("dev", "test"))
    args = args.parse_args()
    folder = os.path.join(HERE, args.job)
    sys.path.insert(0, folder)
    from check import FIELDS, count, parts
    cases = rows(f"{folder}/data/{args.set}.jsonl")
    counts = {}
    for name, title in NAMES.items():
        path = f"{folder}/data/{args.set}-{name}.replies.jsonl"
        if not os.path.exists(path):
            continue
        replies = rows(path)
        # A check of the first rows only has fewer replies.
        if [r["id"] for r in replies] != [c["id"] for c in cases[:len(replies)]] or \
                (args.set == "test" and len(replies) != len(cases)):
            sys.exit(f"{path} does not hold one reply for each row in order. Make it again.")
        counts[name] = [count(r["text"], c) for r, c in zip(replies, cases)]
        whole = sum(g == r == w for g, r, w in counts[name])
        print(f"{title:30} {f1(counts[name]):5.1f}   whole row right {whole} of {len(replies)}")
        print("   " + ", ".join(f"{f} {f1([parts(r['text'], c)[f] for r, c in zip(replies, cases)]):.0f}" for f in FIELDS))
    if args.set == "dev" or "taught" not in counts:
        return
    with open(f"{folder}/marks.json", encoding="utf-8") as f:
        marks = json.load(f)
    missing = [n for n in NAMES if n not in counts]
    if missing:
        sys.exit(f"no verdict: the replies of {', '.join(missing)} are missing")
    score = {n: f1(c) for n, c in counts.items()}
    untrained = max(score["four"], score["near"])
    checks = [(f"at least {marks['score']}", score["taught"], marks["score"]),
              (f"{marks['ahead_of_untrained']} ahead of the untrained model with 4 examples",
               score["taught"] - untrained, marks["ahead_of_untrained"]),
              (f"{marks['ahead_of_plain']} ahead of counting words", score["taught"] - score["plain"], marks["ahead_of_plain"])]
    print()
    for text, got, want in checks:
        print(f"{'yes' if got >= want else 'NO ':4}{text}: {got:.1f}")
    draw = random.Random(0)
    for rival in ("four", "near", "plain"):
        gaps = []
        for _ in range(1000):
            pick = [draw.randrange(len(cases)) for _ in cases]
            gaps.append(f1([counts["taught"][i] for i in pick]) - f1([counts[rival][i] for i in pick]))
        gaps.sort()
        print(f"    ahead of {NAMES[rival]}: 95% of 1,000 draws of the rows lie from {gaps[25]:.1f} to {gaps[974]:.1f}")
    print("PASSED" if all(got >= want for _, got, want in checks) else "DID NOT PASS: do not publish this model")


if __name__ == "__main__":
    main()
