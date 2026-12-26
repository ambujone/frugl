"""What the simple methods get on this job, with the same check as the model.

    pip install numpy && python3 baseline.py            # the 300 practice rows
    python3 baseline.py --sealed                        # the 500 sealed rows

The four methods are those of the screening in ../screen/MARKS.md and the code
for them is ../screen/screen.py, so a number here and a number there mean the
same thing. The score is micro F1 over the skill phrases.
"""

import argparse, json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "screen"))

import screen  # noqa: E402  The simple methods, written once.


def rows(name):
    path = os.path.join(HERE, "data", name)
    if not os.path.exists(path):
        raise SystemExit(f"{path} is missing. Run: python3 prepare.py")
    out = []
    for line in open(path, encoding="utf-8"):
        row = json.loads(line)
        tokens = row["question"].split()
        answer = [] if row["answer"] == "none" else row["answer"].split("\n")
        out.append((tokens, marks(tokens, answer)))
    return out


def marks(tokens, answer):
    """Where each phrase of the answer sits in the sentence, as (first, last, kind)."""
    out, used = [], set()
    for phrase in answer:
        words = phrase.split()
        for start in range(len(tokens) - len(words) + 1):
            if tokens[start : start + len(words)] == words and not used & set(range(start, start + len(words))):
                out.append((start, start + len(words), "skill"))
                used |= set(range(start, start + len(words)))
                break
    return out


def scores(train, test):
    golds = [gold for _, gold in test]
    out = {"most frequent": 100.0 * screen.spans(golds, [[]] * len(test))}

    known = {}
    for tokens, gold in train:
        for start, end, kind in gold:
            known.setdefault(tuple(word.lower() for word in tokens[start:end]), kind)
    longest = max((len(words) for words in known), default=1)
    said = []
    for tokens, _ in test:
        lower = [word.lower() for word in tokens]
        found, taken = [], set()
        for width in range(longest, 0, -1):
            for start in range(len(tokens) - width + 1):
                kind = known.get(tuple(lower[start : start + width]))
                if kind and not taken & set(range(start, start + width)):
                    found.append((start, start + width, kind))
                    taken |= set(range(start, start + width))
        said.append(found)
    out["known names"] = 100.0 * screen.spans(golds, said)

    train_x = screen.matrix([" ".join(tokens) for tokens, _ in train])
    test_x = screen.matrix([" ".join(tokens) for tokens, _ in test])
    said = []
    for row, i in zip(test, screen.nearest(train_x, test_x)):  # The phrases of the nearest row, found again here.
        tokens, lower = row[0], [word.lower() for word in row[0]]
        neighbour, found, taken = train[i], [], set()
        for start, end, kind in neighbour[1]:
            words = [word.lower() for word in neighbour[0][start:end]]
            for at in range(len(tokens) - len(words) + 1):
                if lower[at : at + len(words)] == words and not taken & set(range(at, at + len(words))):
                    found.append((at, at + len(words), kind))
                    taken |= set(range(at, at + len(words)))
                    break
        said.append(found)
    out["nearest row"] = 100.0 * screen.spans(golds, said)

    token_x, token_y = [], []
    for tokens, gold in train:
        tags = [0] * len(tokens)
        for start, end, _ in gold:
            for i in range(start, end):
                tags[i] = 1
        token_x.extend(screen.token_features(tokens))
        token_y.extend(tags)
    flat = [feature for tokens, _ in test for feature in screen.token_features(tokens)]
    guess = screen.linear(token_x, np.array(token_y), flat, 2, lopsided=True).argmax(1)
    said, at = [], 0
    for tokens, _ in test:
        tags = ["O" if g == 0 else "B-skill" for g in guess[at : at + len(tokens)]]
        at += len(tokens)
        said.append(screen.span_set(screen.join_runs(tags)))
    out["linear"] = 100.0 * screen.spans(golds, said)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sealed", action="store_true", help="score the 500 sealed rows instead")
    args = parser.parse_args()
    train = rows("train.jsonl")
    test = rows("sealed.jsonl" if args.sealed else "practice.jsonl")
    where = "sealed" if args.sealed else "practice"
    found = scores(train, test)
    print(f"{len(test)} {where} rows, {sum(len(gold) for _, gold in test)} skill phrases in them")
    for name, value in sorted(found.items(), key=lambda pair: -pair[1]):
        print(f"  {name:14} {value:5.1f}")
    best = max(found, key=found.get)
    print(f"the best simple method is {best} with {found[best]:.1f}")
    with open(os.path.join(HERE, "data", f"baseline-{where}.json"), "w", encoding="utf-8") as out:
        json.dump({name: round(value, 1) for name, value in found.items()}, out, indent=1)


if __name__ == "__main__":
    main()
