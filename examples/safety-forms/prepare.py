"""Read a workplace injury report and write its four OIICS 3.0 codes.

Run with: python3 prepare.py
The reports and codes are OSHA's Severe Injury Reports (public domain), as split by Gyde under CC0. Training
reports are from 2024 and the sealed ones from 2025.
"""
import collections
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from lib import EXAMPLES, download, nearest, rows, write

FROM = "https://huggingface.co/datasets/Gydeai/oiics-3.0-injury-coding-bench/resolve/342b409e0ae4649d9ee9361f17835cd963123ec8/"
FILES = {
    "train": ("oiics/data/splits/train.jsonl", "118b774b94bf67281b9e5bee5c9a7b42a55b4cfdf480036cfbbdd3c6bdd99c37"),
    "val": ("oiics/data/splits/val.jsonl", "984101b327ef3abf4c7950407b5cd45414a4f62516b4a653e245610747886f3c"),
    "test": ("oiics/data/splits/test.jsonl", "803b38d7d456238d3833c4a58d61794daa9d3faa521b84883ee39b2a86af4d91"),
    "claude": ("predictions/claude-opus-5-5_test1000.jsonl", "10eaf6bf02e9f03695790aeae8c568a815cdf27c4901a2716dddd4fde934dd72"),
}
FIELDS = {"nature": "nature", "body": "part_of_body", "event": "event", "source": "source"}
SYSTEM = """Code the workplace injury report with OIICS 3.0. Write four lines: nature of the injury, part of body, event and source."""
COMMON = 40  # The codes of each field that the untrained model sees with their meaning.


def case(r):
    return {"id": r["id"], "input": " ".join(r["narrative"].split()),
            "right": "\n".join(f"{name} {r[column]}" for name, column in FIELDS.items())}


def main():
    os.chdir(HERE)
    for name, (path, sha256) in FILES.items():
        download(FROM + path, f"source/{name}.jsonl", sha256)
    raw = {name: rows(f"source/{name}.jsonl") for name in FILES}
    order = lambda part: random.Random(20261226).sample(part, len(part))
    train = order([case(r) for r in raw["train"]])
    held = order([case(r) for r in raw["val"]])
    # 500 of the 1,000 reports of 2025 that Gyde also asked Claude Opus 5.5, so its answers stand beside ours.
    asked = {r["id"] for r in raw["claude"]}
    test = order([case(r) for r in raw["test"] if r["id"] in asked])
    drop = lambda part, pool: [c for c, best in zip(part, nearest(part, pool, 1)) if not best or best[0][0] < 0.7]
    test = drop(test, train + held)[:500]
    dev = drop(held, train)[:300]
    names = {c["id"] for c in dev}
    val = [c for c in held if c["id"] not in names]
    dev = drop(dev, val)

    lines = []
    for name, column in FIELDS.items():
        titles = {r[column]: r[column + "_title"] for r in raw["train"]}
        common = collections.Counter(r[column] for r in raw["train"]).most_common(COMMON)
        lines.append(f"Common codes for {name}: " + "; ".join(f"{c} {' '.join(titles[c].split())}" for c, _ in common))
    hints = "Write each line as the field and the code, as in the examples, and nothing else.\n\n" + "\n".join(lines)
    write(SYSTEM, hints, train[:EXAMPLES], train, val, dev, test)

    titles = {name: {r[column]: " ".join(r[column + "_title"].split()) for r in raw["train"] + raw["val"]}
              for name, column in FIELDS.items()}
    with open("data/titles.json", "w", encoding="utf-8") as f:
        json.dump(titles, f, indent=1, sort_keys=True)


if __name__ == "__main__":
    main()
