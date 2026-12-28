#!/usr/bin/env python3
"""Writes the puzzles of docs/puzzles, five for each round and easy ones first.

    git clone https://github.com/fchollet/ARC-AGI
    python3 scripts/puzzles.py ARC-AGI
    python3 scripts/puzzles.py --answers FILE

The second form writes docs/puzzles/answers.json for ai-recorded.js from what an AI
answered: {"ID": {"tries": [GRID, GRID], "seconds": 1.5}} with grids as arrays of rows.
"""

import json
import sys
from pathlib import Path

OUT = Path(__file__).parent.parent / "docs/puzzles"

ROUNDS = """
66e6c45b fc754716 8fbca751 6ad5bdfd ce039d91
4cd1b7b2 00576224 e633a9e5 84db8fc4 d2acf2cb
af24b4cc 59341089 2c737e39 27f8ce4f 917bccba
68b67ca3 27a77e38 73182012 9c1e755f 67c52801
575b1a71 c8b7cc0f 03560426 48131b3c e5c44e8f
f45f5ca7 34b99a2b 69889d6e 782b5218 90347967
5783df64 ca8de6ea 506d28a5 137f0df0 b0722778
ae58858e 2072aba6 ef26cbf6 0c786b71 626c0bcc
e7dd8335 94414823 64a7c07e 7c8af763 bf32578f
9f27f097 c7d4e6ad a406ac07 f3cdc58f 7e02026e
aa18de87 e69241bd 12eac192 17cae0c1 0692e18c
9c56f360 60c09cac 0becf7df 7ee1c6ea 4e469f39
"""


def text(grid):
    return "/".join("".join(map(str, row)) for row in grid)


def pack(key, grid):
    """Moves each colour so that nobody reads an answer by accident. unpack in grids.js moves it back."""
    n = 7
    for c in key:
        n = (n * 31 + ord(c)) % 2**32
    out = ""
    for c in text(grid):
        if c != "/":
            n = (n * 1103515245 + 12345) % 2**32
            c = str((int(c) + (n >> 16)) % 10)
        out += c
    return out


def puzzle(arc, name):
    task = json.loads((arc / f"data/evaluation/{name}.json").read_text())
    test = task["test"][0]
    return {
        "id": name,
        "train": [[text(p["input"]), text(p["output"])] for p in task["train"]],
        "input": text(test["input"]),
        "answer": pack(name, test["output"]),
    }


def main(args):
    if len(args) == 2 and args[0] == "--answers":
        given = json.loads(Path(args[1]).read_text())
        missing = [name for name in ROUNDS.split() if name not in given]
        if missing:
            sys.exit(f"{args[1]} has no answer for {' '.join(missing)}")
        rows = {
            name: {
                "tries": [pack(f"{name}/{i}", grid) for i, grid in enumerate(given[name]["tries"])],
                "seconds": given[name]["seconds"],
            }
            for name in ROUNDS.split()
        }
        write("answers.json", "{\n" + ",\n".join(f'"{k}":{line(v)}' for k, v in rows.items()) + "\n}\n")
    elif len(args) == 1 and not args[0].startswith("-"):
        write("puzzles.json", "[\n" + ",\n".join(line(puzzle(Path(args[0]), n)) for n in ROUNDS.split()) + "\n]\n")
    else:
        sys.exit(__doc__)


def line(value):
    return json.dumps(value, separators=(",", ":"))


def write(name, body):
    (OUT / name).write_text(body)
    print(f"{OUT / name}: {len(body)} bytes")


if __name__ == "__main__":
    main(sys.argv[1:])
