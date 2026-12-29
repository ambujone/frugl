#!/usr/bin/env python3
"""Teaches a tiny AI to add. It needs Python and frugl and nothing else.

  python3 add.py                                         # writes the sums to learn from and 1,000 to test
  frugl train add.frugl --seed 20 --portable-gemm --save add.ck
  python3 add.py score                                   # how many of the 1,000 are right?
  python3 add.py 347 586                                 # ask it

FRUGL names the frugl to run. Without it the one on the PATH runs.
"""
import array, json, os, random, struct, subprocess, sys, tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
FRUGL = os.environ.get("FRUGL", "frugl")
EQUALS = 10  # the sign after the digits 0 to 9


def paper(a, b):
    """The sum as on paper: what the AI reads at first and what it has to write."""
    read = [n // 10**k % 10 for n in (a, b) for k in range(3)] + [EQUALS]
    write, carry = [], 0
    for k in range(3):
        carry, digit = divmod(read[k] + read[k + 3] + carry, 10)
        write += [digit, carry]
    return read, write


def test_sums():
    """1,000 sums that are never in the training data."""
    draw = random.Random(1)
    return [(draw.randrange(1000), draw.randrange(1000)) for _ in range(1000)]


def train_sums():
    kept = {frozenset(s) for s in test_sums()}
    draw = random.Random(0)
    sums = ((draw.randrange(1000), draw.randrange(1000)) for _ in range(200_000))
    return [s for s in sums if frozenset(s) not in kept]


def save(path, columns):
    """Writes columns of whole numbers as a safetensors file: name -> rows."""
    head, body = {}, b""
    for name, rows in columns.items():
        data = array.array("i", (n for row in rows for n in row)).tobytes()
        head[name] = {"dtype": "I32", "shape": [len(rows), len(rows[0])], "data_offsets": [len(body), len(body) + len(data)]}
        body += data
    text = json.dumps(head).encode()
    Path(path).write_bytes(struct.pack("<Q", len(text)) + text + body)


def save_sums(path, sums):
    pairs = [paper(a, b) for a, b in sums]
    # It learns every sign of a sum at once, so it reads the ones that it should have written before.
    save(path, {"signs": [read + write[:5] for read, write in pairs], "answer": [write for _, write in pairs]})


def ask(sums):
    """The answers of the AI. It writes one sign, reads it again and writes the next."""
    rows = [paper(a, b)[0] + [0] * 5 for a, b in sums]
    wrote = [[] for _ in sums]
    with tempfile.TemporaryDirectory() as folder:
        asked, told = Path(folder) / "ask.safetensors", Path(folder) / "told.safetensors"
        for k in range(6):
            save(asked, {"signs": rows})
            run = [FRUGL, "predict", str(HERE / "add.frugl"), "--load", str(HERE / "add.ck"), str(asked), "-o", str(told)]
            subprocess.run(run, check=True, stdout=subprocess.DEVNULL)
            raw = told.read_bytes()
            scores = array.array("f", raw[len(raw) - 4 * 60 * len(sums):])
            for i, row in enumerate(rows):
                ten = scores[60 * i + 10 * k : 60 * i + 10 * k + 10]
                wrote[i].append(ten.index(max(ten)))
                if k < 5:
                    row[7 + k] = wrote[i][-1]
    return [w[0] + 10 * w[2] + 100 * w[4] + 1000 * w[5] for w in wrote]


def main():
    if sys.argv[1:] == ["score"]:
        sums = test_sums()
        right = sum(a + b == c for (a, b), c in zip(sums, ask(sums)))
        print(f"{right} of {len(sums)} sums right that it never saw")
    elif len(sys.argv) == 3 and all(n.isdecimal() and int(n) < 1000 for n in sys.argv[1:]):
        a, b = map(int, sys.argv[1:])
        print(f"{a} + {b} = {ask([(a, b)])[0]}")
    elif len(sys.argv) == 1:
        save_sums(HERE / "train.safetensors", train_sums())
        save_sums(HERE / "test.safetensors", test_sums())
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
