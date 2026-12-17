"""Work out a number from a company's yearly report. The data is FinQA under the MIT licence.

Run with: python3 report/prepare.py
It needs tokenizers 0.22 to leave out the pages that are too long.
"""
import collections
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from check import right, value
from lib import counter, download, shuffled, write

FINQA = "https://raw.githubusercontent.com/czyssrs/FinQA/0f16e2867befa6840783e58be38c9efb9229d742/dataset"

SYSTEM = """Read the part of a company's yearly report and answer the question with a calculation. Write one line with numbers from the report and + - * / and brackets, for example:
(5829 - 5735) / 5735
A calculator works it out, so do not write the result. If one number from the report is the answer then write only that number. Write only the calculation."""
NOTES = """Keep in mind:
- A change from one year to another is the later value minus the earlier one. A growth rate or a change in percent is that change divided by the earlier value.
- A share or portion is the part divided by the whole. An average is the sum divided by how many there are.
- Look at the year in the column names. The newest year is not always on the left.
- Keep the unit that the question asks for. If it asks for millions and the report shows millions then use the numbers as they are.
- Write numbers without commas and without a currency sign."""
VAL, DEV, TEST, EXAMPLES = 40, 100, 400, 4
CONTEXT = 1024
CONST = {"const_m1": "(-1)"}
SIGN = {"add": "+", "subtract": "-", "multiply": "*", "divide": "/"}


def calculation(program):
    """'subtract(5829, 5735), divide(#0, 5735)' is '(5829 - 5735) / 5735'. None if a step is not + - * /."""
    steps = []
    for op, a, b in re.findall(r"(\w+)\(([^,()]+),([^,()]+)\)", program):
        if op not in SIGN:
            return None
        sides = []
        for x in (a.strip(), b.strip()):
            if x.startswith("#"):
                if int(x[1:]) >= len(steps):
                    return None
                x = f"({steps[int(x[1:])]})"
            elif x.startswith("const_"):
                x = CONST.get(x, x[6:])
            sides.append(x)
        steps.append(f"{sides[0]} {SIGN[op]} {sides[1]}")
    return steps[-1] if steps else None


def page(x, lines):
    """The report with the given text lines. The table stands where it stood."""
    n = len(x["pre_text"])
    text = lambda a, b: [s.strip() for i, s in enumerate((x["pre_text"] + x["post_text"])) if a <= i < b and i in lines and len(s.strip()) > 2]
    table = [" | ".join(c.strip() for c in r) for r in x["table"]]
    return "\n".join(text(0, n) + table + text(n, 10 ** 6)) + f"\nQuestion: {' '.join(x['qa']['question'].split())}"


def cases(split, count):
    why, out = collections.Counter(), []
    for x in json.load(open(f"source/{split}.json", encoding="utf-8")):
        sum_, gold = calculation(x["qa"]["program"]), x["qa"]["exe_ans"]
        got = value(sum_) if sum_ else None
        if got is None or not isinstance(gold, (int, float)) or gold == 0 or abs(got - gold) > max(1e-4, abs(gold) * 1e-3):
            why["no plain calculation"] += 1
            continue
        everything = set(range(len(x["pre_text"]) + len(x["post_text"])))
        size = lambda lines: count(SYSTEM + page(x, lines) + sum_) + 25
        keep = everything
        if size(keep) > CONTEXT:
            if split != "train":
                why["too long"] += 1
                continue
            # Training only: drop text lines from the end that the answer does not need.
            need = {int(k.split("_")[1]) for k in x["qa"]["gold_inds"] if k.startswith("text_")}
            over = size(keep) - CONTEXT + 10
            for i in sorted(everything - need, reverse=True):
                if over <= 0:
                    break
                line = (x["pre_text"] + x["post_text"])[i].strip()
                keep, over = keep - {i}, over - (count(line) if len(line) > 2 else 0)
            if size(keep) > CONTEXT:
                why["too long"] += 1
                continue
            why["shortened"] += 1
        out.append({"id": x["id"], "input": page(x, keep), "right": sum_, "check": gold, "file": x["filename"]})
    print(split, len(out), dict(why))
    return out


def main():
    os.chdir(HERE)
    for split in ("train", "dev", "test"):
        download(f"{FINQA}/{split}.json", f"source/{split}.json")
    count = counter()
    # A few tiny answers are rounded so much in FinQA that its own calculation is not within 1% of them. They are left out
    # after the shuffle, so the next case in the same order takes the place.
    draw = lambda split: [c for c in shuffled(cases(split, count)) if right(c["right"], c) or print("fails its own check:", c["id"])]
    test, dev = draw("test")[:TEST], draw("dev")[:DEV]
    pages = {c["file"] for c in test + dev}
    learn = [c for c in draw("train") if c["file"] not in pages]
    both = lambda f: {c["file"].rsplit("/", 1)[0] for c in f}
    print("test reports (company and year) that are also in training on another page:", len(both(test) & both(learn)), "of", len(both(test)))
    shown = [c for c in learn if len(c["input"]) < 2200][:EXAMPLES]
    ids = {c["id"] for c in shown}
    learn = [c for c in learn if c["id"] not in ids]
    write("report", SYSTEM, learn[VAL:], learn[:VAL], dev, test, shown, NOTES)


if __name__ == "__main__":
    main()
