"""Scores replies to number puzzles: 1 if the last `Answer:` of a reply is a
sum of the puzzle's numbers, each used once, that makes the target, else 0.

frugl sends one JSON line for each group of replies, {"task": LINE, "replies":
[...]}, and reads one line back. Nothing in a reply runs: the arithmetic is read
as a tree of numbers and + - * /. The replies and scores go to the file that
--log names. --shuffle deals the scores of each group out at random, so that a
run learns nothing from them while the mean of a group stays the same.
"""

import ast
import json
import random
import re
import sys
from fractions import Fraction

OPS = {ast.Add: lambda a, b: a + b, ast.Sub: lambda a, b: a - b,
       ast.Mult: lambda a, b: a * b, ast.Div: lambda a, b: a / b}


def value(node, used):
    """The value of a tree of whole numbers and + - * /. Notes the numbers."""
    if isinstance(node, ast.BinOp) and type(node.op) in OPS:
        return OPS[type(node.op)](value(node.left, used), value(node.right, used))
    if isinstance(node, ast.Constant) and type(node.value) is int:
        used.append(node.value)
        return Fraction(node.value)
    raise ValueError("not a sum")


def score(task, reply):
    answers = re.findall(r"Answer:([^\n]*)", reply)
    text = answers[-1].strip() if answers else ""
    # Longer than any right answer, and too short to nest deep.
    if not re.fullmatch(r"[-+*/() 0-9]{1,60}", text):
        return 0.0
    used = []
    try:
        right = value(ast.parse(text, mode="eval").body, used) == task["target"]
    except (ValueError, SyntaxError, ZeroDivisionError):
        return 0.0
    return float(right and sorted(used) == sorted(task["numbers"]))


def main():
    shuffle, log = "--shuffle" in sys.argv, None
    if "--log" in sys.argv:
        log = open(sys.argv[sys.argv.index("--log") + 1], "a")
    deal = random.Random(0)
    for line in sys.stdin:
        request = json.loads(line)
        rewards = [score(request["task"], r) for r in request["replies"]]
        if shuffle:
            deal.shuffle(rewards)
        if log:
            print(json.dumps({**request, "rewards": rewards}), file=log, flush=True)
        print(json.dumps({"rewards": rewards}), flush=True)


if __name__ == "__main__":
    main()
