"""Scores what an agent printed: 1 if its answer is right, else 0."""
import json
import re
import sqlite3
import sys
from pathlib import Path

DB = sqlite3.connect(Path(__file__).with_name("shop.db"))
NAMES = [n for (n,) in DB.execute("select name from products union select category from products")]
GIVEN = re.compile(rf"\b(?:{'|'.join(NAMES)})\b|-?\d+(?:\.\d+)?", re.I)


def given(text):
    """The names and the numbers in `text`, in order."""
    found = GIVEN.findall(text.replace(",", ""))
    return [f.lower() if f.lower() in NAMES else float(f) for f in found]


def right(task, text):
    """The answer is the first name or number that the question does not have."""
    asked, said = given(task["prompt"]), given(text)
    answer = next((s for s in said if s not in asked), said[-1] if said else None)
    if isinstance(answer, float) and isinstance(task["answer"], (int, float)):
        return abs(answer - task["answer"]) < 0.01
    return answer == task["answer"]


if __name__ == "__main__":
    for line in sys.stdin:
        r = json.loads(line)
        rewards = [float(right(r["task"], reply)) for reply in r["replies"]]
        print(json.dumps({"rewards": rewards}), flush=True)
