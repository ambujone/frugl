"""Scores the answers of our run in answers.json, or those of your model.

Run with: python3 score.py [ANSWERS.jsonl [ROWS.csv [FROM:TO]]]
"""
import json, os, re, sys

from lib import HERE, score, table


def bare(answer):
    """The items of an answer without bullets and a title, so that a model that was not taught loses nothing by its style."""
    lines = [re.sub(r"^\s*(?:[-*•]|\d+[.)])\s+", "", line).strip(" `") for line in answer.splitlines()]
    return "\n".join(line for line in lines if line and line.lower().rstrip(":") not in ("private items", "none"))


def main():
    if len(sys.argv) < 2:
        rows = table("test.csv")
        with open(os.path.join(HERE, "answers.json"), encoding="utf-8") as f:
            for who, answers in json.load(f).items():
                right, safe = score(rows, map(bare, answers))
                print(f"{who:28} {right:3} of {len(rows)} right, {safe:3} with nothing private left")
        return
    name = sys.argv[2] if len(sys.argv) > 2 else "test.csv"
    start, end = map(int, sys.argv[3].split(":")) if len(sys.argv) > 3 else (0, None)
    rows = table(name)[start:end]
    with open(sys.argv[1], encoding="utf-8") as f:
        answers = {a["line"]: bare(a["text"]) for a in map(json.loads, f)}
    assert len(answers) == len(rows), f"{len(answers)} answers for {len(rows)} texts"
    right, safe = score(rows, [answers[i + 1] for i in range(len(rows))])
    print(f"{right} of {len(rows)} right, {safe} with nothing private left")


if __name__ == "__main__":
    main()
