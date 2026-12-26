"""What score.py, rules.py and redact.py share."""
import csv, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))


def table(name):
    """The rows of a CSV file as pairs: the text and its private items, one a line."""
    with open(os.path.join(HERE, name), encoding="utf-8", newline="") as f:
        return [(r["text"], r["private"]) for r in csv.DictReader(f)]


def places(text, answer):
    """Where the items of an answer are in the text, as sorted pairs of start and end that do not overlap."""
    found = []
    items = {i.strip() for i in answer.splitlines()} - {"", "none"}
    for item in sorted(items, key=len, reverse=True):
        # Not inside a longer word or number.
        for m in re.finditer(r"(?<!\w)" + re.escape(item) + r"(?!\w)", text):
            if all(m.end() <= a or m.start() >= b for a, b in found):
                found.append(m.span())
    return sorted(found)


def hidden(text, answer):
    """The letters and digits that are blacked out."""
    return {i for a, b in places(text, answer) for i in range(a, b) if text[i].isalnum()}


def score(rows, answers):
    """Texts that are exactly right and texts with nothing private left."""
    answers = list(answers)
    assert len(answers) == len(rows), f"{len(answers)} answers for {len(rows)} texts"
    right = safe = 0
    for (text, private), answer in zip(rows, answers):
        want, got = hidden(text, private), hidden(text, answer)
        right += want == got
        safe += want <= got
    return right, safe
