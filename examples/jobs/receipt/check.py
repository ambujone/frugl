"""Is the answer right? Every item must be there with its count, name and price, and the total. Nothing may be added."""
import re
from collections import Counter


def read(text):
    """The items and the total of an answer. Case, spaces and punctuation in names and the digit grouping do not matter."""
    items, total = Counter(), None
    for line in text.strip().splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) == 2 and cells[0].lower() == "total":
            total = amount(cells[1])
        elif len(cells) == 3:
            count = re.fullmatch(r"(\d+)\s*x?", cells[0].lower())
            items[(int(count[1]) if count else cells[0], re.sub(r"[\W_]+", "", cells[1].lower()), amount(cells[2]))] += 1
    return items, total


def amount(text):
    text = re.sub(r"[.,]\d{2}$", "", re.sub(r"[^\d.,-]", "", text))
    return re.sub(r"[.,]", "", text)


def right(answer, case):
    return read(answer) == read(case["right"])
