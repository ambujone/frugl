#!/usr/bin/env python3
"""Keeps the measured numbers of the pages the same as in bench/numbers.json.

    python3 scripts/numbers.py           # after a change of bench/numbers.json: writes its numbers into the pages
    python3 scripts/numbers.py --check   # what CI runs

The check proves that the pages agree with that file. It does not prove that a number is still
true: only a new measurement does. It sees only the places that the file lists.

An entry quotes the words of a page around its numbers, with the name of a value in braces for
each number. The page itself has no marks. A space in the words stands for any space or line
break of the page. In the words
    {frugl}        is the number as the file has it
    {frugl:.1f}    is that number rounded to one digit after the point
    {frugl<torch}  is by how many percent the first is less than the second
"""
import json, pathlib, re, sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
FILE = "bench/numbers.json"
FIELDS = ("what", "machine", "date", "versions", "how", "values", "pages")
HOLE = re.compile(r"\{(\w+)(?:<(\w+)|:(\.\d+f))?\}")
NUMBER = r"((?<![\d.,])\d(?:[\d.,]*\d)?)"


def shown(entry, hole):
    """The number that belongs in a pair of braces."""
    name, other, digits = hole.groups()
    for key in filter(None, (name, other)):
        if key not in entry["values"]:
            sys.exit(f"{FILE}: {entry['id']} quotes {hole[0]} but has no value `{key}`. Add it to its values.")
    text = entry["values"][name].split()[0]
    number = float(text.replace(",", ""))
    if other:
        less = 100 - 100 * number / float(entry["values"][other].split()[0].replace(",", ""))
        if less < 0.5:
            sys.exit(f"{FILE}: {entry['id']} quotes {hole[0]} but `{name}` is not less than `{other}`. Change the words on the page.")
        return f"{less:.0f}"
    return format(number, digits) if digits else text


def pattern(words):
    """The words as a regex with a group for each number."""
    parts = [r"(?:\s|&nbsp;)+".join(map(re.escape, part.split(" "))) for part in HOLE.split(words)[::4]]
    return re.compile(NUMBER.join(parts))


def main():
    check = "--check" in sys.argv
    entries = json.loads((ROOT / FILE).read_text())["entries"]
    pages, wrong = {}, []
    for entry in entries:
        for field in FIELDS:
            if not entry.get(field):
                sys.exit(f"{FILE}: {entry['id']} has no `{field}`. Add it.")
        used = set()
        for page, quotes in entry["pages"].items():
            pages.setdefault(page, (ROOT / page).read_text())
            for words in quotes:
                text = pages[page]
                holes = list(HOLE.finditer(words))
                right = [shown(entry, hole) for hole in holes]
                used.update(name for hole in holes for name in hole.groups()[:2])
                found = list(pattern(words).finditer(text))
                if not found:
                    now = iter(right)
                    wrong.append(f"{page} does not say `{HOLE.sub(lambda _: next(now), words)}` ({entry['id']}). "
                                 f"Write that on the page or change the words in {FILE}.")
                elif not check and len({match.groups() for match in found}) > 1:
                    lines = ", ".join(str(text.count("\n", 0, match.start()) + 1) for match in found)
                    wrong.append(f"{page} has the words `{words}` ({entry['id']}) with different numbers in lines {lines}. "
                                 f"Quote more words in {FILE} or correct the page.")
                for match in reversed(found):
                    for i in range(len(right), 0, -1):
                        if match[i] == right[i - 1]:
                            continue
                        if check:
                            line = text.count("\n", 0, match.start(i)) + 1
                            wrong.append(f"{page}:{line} says {match[i]} and {FILE} says {right[i - 1]} "
                                         f"({entry['id']}, {holes[i - 1][0]}). Correct the one that is wrong.")
                        else:
                            pages[page] = pages[page][:match.start(i)] + right[i - 1] + pages[page][match.end(i):]
        if unused := entry["values"].keys() - used:
            sys.exit(f"{FILE}: no page of {entry['id']} quotes {', '.join(sorted(unused))}. Quote it or remove it.")
    if wrong:
        sys.exit("\n".join(wrong))
    if not check:
        for page, text in pages.items():
            (ROOT / page).write_text(text)


main()
