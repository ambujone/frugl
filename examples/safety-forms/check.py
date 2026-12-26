"""How many of the four codes are right? Every code has to match to its last digit."""
import re

FIELDS = ("nature", "body", "event", "source")


def read(text):
    """The codes of an answer. The first line of a field counts."""
    found = {}
    for name, code in re.findall(r"^\W*(nature|body|event|source)\W+(\d+)", text.lower(), re.M):
        found.setdefault(name, code)
    return found


def count(answer, case):
    """(given, right, wanted). A missing code is a wrong one, so given is always 4."""
    got, want = read(answer), read(case["right"])
    return len(FIELDS), sum(got.get(f) == want[f] for f in FIELDS), len(FIELDS)


def parts(answer, case):
    """The same for each field."""
    got, want = read(answer), read(case["right"])
    return {f: (1, int(got.get(f) == want[f]), 1) for f in FIELDS}
