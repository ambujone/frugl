"""How many of the four codes are right? Every code has to match to its last digit."""
import re

FIELDS = ("nature", "body", "event", "source")


def read(text):
    """The codes of an answer. The first line of a field counts."""
    found = {}
    # An untrained model may write "- **Part of body**: 51" or "1. event code: 4141".
    for name, code in re.findall(r"^\W*(?:\d+[.)]\W*)?(?:part of )?(nature|body|event|source)\b\D*?(\d+)", text.lower(), re.M):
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
