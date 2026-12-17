"""Is the answer right? The action and every detail must be the same as the label. Nothing may be added."""
import re
from collections import Counter


def read(text):
    line = next((x for x in text.strip().strip("`").splitlines() if x.strip()), "")
    action, _, rest = line.partition(":")
    details = Counter()
    for part in filter(str.strip, rest.split(";")):
        name, _, value = part.partition("=")
        details[(name.strip().lower(), re.sub(r"[^\w]+", " ", value.lower()).strip())] += 1
    return action.strip().lower(), details


def right(answer, case):
    return read(answer) == read(case["right"])
