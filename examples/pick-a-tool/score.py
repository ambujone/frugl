"""Counts right answers. Right means the right tool with every argument the user gave and no other.

Run with: python3 score.py runs/taught-test.jsonl
"""
import json, re, sys


def plain(value):
    """Capitals, spaces and most punctuation do not count, as on the Berkeley leaderboard."""
    return re.sub(r"[ ,./\-_*^]", "", str(value)).lower().replace("'", '"')


def listed(value):  # A few answers of BFCL stand without their list.
    return value if isinstance(value, list) else [value]


def same(got, want):
    if isinstance(want, dict):  # Each value is the list of answers that count. "" in it means it can be left out.
        return (isinstance(got, dict) and set(got) <= set(want) and
                all(any(same(got[k], w) for w in listed(want[k])) if k in got else "" in listed(want[k]) for k in want))
    if isinstance(want, list):
        return isinstance(got, list) and len(got) == len(want) and all(map(same, got, want))
    if isinstance(want, str):
        return not isinstance(got, (dict, list)) and plain(got) == plain(want)
    return type(got) in ((int, float) if type(want) in (int, float) else (type(want),)) and got == want


def right(call, want):
    """call: {"name", "arguments"} or None for a reply without a call. want: the same from the test."""
    if call is None or want is None:
        return call is want
    return call["name"] == want["name"] and same(call["arguments"], want["arguments"])


def rows(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def report(name, cases):
    """cases: a list of (call, want)."""
    n, tool = len(cases), sum((c and c["name"]) == (w and w["name"]) for c, w in cases)
    some = [(c, w) for c, w in cases if w is None]
    line = f"{name}: {sum(right(c, w) for c, w in cases)} of {n} right, the right tool in {tool}"
    print(line + (f", none said in {sum(c is None for c, _ in some)} of {len(some)}" if some else ""), flush=True)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("Name the files with the answers, such as: python3 score.py runs/taught-test.jsonl")
    for path in sys.argv[1:]:
        report(path, [(r["call"], r["right"]) for r in rows(path)])
