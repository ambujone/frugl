"""Compares the answers of two versions to the same questions.

    python3 pairs.py old.jsonl new.jsonl

Both files come from `frugl score FOLDER --test FILE -o answers.jsonl`.
"""
import csv, json, math, sys

Z = 1.959964


def questions(path):
    """The texts of a table with their right answers, as `frugl new` writes them."""
    rows = list(csv.DictReader(open(path, newline="")))
    answer = lambda r: r["label"] if "label" in r else json.dumps({k: r[k] for k in r if k != "text"}, ensure_ascii=False, separators=(",", ":"))
    return [(r["text"], answer(r)) for r in rows]


def wilson(right, n):
    p = right / n
    middle, half = p + Z * Z / 2 / n, Z * math.sqrt(p * (1 - p) / n + Z * Z / 4 / n / n)
    return (middle - half) / (1 + Z * Z / n), (middle + half) / (1 + Z * Z / n)


def gain(old, new):
    """The 95% range of the gain in points: method 10 of Newcombe 1998 for pairs."""
    n = len(old)
    both, won = sum(a and b for a, b in zip(old, new)), sum(b and not a for a, b in zip(old, new))
    lost = sum(a and not b for a, b in zip(old, new))
    none = n - both - won - lost
    p, q = (both + won) / n, (both + lost) / n
    (l1, u1), (l2, u2) = wilson(both + won, n), wilson(both + lost, n)
    under = math.sqrt((both + won) * (lost + none) * (both + lost) * (won + none))
    over = both * none - won * lost
    phi = 0 if not under else (max(over - n / 2, 0) if over > 0 else over) / under
    low = p - q - math.sqrt(max((p - l1) ** 2 - 2 * phi * (p - l1) * (u2 - q) + (u2 - q) ** 2, 0))
    high = p - q + math.sqrt(max((u1 - p) ** 2 - 2 * phi * (u1 - p) * (q - l2) + (q - l2) ** 2, 0))
    return 100 * low, 100 * high


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    old, new = ([bool(json.loads(line)["correct"]) for line in open(p)] for p in sys.argv[1:])
    if len(old) != len(new):
        sys.exit("the two files do not answer the same questions")
    low, high = gain(old, new)
    print(f"{sum(new)} of {len(new)} right in place of {sum(old)}, {100 * (sum(new) - sum(old)) / len(old):+.1f} points, 95% range {low:+.1f} to {high:+.1f}")
