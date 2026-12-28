import csv


def read(path):
    with open(path, newline="") as f:
        return [(r["date"], r["category"], float(r["amount"])) for r in csv.DictReader(f)]


def by_category(rows):
    """The sum of each category, the largest first."""
    sums = {}
    for _, category, amount in rows:
        sums[category] = sums.get(category, 0) + amount
    return dict(sorted(sums.items(), key=lambda kv: (-kv[1], kv[0])))


def table(sums):
    lines = [f"{name:<12}{amount:>10.2f}" for name, amount in sums.items()]
    return "\n".join(lines + [f"{'total':<12}{sum(sums.values()):>10.2f}"])
