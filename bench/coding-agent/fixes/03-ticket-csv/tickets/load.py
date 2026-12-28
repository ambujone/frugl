import csv
import io


def load(text):
    """The tickets of an export as a list of dicts, one for each row."""
    rows = [r for r in csv.reader(io.StringIO(text, newline="")) if r]
    if not rows:
        return []
    names = [n.strip().lower() for n in rows[0]]
    for n, row in enumerate(rows[1:], 1):
        if len(row) != len(names):
            raise ValueError(f"row {n} has {len(row)} fields, the header has {len(names)}")
    return [dict(zip(names, row)) for row in rows[1:]]
