from collections import Counter

from .load import load


def by_status(text):
    """How many tickets have each status."""
    return dict(Counter(t["status"] for t in load(text)))
