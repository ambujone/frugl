import re
from dataclasses import replace
from datetime import timedelta

from .ticket import PRIORITIES

PAUSE = timedelta(hours=48)


def key(ticket):
    subject = " ".join(ticket.subject.lower().split())
    return ticket.customer, re.sub(r"^((re|fwd?): ?)+", "", subject)


def merge_duplicates(tickets):
    """One new ticket for each group of tickets that say the same."""
    out, open_groups = [], {}
    for t in sorted(tickets, key=lambda t: (t.created, t.id)):
        k = key(t)
        merged, last = open_groups.get(k, (None, None))
        if merged is None or t.created - last > PAUSE:
            merged = replace(t, tags=[])
            out.append(merged)
        merged.priority = max(merged.priority, t.priority, key=PRIORITIES.index)
        merged.tags += [tag for tag in dict.fromkeys(t.tags) if tag not in merged.tags]
        open_groups[k] = merged, t.created
    return out
