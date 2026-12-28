from calendar import monthrange
from datetime import date

MONTHS = {"month": 1, "quarter": 3, "year": 12}


def due_dates(start, count=None, every="month", until=None):
    """The dates of a contract: the first `count` or those up to `until`."""
    if every not in MONTHS:
        raise ValueError(f"every={every!r} is none of {', '.join(MONTHS)}")
    if count is None and until is None:
        raise ValueError("needs a count or a last date")
    out = []
    while count is None or len(out) < count:
        year, month = divmod(start.month - 1 + len(out) * MONTHS[every], 12)
        year, month = start.year + year, month + 1
        day = date(year, month, min(start.day, monthrange(year, month)[1]))
        if until is not None and day > until:
            break
        out.append(day)
    return out
