from .calendar import HOLIDAYS, days, is_weekend


def leave_days(first, last, holidays=HOLIDAYS):
    """The working days from first to last, both included."""
    total = (last - first).days + 1
    weekend = sum(1 for d in days(first, last) if is_weekend(d))
    free = sum(1 for d in holidays if first <= d <= last)
    return total - weekend - free
