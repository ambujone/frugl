from .calendar import HOLIDAYS, days, is_weekend


def leave_days(first, last, holidays=HOLIDAYS, half_days=()):
    """The working days from first to last, both included."""
    if last < first:
        raise ValueError(f"the last day {last} is before the first day {first}")
    work = [d for d in days(first, last) if not is_weekend(d) and d not in holidays]
    halves = sum(1 for d in work if d in half_days)
    return len(work) - halves / 2 if halves else len(work)
