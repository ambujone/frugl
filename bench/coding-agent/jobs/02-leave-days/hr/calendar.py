from datetime import date, timedelta

HOLIDAYS = {
    date(2026, 1, 1),
    date(2026, 4, 3),
    date(2026, 4, 6),
    date(2026, 5, 1),
    date(2026, 10, 3),  # a Saturday
    date(2026, 12, 25),
    date(2026, 12, 26),  # a Saturday
}


def days(first, last):
    """Every date from first to last, both included."""
    while first <= last:
        yield first
        first += timedelta(days=1)


def is_weekend(day):
    return day.weekday() >= 5
