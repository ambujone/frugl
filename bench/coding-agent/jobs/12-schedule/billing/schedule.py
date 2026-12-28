def due_dates(start, count):
    """The first `count` dates of a contract that is billed each month."""
    out, day = [], start
    for _ in range(count):
        out.append(day)
        if day.month == 12:
            day = day.replace(year=day.year + 1, month=1)
        else:
            day = day.replace(month=day.month + 1)
    return out
