from datetime import timedelta

from . import hours as work


def deadline(created, hours):
    """The time by which a ticket from `created` needs a first reply."""
    left = timedelta(hours=hours)
    at = created
    while True:
        midnight = at.replace(hour=0, minute=0, second=0, microsecond=0)
        opens = midnight + timedelta(hours=work.OPENS)
        closes = midnight + timedelta(hours=work.CLOSES)
        if at.weekday() in work.WORKDAYS and at < closes:
            at = max(at, opens)
            if at + left <= closes:
                return at + left
            left -= closes - at
        at = midnight + timedelta(days=1)
