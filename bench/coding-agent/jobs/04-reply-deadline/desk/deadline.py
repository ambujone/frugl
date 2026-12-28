from datetime import timedelta


def deadline(created, hours):
    """The time by which a ticket from `created` needs a first reply."""
    return created + timedelta(hours=hours)
