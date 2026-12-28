from functools import partial

from .price import calc as price_of

bulk = partial(price_of, 100)


def quote(name, cents):
    """A line for the price list with the price of one and of a hundred."""
    return f"{name}: {price_of(1, cents, 0)} / {bulk(cents, 15)}"
