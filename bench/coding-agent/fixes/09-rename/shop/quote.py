from .price import net_price


def quote(name, cents):
    """A line for the price list with the price of one and of a hundred."""
    return f"{name}: {net_price(cents, 1)} / {net_price(cents, 100, discount=15)}"
