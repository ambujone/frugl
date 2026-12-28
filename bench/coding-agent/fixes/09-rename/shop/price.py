def net_price(price, count, *, discount=0):
    """The price of `count` pieces in cents, less a discount in percent."""
    if not 0 <= discount <= 100:
        raise ValueError(f"a discount of {discount}% is not between 0 and 100")
    return count * price * (100 - discount) // 100
