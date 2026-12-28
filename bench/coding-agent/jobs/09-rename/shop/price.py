def calc(count, price, discount):
    """The price of `count` pieces in cents, less a discount in percent."""
    return count * price * (100 - discount) // 100
