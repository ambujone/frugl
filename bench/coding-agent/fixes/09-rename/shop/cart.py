from .price import net_price


class Cart:
    def __init__(self, discount=0):
        self.discount = discount
        self.items = []

    def add(self, name, cents, count=1):
        self.items.append((name, cents, count))

    def total(self):
        return sum(net_price(cents, n, discount=self.discount) for _, cents, n in self.items)
