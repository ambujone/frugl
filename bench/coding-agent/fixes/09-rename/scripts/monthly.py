"""Prints what the standing orders of a month cost."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from shop import net_price

ORDERS = [("paper", 40, 399, 10), ("toner", 3, 8900, 0), ("pens", 200, 55, 25)]


def main():
    total = 0
    for name, count, cents, discount in ORDERS:
        cost = net_price(cents, count, discount=discount)
        total += cost
        print(name, cost)
    print("total", total)


if __name__ == "__main__":
    main()
