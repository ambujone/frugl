"""Prints what the standing orders of a month cost."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from shop import calc

ORDERS = [("paper", 40, 399, 10), ("toner", 3, 8900, 0), ("pens", 200, 55, 25)]


def main():
    for name, count, cents, discount in ORDERS:
        print(name, calc(count, cents, discount))
    print("total", sum(calc(*order[1:]) for order in ORDERS))


if __name__ == "__main__":
    main()
