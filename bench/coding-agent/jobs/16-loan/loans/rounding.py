from fractions import Fraction
from math import floor


def round_cents(amount):
    """A Fraction, Decimal or int as whole cents, half a cent up."""
    return floor(Fraction(amount) + Fraction(1, 2))
