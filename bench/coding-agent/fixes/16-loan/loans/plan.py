from fractions import Fraction

from .rounding import round_cents


def schedule(cents, percent, months):
    """The plan for paying back a loan, one dict for each month."""
    r = Fraction(percent) / 1200
    if cents < 1 or months < 1 or r < 0:
        raise ValueError("needs a loan, one month or more and a rate of 0 or more")
    payment = round_cents(cents * r / (1 - (1 + r) ** -months) if r else Fraction(cents, months))
    plan, balance = [], cents
    for month in range(1, months + 1):
        interest = round_cents(balance * r)
        paid = payment if month < months else balance + interest
        principal = paid - interest
        balance -= principal
        plan.append({"month": month, "payment": paid, "interest": interest, "principal": principal, "balance": balance})
    return plan


def total_interest(plan):
    return sum(p["interest"] for p in plan)
