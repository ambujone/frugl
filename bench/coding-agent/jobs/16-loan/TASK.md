Write `schedule(cents, percent, months)` in `loans/plan.py`. It returns the plan for paying back a loan, one dict for each month: `{"month": 1, "payment": ..., "interest": ..., "principal": ..., "balance": ...}`, all whole cents (`int`).

- The interest of a month is the balance before it times `percent` / 100 / 12, rounded with `round_cents` from `loans/rounding.py`.
- The payment is the same each month: balance * r / (1 - (1 + r) ** -months) with r = percent / 100 / 12, rounded with `round_cents`. With 0 percent it is the loan divided by the months.
- The payment covers the interest first and the rest is the principal, which lowers the balance.
- The last payment is what is still owed, so that the last balance is exactly 0.

`percent` is a string or an int and has to be worked with exactly, so do not use floats. Also add `total_interest(plan)`. A loan, a rate or a number of months that makes no sense (a loan or months below 1, a rate below 0) raises `ValueError`.
