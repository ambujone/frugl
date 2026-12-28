`match(invoices, payments)` in `finance/match.py` finds the invoice that each payment pays. With the 30,000 invoices and payments of a real month it runs for many minutes.

Make it fast enough for 30,000 of each within 5 seconds. The results have to stay exactly the same, also the order of the list and which invoice is taken if several fit. Neither list may change.
