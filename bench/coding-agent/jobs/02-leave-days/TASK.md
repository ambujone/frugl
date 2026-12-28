`leave_days` in `hr/leave.py` tells how many days of leave a request costs. Two people reported wrong numbers:

- A public holiday on a Saturday or Sunday makes the request one day cheaper than it should be.
- A request whose last day is before its first day costs a negative number of days. It should raise `ValueError`.

Fix both. Also add an optional argument `half_days=()`, a collection of dates on which the person only takes half a day off. Such a date costs 0.5 if it is a working day in the request, else nothing. The result is an `int` if no half day counts and a `float` otherwise.
