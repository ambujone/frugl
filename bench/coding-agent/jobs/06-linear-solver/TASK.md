`solve(a, b)` in `linalg/solve.py` solves a system of linear equations with exact fractions. It fails with `ZeroDivisionError` for some systems that have a solution, such as `solve([[0, 1], [1, 0]], [2, 3])`.

- Make it solve every square system with exactly one solution.
- Raise `linalg.solve.Singular` (a new subclass of `ValueError`) if the system has none or more than one.
- Raise `ValueError`, but not `Singular`, if `a` is not square or `b` has another length.
- Do not change the lists of the caller. At the moment `solve` does.

The result stays a list of `Fraction`.
