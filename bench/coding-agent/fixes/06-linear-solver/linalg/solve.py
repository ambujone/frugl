from fractions import Fraction


class Singular(ValueError):
    """The system has no solution or more than one."""


def solve(a, b):
    """The x with a @ x = b."""
    n = len(a)
    if len(b) != n or any(len(row) != n for row in a):
        raise ValueError(f"needs {n} equations with {n} unknowns and {n} results")
    rows = [[Fraction(v) for v in [*row, r]] for row, r in zip(a, b)]
    for i in range(n):
        p = next((j for j in range(i, n) if rows[j][i]), None)
        if p is None:
            raise Singular("the system has no single solution")
        rows[i], rows[p] = rows[p], rows[i]
        rows[i] = [v / rows[i][i] for v in rows[i]]
        for j in range(n):
            if j != i:
                f = rows[j][i]
                rows[j] = [v - f * w for v, w in zip(rows[j], rows[i])]
    return [row[n] for row in rows]
