from fractions import Fraction


def solve(a, b):
    """The x with a @ x = b."""
    n = len(a)
    for i in range(n):
        a[i] = [Fraction(v) for v in a[i]]
        b[i] = Fraction(b[i])
    for i in range(n):
        for j in range(i + 1, n):
            f = a[j][i] / a[i][i]
            for k in range(i, n):
                a[j][k] -= f * a[i][k]
            b[j] -= f * b[i]
    x = [Fraction(0)] * n
    for i in reversed(range(n)):
        rest = sum(a[i][k] * x[k] for k in range(i + 1, n))
        x[i] = (b[i] - rest) / a[i][i]
    return x
