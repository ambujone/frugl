import re


def tokens(text):
    return re.findall(r"\d+\.?\d*|[-+*/()]", text)


def evaluate(text):
    """The value of a formula with + - * / and brackets."""
    ts = tokens(text)
    value, rest = add(ts)
    return value


def add(ts):
    value, ts = mul(ts)
    while ts and ts[0] in "+-":
        right, rest = mul(ts[1:])
        value = value + right if ts[0] == "+" else value - right
        ts = rest
    return value, ts


def mul(ts):
    value, ts = atom(ts)
    while ts and ts[0] in "*/":
        right, rest = atom(ts[1:])
        value = value * right if ts[0] == "*" else value / right
        ts = rest
    return value, ts


def atom(ts):
    if ts[0] == "(":
        value, ts = add(ts[1:])
        return value, ts[1:]
    return float(ts[0]), ts[1:]
