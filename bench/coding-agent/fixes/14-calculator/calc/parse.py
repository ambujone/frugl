import re

TOKEN = re.compile(r"\s*(?:(\d+\.?\d*)|([A-Za-z_]\w*)|([-+*/^(),]))")
FUNCTIONS = {"min": min, "max": max}


def tokens(text):
    out, at = [], 0
    text = text.rstrip()
    while at < len(text):
        m = TOKEN.match(text, at)
        if not m:
            raise ValueError(f"cannot read {text[at:]!r}")
        out.append(m[1] or m[2] or m[3])
        at = m.end()
    return out


def evaluate(text, names=None):
    """The value of a formula."""
    p = Parser(tokens(text), names or {})
    value = p.add()
    if p.next() is not None:
        raise ValueError(f"{p.next()!r} is not expected in {text!r}")
    return value


class Parser:
    def __init__(self, ts, names):
        self.ts, self.names, self.at = ts, names, 0

    def next(self):
        return self.ts[self.at] if self.at < len(self.ts) else None

    def take(self, *which):
        t = self.next()
        if t is not None and t in which:
            self.at += 1
            return t
        return None

    def need(self, what):
        if not self.take(what):
            raise ValueError(f"needs {what!r}")

    def add(self):
        value = self.mul()
        while op := self.take("+", "-"):
            right = self.mul()
            value = value + right if op == "+" else value - right
        return value

    def mul(self):
        value = self.minus()
        while op := self.take("*", "/"):
            right = self.minus()
            value = value * right if op == "*" else value / right
        return value

    def minus(self):
        if self.take("-"):
            return -self.minus()
        value = self.atom()
        return value ** self.minus() if self.take("^") else value

    def atom(self):
        if self.take("("):
            value = self.add()
            self.need(")")
            return value
        t = self.next()
        if t is None or not (t[0].isalnum() or t[0] == "_"):
            raise ValueError("needs a value")
        self.at += 1
        if t[0].isdigit():
            return float(t)
        if t in FUNCTIONS and self.take("("):
            values = [self.add()]
            while self.take(","):
                values.append(self.add())
            self.need(")")
            return FUNCTIONS[t](values)
        if t not in self.names:
            raise ValueError(f"unknown name {t}")
        return self.names[t]
