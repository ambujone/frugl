import re

FIELD = re.compile(r"\\\{\{|\{\{\s*(\w+)\s*((?:\|\s*\w+(?:\s*\"[^\"]*\")?\s*)*)\}\}")
STEP = re.compile(r"\|\s*(\w+)(?:\s*\"([^\"]*)\")?")


class MissingFields(KeyError):
    def __init__(self, names):
        super().__init__(", ".join(names))
        self.names = names


def fill(letter, fields):
    """The letter with every {{name}} replaced by its field."""
    missing = []

    def value(m):
        if m[1] is None:
            return "{{"
        text = str(fields[m[1]]) if m[1] in fields else None
        for word, other in STEP.findall(m[2]):
            if word == "or":
                text = text or other
            elif word in ("upper", "lower"):
                text = text and getattr(text, word)()
            else:
                raise ValueError(f"unknown word {word} for the field {m[1]}")
        if text is None:
            if m[1] not in missing:
                missing.append(m[1])
            return ""
        return text

    out = FIELD.sub(value, letter)
    if missing:
        raise MissingFields(missing)
    return out
