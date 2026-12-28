import re

CURRENCY = r"(?:€|\$|£|EUR|USD|GBP|CHF)"
NUMBER = re.compile(
    r"(?P<whole>\d+|\d{1,3}(?P<sep>[ ,.'])\d{3}(?:(?P=sep)\d{3})*)"
    r"(?:(?!(?P=sep))[.,](?P<part>\d{1,2}))?"
)


def parse_amount(text):
    """An amount as whole cents."""
    t = re.sub(rf"^{CURRENCY}|{CURRENCY}$", "", text.strip(), count=1).strip()
    negative = False
    for shape in (r"-(.*)", r"(.*)-", r"\((.*)\)"):
        if m := re.fullmatch(shape, t):
            negative, t = True, m[1].strip()
            break
    m = NUMBER.fullmatch(t)
    if not m:
        raise ValueError(f"{text!r} is no amount")
    whole = re.sub(r"\D", "", m["whole"])
    cents = int(whole) * 100 + int((m["part"] or "").ljust(2, "0"))
    return -cents if negative else cents
