from decimal import Decimal

from .money import cents


def line_total(line):
    """Net, tax and gross of one line: {"price": 9.99, "count": 3, "rate": 19}."""
    net = cents(Decimal(str(line["price"])) * line["count"])
    tax = cents(net * Decimal(str(line["rate"])) / 100)
    return {"net": net, "tax": tax, "gross": net + tax}


def invoice_total(lines):
    """The sums over all lines."""
    totals = [line_total(l) for l in lines]
    return {k: sum((t[k] for t in totals), cents(0)) for k in ("net", "tax", "gross")}
