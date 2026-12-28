from .money import cents


def line_total(line):
    """Net, tax and gross of one line: {"price": 9.99, "count": 3, "rate": 19}."""
    net = float(line["price"]) * line["count"]
    tax = net * float(line["rate"]) / 100
    return {"net": cents(net), "tax": cents(tax), "gross": cents(net + tax)}


def invoice_total(lines):
    """The sums over all lines."""
    net = sum(float(l["price"]) * l["count"] for l in lines)
    tax = sum(float(l["price"]) * l["count"] * float(l["rate"]) / 100 for l in lines)
    return {"net": cents(net), "tax": cents(tax), "gross": cents(net + tax)}
