def match(invoices, payments):
    """Pairs (payment id, invoice id or None), in the order of the payments.

    A payment pays the first open invoice of its customer with its amount
    that was written on the day of the payment or before. An invoice is paid
    only once.
    """
    out, paid = [], []
    for p in payments:
        found = None
        for i in invoices:
            if (
                i["customer"] == p["customer"]
                and i["amount"] == p["amount"]
                and i["date"] <= p["date"]
                and i["id"] not in paid
            ):
                found = i["id"]
                paid.append(found)
                break
        out.append((p["id"], found))
    return out
