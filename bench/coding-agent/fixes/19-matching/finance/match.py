def match(invoices, payments):
    """Pairs (payment id, invoice id or None), in the order of the payments.

    A payment pays the first open invoice of its customer with its amount
    that was written on the day of the payment or before. An invoice is paid
    only once.
    """
    waiting = {}
    for i in invoices:
        waiting.setdefault((i["customer"], i["amount"]), []).append(i)
    out = []
    for p in payments:
        mine = waiting.get((p["customer"], p["amount"]), [])
        at = next((k for k, i in enumerate(mine) if i["date"] <= p["date"]), None)
        out.append((p["id"], None if at is None else mine.pop(at)["id"]))
    return out
