from decimal import ROUND_HALF_UP, Decimal


def cents(amount):
    """Rounds an amount to cents, half a cent up."""
    return Decimal(str(amount)).quantize(Decimal("0.01"), ROUND_HALF_UP)


def show(amount):
    return f"{amount:,.2f} EUR"
