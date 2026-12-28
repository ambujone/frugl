from .amount import parse_amount


def balance(lines):
    """The sum of a statement in cents. A line is "date;text;amount"."""
    return sum(parse_amount(line.split(";")[2]) for line in lines)
