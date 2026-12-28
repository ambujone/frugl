def balance(lines):
    """The sum of a statement in cents. A line is "date;text;amount"."""
    return sum(int(float(line.split(";")[2]) * 100) for line in lines)
