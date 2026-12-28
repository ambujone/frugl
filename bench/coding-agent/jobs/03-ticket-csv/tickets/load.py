def load(text):
    """The tickets of an export as a list of dicts, one for each row."""
    lines = text.strip().split("\n")
    names = lines[0].split(",")
    return [dict(zip(names, line.split(","))) for line in lines[1:]]
