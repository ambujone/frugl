def fill(letter, fields):
    """The letter with every {{name}} replaced by its field."""
    for name, value in fields.items():
        letter = letter.replace("{{" + name + "}}", str(value))
    return letter
