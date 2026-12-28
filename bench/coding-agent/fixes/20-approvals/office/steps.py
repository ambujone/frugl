def parse(text):
    """The rules as a dict from each step to the set of steps it waits for."""
    rules = {}
    for line in text.splitlines():
        line = line.split("#")[0].strip()
        if not line:
            continue
        step, _, before = line.partition(":")
        names = {b.strip() for b in before.split(",") if b.strip()}
        rules.setdefault(step.strip(), set()).update(names)
        for name in names:
            rules.setdefault(name, set())
    return rules
