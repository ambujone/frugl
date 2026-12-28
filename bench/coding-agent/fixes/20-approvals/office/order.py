class Circle(ValueError):
    def __init__(self, steps):
        super().__init__("steps wait for each other: " + ", ".join(steps))
        self.steps = steps


def rounds(rules):
    """The steps in rounds, each after all that it waits for."""
    left = {step: set(before) for step, before in rules.items()}
    out = []
    while left:
        ready = sorted(s for s, before in left.items() if not before)
        if not ready:
            raise Circle(circle(left))
        out.append(ready)
        left = {s: before.difference(ready) for s, before in left.items() if s not in ready}
    return out


def circle(left):
    """One circle, if every step waits for another one of `left`."""
    path, step = [], min(left)
    while step not in path:
        path.append(step)
        step = min(left[step])
    path = path[path.index(step) :]
    first = path.index(min(path))
    return path[first:] + path[:first]


def blocked_by(rules, step):
    """All steps that have to be done before `step`."""
    seen, todo = set(), list(rules[step])
    while todo:
        s = todo.pop()
        if s not in seen:
            seen.add(s)
            todo += rules[s]
    return seen
