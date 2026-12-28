def merge(base, more):
    """`more` put over `base`."""
    out = dict(base)
    out.update(more)
    return out
