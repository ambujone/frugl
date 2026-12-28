from .merge import merge


def load(defaults, file):
    return merge(defaults, file)
