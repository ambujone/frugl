from .env import from_env
from .merge import merge


def load(defaults, file, env):
    return merge(merge(defaults, file), from_env(env))
