import json


def from_env(env, prefix="APP_"):
    """The settings in the variables that start with `prefix`."""
    out = {}
    for name, text in env.items():
        if not name.startswith(prefix):
            continue
        *path, last = name[len(prefix):].lower().split("__")
        at = out
        for key in path:
            at = at.setdefault(key, {})
        try:
            at[last] = json.loads(text)
        except ValueError:
            at[last] = text
    return out
