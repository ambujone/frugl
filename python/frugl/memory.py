"""What a training step needs beside its plan."""

import gc
import re
import weakref

import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves

UNITS = {"": 1, "B": 1, "KB": 10**3, "MB": 10**6, "GB": 10**9, "TB": 10**12}
UNITS |= {"KIB": 2**10, "MIB": 2**20, "GIB": 2**30, "TIB": 2**40}


def parse(budget):
    """The bytes of a budget such as `"6GiB"`, or None without one."""
    if budget is None or isinstance(budget, int):
        return budget
    m = re.fullmatch(r"\s*([\d.]+)\s*([A-Za-z]*)\s*", str(budget))
    if not m or m[2].upper() not in UNITS:
        raise ValueError(f'budget={budget!r} is no size. Write a number with a unit: budget="6GiB"')
    return int(float(m[1]) * UNITS[m[2].upper()])


def show(n):
    for unit in ("B", "KiB", "MiB"):
        if n < 1024:
            break
        n /= 1024
    else:
        unit = "GiB"
    return f"{n:.0f} {unit}" if unit == "B" else f"{n:.2f} {unit}"


def storages(tensors):
    """The bytes of the memory of `tensors`, each once."""
    seen = {t.untyped_storage()._cdata: t.untyped_storage().nbytes() for t in tensors}
    return sum(seen.values())


class Peak(TorchDispatchMode):
    """Counts the bytes of the tensors that operations make, as they come and go."""

    def __init__(self):
        super().__init__()
        self.live = self.most = 0
        self.known = set()

    def know(self, t):
        s = t.untyped_storage()
        if s._cdata not in self.known:
            self.known.add(s._cdata)
            self.add(s.nbytes())
            weakref.finalize(s, self.drop, s._cdata, s.nbytes())

    def add(self, n):
        self.live += n
        self.most = max(self.most, self.live)

    def drop(self, key, n):
        self.known.discard(key)
        self.live -= n

    def __torch_dispatch__(self, f, types, args=(), kwargs=None):
        out = f(*args, **(kwargs or {}))
        for t in tree_leaves(out):
            if isinstance(t, torch.Tensor):
                self.know(t)
        return out


def optimizers_of(params):
    """The optimizers that have one of `params` so far."""
    ids = {id(p) for p in params}
    return [
        o
        for o in gc.get_objects()
        # A wrapper of an optimizer, such as that of accelerate, lacks its own fields.
        if issubclass(type(o), torch.optim.Optimizer)
        and "param_groups" in o.__dict__
        and any(id(p) in ids for group in o.param_groups for p in group["params"])
    ]


def of_optimizers(params):
    """The bytes of the state of all optimizers of `params` and the most that
    the step of one takes for a moment. Parameters without an optimizer yet are
    taken to get Adam."""
    found = optimizers_of(params)
    have = {id(p) for o in found for group in o.param_groups for p in group["params"]}
    rest = [p for p in params if id(p) not in have] if not found else []
    sizes = [like_adam(rest), *map(of_optimizer, found)]
    return sum(state for state, _ in sizes), max(scratch for _, scratch in sizes)


def like_adam(params):
    return 2 * storages(params), 2 * max((p.nbytes for p in params), default=0)


def of_optimizer(found):
    """The bytes of the state of an optimizer and those that its step takes."""
    params = [p for group in found.param_groups for p in group["params"]]
    if isinstance(found, torch.optim.LBFGS):
        # Two vectors for each step that it remembers and what it makes of them.
        size = storages(params)
        return (2 * found.param_groups[0]["history_size"] + 6) * size, 5 * size
    if not type(found).__module__.startswith("torch.optim."):
        # Its step may hold on to the real weights, such as that of a wrapper
        # with another optimizer inside. So take Adam's or what is there by now.
        held = [t for s in found.state.values() for t in tree_leaves(s) if isinstance(t, torch.Tensor)]
        state, scratch = like_adam(params)
        return max(state, storages(held)), scratch
    try:
        groups, copies = [], []
        for group in found.param_groups:
            own = [torch.nn.Parameter(torch.empty_like(p, device="meta")) for p in group["params"]]
            for p, q in zip(group["params"], own):
                q.grad = torch.empty_like(q) if p.requires_grad else None
            copies += own
            groups.append({**group, "params": own})
        twin = type(found).__new__(type(found))
        twin.__dict__.update({k: v for k, v in found.__dict__.items() if "hook" not in k})
        torch.optim.Optimizer.__init__(twin, groups, dict(found.defaults))
        with torch.no_grad():
            # The first step makes the state and the second one only uses it.
            step = type(found).step
            while hasattr(step, "__wrapped__"):  # These call the user's hooks.
                step = step.__wrapped__
            step(twin)
            state = [t for s in twin.state.values() for t in tree_leaves(s) if isinstance(t, torch.Tensor)]
            size = storages(state)
            with Peak() as peak:
                peak.known = {
                    t.untyped_storage()._cdata
                    for t in [*state, *copies, *(q.grad for q in copies if q.grad is not None)]
                }
                step(twin)
        # Some operations on lists of tensors make copies that no mode sees.
        lists = any(group.get("foreach") for group in found.param_groups)
        return size, peak.most + 2 * lists * max(p.nbytes for p in params)
    except Exception:
        return like_adam(params)
