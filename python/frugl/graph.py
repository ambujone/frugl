"""The graph of a training step that PyTorch gives, as text of frugl's Graph IR."""

import linecache
import operator
import re

import torch
from torch._functorch._aot_autograd.descriptors import InputMutationAOTOutput
from torch.utils._pytree import tree_leaves as flat

from .layers import layers
from .ops import KINDS, LOWER, Builder, Unsupported, Value, args_of, check_integers, is_getitem, text

# Operations that draw random numbers. PyTorch draws them, so a run has those
# of eager PyTorch.
MASKS = ("native_dropout", "bernoulli")
DRAWS = (*MASKS, "rand", "randn", "rand_like", "randn_like")


def order_of(t):
    """The axes of `t` from the one with the largest stride on, if `t` is dense
    in that order and has more than one. Images and the filters of a model in
    `channels_last` are."""
    order = sorted(range(t.dim()), key=lambda k: (-t.stride(k), k))
    return order if not t.is_contiguous() and t.permute(order).is_contiguous() else None


def name_of(node):
    """`add` for `aten.add.Tensor`."""
    schema = getattr(node.target, "_schema", None)
    return schema.name.split("::")[-1] if schema else str(node.target)


def line_of(node):
    """The line of the user's code that `node` is for."""
    places = re.findall(r'File "([^"]+)", line (\d+)', node.meta.get("stack_trace") or "")
    places = [p for p in places if "/torch/" not in p[0] and "<eval_with_key>" not in p[0]]
    if not places:
        return None
    file, line = places[-1]
    code = linecache.getline(file, int(line)).strip()
    return f"{file}:{line}" + (f": {code}" if code else "")


def module_of(node):
    """The path of the module that `node` is in, such as `blocks.3.attn`."""
    stack = node.meta.get("nn_module_stack") or {}
    path = [v[0] for v in stack.values() if isinstance(v, tuple)]
    path = path[-1] if path else ""
    path = re.sub(
        r"\._modules\['(\w+)'\]|\['(\w+)'\]|\[(\d+)\]", lambda m: "." + next(filter(None, m.groups())), path
    )
    return ".".join(
        p for p in path.split(".") if p not in ("self", "L", "fn", "__self__", "_orig_mod", "_modules")
    )


def one_product(graph):
    """Writes a sum of products of matrices as one product of longer matrices.

    The weight of an LSTM has such a sum for its gradient, with a term of the
    size of the weight for each step in time. That many terms would wait in
    memory for the sum.
    """
    aten = torch.ops.aten
    plus, turn = aten.add.Tensor, aten.permute.default

    def is_sum(n):
        given = all(isinstance(a, torch.fx.Node) for a in n.args)
        return n.target is plus and given and len(n.args) == 2 and not n.kwargs and n.meta["val"].dim() == 2

    def terms(n):
        """The terms of the sum `n`, the last one first."""
        todo, found = list(n.args), []
        while todo:
            a = todo.pop()
            if is_sum(a) and len(a.users) == 1 and a.meta["val"].shape == n.meta["val"].shape:
                todo.extend(a.args)
            else:
                found.append(a)
        return found

    def product(n):
        """The product that `n` is and whether it is turned."""
        turned = False
        while n.target is turn:
            turned ^= [k % 2 for k in n.args[1]] == [1, 0]
            n = n.args[0]
        return n, turned

    def make(f, *args):
        n = graph.call_function(f, args)
        vals = torch.fx.node.map_arg(args, lambda a: a.meta["val"])
        n.meta = {**last.meta, "val": f(*vals)}
        return n

    for last in list(graph.nodes):
        if not is_sum(last) or any(map(is_sum, last.users)):
            continue
        found = [product(n) for n in terms(last)]
        size = lambda n: n.meta["val"].numel()
        if len(found) < 3 or any(
            n.target is not aten.mm.default or turned != found[0][1] or sum(map(size, n.args)) >= size(n)
            for n, turned in found
        ):
            continue
        fake = last.meta["val"].fake_mode
        with graph.inserting_before(last), fake:
            left = make(aten.cat.default, [n.args[0] for n, _ in found], 1)
            right = make(aten.cat.default, [n.args[1] for n, _ in found], 0)
            whole = make(aten.mm.default, left, right)
            if found[0][1]:
                whole = make(turn, whole, [1, 0])
        last.replace_all_uses_with(whole)


class Step:
    """The text of a step and how its tensors go in and out.

    The tensors of the graph are, in order, the arguments of the forward pass,
    the random numbers, the outputs of the forward pass, the arguments of the
    backward pass and the gradients.
    """

    def __init__(self, joint, outputs):
        self.joint = joint
        one_product(joint.graph)
        nodes = list(joint.graph.nodes)
        ends = next(n for n in nodes if n.op == "output").args[0]
        given = [n for n in nodes if n.op == "placeholder"]
        for n in given:
            t = n.meta.get("val")
            if isinstance(t, torch.Tensor) and t.device.type != "cpu":
                raise NotImplementedError(
                    f"frugl runs a PyTorch model on the processor and a tensor of this one is on "
                    f'`{t.device}`. Write model.to("cpu") and give it a batch that is there'
                )
        self.primals = [n for n in given if not n.name.startswith("tangents")]
        self.tangents = [n for n in given if n.name.startswith("tangents")]
        self.outputs, self.grads = list(ends[:outputs]), list(ends[outputs:])
        # The outputs that go into the loss. The others are buffers that the
        # model changes, such as the statistics of a batch norm.
        what = next(n for n in nodes if n.op == "output").meta["desc"][:outputs]
        late = [n.meta["desc"].output for n in self.tangents]
        self.to_loss = [n for n, d in zip(self.outputs, what) if d in late]
        buffers = [d.mutated_input for d in what if isinstance(d, InputMutationAOTOutput)]
        self.changed = [i for i, n in enumerate(self.primals) if n.meta["desc"] in buffers]
        self.forward = self.reached(self.outputs)
        self.backward = self.reached(self.grads)
        self.draws = []
        # The tensors that the model's code makes from numbers.
        self.fixed = []
        self.declared = []
        # The order of the axes in memory of each tensor that has its own.
        self.orders = {}
        self.lines = []
        self.g = Builder()
        self.layers = self.cut()
        self.values = {}
        vals = (n.meta.get("val") for n in self.forward | self.backward)
        self.narrowed = any(isinstance(t, torch.Tensor) and t.dtype == torch.float64 for t in vals)
        self.write()

    @staticmethod
    def reached(ends):
        """The nodes that `ends` need."""
        seen, todo = set(), [n for n in ends if isinstance(n, torch.fx.Node)]
        while todo:
            n = todo.pop()
            if n not in seen:
                seen.add(n)
                todo.extend(n.all_input_nodes)
        return seen

    def cut(self):
        """The layer of each operation of the forward pass."""
        read = {i for n in self.backward - self.forward for i in n.all_input_nodes}
        nodes = [n for n in self.joint.graph.nodes if n in self.forward and n.op == "call_function"]
        size = lambda n: sum(
            t.nbytes for t in flat([n.meta.get("val")]) if isinstance(t, torch.Tensor)
        )  # fmt: skip
        return layers(nodes, name_of, size, read) if nodes else {}

    def declare(self, kind, name, t):
        shape = tuple(t.shape)
        if name in self.orders:
            shape = tuple(shape[k] for k in self.orders[name])
        dtype = self.kind(t.dtype)
        if 0 in shape:
            raise Unsupported("a tensor without elements")
        self.declared.append(f"{kind} {name}: {dtype}{text(shape)} = zeros")
        return Value(name, shape, dtype)

    @staticmethod
    def kind(dtype):
        """The type of frugl for `dtype`. It computes in f32 what is in f64."""
        if dtype not in KINDS:
            why = ". frugl trains in float32, so leave out autocast" if dtype.is_floating_point else ""
            raise Unsupported(f"the type {dtype}{why}")
        return KINDS[dtype]

    def given(self, name, t):
        if order := order_of(t):
            self.orders[name] = order
        v = self.declare("param", name, t)
        v = self.g.emit("param", [v], v.shape, v.kind)
        v = self.g.permute(v, [order.index(k) for k in range(t.dim())]) if order else v
        v.dtype = t.dtype
        return v

    def write(self):
        later = [n for n in self.joint.graph.nodes if n in self.backward and n not in self.forward]
        for i, n in enumerate(self.primals):
            if n in self.forward or n in self.backward:
                self.place(n, ", phase=bwd" if n not in self.forward else "")
                self.at(n, lambda n=n, i=i: self.given(f"in{i}", n.meta["val"]))
        for n in self.joint.graph.nodes:
            if n in self.forward:
                self.place(n, "")
                self.at(n, lambda n=n: self.node(n))
            elif n.op == "call_function" and name_of(n) in DRAWS and n not in self.backward:
                # Nothing reads it, but eager PyTorch draws it too.
                self.at(n, lambda n=n: self.node(n))
        for i, n in enumerate(self.outputs):
            self.give(f"out{i}", n)
        for i, n in enumerate(self.tangents):
            if n in self.backward:
                self.place(n, ", phase=bwd")
                self.at(n, lambda n=n, i=i: self.given(f"late{i}", n.meta["val"]))
        for n in later:
            self.place(n, ", phase=bwd")
            self.at(n, lambda n=n: self.node(n))
        for i, n in enumerate(self.grads):
            self.give(f"grad{i}", n)

    def place(self, n, phase):
        module = module_of(n)
        said = re.sub(r"[^\w./]", "_", f"{module or 'step'}/{n.name}")
        layer = "" if phase or n not in self.layers else f", layer={self.layers[n]}"
        self.g.loc = f' loc("{said}"{layer}{phase})'

    def at(self, n, f):
        """Keeps the value of `n`, or says which line of the user it is for."""
        if n in self.values or n.op == "output":
            return
        try:
            self.values[n] = f()
        except Unsupported as e:
            raise self.error(n, e) from None
        except (KeyError, AttributeError, TypeError, IndexError, ValueError, AssertionError) as e:
            raise self.error(n, Unsupported(f"this form of it ({type(e).__name__}: {e})")) from e

    def error(self, n, why):
        at = line_of(n)
        target = str(n.target) if n.op == "call_function" else n.name
        where = f"\n  {at}" if at else ""
        module = module_of(n)
        inside = f" in `{module}`" if module else ""
        return NotImplementedError(f"frugl cannot run `{target}`{inside} yet: {why}{where}")

    def give(self, name, n):
        """The state `name` takes the value of `n`."""
        if not isinstance(n, torch.fx.Node):
            return
        t = n.meta["val"]
        if name.startswith("grad") and t.dtype != torch.float32:
            raise NotImplementedError(f"frugl trains weights in float32, not {t.dtype}: model.float()")
        v = self.g.expand(self.g.to(self.values[n], self.kind(t.dtype)), tuple(t.shape))
        # PyTorch copies a gradient that is not in the order of its weight.
        if name.startswith("grad") and (order := self.orders.get(name.replace("grad", "in"))):
            self.orders[name] = order
            v = self.g.permute(v, order)
        self.declare("state", name, t)
        self.lines.append(f"update {name} = {v.name}")

    def node(self, n):
        if n.op != "call_function":
            if n.op != "get_attr":
                raise Unsupported(f"a `{n.op}`")
            t = operator.attrgetter(n.target)(self.joint)
            if t.numel() == 0:
                return self.result(t)
            self.fixed.append(t)
            return self.given(f"fixed{len(self.fixed) - 1}", self.fixed[-1])
        if is_getitem(n):
            return self.values[n.args[0]][n.args[1]]
        name = name_of(n)
        val = n.meta.get("val")
        if name in DRAWS:
            return self.draw(n, name, val)
        if name not in LOWER:
            raise Unsupported("frugl has no such operation")
        out = [self.result(t) for t in val] if isinstance(val, (list, tuple)) else self.result(val)
        args = args_of(n, lambda x: self.values[x])
        v = check_integers(self.g, args, out, LOWER[name](self.g, args, out))
        for o, got in zip(out, v) if isinstance(out, list) else [(out, v)]:
            used = o is not None and got is not None
            if used and (got.shape != o.shape or got.kind != o.kind) and 0 not in o.shape:
                raise Unsupported(f"internal error: {got.kind}{got.shape} for {o.kind}{o.shape}")
            if used and got.dtype is None:
                got.dtype = o.dtype
        return v

    def result(self, t):
        if t is None:
            return None
        if not isinstance(t, torch.Tensor):
            raise Unsupported("a value that is known only when the step runs")
        if not all(isinstance(k, int) for k in t.shape):
            raise Unsupported("a shape that is known only when the step runs")
        return Value("", tuple(t.shape), self.kind(t.dtype), dtype=t.dtype)

    def draw(self, n, name, val):
        g, args = self.g, dict(zip((a.name for a in n.target._schema.arguments), n.args))
        kind = torch.bool if name in MASKS else torch.float32
        t = val[0] if isinstance(val, (list, tuple)) else val
        keep = None
        if name == "native_dropout":
            x = self.values[args["input"]]
            # PyTorch draws in the order that the input has in memory.
            t = args["input"].meta["val"]
            if args["train"] is False or args["p"] == 0:
                return [x, g.const(1, x.shape, "bool")]
            if args["p"] == 1:
                return [g.const(0, x.shape), g.const(0, x.shape, "bool")]
            keep = 1 - args["p"]
        elif name == "bernoulli":
            keep = n.args[1] if len(n.args) > 1 else n.kwargs.get("p")
            if keep is None:
                raise Unsupported("a mask whose chance is a tensor")
        self.draws.append((name, tuple(t.shape), order_of(t), t.dtype, keep))
        mask = self.given(f"draw{len(self.draws) - 1}", torch.empty(t.shape, dtype=kind, device="meta"))
        if name == "native_dropout":
            return [g.where(mask, g.mul(x, 1 / keep), 0), mask]
        return g.to(mask, self.kind(t.dtype))

    def text(self):
        return "\n".join([*self.declared, "", *self.g.lines, "", *self.lines, ""])
