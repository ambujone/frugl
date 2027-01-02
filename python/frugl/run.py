"""A training step that frugl compiled, run on PyTorch's own tensors."""

import ctypes
import json
import os
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import weakref

import torch

from . import memory
from .graph import Step

TYPES = {"f32": torch.float32, "i32": torch.int32, "bool": torch.bool}

# What the small tensors of a script take, such as the numbers that it logs.
SMALL = 2**20

# The plans of all steps and the forward passes that have working memory, by its address.
plans = []
calls = {}


def command():
    """The `frugl` command that came with this package."""
    name = "frugl" + (sysconfig.get_config_var("EXE") or "")
    user = sysconfig.get_path("scripts", sysconfig.get_preferred_scheme("user"))
    own = [os.path.join(folder, name) for folder in (sysconfig.get_path("scripts"), user)]
    found = os.environ.get("FRUGL") or next(filter(os.path.exists, own), shutil.which("frugl"))
    if not found:
        raise RuntimeError("the `frugl` command is not there. Run `pip install frugl`")
    return found


def pytorch():
    """PyTorch's own product of matrices, what sets its threads and what runs a
    function on all of them, or None if it lacks one."""
    folder = os.path.join(os.path.dirname(torch.__file__), "lib")
    for name in ("libtorch_cpu.so", "libtorch_cpu.dylib"):
        try:
            lib = ctypes.CDLL(os.path.join(folder, name))
            return lib.sgemm_, getattr(lib, "MKL_Set_Num_Threads_Local", None), lib.GOMP_parallel
        except (OSError, AttributeError):
            continue
    return None


class Call:
    """One forward pass that waits for its backward pass."""

    def __init__(self, size, tensors, params):
        self.bytes, self.tensors, self.params = size, tensors, params
        self.seen = [(t, t._version) for t in tensors if t is not None]
        self.done = False

    def check(self):
        if self.done:
            raise RuntimeError(
                "frugl runs the backward pass of a step once. Call the model again before another backward()"
            )
        if any(t._version != v for t, v in self.seen):
            raise RuntimeError(
                "a weight, an input or an output of the model was changed in place between the "
                "forward and the backward pass. Change a copy: x = x.clone()"
            )


class Compiled:
    """A step of one shape. The first forward pass plans and compiles it."""

    def __init__(self, step, batch, options):
        self.step = step
        self.batch = batch
        self.options = options
        self.plan = None
        # What of earlier steps was in memory at the worst moment so far.
        self.waiting = self.held = 0

    def size(self, nodes):
        """The bytes of the values of `nodes`."""
        vals = (n.meta.get("val") for n in nodes if isinstance(n, torch.fx.Node))
        return sum(t.nbytes for t in vals if isinstance(t, torch.Tensor))

    def outside(self, params):
        """The bytes beside the plan during the step and all bytes during the
        step of the optimizer, when the working memory of the step is gone."""
        step = self.step
        state, scratch = memory.of_optimizers(params)
        grads = self.size(step.grads)
        # If the model does not give its loss, a cross entropy outside of it
        # makes two more copies of what it gives and may compare it with a target
        # of that size. Of log probabilities it makes one.
        loss = sum(self.size([n]) * (1 if "log_softmax" in str(n.target) else 3) for n in step.to_loss)
        if any(n.meta["val"].dim() == 0 for n in step.to_loss):
            loss = 0
        # These go into the step as copies of another type or order.
        tensors = [(i, n) for i, n in enumerate(step.primals) if self.size([n])]
        copies = self.size(n for i, n in tensors if self.copies(f"in{i}", n.meta["val"]))
        # The backward pass may want a buffer as it was before the model changed it.
        copies += self.size(step.primals[i] for i in step.changed)
        # A script may load the next batch before it lets go of this one.
        both = state + self.size(self.batch) + SMALL + grads * self.options["accumulate"]
        later = self.size(step.primals) + self.size(step.outputs) + grads + scratch
        return both + loss + copies, both + later

    def build(self, primals):
        step, budget = self.step, self.options["budget"]
        beside, later = self.outside([p for p in primals if p.requires_grad])
        args = [command(), "build", None, "--library"]
        names = [line.split()[1].rstrip(":") for line in step.declared]
        for name in names:
            if name.startswith(("late", "grad")):
                args += ["--late", name]
        own = pytorch()
        if own:
            args.append("--caller")
        if budget is not None:
            args += ["--budget", str(max(1024, budget - beside))]
        with tempfile.TemporaryDirectory() as folder:
            args[2] = os.path.join(folder, "step.fgir")
            with open(args[2], "w") as f:
                f.write(step.text())
            run = subprocess.run(args, capture_output=True, text=True)
        if run.returncode:
            raise RuntimeError(f"frugl could not build the step: {run.stderr.strip()}")
        plan = json.loads(run.stdout.splitlines()[-1])
        self.inside, self.beside, self.later = plan.get("smallest", plan.get("total")), beside, later
        self.steps, needs = 0, max(self.inside + beside, later)
        if budget is not None and needs > budget:
            raise MemoryError(
                f"the step does not fit in {memory.show(budget)}. The least that frugl found is "
                f"{memory.show(needs)}. {memory.show(later)} of it are the weights, the gradients "
                f"and the optimizer. Use a larger budget or a smaller batch"
            )
        self.plan = dict(
            promised=needs,
            without_budget=max(plan["without_budget"] + beside, later),
            working=plan["arena"],
            more_work=plan["more_work"],
        )
        self.lib = ctypes.CDLL(plan["library"])
        if own:
            self.lib.step_blas(*own[:2])
        self.team = own and hasattr(self.lib, "step_pool_use") and own[2]
        # The library takes the params first and then the states.
        states = [line.startswith("state") for line in step.declared]
        order = sorted(range(len(names)), key=states.__getitem__)
        self.places = {names[i]: k for k, i in enumerate(order)}
        self.again = {self.places[n] for n in plan["again"]}
        said = f"frugl: the step takes {memory.show(needs)}"
        if plan["more_work"] > 0.0005:
            without = memory.show(self.plan["without_budget"])
            said += f" instead of {without} and computes {100 * plan['more_work']:.1f}% more"
        print(said, file=sys.stderr)
        if step.narrowed:
            print("frugl: what the model computes in float64 is in float32 here", file=sys.stderr)
        plans.append(self.plan)

    def more(self, size, why, how):
        """The step takes `size` more bytes than it promised, because of `why`."""
        budget, needs = self.options["budget"], self.plan["promised"] + size
        if budget is not None and needs > budget:
            raise MemoryError(
                f"{why}, so the step takes {memory.show(needs)}. That is over the budget of "
                f"{memory.show(budget)}. {how}"
            )
        self.plan["promised"] = needs
        print(f"frugl: {why}, so the step takes {memory.show(needs)}", file=sys.stderr)

    def halves(self):
        """The two graphs that AOTAutograd wants. Only their ends matter."""
        step = self.step
        fake = next(n.meta["val"] for n in step.primals if isinstance(n.meta.get("val"), torch.Tensor))
        with fake.fake_mode:
            val = torch.empty(1, dtype=torch.uint8)
        forward = torch.fx.Graph()
        given = {}
        for n in step.primals:
            given[n] = forward.placeholder(n.name)
            given[n].meta = dict(n.meta)
        ends = []
        for n in step.outputs:
            if isinstance(n, torch.fx.Node) and n not in given:
                given[n] = forward.call_function(torch.empty, (1,))
                given[n].meta = dict(n.meta)
            ends.append(given[n] if isinstance(n, torch.fx.Node) else n)
        arena = forward.call_function(torch.empty, (1,), name="arena")
        arena.meta["val"] = val
        forward.output((*ends, arena))
        backward = torch.fx.Graph()
        arena = backward.placeholder("arena")
        arena.meta["val"] = val
        for n in step.tangents:
            backward.placeholder(n.name).meta = dict(n.meta)
        ends = []
        for n in step.grads:
            if isinstance(n, torch.fx.Node):
                end = backward.call_function(torch.empty, (1,))
                end.meta = dict(n.meta)
                ends.append(end)
            else:
                ends.append(None)
        backward.output(tuple(ends))
        return torch.fx.GraphModule({}, forward), torch.fx.GraphModule({}, backward)

    def copies(self, name, t):
        order = self.step.orders.get(name, tuple(range(t.dim())))
        return t.dtype != TYPES[Step.kind(t.dtype)] or not t.permute(order).is_contiguous()

    def fit(self, name, t):
        """`t` as the step reads it: dense, in order and of one of its types."""
        t = t.detach()
        kind = TYPES[Step.kind(t.dtype)]
        if t.dtype != kind:
            if t.dtype == torch.int64 and t.numel():
                low, high = t.aminmax()
                if low < -(2**31) or high >= 2**31:
                    raise OverflowError("an integer of the input does not fit 32 bits")
            t = t.to(kind)
        return t.permute(self.step.orders.get(name, tuple(range(t.dim())))).contiguous()

    def run(self, part, arena, tensors):
        at = (ctypes.c_void_p * len(tensors))(*[t.data_ptr() if t is not None else None for t in tensors])
        if self.team:
            self.lib.step_pool_use(self.team, torch.get_num_threads())
        status = self.lib.step_part(ctypes.c_void_p(arena.data_ptr()), at, part)
        if status:
            raise IndexError(
                "an index is out of range, such as a label or a token that the model lacks, or an "
                "integer does not fit its type or 32 bits"
            )

    @staticmethod
    def empty(shape, order, dtype):
        """Memory for a tensor whose axes are in memory in `order`, if it has its own."""
        order = order or list(range(len(shape)))
        t = torch.empty([shape[k] for k in order], dtype=dtype)
        return t.permute([order.index(k) for k in range(len(shape))])

    def new(self, name, n):
        """Memory for the result `name` of the step, which is `n` in the graph."""
        t = n.meta["val"]
        return self.empty(t.shape, self.step.orders.get(name), TYPES[Step.kind(t.dtype)])

    def forward(self, *primals):
        if self.plan is None:
            self.build(primals)
        if self.steps == 1:
            # A script may make its optimizer after the first step.
            beside, later = self.outside([p for p in primals if p.requires_grad])
            more = max(self.inside + beside, later) - max(self.inside + self.beside, self.later)
            if more > 0:
                self.more(more, "the optimizer takes more than before", "Make it before the first step")
                self.beside, self.later = beside, later
        # After an error the next call looks again.
        self.steps += 1
        waiting = sum(c.bytes for c in calls.values() if not c.done)
        if waiting > self.waiting:
            self.more(
                waiting - self.waiting,
                "an earlier result of a model still waits for backward()",
                "Call backward() on each loss before the next one, or the model in torch.no_grad()",
            )
            self.waiting = waiting
        step, tensors = self.step, [None] * len(self.places)
        for i, t in enumerate(primals):
            if (k := self.places.get(f"in{i}")) is not None:
                tensors[k] = self.fit(f"in{i}", t)
        for i, (name, shape, order, dtype, keep) in enumerate(step.draws):
            t = self.empty(shape, order, dtype if keep is None else torch.bool)
            if keep is not None:
                t.bernoulli_(keep)
            elif name.startswith("randn"):
                t.normal_()
            else:
                t.uniform_()
            if (k := self.places.get(f"draw{i}")) is not None:
                tensors[k] = t.contiguous().to(torch.float32 if keep is None else torch.bool)
        for i, t in enumerate(step.fixed):
            tensors[self.places[f"fixed{i}"]] = self.fit(f"fixed{i}", t)
        outputs = []
        for i, n in enumerate(step.outputs):
            if not isinstance(n, torch.fx.Node):
                outputs.append(n)
                continue
            t = self.new(f"out{i}", n)
            tensors[self.places[f"out{i}"]] = t
            outputs.append(t if t.dtype == n.meta["val"].dtype else None)
        arena = torch.empty(self.plan["working"], dtype=torch.uint8)
        self.run(0, arena, tensors)
        for i, n in enumerate(step.outputs):
            if outputs[i] is None and isinstance(n, torch.fx.Node):
                outputs[i] = tensors[self.places[f"out{i}"]].to(n.meta["val"].dtype)
        # The rest may change or go before the backward pass.
        kept = [t if k in self.again else None for k, t in enumerate(tensors)]
        for i in step.changed:
            # PyTorch writes the new value of a buffer into it after this.
            k = self.places.get(f"in{i}")
            if k in self.again and kept[k].data_ptr() == primals[i].data_ptr():
                kept[k] = kept[k].clone()
        at = arena.data_ptr()
        calls[at] = Call(arena.nbytes, kept, [p for p in primals if p.requires_grad])
        weakref.finalize(arena.untyped_storage(), calls.pop, at, None)
        return (*outputs, arena)

    def backward(self, arena, *tangents):
        step, call = self.step, calls[arena.data_ptr()]
        call.check()
        if not self.options["accumulate"]:
            held = sum(p.grad.nbytes for p in call.params if p.grad is not None)
            if held > self.held:
                self.more(
                    held - self.held,
                    "the gradients of the last step are still there",
                    "Write optimizer.zero_grad() before backward(), or accumulate=True next to "
                    "budget= if you add up the gradients of several batches",
                )
                self.held = held
        tensors = list(call.tensors)
        for i, t in enumerate(tangents):
            if (k := self.places.get(f"late{i}")) is not None:
                tensors[k] = self.fit(f"late{i}", t)
        grads = []
        for i, n in enumerate(step.grads):
            t = None
            if isinstance(n, torch.fx.Node):
                t = tensors[self.places[f"grad{i}"]] = self.new(f"grad{i}", n)
            grads.append(t)
        call.done, call.tensors, call.seen, call.params = True, None, None, None
        self.run(1, arena, tensors)
        return tuple(grads)
