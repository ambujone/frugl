"""Train a PyTorch model in a memory budget that holds.

    import frugl
    model = frugl.compile(model, budget="6GiB")

The rest of the script stays as it is.
"""

import functools
import logging

import torch

if not torch.__version__.startswith("2.16."):
    # What follows takes parts of PyTorch that change from one version to the next.
    raise ImportError(
        f"frugl needs PyTorch 2.16 and this is {torch.__version__}. Run `pip install torch==2.16.0`"
    )

from torch._decomp import core_aten_decompositions, decompositions
from torch._dynamo import config
from torch._dynamo.backends.common import aot_autograd
from torch._functorch.aot_autograd import make_boxed_func

from . import memory
from .graph import Step
from .run import Compiled, plans

__all__ = ["backend", "compile", "summary"]

# Operations that frugl writes in a better way than PyTorch's own parts.
OWN = {torch.ops.aten.roll.default}


LAYERS = decompositions._rnn_helper


def rnn_layers(x, hidden, params, biases, count, dropout, train, both_ways, batch_first, layer):
    """The layers of an LSTM, a GRU or an RNN with the dropout between them,
    which PyTorch 2.16 leaves out when it takes them apart."""
    x = x.transpose(0, 1) if batch_first else x
    n, ends = 2 if both_ways else 1, []
    for i in range(count):
        part = slice(i * n, (i + 1) * n)
        x, end = LAYERS(x, hidden[part], params[part], biases, 1, 0.0, train, both_ways, False, layer)
        ends += end
        if dropout and train and i < count - 1:
            x = torch.dropout(x, dropout, True)
    return x.transpose(0, 1) if batch_first else x, ends


def plain_names(module, state, prefix, *_):
    """Takes the `_orig_mod.` of torch.compile out of the names of a state_dict."""
    for name in [k for k in state if k.startswith(f"{prefix}_orig_mod.")]:
        state[prefix + name[len(prefix) + 10 :]] = state.pop(name)


def inner_names(module, state, prefix, *_):
    """Puts it back for load_state_dict()."""
    for name in [k for k in state if k.startswith(prefix) and not k.startswith(f"{prefix}_orig_mod.")]:
        state[f"{prefix}_orig_mod.{name[len(prefix) :]}"] = state.pop(name)


def compile(model, budget=None, accumulate=False):
    """Gives `model` whose training step runs in frugl.

    `model` is a module or a function of tensors. With a `budget` such as
    "6GiB" the step computes some values again, so that weights, gradients,
    optimizer state and working memory stay under it. If that cannot be, the
    first step raises a MemoryError that says what it needs. `accumulate` counts
    a second copy of the gradients, for a script that adds up those of several
    batches.
    """
    config.allow_rnn = True
    # Each new shape is a step of its own. Never go back to PyTorch in silence.
    config.recompile_limit = max(config.recompile_limit, 1024)
    config.accumulated_recompile_limit = max(config.accumulated_recompile_limit, 4096)
    config.fail_on_recompile_limit_hit = True
    config.ignore_logging_functions |= {
        f for n in dir(logging.Logger) if callable(f := getattr(logging.Logger, n)) and not n.startswith("_")
    }
    compiled = torch.compile(model, backend=Backend(budget, accumulate), dynamic=False, fullgraph=True)
    module = isinstance(model, torch.nn.Module)
    step = compiled.forward if module else compiled

    @functools.wraps(step)
    def call(*args, **kwargs):
        # Without gradients there is no step to plan, such as when a model writes text.
        return (step if torch.is_grad_enabled() else model)(*args, **kwargs)

    if not module:
        return call
    compiled.forward = call
    # So a saved file fits the model with and without frugl.
    compiled.register_state_dict_post_hook(plain_names)
    compiled.register_load_state_dict_pre_hook(inner_names)
    return compiled


def backend(gm, inputs, budget=None, accumulate=False):
    """The backend of `torch.compile(model, backend=frugl.backend)`."""
    return Backend(budget, accumulate)(gm, inputs)


def summary():
    """What frugl planned for each step that it compiled, in bytes."""
    return [dict(plan) for plan in plans]


class Backend:
    def __init__(self, budget, accumulate):
        self.options = dict(budget=memory.parse(budget), accumulate=accumulate)

    def __call__(self, gm, inputs):
        compiled = None
        # A script may ask for backward(retain_graph=True). PyTorch reads this at
        # each step too.
        torch._functorch.config.donated_buffer = False

        def partition(joint, _, *, num_fwd_outputs, static_lifetime_input_indices=(), **__):
            nonlocal compiled
            step = Step(joint, num_fwd_outputs)
            own = set(static_lifetime_input_indices or ())
            batch = [n for i, n in enumerate(step.primals) if i not in own]
            compiled = Compiled(step, batch, self.options)
            return compiled.halves()

        aot = aot_autograd(
            fw_compiler=lambda gm, _: make_boxed_func(compiled.forward),
            bw_compiler=lambda gm, _: make_boxed_func(compiled.backward),
            inference_compiler=lambda gm, _: gm,
            partition_fn=partition,
            decompositions={f: how for f, how in core_aten_decompositions().items() if f not in OWN},
        )
        # Attention and LSTMs then come as operations on matrices.
        math = torch.nn.attention.SDPBackend.MATH
        dnn = torch._C._get_mkldnn_enabled()
        torch._C._set_mkldnn_enabled(False)
        decompositions._rnn_helper = rnn_layers
        try:
            with torch.nn.attention.sdpa_kernel(math):
                return aot(gm, inputs)
        finally:
            decompositions._rnn_helper = LAYERS
            torch._C._set_mkldnn_enabled(dnn)
