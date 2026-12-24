"""Runs the models that `to_torch.rs` wrote and compares their numbers.

Each directory given has a model.py and its model.safetensors, and in
want.safetensors a batch with the loss, the logits and the gradients that frugl gives for it.
other.safetensors has the same for a batch of another size.
Prints the largest differences and fails if one is more than rounding.
"""

import importlib.util
import inspect
import pathlib
import sys

import torch
from safetensors.torch import load_file

# Of the largest value.
TOLERANCE = 1e-5
# A gradient is the sum of many terms that cancel.
GRADIENT = 1e-4

torch.set_num_threads(1)
failed = False
for path in map(pathlib.Path, sys.argv[1:]):
    spec = importlib.util.spec_from_file_location("model", path / "model.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    name, method, *frozen = (path / "names").read_text().split()
    model = getattr(module, name)().eval()
    model.load_state_dict(load_file(path / "model.safetensors"))
    keeps = [n for n, p in model.named_parameters() if not p.requires_grad]
    assert keeps == frozen, f"{path.name}: {keeps} do not train, in frugl {frozen}"
    loss_of = getattr(model, method)

    def differ(what, got, want, most=TOLERANCE):
        global failed
        assert got.shape == want.shape, f"{path.name}: {what} {got.shape} {want.shape}"
        far = ((got - want).abs().max() / want.abs().max().clamp(min=1e-3)).item()
        bad = not far <= most
        failed |= bad
        print(f"{path.name}: {what} {far:.1e}{' TOO FAR' if bad else ''}")

    for file in path / "want.safetensors", path / "other.safetensors":
        want = load_file(file)
        batch = {k.removeprefix("int "): v.int() if "int " in k else v for k, v in want.items()}
        # Its tokens can have any name. The other fields have theirs.
        names = list(inspect.signature(model.forward).parameters)
        inputs = [batch["idx"] if "idx" in batch else batch[names[0]]]
        inputs += [batch[k] for k in names[1:]]
        differ(f"{file.stem} logits", model(*inputs), want["logits"])
        args = [batch[k] for k in inspect.signature(loss_of).parameters]
        loss = loss_of(*args)
        differ(f"{file.stem} loss", loss.reshape(1), want["loss"])
        model.zero_grad()
        loss.backward()
        for n, p in model.named_parameters():
            if f"grad {n}" not in want:
                # Frozen, or it does not reach the loss.
                assert p.grad is None or not p.grad.any(), f"{path.name}: gradient of {n}"
            else:
                grad = want[f"grad {n}"]
                # The params of another batch are the start of these.
                got = p.grad[tuple(map(slice, grad.shape))]
                differ(f"{file.stem} gradient of {n}", got, grad, GRADIENT)
    # It trains.
    model.train()
    loss_of(*args).backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())
sys.exit(failed)
