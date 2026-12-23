"""Runs the models that `to_torch.rs` wrote and compares their numbers.

Each directory given has a model.py and its model.safetensors, and in
want.safetensors a batch with the loss and the logits that frugl gives for it.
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

    def differ(what, got, want):
        global failed
        assert got.shape == want.shape, f"{path.name}: {what} {got.shape} {want.shape}"
        far = ((got - want).abs().max() / want.abs().max().clamp(min=1e-3)).item()
        bad = not far <= TOLERANCE
        failed |= bad
        print(f"{path.name}: {what} {far:.1e}{' TOO FAR' if bad else ''}")

    for file in path / "want.safetensors", path / "other.safetensors":
        want = load_file(file)
        batch = {k: v.int() if k in ("idx", "tgt") else v for k, v in want.items()}
        # Its tokens can have any name. `image` and `at` have theirs.
        inputs = [batch["idx"]]
        inputs += [batch[k] for k in list(inspect.signature(model.forward).parameters)[1:]]
        differ(f"{file.stem} logits", model(*inputs), want["logits"])
        args = [batch[k] for k in inspect.signature(loss_of).parameters]
        differ(f"{file.stem} loss", loss_of(*args).reshape(1), want["loss"])
    # It trains.
    model.train()
    loss_of(*args).backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())
sys.exit(failed)
