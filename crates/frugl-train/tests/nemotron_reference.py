"""Writes what Hugging Face transformers computes for small Nemotron-H models
with the layers of Nemotron-Labs-Cascade-3-30B-A3B and Nemotron-3-Nano-4B, for
the check in crates/frugl-train/tests/nemotron.rs.

    python nemotron_reference.py cascade-3 nano-4b > nemotron_golden.json
    python nemotron_reference.py all-kinds > nemotron_kinds_golden.json

It needs no weights file: value i of a tensor is `value(name, i)` of
qwen3_moe_reference.py. Needs torch and transformers.

The models are those of nemotron_configs.json, next to this file: small ones with
the layers of each program of examples/nemotron and one with every kind of layer
and other sizes. For each the JSON holds the `logits` of the tokens
(i * 7 + 3) % V in 2 rows of 20, row by row, and the 8 tokens that greedy
decoding adds to each of `prompts`, in `greedy`. `loss` is that of the batch with
a LoRA update of rank 16 on each linear layer that the program adapts, whose
targets are the tokens (i * 5 + 1) % V. In "all-kinds" that is what `frugl new`
adapts: MLPs and shared experts too and no `out_proj`. `grads` holds the gradient in float64 of
each LoRA tensor: its norm and 3 of its values, evenly spaced from the first.
"""

import json
import math
import pathlib
import sys

import torch
from transformers import NemotronHConfig, NemotronHForCausalLM

from qwen3_moe_reference import value

V, B, T, NEW, RANK = 32, 2, 20, 8, 16
PROMPTS = [[3, 10, 17], [5], list(range(9, 20))]
ADAPTED = ("in_proj", "out_proj", "q_proj", "k_proj", "v_proj", "o_proj")
NEW_ADAPTED = ("in_proj", "q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj")
MODELS = json.loads((pathlib.Path(__file__).parent / "nemotron_configs.json").read_text())


class Lora(torch.nn.Module):
    """A linear layer with a LoRA update, scaled by 2 as the programs do."""

    def __init__(self, name, base):
        super().__init__()
        self.base = base
        for x, shape in [("a", (RANK, base.in_features)), ("b", (base.out_features, RANK))]:
            flat = [value(f"{name}.lora_{x}", i) for i in range(math.prod(shape))]
            p = torch.tensor(flat, dtype=torch.float32).double().view(shape)
            setattr(self, f"lora_{x}", torch.nn.Parameter(p))

    def forward(self, x):
        return self.base(x) + (x @ self.lora_a.T) @ self.lora_b.T * 2.0


def fill(name, t):
    """Sets `t` to the values of the tensor that the files call `name`."""
    flat = [value(name, i) for i in range(t.numel())]
    t.copy_(torch.tensor(flat, dtype=torch.float32).view(t.shape))


def build(config):
    # The other way to run the experts takes no float64.
    config = NemotronHConfig(**config, pad_token_id=None, experts_implementation="eager")
    model = NemotronHForCausalLM(config).double().eval()
    with torch.no_grad():
        for name, t in [*model.named_parameters(), *model.named_buffers()]:
            name = name.replace("model.", "backbone.")
            # The files have a tensor for each expert.
            if ".experts." in name:
                name = name.removesuffix(".weight")
                stem, part = name.rsplit(".", 1)
                for e in range(t.shape[0]):
                    fill(f"{stem}.{e}.{part}.weight", t[e])
            else:
                fill(name, t)
    return model


def main():
    torch.set_num_threads(1)
    out = {"prompts": PROMPTS}
    n = torch.arange(B * T)
    idx, tgt = ((n * 7 + 3) % V).view(B, T), ((n * 5 + 1) % V).view(B, T)
    for name in sys.argv[1:]:
        model = build(MODELS[name])
        with torch.no_grad():
            logits = model(idx, use_cache=False, num_logits_to_keep=None).logits
            greedy = []
            for prompt in PROMPTS:
                ids = list(prompt)
                for _ in range(NEW):
                    ids.append(int(model(torch.tensor([ids]), use_cache=False).logits[0, -1].argmax()))
                greedy.append(ids[len(prompt):])
        assert logits.shape == (B, T, V)
        for path, layer in list(model.named_modules()):
            if path.endswith(NEW_ADAPTED if name == "all-kinds" else ADAPTED):
                parent, leaf = path.rsplit(".", 1)
                setattr(model.get_submodule(parent), leaf, Lora(path.replace("model.", "backbone."), layer))
        loss = torch.nn.functional.cross_entropy(model(idx, use_cache=False).logits.view(-1, V), tgt.view(-1))
        loss.backward()
        grads = {}
        for path, p in model.named_parameters():
            if "lora_" in path:
                g = p.grad.reshape(-1)
                some = [g[i * g.numel() // 3].item() for i in range(3)]
                grads[path.replace("model.", "backbone.")] = [g.norm().item(), *some]
        out[name] = {
            "logits": [round(x, 7) for x in logits.reshape(-1).tolist()],
            "greedy": greedy,
            "loss": loss.item(),
            "grads": {k: [float(f"{x:.8g}") for x in g] for k, g in grads.items()},
        }
        print(name, "largest logit", logits.abs().max().item(), "loss", loss.item(), file=sys.stderr)
    print(json.dumps(out))


main()
