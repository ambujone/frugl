"""Writes what Hugging Face transformers computes for the text of a small
MuseGlimmerForConditionalGeneration, for the check in
crates/frugl-train/tests/muse_glimmer.rs.

    python muse_glimmer_reference.py > muse_glimmer_golden.json
    python muse_glimmer_reference.py --load DIR

The model is that of muse_glimmer_config.json, next to this file. It needs no
weights file: value i of a tensor is `value(name, i)` of
qwen3_moe_reference.py. Needs torch and transformers, and peft for --load.

The JSON holds the tokens `idx` of a batch of 2 rows of 24 tokens, four times
the sliding window, the `logits` of the batch, row by row, and for each of
`prompts` the 8 tokens that greedy decoding adds, in `greedy`. `lora` holds
the `loss` of the batch with a LoRA update of rank 2 on every linear layer
that `frugl new --lora` adapts, whose targets are the tokens (i * 5 + 1) % 64,
and the gradient in float64 of each tensor: its norm and 8 of its values,
evenly spaced from the first. The LoRA matrices of the layer `x.weight` are
`x.lora_a` and `x.lora_b` and have the values of the formula too. `long` holds
the logits at 32 positions of 4,096 tokens, the longest context that frugl
takes, for the model with its real window of 2,048 tokens.

With --load, DIR has what the test wrote: the model that `frugl export
--merge-lora` gives in `merged`, the adapter in `adapter`, the weights both
come from in `base` and the logits of frugl for the batch in `logits.bin`, as
f32. It checks that transformers and PEFT load them with every tensor of the
text model and compute those logits.

transformers embeds an image or video token as token 0 before the picture takes
its place, so the config puts both behind the vocabulary.
"""

import copy
import json
import math
import pathlib
import struct
import sys

import torch
from transformers import MuseGlimmerConfig, MuseGlimmerForConditionalGeneration

from qwen3_moe_reference import value

B, T, NEW = 2, 24, 8
LONG, WINDOW, PLACES = 4096, 2048, 32
PROMPTS = [[3, 10, 17], [5], list(range(9, 23))]
ADAPTED = "q_proj k_proj v_proj o_proj gate_proj up_proj down_proj".split()


class Lora(torch.nn.Module):
    """A linear layer with a LoRA update, scaled by 2 as `frugl new` does."""

    def __init__(self, name, base, rank):
        super().__init__()
        self.base = base
        for x, shape in [("a", (rank, base.in_features)), ("b", (base.out_features, rank))]:
            flat = [value(f"{name}.lora_{x}", i) for i in range(math.prod(shape))]
            p = torch.tensor(flat, dtype=torch.float32).to(base.weight.dtype).view(shape)
            setattr(self, f"lora_{x}", torch.nn.Parameter(p))

    def forward(self, x):
        return self.base(x) + (x @ self.lora_a.T) @ self.lora_b.T * 2.0


def build(config, dtype=torch.float32):
    model = MuseGlimmerForConditionalGeneration(MuseGlimmerConfig(**copy.deepcopy(config)))
    model = model.to(dtype).eval()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if ".language_model." in name or name.startswith("lm_head"):
                flat = [value(name, i) for i in range(p.numel())]
                p.copy_(torch.tensor(flat, dtype=torch.float64).float().view(p.shape))
    return model


def logits(model, idx):
    with torch.no_grad():
        return model(idx, use_cache=False).logits


def tokens():
    return torch.tensor([(i * 7 + 3) % 64 for i in range(B * T)]).view(B, T)


def main():
    here = pathlib.Path(__file__).parent
    config = json.loads((here / "muse_glimmer_config.json").read_text())
    nine = lambda x: [float(f"{v:.9g}") for v in x.flatten().tolist()]
    idx = tokens()
    model = build(config)
    out = {"idx": idx.flatten().tolist(), "prompts": PROMPTS, "logits": nine(logits(model, idx))}
    out["greedy"] = []
    for prompt in PROMPTS:
        ids = list(prompt)
        for _ in range(NEW):
            ids.append(int(logits(model, torch.tensor([ids]))[0, -1].argmax()))
        out["greedy"].append(ids[len(prompt) :])

    model = build(config, torch.float64)
    model.requires_grad_(False)
    for name, m in list(model.named_modules()):
        if ".language_model." in name and name.endswith(tuple(ADAPTED)):
            at, last = name.rsplit(".", 1)
            setattr(model.get_submodule(at), last, Lora(name, m, 2))
    tgt = torch.tensor([(i * 5 + 1) % 64 for i in range(B * T)])
    loss = torch.nn.functional.cross_entropy(model(idx, use_cache=False).logits.flatten(0, 1), tgt)
    loss.backward()
    some = lambda g: [g.norm().item(), *(g.flatten()[i * g.numel() // 8].item() for i in range(8))]
    grads = {n: p.grad for n, p in model.named_parameters() if p.requires_grad}
    grads = {n: [float(f"{x:.9g}") for x in some(g)] for n, g in grads.items()}
    out["lora"] = {"loss": loss.item(), "grads": grads}

    config["text_config"]["sliding_window"] = WINDOW
    long = torch.tensor([[(i * i + 3 * i) % 61 for i in range(LONG)]])
    at = [(i + 1) * LONG // PLACES - 1 for i in range(PLACES)]
    out["long"] = {"at": at, "logits": nine(logits(build(config), long)[0, at])}
    print(json.dumps(out))


def load(dir):
    from peft import PeftModel

    raw = (dir / "logits.bin").read_bytes()
    want = torch.tensor(struct.unpack(f"<{len(raw) // 4}f", raw)).view(B, T, 64)

    def model(at):
        got, info = MuseGlimmerForConditionalGeneration.from_pretrained(
            dir / at, dtype=torch.float32, output_loading_info=True
        )
        text = [k for k in info["missing_keys"] if "vision" not in k]
        assert not text and not info["unexpected_keys"] and not info["mismatched_keys"], info
        return got.eval()

    base = model("base")
    tuned = PeftModel.from_pretrained(base, dir / "adapter")
    adapted = [n for n, _ in tuned.named_parameters() if "lora_A" in n]
    assert len(adapted) == 8 * 8 and not any("vision" in n for n in adapted), adapted
    for name, got in [("merged", model("merged")), ("adapter", tuned.eval())]:
        print(f"{name}: largest difference of a logit: {(logits(got, tokens()) - want).abs().max():.2e}")


if __name__ == "__main__":
    load(pathlib.Path(sys.argv[2])) if sys.argv[1:2] == ["--load"] else main()
