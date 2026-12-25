"""Writes what Hugging Face transformers computes for small Nemotron-H models
with the layers of Nemotron-Labs-Cascade-3-30B-A3B and Nemotron-3-Nano-4B, for
the check in crates/frugl-train/tests/nemotron.rs.

    python nemotron_reference.py > nemotron_golden.json

It needs no weights file: value i of a tensor is `value(name, i)` of
qwen3_moe_reference.py. Needs torch and transformers.

For each program of examples/nemotron the JSON holds the `logits` of the tokens
(i * 7 + 3) % V in 2 rows of 20, row by row, and the 8 tokens that greedy
decoding adds to each of `prompts`, in `greedy`. `loss` is that of the batch with
a LoRA update of rank 16 on each linear layer that the program adapts, whose
targets are the tokens (i * 5 + 1) % V. `grads` holds the gradient in float64 of
each LoRA tensor: its norm and 3 of its values, evenly spaced from the first.
"""

import json
import math
import sys

import torch
from transformers import NemotronHConfig, NemotronHForCausalLM

from qwen3_moe_reference import value

V, B, T, NEW, RANK = 32, 2, 20, 8, 16
PROMPTS = [[3, 10, 17], [5], list(range(9, 20))]
ADAPTED = ("in_proj", "out_proj", "q_proj", "k_proj", "v_proj", "o_proj")
SMALL = dict(
    vocab_size=V, hidden_size=16, num_attention_heads=4, num_key_value_heads=2, head_dim=8,
    mamba_num_heads=4, mamba_head_dim=4, n_groups=2, ssm_state_size=4, conv_kernel=4, chunk_size=8,
    layer_norm_epsilon=1e-5, pad_token_id=None, use_mamba_kernels=False, intermediate_size=24,
)
MODELS = {
    "cascade-3": dict(
        hybrid_override_pattern="MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME",
        n_routed_experts=8, num_experts_per_tok=3, moe_intermediate_size=12, n_shared_experts=1,
        moe_shared_expert_intermediate_size=20, routed_scaling_factor=2.5, norm_topk_prob=True,
        n_group=1, topk_group=1,
    ),
    "nano-4b": dict(hybrid_override_pattern="M-M-M-MM-M-M*-M-M*-M-M-M*-M-M-MM*-MMM-M-M-"),
}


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


def build(extra):
    # The other way to run the experts takes no float64.
    config = NemotronHConfig(**SMALL, **extra, experts_implementation="eager")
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
    out = {"prompts": PROMPTS}
    n = torch.arange(B * T)
    idx, tgt = ((n * 7 + 3) % V).view(B, T), ((n * 5 + 1) % V).view(B, T)
    for name, extra in MODELS.items():
        model = build(extra)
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
            if path.endswith(ADAPTED):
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
