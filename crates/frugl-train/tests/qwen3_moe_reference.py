"""Writes what Hugging Face transformers computes for a small
Qwen3MoeForCausalLM, for the check in crates/frugl-train/tests/qwen3_moe.rs.

    python qwen3_moe_reference.py > qwen3_moe_golden.json

The model is that of qwen3_moe_config.json, next to this file. It needs no
weights file: value i of the tensor `name` is `value(name, i)` below, which
the test computes the same way. Needs torch, transformers and safetensors.

The JSON holds the tokens `idx` of a batch of 2 rows of 8 tokens, the
`logits` of the batch, row by row, and for each of `prompts`, 3 tokens
each, the 5 tokens that greedy decoding adds, in `greedy`.
"""

import json
import math
import pathlib
import tempfile

import torch
from safetensors.torch import save_file
from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

B, T, NEW = 2, 8, 5
PROMPTS = [[1, 2, 3], [30, 7, 19], [5, 5, 5]]


def scale(name):
    """Norm weights lie around 1 and the others around 0."""
    if "norm" in name or "scalar" in name:
        return 1.0, 0.25
    if "embed_tokens" in name:
        return 0.0, 1.0
    if name.endswith("mlp.gate.weight"):
        return 0.0, 0.5
    if "lora" in name:
        return 0.0, 0.02
    return 0.0, 0.3


def value(name, i):
    """Value `i` of the tensor `name`: its base plus a number in
    [-amp, amp) that 32-bit integer arithmetic gives from an FNV-1a hash
    of the name and `i`."""
    h = 2166136261
    for b in name.encode():
        h = ((h ^ b) * 16777619) & 0xFFFFFFFF
    x = (h + i * 2654435761) & 0xFFFFFFFF
    x ^= x >> 15
    x = (x * 2246822519) & 0xFFFFFFFF
    x ^= x >> 13
    base, amp = scale(name)
    return base + ((x >> 8) / 2**24 - 0.5) * 2 * amp


def tensors(c):
    """The names and shapes of the model's tensors, as the files of
    Qwen/Qwen3-30B-A3B name them: one tensor for each linear layer of each
    expert."""
    (d, h, hs) = (c.hidden_size, c.moe_intermediate_size, c.head_dim)
    (q, kv) = (c.num_attention_heads * hs, c.num_key_value_heads * hs)
    out = {"model.embed_tokens.weight": (c.vocab_size, d)}
    for l in range(c.num_hidden_layers):
        layer = {
            "input_layernorm.weight": (d,),
            "self_attn.q_proj.weight": (q, d),
            "self_attn.k_proj.weight": (kv, d),
            "self_attn.v_proj.weight": (kv, d),
            "self_attn.q_norm.weight": (hs,),
            "self_attn.k_norm.weight": (hs,),
            "self_attn.o_proj.weight": (d, q),
            "post_attention_layernorm.weight": (d,),
            "mlp.gate.weight": (c.num_experts, d),
        }
        for e in range(c.num_experts):
            layer[f"mlp.experts.{e}.gate_proj.weight"] = (h, d)
            layer[f"mlp.experts.{e}.up_proj.weight"] = (h, d)
            layer[f"mlp.experts.{e}.down_proj.weight"] = (d, h)
        out.update({f"model.layers.{l}.{k}": v for k, v in layer.items()})
    out["model.norm.weight"] = (d,)
    out["lm_head.weight"] = (c.vocab_size, d)
    return out


def main():
    here = pathlib.Path(__file__).parent
    config = Qwen3MoeConfig(**json.loads((here / "qwen3_moe_config.json").read_text()))
    weights = {}
    for name, shape in tensors(config).items():
        flat = [value(name, i) for i in range(math.prod(shape))]
        weights[name] = torch.tensor(flat, dtype=torch.float64).float().view(shape)
    # transformers reads the tensors of each expert from a file, as it does
    # those of the model on the Hub.
    with tempfile.TemporaryDirectory() as d:
        config.save_pretrained(d)
        save_file(weights, f"{d}/model.safetensors", {"format": "pt"})
        model, info = Qwen3MoeForCausalLM.from_pretrained(d, output_loading_info=True)
    assert not any(info[k] for k in ("missing_keys", "unexpected_keys", "mismatched_keys")), info
    model.eval()
    with torch.no_grad():
        v = config.vocab_size
        idx = torch.tensor([(i * 7 + 3) % v for i in range(B * T)]).view(B, T)
        logits = model(idx).logits
        greedy = []
        for prompt in PROMPTS:
            ids = list(prompt)
            for _ in range(NEW):
                ids.append(int(model(torch.tensor([ids])).logits[0, -1].argmax()))
            greedy.append(ids[len(prompt) :])
    out = {
        "idx": idx.flatten().tolist(),
        "logits": [float(f"{x:.9g}") for x in logits.flatten().tolist()],
        "prompts": PROMPTS,
        "greedy": greedy,
    }
    print(json.dumps(out))


if __name__ == "__main__":
    main()
