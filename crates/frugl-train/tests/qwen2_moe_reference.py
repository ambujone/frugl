"""Writes what Hugging Face transformers computes for a small
Qwen2MoeForCausalLM, for the check in crates/frugl-train/tests/qwen3_moe.rs.

    python qwen2_moe_reference.py > qwen2_moe_golden.json

The model is that of qwen2_moe_config.json, next to this file. Each layer has
a shared expert besides the experts of its router. The weights, the batch and
the JSON are those of qwen3_moe_reference.py. Needs torch, transformers and
safetensors.
"""

import json
import math
import pathlib
import tempfile

import torch
from qwen3_moe_reference import B, NEW, PROMPTS, T, value
from safetensors.torch import save_file
from transformers import Qwen2MoeConfig, Qwen2MoeForCausalLM


def tensors(c):
    """The names and shapes of the model's tensors, as the files of
    Qwen/Qwen1.5-MoE-A2.7B name them: one tensor for each linear layer of
    each expert."""
    (d, h, s) = (c.hidden_size, c.moe_intermediate_size, c.shared_expert_intermediate_size)
    hs = d // c.num_attention_heads
    (q, kv) = (c.num_attention_heads * hs, c.num_key_value_heads * hs)
    out = {"model.embed_tokens.weight": (c.vocab_size, d)}
    for l in range(c.num_hidden_layers):
        layer = {
            "input_layernorm.weight": (d,),
            "self_attn.q_proj.weight": (q, d),
            "self_attn.q_proj.bias": (q,),
            "self_attn.k_proj.weight": (kv, d),
            "self_attn.k_proj.bias": (kv,),
            "self_attn.v_proj.weight": (kv, d),
            "self_attn.v_proj.bias": (kv,),
            "self_attn.o_proj.weight": (d, q),
            "post_attention_layernorm.weight": (d,),
            "mlp.gate.weight": (c.num_experts, d),
            "mlp.shared_expert.gate_proj.weight": (s, d),
            "mlp.shared_expert.up_proj.weight": (s, d),
            "mlp.shared_expert.down_proj.weight": (d, s),
            "mlp.shared_expert_gate.weight": (1, d),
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
    config = Qwen2MoeConfig(**json.loads((here / "qwen2_moe_config.json").read_text()))
    weights = {}
    for name, shape in tensors(config).items():
        flat = [value(name, i) for i in range(math.prod(shape))]
        weights[name] = torch.tensor(flat, dtype=torch.float64).float().view(shape)
    with tempfile.TemporaryDirectory() as d:
        config.save_pretrained(d)
        save_file(weights, f"{d}/model.safetensors", {"format": "pt"})
        model, info = Qwen2MoeForCausalLM.from_pretrained(d, output_loading_info=True)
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
