"""Writes what Hugging Face transformers computes for a small
ZayaForCausalLM, for the check in crates/frugl-train/tests/zaya.rs.

    python zaya_reference.py > zaya_golden.json

The model is that of zaya_config.json, next to this file: 3 layers, 4 heads
over 2 key/value heads and 4 experts next to the one that does nothing. It
needs no weights file: value i of a tensor is `value(name, i)` of
qwen3_moe_reference.py, with the name that the tensor has in the published
files. transformers reads them from a file under these names, so the names
are checked too. Needs torch, safetensors and transformers 5.27.

The JSON holds the tokens `idx` of a batch of 2 rows of 11 tokens and its
`logits`, row by row, in float64. `greedy` has the 5 tokens that greedy
decoding adds to each of `prompts`, 3 tokens each, with and without a cache.
`lora` is that of qwen3_5_reference.py for LoRA updates of rank 2 on q, k, o
and both halves of v. `bites` says how far the logits move when a part of the
model that a small one could hide is another.
"""

import json
import math
import pathlib
import tempfile

import qwen3_5_reference as reference
import torch
from inkling2_reference import Wide, in_file
from qwen3_moe_reference import NEW, PROMPTS, value
from safetensors.torch import save_file
from transformers import ZayaConfig, ZayaForCausalLM
from transformers.models.zaya import modeling_zaya

B, T = 2, 11


def own(name, i):
    """Value `i` of a tensor. The routers get larger ones and their biases
    smaller ones, so that tokens take different experts and some take none.
    Scales lie around 1."""
    if name.endswith("_scale"):
        return value(name, i) + 1.0
    if name.endswith("balancing_biases"):
        return value(name, i) * 0.25
    return value(name, i) * (2.0 if ".mlp.gate." in name else 1.0)


def build(config, change=lambda name, x: x):
    """The model of `config`, read by transformers from the published names."""
    c = ZayaConfig(**json.loads(json.dumps(config)))
    model = ZayaForCausalLM(c).float()
    with tempfile.TemporaryDirectory() as dir:
        tensors = {}
        for name, p in model.state_dict().items():
            if name == "lm_head.weight":
                continue
            flat = [own(name, i) for i in range(math.prod(p.shape))]
            x = torch.tensor(flat, dtype=torch.float64).float().view(p.shape)
            tensors[name] = change(name, x)
        save_file(tensors, f"{dir}/model.safetensors")
        c.save_pretrained(dir)
        model, info = ZayaForCausalLM.from_pretrained(
            dir, dtype=torch.float32, attn_implementation="eager", output_loading_info=True
        )
    assert not any(info.values()), info
    # transformers 5.27.1 sets the last of them to -1 after it has read the
    # file. That is what the published files hold, but no token would skip.
    for name, x in model.named_buffers():
        if name.endswith("balancing_biases"):
            x.copy_(tensors[name])
    model.config._experts_implementation = "eager"
    return model.eval()


def main():
    here = pathlib.Path(__file__).parent
    config = json.loads((here / "zaya_config.json").read_text())
    model, v = build(config), config["vocab_size"]
    idx = torch.tensor([(i * 7 + 3) % v for i in range(B * T)]).view(B, T)
    out = {"idx": idx.flatten().tolist(), "prompts": PROMPTS, "greedy": []}
    picks = []
    hooks = [
        layer.mlp.gate.register_forward_hook(lambda m, a, y: picks.append((y[1] == 0).float().mean().item()))
        for layer in model.model.layers
    ]
    with torch.no_grad():
        logits = model(idx, use_cache=False).logits
        for hook in hooks:
            hook.remove()
        # The part of the tokens that skip the experts of each layer.
        out["skips"] = [round(p, 3) for p in picks]
        assert any(0 < p < 1 for p in picks), picks
        for prompt in PROMPTS:
            ids = list(prompt)
            for _ in range(NEW):
                ids.append(int(model(torch.tensor([ids]), use_cache=False).logits[0, -1].argmax()))
            cached = model.generate(torch.tensor([prompt]), max_new_tokens=NEW, do_sample=False, eos_token_id=-1)
            assert cached[0].tolist() == ids
            out["greedy"].append(ids[len(prompt) :])
        far = lambda m: (m(idx, use_cache=False).logits - logits).abs().max().item()
        rope = {"partial_rotary_factor": 0.5, "rope_theta": 100.0, "rope_type": "default"}
        out["bites"] = {
            name: far(build({**config, **new}))
            for name, new in {
                "rope_theta": {"rope_parameters": {"hybrid": {**rope, "rope_theta": 10000.0}}},
                "partial_rotary_factor": {"rope_parameters": {"hybrid": {**rope, "partial_rotary_factor": 1.0}}},
                "rms_norm_eps": {"rms_norm_eps": 1e-6},
            }.items()
        }
        for part in ["conv_qk_depthwise", "conv_qk_grouped", "v_proj_delayed", "router_states_scale", "balancing_biases"]:
            without = lambda name, x: torch.zeros_like(x) if part in name else x
            out["bites"][part] = far(build(config, without))
    assert min(out["bites"].values()) > 1e-3, out["bites"]

    # The model casts to float32 in places.
    modeling_zaya.torch = Wide()
    model = model.double()
    wide = model(idx, use_cache=False).logits
    assert (wide - logits).abs().max() < 3e-5, (wide - logits).abs().max()
    out["logits"] = [float(f"{x:.9g}") for x in wide.flatten().tolist()]
    reference.ADAPTED = ["q_proj", "k_proj", "v_proj_current", "v_proj_delayed", "o_proj"]
    reference.add_lora(model, 2)
    tgt = torch.tensor([(i * 5 + 1) % v for i in range(B * T)]).view(B, T)
    loss, grads = reference.backward(model, idx, tgt)
    some = lambda g: [g.norm().item(), *(g.flatten()[i * g.numel() // 8].item() for i in range(8))]
    grads = {n: [float(f"{x:.6g}") for x in some(g.double())] for n, g in grads.items()}
    out["lora"] = {"loss": loss, "grads": grads}
    print(json.dumps(out))


if __name__ == "__main__":
    main()
