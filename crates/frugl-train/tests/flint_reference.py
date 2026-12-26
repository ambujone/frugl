"""Writes what Hugging Face transformers computes for a small
FlintForCausalLM, for the check in crates/frugl-train/tests/flint.rs.

    python flint_reference.py > flint_golden.json

The model is that of flint_config.json, next to this file: 6 layers, of which
the first 2 have a dense MLP and 3 a window of 5 tokens. It needs no weights
file: value i of a tensor is `value(name, i)` of qwen3_moe_reference.py, with
the name that the tensor has in the published files, where each expert has its
own. transformers reads them from a file under these names, so the names and
the order of the experts are checked too. Needs torch,
safetensors and transformers 5.27.

The JSON holds the tokens `idx` of a batch of 2 rows of 11 tokens and its
`logits`, row by row, in float64. `greedy` has the 5 tokens that greedy
decoding adds to each of `prompts`, 3 tokens each, with and without a cache.
`lora` is that of qwen3_5_reference.py for LoRA updates of rank 2 on q, k, v
and o. `bites` says how far the logits move when a part of the model that a
small one could hide is another.
"""

import json
import math
import pathlib
import tempfile

import qwen3_5_reference as reference
import torch
from inkling2_reference import in_file
from qwen3_moe_reference import NEW, PROMPTS, value
from safetensors.torch import save_file
from transformers import FlintConfig, FlintForCausalLM

B, T = 2, 11


def build(config, change=lambda name, x: x):
    """The model of `config`, read by transformers from the published names."""
    c = FlintConfig(**config)
    model = FlintForCausalLM(c).float()
    with tempfile.TemporaryDirectory() as dir:
        tensors = {}
        for name, p in in_file(model, lambda p: p).items():
            flat = [value(name, i) for i in range(math.prod(p.shape))]
            x = torch.tensor(flat, dtype=torch.float64).float().view(p.shape)
            tensors[name] = change(name, x)
        save_file(tensors, f"{dir}/model.safetensors")
        c.save_pretrained(dir)
        model, info = FlintForCausalLM.from_pretrained(
            dir, dtype=torch.float32, attn_implementation="eager", output_loading_info=True
        )
    assert not any(info.values()), info
    model.config._experts_implementation = "eager"
    return model.eval()


def main():
    here = pathlib.Path(__file__).parent
    config = json.loads((here / "flint_config.json").read_text())
    model, v = build(config), config["vocab_size"]
    idx = torch.tensor([(i * 7 + 3) % v for i in range(B * T)]).view(B, T)
    out = {"idx": idx.flatten().tolist(), "prompts": PROMPTS, "greedy": []}
    with torch.no_grad():
        logits = model(idx, use_cache=False).logits
        for prompt in PROMPTS:
            ids = list(prompt)
            for _ in range(NEW):
                ids.append(int(model(torch.tensor([ids]), use_cache=False).logits[0, -1].argmax()))
            cached = model.generate(torch.tensor([prompt]), max_new_tokens=NEW, do_sample=False, eos_token_id=-1)
            assert cached[0].tolist() == ids
            out["greedy"].append(ids[len(prompt) :])
        far = lambda m: (m(idx, use_cache=False).logits - logits).abs().max().item()
        out["bites"] = {
            name: far(build({**config, name: new}))
            for name, new in {
                "sliding_window": 6,
                "rope_theta": 10000.0,
                "rms_norm_eps": 1e-6,
                "norm_topk_prob": False,
            }.items()
        }
        without = lambda name, x: torch.full_like(x, -1e9) if name.endswith("softmax_offset") else x
        out["bites"]["sinks"] = far(build(config, without))
    assert min(out["bites"].values()) > 1e-3, out["bites"]

    # The model casts to float32 in places.
    model = model.double()
    torch.Tensor.float = torch.Tensor.double
    wide = model(idx, use_cache=False).logits
    assert (wide - logits).abs().max() < 3e-5, (wide - logits).abs().max()
    out["logits"] = [float(f"{x:.9g}") for x in wide.flatten().tolist()]
    reference.ADAPTED = ["q_proj", "k_proj", "v_proj", "o_proj"]
    reference.add_lora(model, 2)
    tgt = torch.tensor([(i * 5 + 1) % v for i in range(B * T)]).view(B, T)
    loss, grads = reference.backward(model, idx, tgt)
    lora = {n: g for n, g in grads.items() if ".lora_" in n}
    for name, m in list(model.named_modules()):
        if isinstance(m, reference.Lora):
            at, last = name.rsplit(".", 1)
            setattr(model.get_submodule(at), last, m.base)
    del torch.Tensor.float
    grads = lora | in_file(model, lambda p: p.grad)
    some = lambda g: [g.norm().item(), *(g.flatten()[i * g.numel() // 8].item() for i in range(8))]
    grads = {n: [float(f"{x:.6g}") for x in some(g.double())] for n, g in grads.items()}
    out["lora"] = {"loss": loss, "grads": grads}
    print(json.dumps(out))


if __name__ == "__main__":
    main()
