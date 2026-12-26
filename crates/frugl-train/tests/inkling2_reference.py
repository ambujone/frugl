"""Writes what Hugging Face transformers computes for the text of a small
Inkling2LoopForConditionalGeneration, for the check in
crates/frugl-train/tests/inkling2.rs.

    python inkling2_reference.py > inkling2_golden.json

The model is that of inkling2_config.json, next to this file: 12 layers in
blocks of 3, of which layers 3 to 8 run 3 times, and a window of 7 tokens. It
needs no weights file: value i of a tensor is `value(name, i)` of
qwen3_moe_reference.py, with the name that the tensor has in the published
files. transformers reads them from a file under these names, so the names and
the order of the values are checked too. The experts are floats there, not
NVFP4. Needs torch, safetensors and transformers 5.27.

The JSON holds the `logits` of a batch of 2 rows of 11 tokens, row by row, in
float64.
`greedy` has the 5 tokens that greedy decoding adds to each of `prompts`, 3
tokens each. `lora` has the loss and the gradients for LoRA updates of rank 2
on q, k, v and o, as that of qwen3_5_reference.py, in float64. `bites` says for
each setting that a small model could hide how far another value moves the
logits.
"""

import json
import logging
import math
import pathlib
import tempfile

import torch
import transformers.models.inkling2_loop.modeling_inkling2_loop as code
from qwen3_5_reference import Lora
from qwen3_moe_reference import NEW, PROMPTS, value
from safetensors.torch import load_file, save_file
from transformers import Inkling2LoopForCausalLM

B, T = 2, 11
ADAPTED = {"wq_du": "q_proj", "wk_dv": "k_proj", "wv_dv": "v_proj", "wo_ud": "o_proj"}


def shapes(c):
    """The tensors of the published files and their shapes."""
    d, h, e, k = c["hidden_size"], c["num_attention_heads"], c["n_routed_experts"], c["sconv_kernel_size"]
    q, kv = h * c["head_dim"], c["num_key_value_heads"] * c["head_dim"]
    loop, block = c["loop_config"], c["n_layers_per_attn_res_block"]
    core = range(loop["core_start"], loop["core_end"])
    out = {
        "embed.weight": (c["vocab_size"], d),
        "unembed.weight": (c["vocab_size"], d),
        "embed_norm.weight": (d,),
        "norm.weight": (d,),
        "attn_res.output_query": (d,),
        "middle_cycle_cross_pass_queries": (2 * len(core), d),
        "middle_cycle_cross_pass_kv_queries": (2 * len(core), d),
    }
    for l in range(c["num_hidden_layers"]):
        full = (l + 1) % block == 0
        layer = {
            "attn.wq_du.weight": (q, d),
            "attn.wk_dv.weight": (kv, d),
            "attn.wv_dv.weight": (kv, d),
            "attn.wo_ud.weight": (d, q),
            "attn.gate_attn.weight": (q, d),
            "attn.wr_du.weight": (h * c["d_rel"], d),
            "attn.attn_sink_proj.weight": (h, d),
            "attn.q_l2_clip.scale": (h, c["head_dim"]),
            "attn.rel_l2_clip.scale": (h, c["d_rel"]),
            "attn.rel_logits_proj.proj": (c["d_rel"], c["rel_extent"]),
            "attn_sconv.weight": (d, 1, k),
            "mlp_sconv.weight": (d, 1, k),
            "mlp_norm.weight": (d,),
            "mlp.gate.weight": (e, d),
            "mlp.gate.bias": (e,),
            "mlp.experts.w13_weight": (e, 2 * c["intermediate_size"], d),
            "mlp.experts.w2_weight": (e, d, c["intermediate_size"]),
        }
        for x in "kv":
            if full:
                layer[f"attn.{x}_sconv.static_w"] = (k, kv)
                layer[f"attn.{x}_sconv.weight_proj"] = (c["num_key_value_heads"] * k, d)
            else:
                layer[f"attn.{x}_sconv.weight"] = (kv, 1, k)
        for norm in ["q_input_norm", "k_input_norm", "v_input_norm"] if full else ["attn_norm"]:
            layer[f"{norm}.weight"] = (d,)
        if l in core:
            for of in ["attn", "k", "v", "mlp"]:
                layer[f"controllers.{of}.down_weight"] = (loop["gate_rank"], 2 * d)
                layer[f"controllers.{of}.forget_weight"] = (d, loop["gate_rank"])
                layer[f"controllers.{of}.gain_weight"] = (d, loop["gate_rank"])
        out |= {f"layers.{l}.{n}": s for n, s in layer.items()}
        out[f"attn_res.mlp_queries.{l}"] = (d,)
        if l > 0:
            out[f"attn_res.attn_queries.{l - 1}"] = (3, d) if full else (d,)
    return {f"model.llm.{n}": s for n, s in out.items()}


def weights(c):
    return {
        n: torch.tensor([value(n, i) for i in range(math.prod(s))], dtype=torch.float64).float().view(s)
        for n, s in shapes(c).items()
    }


def load(c, tensors):
    """The model of config `c`, read by transformers from the published names."""
    with tempfile.TemporaryDirectory() as dir:
        save_file(tensors, f"{dir}/model.safetensors")
        config = Inkling2LoopForCausalLM.config_class(**c)
        config.save_pretrained(dir)
        model, info = Inkling2LoopForCausalLM.from_pretrained(
            dir, dtype=torch.float32, attn_implementation="eager", output_loading_info=True
        )
    assert not any(info.values()), info
    model.config._experts_implementation = "eager"
    return model.eval()


def in_file(model, get):
    """`get(param)` of each param of `model`, under the published names."""
    with torch.no_grad(), tempfile.TemporaryDirectory() as dir:
        # Taken before the first param changes.
        new = {n: get(p).detach().clone().float() for n, p in model.named_parameters()}
        old = {n: p.detach().clone() for n, p in model.named_parameters()}
        for n, p in model.named_parameters():
            p.copy_(new[n])
        model.save_pretrained(dir)
        for n, p in model.named_parameters():
            p.copy_(old[n])
        return load_file(f"{dir}/model.safetensors")


class Wide:
    """torch, whose float32 is float64: the model casts to float32 in places."""

    float32 = torch.float64

    def __getattr__(self, name):
        return getattr(torch, name)


def main():
    logging.disable(logging.WARNING)
    here = pathlib.Path(__file__).parent
    c = json.loads((here / "inkling2_config.json").read_text())["text_config"]
    v = c["unpadded_vocab_size"]
    file = weights(c)
    model = load(c, file)
    idx = torch.tensor([(i * 7 + 3) % v for i in range(B * T)]).view(B, T)
    out = {"idx": idx.flatten().tolist(), "prompts": PROMPTS, "greedy": []}
    with torch.no_grad():
        logits = model(idx, use_cache=False).logits
        for prompt in PROMPTS:
            ids = list(prompt)
            for _ in range(NEW):
                ids.append(int(model(torch.tensor([ids]), use_cache=False).logits[0, -1].argmax()))
            out["greedy"].append(ids[len(prompt) :])
        # Each of these has to matter in the small model.
        far = lambda **new: (load({**c, **new}, file)(idx, use_cache=False).logits - logits).abs().max().item()
        out["bites"] = {
            name: far(**{name: new})
            for name, new in {
                "log_scaling_n_floor": 100,
                "rms_norm_eps": 1e-6,
                "qk_l2_clip_threshold": 100.0,
                "rel_l2_clip_threshold": 100.0,
                "mlp_gate_softcap": 100.0,
                "mlp_up_softcap": 100.0,
                "final_logit_softcapping": 100.0,
            }.items()
        }
        file_ = {n: torch.zeros_like(x) if n.endswith("mlp.gate.bias") else x for n, x in file.items()}
        out["bites"]["router bias"] = (load(c, file_)(idx, use_cache=False).logits - logits).abs().max().item()
    assert min(out["bites"].values()) > 1e-3, out["bites"]

    model = model.double()
    code.torch, torch.Tensor.float = Wide(), torch.Tensor.double
    wide = model(idx, use_cache=False).logits
    assert (wide - logits).abs().max() < 3e-5, (wide - logits).abs().max()
    out["logits"] = [float(f"{x:.9g}") for x in wide.flatten().tolist()]
    lora = {}
    for l, layer in enumerate(model.model.layers):
        for tensor, proj in ADAPTED.items():
            name = f"model.llm.layers.{l}.attn.{tensor}"
            at = getattr(layer.self_attn, proj)
            at.linear = lora[name] = Lora(name, at.linear, 2)
    tgt = torch.tensor([(i * 5 + 1) % v for i in range(B * T)]).view(B, T)
    loss = torch.nn.functional.cross_entropy(model(idx, use_cache=False).logits.flatten(0, 1), tgt.flatten())
    loss.backward()
    grads = {}
    for l, layer in enumerate(model.model.layers):
        for tensor, proj in ADAPTED.items():
            name = f"model.llm.layers.{l}.attn.{tensor}"
            grads |= {f"{name}.lora_{x}": getattr(lora[name], f"lora_{x}").grad for x in "ab"}
            getattr(layer.self_attn, proj).linear = lora[name].base
    del torch.Tensor.float
    code.torch = torch
    published = in_file(model, lambda p: p.grad)
    assert {n: x.shape for n, x in published.items()} == {n: x.shape for n, x in file.items() if n in published}
    # The bias of the router only picks and is no param of the reference.
    assert set(file) - set(published) <= {n for n in file if n.endswith("mlp.gate.bias")}, set(file) - set(published)
    grads |= {n: g for n, g in published.items() if not n.endswith("mlp.gate.bias")}
    some = lambda g: [g.norm().item(), *(g.flatten()[i * g.numel() // 4].item() for i in range(4))]
    out["lora"] = {
        "loss": loss.item(),
        "grads": {n: [float(f"{x:.6g}") for x in some(g.double())] for n, g in grads.items()},
    }
    print(json.dumps(out))


if __name__ == "__main__":
    main()
