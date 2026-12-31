"""Writes what Hugging Face transformers computes for the text of a small
Mistral 5, for the check in crates/frugl-train/tests/mistral5.rs.

    python mistral5_reference.py > mistral5_golden.json

The model is that of mistral5_params.json, next to this file. It needs no
weights file: value i of a tensor is `value(name, i)` of
qwen3_moe_reference.py, with the name that the tensor has in Mistral's own
files. Those of the experts are `mxfp4(name, rows, cols)`. Needs torch and transformers with the class of Mistral 5, which was
https://github.com/huggingface/transformers/pull/52217 at commit 793e698.

The JSON holds the tokens `idx` of a batch of 2 rows of 11 tokens and the
`logits` of the batch, row by row. `greedy` has the 5 tokens that greedy
decoding adds to each of `prompts`. `lora` has the loss of LoRA updates of
rank 2 on q, k, v and o and of each of their gradients the norm and 8 values.
"""

import json
import math
import pathlib

import torch
from qwen3_moe_reference import NEW, PROMPTS, value
from torch.func import functional_call
from transformers import Mistral5NemochonkForCausalLM, Mistral5NemochonkTextConfig

B, T, RANK = 2, 11, 2


def values(name, *shape):
    flat = [value(name, i) for i in range(math.prod(shape))]
    return torch.tensor(flat, dtype=torch.float64).view(shape)


def mxfp4(name, rows, cols):
    """A matrix in MXFP4: a code of 4 bits for each value and a power of two for each 32 of a row.

    value() has too many digits for that, so the codes and the powers have a formula of their own.
    """
    first = sum(name.encode())
    code = (torch.arange(rows * cols).view(rows, cols) * 5 + torch.arange(rows)[:, None] + first) % 16
    power = (torch.arange(rows)[:, None] + torch.arange(cols // 32)[None]) % 3 - 6
    size = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=torch.float64)[code % 8]
    return torch.where(code < 8, size, -size) * (2.0**power).repeat_interleave(32, 1)


def layers(pattern):
    """The block of each mixer, whether it is attention, and what follows it with the block of that."""
    out = []
    for i, kind in enumerate(pattern):
        if kind in "M*":
            out.append([i, kind == "*", "none", None])
        else:
            out[-1][2:] = ["dense", i] if kind == "-" else ["sparse", i - 1]
    return out


def build(p):
    moe, gdp = p["moe"], p["gdp"]
    kinds = layers(p["hybrid_layer_pattern"])
    config = Mistral5NemochonkTextConfig(
        vocab_size=p["vocab_size"],
        hidden_size=p["dim"],
        intermediate_size=p["hidden_dim"],
        num_hidden_layers=len(kinds),
        num_attention_heads=p["n_heads"],
        num_key_value_heads=1,
        head_dim=p["head_dim"],
        linear_key_head_dim=gdp["qk_head_dim"],
        linear_value_head_dim=gdp["v_head_dim"],
        linear_num_key_heads=gdp["n_qk_heads"],
        linear_num_value_heads=gdp["n_v_heads"],
        layer_types=["indexed_attention" if a else "linear_attention" for _, a, _, _ in kinds],
        mlp_layer_types=[f for _, _, f, _ in kinds],
        index_n_heads=p["dsa"]["n_heads"],
        index_head_dim=p["dsa"]["head_dim"],
        n_routed_experts=moe["num_experts"],
        num_experts_per_tok=moe["num_experts_per_tok"],
        moe_intermediate_size=moe["expert_hidden_dim"],
        moe_latent_size=moe["expert_latent_dim"],
    )
    config._attn_implementation = "eager"
    # The faster way to run the experts takes no float64.
    config._experts_implementation = "eager"
    model = Mistral5NemochonkForCausalLM(config).eval()
    return model, weights(p, kinds, {k: tuple(v.shape) for k, v in model.state_dict().items()})


def weights(p, kinds, shapes):
    """The state dict of the class and, for the layers that LoRA adapts, where each part of a matrix is."""
    c, s = p["dim"], p["residual"]["wide_residual"]["num_residuals"]
    gdp = p["gdp"]
    kd, vd = gdp["n_qk_heads"] * gdp["qk_head_dim"], gdp["n_qk_heads"] * gdp["v_head_dim"]
    m, w = gdp["num_householder"], gdp["conv_kernel_size"]
    sd, adapted = {}, {}

    def streams(at, name):
        sd[at + ".hc_pre"] = values(name + ".reader.read_logit", s).sigmoid()
        sd[at + ".hc_post"] = 2 * values(name + ".writer.write_logit", s).sigmoid()
        sd[at + ".hc_res"] = 1 - 0.1 * (-values(name + ".writer.discount.retention_logit", s)).sigmoid()

    def same(at, name):
        sd[at] = values(name, *shapes[at])

    for l, (i, attends, ffn, f) in enumerate(kinds):
        at, a = f"model.layers.{l}.", f"layers.{i}.attention."
        same(at + "input_layernorm.weight", f"layers.{i}.attention_norm.weight")
        streams(at + "attn_hc", f"layers.{i}.attention_connection")
        if attends:
            for x in "qkvo":
                same(at + f"self_attn.{x}_proj.weight", a + f"w{x}.weight")
                adapted[(x, i)] = [at + f"self_attn.{x}_proj.weight", 0]
        else:
            sizes = {"q": kd, "k": m * kd, "v": m * vd}
            sd[at + "self_attn.in_proj_qkv.weight"] = torch.cat([values(a + f"w{x}.weight", n, c) for x, n in sizes.items()])
            sd[at + "self_attn.conv1d.weight"] = torch.cat(
                [values(a + f"{x}_conv1d.weight", n, w) for x, n in sizes.items()]
            ).unsqueeze(1)
            for x, y in (("wo_gate", "in_proj_z"), ("w_beta", "in_proj_b"), ("w_decay", "in_proj_a"), ("wo", "out_proj")):
                same(at + f"self_attn.{y}.weight", a + x + ".weight")
            same(at + "self_attn.A_log", a + "decay.A_log")
            same(at + "self_attn.dt_bias", a + "decay.dt_bias")
            same(at + "self_attn.norm.weight", a + "o_norm.weight")
            for x, first in (("q", 0), ("k", kd), ("v", kd + m * kd)):
                adapted[("d" + x, i)] = [at + "self_attn.in_proj_qkv.weight", first]
            adapted[("dout", i)] = [at + "self_attn.out_proj.weight", 0]
        if ffn == "none":
            continue
        same(at + "post_attention_layernorm.weight", f"layers.{f}.ffn_norm.weight")
        streams(at + "ffn_hc", f"layers.{f}.ffn_connection")
        if ffn == "dense":
            same(at + "mlp.up_proj.weight", f"layers.{f}.ffn.ffn.w1.weight")
            same(at + "mlp.down_proj.weight", f"layers.{f}.ffn.ffn.w2.weight")
            continue
        sd[at + "mlp.hc.hc_pre"] = values(f"layers.{f}.shortcut_moe_reader.read_logit", s).sigmoid()
        for x, y in (
            ("gate.weight", "gate.weight"),
            ("router_biases", "gate.e_score_correction_bias"),
            ("shortcut_moe_pre_norm.weight", "norm.weight"),
            ("routed_expert_norm.weight", "latent_norm.weight"),
            ("routed_expert_down_proj.weight", "fc1_latent_proj.weight"),
            ("routed_expert_up_proj.weight", "fc2_latent_proj.weight"),
            ("shared_experts.w1.weight", "shared_experts.up_proj.weight"),
            ("shared_experts.w2.weight", "shared_experts.down_proj.weight"),
        ):
            same(at + "mlp." + y, f"layers.{f}.{x}")
        for x, y in (("w1", "up_proj"), ("w2", "down_proj")):
            n, *shape = shapes[at + "mlp.experts." + y]
            sd[at + "mlp.experts." + y] = torch.stack(
                [mxfp4(f"layers.{f}.experts.{e}.{x}.weight", *shape) for e in range(n)]
            )
    same("model.embed_tokens.weight", "tok_embeddings.weight")
    same("model.norm.weight", "norm.weight")
    same("lm_head.weight", "output.weight")
    last = [k for k in shapes if k not in sd and k.endswith("hc_pre")]
    assert len(last) == 1, last
    sd[last[0]] = values("wide_residual_readout.read_logit", s).sigmoid()
    # The indexer picks tokens and reads all of a text this short.
    rest = [k for k in shapes if k not in sd]
    assert all(".indexer." in k for k in rest), rest
    sd.update({k: torch.zeros(shapes[k], dtype=torch.float64) for k in rest})
    for k, v in sd.items():
        assert tuple(v.shape) == shapes[k], (k, v.shape, shapes[k])
    return sd, adapted


def main():
    p = json.loads((pathlib.Path(__file__).parent / "mistral5_params.json").read_text())
    model, (sd, adapted) = build(p)
    model = model.double()
    v = p["vocab_size"]
    tokens = [(i * 7 + 3) % v for i in range(B * T)]
    idx = torch.tensor(tokens).view(B, T)
    run = lambda sd, idx: functional_call(model, sd, (idx,), {"use_cache": False}).logits
    with torch.no_grad():
        logits = run(sd, idx)
        greedy = []
        for prompt in PROMPTS:
            ids = list(prompt)
            for _ in range(NEW):
                ids.append(int(run(sd, torch.tensor([ids]))[0, -1].argmax()))
            greedy.append(ids[len(prompt) :])
    # LoRA: w + alpha / rank * b @ a on some rows of a matrix.
    gdp = p["gdp"]
    kd, vd = gdp["n_qk_heads"] * gdp["qk_head_dim"], gdp["n_qk_heads"] * gdp["v_head_dim"]
    sizes = {"dq": kd, "dk": gdp["num_householder"] * kd, "dv": gdp["num_householder"] * vd}
    lora, tuned = {}, {k: x.clone() for k, x in sd.items()}
    for (t, i), (at, first) in adapted.items():
        rows, cols = sd[at].shape
        rows = sizes.get(t, rows)
        name = f"layers.{i}.attention.w{t[1:2] if t[0] == 'd' else t}"
        a = values(f"{name}.lora_a", RANK, cols).requires_grad_()
        b = values(f"{name}.lora_b", rows, RANK).requires_grad_()
        lora[f"{name}.lora_a"], lora[f"{name}.lora_b"] = a, b
        add = torch.zeros_like(sd[at])
        tuned[at] = tuned[at] + torch.cat([add[:first], 2.0 * b @ a, add[first + rows :]])
    tgt = torch.tensor([(i * 5 + 1) % v for i in range(B * T)])
    loss = torch.nn.functional.cross_entropy(run(tuned, idx).flatten(0, 1), tgt)
    loss.backward()
    some = lambda g: [g.norm().item(), *(g.flatten()[i * g.numel() // 8].item() for i in range(8))]
    out = {
        "idx": tokens,
        "logits": [float(f"{x:.9g}") for x in logits.flatten().tolist()],
        "prompts": PROMPTS,
        "greedy": greedy,
        "lora": {
            "loss": loss.item(),
            "grads": {n: [float(f"{x:.6g}") for x in some(x.grad)] for n, x in lora.items()},
        },
    }
    print(json.dumps(out))


if __name__ == "__main__":
    main()
