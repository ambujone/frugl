"""Writes what PEFT computes with adapters for a small Llama, Qwen3, Granite,
SmolLM3, OLMo 2, Nemotron and ZAYA, for the check in crates/frugl-train/tests/adapter.rs.

    python adapter_reference.py > adapter_golden.json

The base models are those of finetune_reference.py and families_reference.py,
the Granite with a head of its own, that of the Nemotron is here and that of the
ZAYA in zaya_config.json. The text is that of the first. The values of
an adapter follow from a formula too, so the file has only the names and
shapes of its tensors, as `save_pretrained` writes them, and its config. The
numbers are from torch 2.16.0, transformers 5.27.1 and peft 0.22.0 on a CPU.
"""

import json
import pathlib
import sys
import tempfile

import torch
from families_reference import MODELS
from finetune_reference import CONFIGS, T, base_name, build, text, windows
from inkling2_reference import Wide
from peft import LoraConfig, get_peft_model
from qwen3_moe_reference import value
from safetensors import safe_open
from transformers.models.zaya import modeling_zaya

ALL = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
ADAPTERS = {
    # LoRA on a head of its own too, and rsLoRA.
    "llama": {"r": 4, "lora_alpha": 6, "use_rslora": True, "target_modules": ALL + ["lm_head"]},
    # Some layers, with an alpha that is not the rank.
    "qwen3": {"r": 2, "lora_alpha": 5, "target_modules": ["q_proj", "v_proj"], "layers_to_transform": [1]},
    # Granite scales what the updates of the MLP and the head add.
    "granite": {"r": 4, "lora_alpha": 6, "target_modules": ALL + ["lm_head"]},
    "smollm3": {"r": 4, "lora_alpha": 6, "target_modules": ALL},
    "olmo2": {"r": 4, "lora_alpha": 6, "target_modules": ALL + ["lm_head"]},
    # PEFT adapts no `out_proj` of a Mamba-2.
    "nemotron": {"r": 4, "lora_alpha": 6, "target_modules": ALL + ["in_proj"]},
    # Two modules make the values.
    "zaya": {
        "r": 4,
        "lora_alpha": 6,
        "target_modules": ["q_proj", "k_proj", "v_proj_current", "v_proj_delayed", "o_proj"],
    },
}
CONFIGS = CONFIGS | {name: config | {"vocab_size": 64} for name, (_, config) in MODELS.items()}
CONFIGS["nemotron"] = {
    "architectures": ["NemotronHForCausalLM"], "model_type": "nemotron_h", "vocab_size": 64, "hidden_size": 16,
    "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 8, "intermediate_size": 24,
    "mamba_num_heads": 4, "mamba_head_dim": 4, "n_groups": 2, "ssm_state_size": 4,
    "layers_block_type": ["linear_attention", "mlp", "full_attention", "linear_attention"],
}
CONFIGS["granite"] = CONFIGS["granite"] | {"tie_word_embeddings": False}
CONFIGS["zaya"] = json.loads((pathlib.Path(__file__).parent / "zaya_config.json").read_text())


def run(name):
    model = build(CONFIGS[name], False)
    if name == "nemotron":
        with torch.no_grad():
            for n, p in model.named_parameters():
                v = [value(n.replace("model.", "backbone."), i) for i in range(p.numel())]
                p.copy_((torch.tensor(v, dtype=torch.float64) * 128).round().view(p.shape) / 128)
    if name == "zaya":
        # It casts to float32 in places. Its files hold the experts of a layer in
        # one tensor and the biases of the router, which are no params.
        modeling_zaya.torch = Wide()
        with torch.no_grad():
            for n, p in [*model.named_parameters(), *model.named_buffers()]:
                if ".experts." in n or n.endswith("balancing_biases"):
                    v = torch.tensor([value(n, i) for i in range(p.numel())], dtype=torch.float64)
                    p.copy_((v * 128).round().view(p.shape) / 128)
    model = get_peft_model(model, LoraConfig(task_type="CAUSAL_LM", **ADAPTERS[name]))
    params = {n: p for n, p in model.named_parameters() if p.requires_grad}
    with torch.no_grad():
        for n, p in params.items():
            v = [10 * value(base_name(n).replace(".default", ""), i) for i in range(p.numel())]
            p.copy_(torch.tensor(v, dtype=torch.float64).float().double().view(p.shape))
    out = {"config": json.dumps(CONFIGS[name])}
    with tempfile.TemporaryDirectory() as d:
        model.save_pretrained(d)
        out["adapter_config"] = open(f"{d}/adapter_config.json").read()
        with safe_open(f"{d}/adapter_model.safetensors", "pt") as f:
            out["tensors"] = {n: f.get_slice(n).get_shape() for n in f.keys()}
    data = text()
    with torch.no_grad():
        out["logits"] = model(input_ids=data[None, :T]).logits[0, -1].tolist()
        ids = data[None, :4]
        while ids.shape[1] < T:
            ids = torch.cat([ids, model(input_ids=ids).logits[:, -1:].argmax(-1)], 1)
        out["greedy"] = ids[0].tolist()
    opt = torch.optim.AdamW(params.values(), lr=1e-3, betas=(0.9, 0.95), eps=1e-8, weight_decay=0)
    out["losses"] = []
    for _, starts in zip(range(10), windows(len(data))):
        ids = torch.stack([data[a : a + T + 1] for a in starts])
        loss = model(input_ids=ids, labels=ids).loss
        opt.zero_grad()
        loss.backward()
        opt.step()
        out["losses"].append(loss.item())
    print(name, out["losses"][0], "->", out["losses"][-1], file=sys.stderr)
    return out


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps({name: run(name) for name in ADAPTERS}, indent=1))
