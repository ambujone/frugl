"""Writes what Hugging Face transformers and PEFT compute when they fine-tune
a small Qwen3, Llama, Qwen2, Gemma 3 and Qwen3 mixture of experts, for the
check in crates/frugl-train/tests/finetune.rs.

    python finetune_reference.py > finetune_golden.json

Each model trains for 300 steps of AdamW, once in full and once with PEFT's
LoRA on all seven linear layers, or on the four of the attention in the
mixture of experts. The loss is the one that transformers
computes from `labels`. The weights and the text follow from formulas and the
batches are the windows that `frugl train --seed 0` draws, so the file holds no
weights and no tokens. The Qwen3 also trains with transformers' own Trainer,
which accumulates two batches of 2 rows in each of 20 steps. Different numbers
of targets count in the rows. Needs torch, transformers, peft and accelerate.
The numbers are from torch 2.16.0, transformers 5.27.1 and peft 0.22.0 on a CPU.

The model runs in float64, but transformers computes the norms and RoPE in
float32 in any case, so the numbers have an error of about that size.

With a directory as an argument it also writes all weights after the last step
there, as NAME.safetensors for each run.
"""

import contextlib
import json
import sys
import tempfile

import torch
from peft import LoraConfig, get_peft_model
from qwen3_moe_reference import value
from safetensors.torch import save_file
from transformers import AutoConfig, AutoModelForCausalLM, Trainer, TrainingArguments

B, T, STEPS, EVERY = 4, 16, 300, 25
RANK, ALPHA = 4, 8.0
SHARED = {
    "attention_bias": False,
    "head_dim": 8,
    "hidden_act": "silu",
    "max_position_embeddings": 2048,
    "num_attention_heads": 4,
    "num_hidden_layers": 2,
    "num_key_value_heads": 2,
    "vocab_size": 64,
}
CONFIGS = {
    # As Qwen3-0.6B: norms on the queries and the keys, heads wider than the
    # channels and a tied head.
    "qwen3": SHARED
    | {
        "architectures": ["Qwen3ForCausalLM"],
        "model_type": "qwen3",
        "hidden_size": 24,
        "intermediate_size": 48,
        "rms_norm_eps": 1e-06,
        "rope_theta": 1000000,
        "tie_word_embeddings": True,
        "use_sliding_window": False,
    },
    # As Llama 3.1: a head of its own and scaled RoPE, with a short original
    # context so that the scaling shows in 16 tokens.
    "llama": SHARED
    | {
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "hidden_size": 32,
        "intermediate_size": 64,
        "mlp_bias": False,
        "rms_norm_eps": 1e-05,
        "rope_scaling": {
            "factor": 8.0,
            "high_freq_factor": 4.0,
            "low_freq_factor": 1.0,
            "original_max_position_embeddings": 64,
            "rope_type": "llama3",
        },
        "rope_theta": 500000.0,
        "tie_word_embeddings": False,
    },
    # As Qwen2.5: biases on the queries, the keys and the values.
    "qwen2": {k: v for k, v in SHARED.items() if k not in ("attention_bias", "head_dim")}
    | {
        "architectures": ["Qwen2ForCausalLM"],
        "model_type": "qwen2",
        "hidden_size": 32,
        "intermediate_size": 64,
        "rms_norm_eps": 1e-06,
        "rope_theta": 1000000.0,
        "tie_word_embeddings": False,
        "use_sliding_window": False,
    },
    # As Gemma 3: norms before and after each part, scaled embeddings, GELU and
    # a layer with a sliding window, shorter than the rows, and its own RoPE.
    "gemma3": {k: v for k, v in SHARED.items() if k != "hidden_act"}
    | {
        "architectures": ["Gemma3ForCausalLM"],
        "model_type": "gemma3_text",
        "hidden_activation": "gelu_pytorch_tanh",
        "hidden_size": 24,
        "intermediate_size": 48,
        "layer_types": ["sliding_attention", "full_attention"],
        # Token 0 is padding by default and its row of the embedding gets no
        # gradient as an input. In this text it is a token like the others.
        "pad_token_id": None,
        "query_pre_attn_scalar": 12,
        "rms_norm_eps": 1e-06,
        "rope_local_base_freq": 10000.0,
        "rope_theta": 1000000.0,
        "sliding_window": 6,
        "tie_word_embeddings": True,
    },
    # As Qwen3-30B-A3B: a token goes through 2 of 4 experts.
    "qwen3_moe": SHARED
    | {
        "architectures": ["Qwen3MoeForCausalLM"],
        "model_type": "qwen3_moe",
        "decoder_sparse_step": 1,
        "hidden_size": 32,
        "intermediate_size": 64,
        "mlp_only_layers": [],
        "moe_intermediate_size": 16,
        "norm_topk_prob": True,
        "num_experts": 4,
        "num_experts_per_tok": 2,
        "rms_norm_eps": 1e-06,
        "rope_theta": 1000000.0,
        "tie_word_embeddings": False,
        "use_sliding_window": False,
    },
}


def text(n=2000):
    """Tokens whose next one often follows from the last two."""
    out = [1, 2]
    for i in range(2, n):
        noise = (i * 2654435761 % 2**32) >> 29
        out.append((out[-1] * 5 + out[-2] * 3 + (noise if noise < 3 else 0)) % 64)
    return torch.tensor(out)


def windows(n, seed=0):
    """The starts of the batches that frugl draws from n tokens."""
    mask = 2**64 - 1
    s = seed ^ 0x6A09E667F3BCC908
    while True:
        row = []
        for _ in range(B):
            s = (s + 0x9E3779B97F4A7C15) & mask
            z = ((s ^ (s >> 30)) * 0xBF58476D1CE4E5B9) & mask
            z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask
            row.append(int(((z ^ (z >> 31)) >> 11) / 2**53 * (n - T)))
        yield row


def base_name(name):
    """The name of a weight in the model's file."""
    return name.removeprefix("base_model.model.").replace(".base_layer", "")


def in_files(name, x):
    """The tensors of the model's files that the param `x` holds. transformers
    keeps the experts of a layer in one tensor and the files hold each."""
    of, _, part = name.rpartition(".experts.")
    if part == "gate_up_proj":
        split = {f"{e}.{p}": v for e, w in enumerate(x) for p, v in zip(("gate", "up"), w.chunk(2))}
    elif part == "down_proj":
        split = {f"{e}.down": w for e, w in enumerate(x)}
    else:
        return {name: x}
    return {f"{of}.experts.{k}_proj.weight": v for k, v in split.items()}


def build(config, lora):
    c = dict(config)
    c = AutoConfig.for_model(c.pop("model_type"), **c)
    # The default code for experts takes no float64.
    model = AutoModelForCausalLM.from_config(c, experts_implementation="eager").double()
    if lora:
        # frugl keeps the experts frozen.
        layers = ("q", "k", "v", "o") if "num_experts" in config else ("q", "k", "v", "o", "gate", "up", "down")
        targets = [f"{n}_proj" for n in layers]
        model = get_peft_model(model, LoraConfig(r=RANK, lora_alpha=ALPHA, target_modules=targets))
    with torch.no_grad():
        for name, p in model.named_parameters():
            if ".lora_B." in name:
                assert not p.any()  # PEFT starts these at 0, as frugl does.
                continue
            for file_name, x in in_files(base_name(name), p).items():
                v = [value(file_name, i) for i in range(x.numel())]
                v = torch.tensor(v, dtype=torch.float64)
                # bf16 holds multiples of 1/128 up to 2, so frugl's frozen
                # weights keep them. The LoRA weights are in f32.
                v = v.float().double() if ".lora_A." in name else (v * 128).round() / 128
                x.copy_(v.view(x.shape))
    return model


def train(name, config, lora):
    model = build(config, lora)
    params = {base_name(n): p for n, p in model.named_parameters() if p.requires_grad}
    opt = torch.optim.AdamW(params.values(), lr=1e-3, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1)
    data = text()
    losses = []
    for step, starts in zip(range(1, STEPS + 1), windows(len(data))):
        ids = torch.stack([data[a : a + T + 1] for a in starts])
        loss = model(input_ids=ids, labels=ids).loss
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step == 1 or step % EVERY == 0:
            losses.append(loss.item())
    print(name, losses[0], "->", losses[-1], file=sys.stderr)
    if len(sys.argv) > 1:
        whole = {n: p.detach().clone().contiguous() for n, p in params.items()}
        save_file(whole, f"{sys.argv[1]}/{name}.safetensors")
    return {"losses": [float(f"{x:.10g}") for x in losses], "weights": probes(params)}


def probes(tensors):
    """Four values of each tensor."""
    out = {}
    files = [x for n, p in tensors.items() for x in in_files(n, p.detach()).items()]
    for n, v in files:
        v = v.flatten()
        k = len(v)
        out[n] = [float(f"{v[i].item():.9g}") for i in (0, k // 3, k // 2, k - 1)]
    return out


def accumulate(config):
    """The Trainer on 4 rows of the text, of which the last 2, 3, 12 and 15
    targets count."""
    model = build(config, False)
    data = text()
    rows = []
    for r, counted in enumerate((2, 3, 12, 15)):
        ids = data[40 * r : 40 * r + T + 1]
        labels = ids.clone()
        labels[: T + 1 - counted] = -100
        rows.append({"input_ids": ids, "labels": labels})
    with tempfile.TemporaryDirectory() as d, contextlib.redirect_stdout(sys.stderr):
        args = TrainingArguments(
            output_dir=d,
            use_cpu=True,
            report_to="none",
            save_strategy="no",
            disable_tqdm=True,
            logging_steps=1,
            per_device_train_batch_size=2,
            gradient_accumulation_steps=2,
            max_steps=20,
            learning_rate=1e-3,
            lr_scheduler_type="constant",
            adam_beta2=0.95,
            weight_decay=0.0,
            max_grad_norm=0.0,
        )
        trainer = Trainer(model, args, train_dataset=rows)
        trainer.train()
    losses = [float(x["loss"]) for x in trainer.state.log_history if "loss" in x]
    assert len(losses) == 20
    return {"losses": losses, "weights": probes(dict(model.named_parameters()))}


def main():
    torch.set_num_threads(1)
    out = {}
    for name, config in CONFIGS.items():
        full = train(name, config, False)
        out[name] = {"config": json.dumps(config), "full": full, "lora": train(f"{name}-lora", config, True)}
    out["qwen3"]["accumulated"] = accumulate(CONFIGS["qwen3"])
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
