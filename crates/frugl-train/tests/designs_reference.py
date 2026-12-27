"""Writes what Hugging Face transformers computes for small models of several
designs, for the check in crates/frugl-train/tests/families.rs.

    python designs_reference.py > designs_golden.json

Needs torch and transformers. The code of Aion, Nanbeige, LFM3 and LFM3-VL comes
from their pages on the Hub: transformers has no Aion and no Nanbeige and its LFM3
turns every channel of a head with full attention, whatever `partial_rotary_factor` says. No model
needs a weights file: value i of a tensor is `value(name, i)` of
qwen3_moe_reference.py.

For each model the JSON holds its config.json, as the files on the Hub have it,
the `logits` of the tokens (i * 7 + 3) % V in 2 rows of 12, row by row and the
6 tokens that greedy decoding adds to each of `prompts`, in `greedy`. `loss` is
that of the batch with a LoRA update of rank 2 on every linear layer that
`frugl new --lora` adapts, whose targets are the tokens (i * 5 + 1) % V. `grads`
holds the gradient in float64 of each LoRA tensor: its norm and 3 of its values,
evenly spaced from the first. The LoRA matrices of the layer `x.weight` are
`x.lora_a` and `x.lora_b` and have the values of the formula too.
"""

import contextlib
import copy
import json
import pathlib
import sys
import tempfile

import torch
import transformers
from safetensors.torch import load_file, save_file
from transformers.dynamic_module_utils import get_class_from_dynamic_module

from qwen3_moe_reference import value

V, B, T, NEW = 32, 2, 12, 6
PROMPTS = [[3, 10, 17], [5], list(range(9, 17))]
LLAMA = "q_proj k_proj v_proj o_proj gate_proj up_proj down_proj".split()

VISION = {"depth": 1, "hidden_size": 16, "intermediate_size": 16, "num_heads": 2, "out_hidden_size": 32}
QWEN = {
    "attention_dropout": 0.0,
    "hidden_act": "silu",
    "hidden_size": 32,
    "intermediate_size": 48,
    "max_position_embeddings": 64,
    "num_attention_heads": 4,
    "num_hidden_layers": 2,
    "num_key_value_heads": 2,
    "rms_norm_eps": 1e-06,
    "rope_theta": 1000000.0,
    "vocab_size": V,
}
# The classes whose code is on the Hub: the file, the model and its commit.
ON_HUB = {
    "AionInstructForCausalLM": (
        "modeling_aion_instruct",
        "microsoft/Aion-1.0-Instruct-2.3B",
        "f0323e118c5b811e53e48601a887d40d00e4acf9",
    ),
    "OlmicroForCausalLM": (
        "modeling_olmicro",
        "salyamq/olmicro-2.7b-instruct",
        "2fe792005569431b97357cdc94b046f47829b522",
    ),
    "Spark2_5ForCausalLM": (
        "modeling_spark",
        "daydreamwarrior/Spark-X2.6-4B",
        "66731df0e04a86eff699a5191839b5ebead2a6c5",
    ),
    "NanbeigeForCausalLM": (
        "modeling_nanbeige",
        "Nanbeige/Nanbeige4.3-3B",
        "1839e48bbb22c1991b1b7ff53122a26d981fc82d",
    ),
    "Lfm3ForCausalLM": (
        "modeling_lfm3",
        "LiquidAI/LFM3-1.7B",
        "f72dfe953f534820b0cbbbff63b003fd2d43ced5",
    ),
    "Lfm3VlForConditionalGeneration": (
        "modeling_lfm3_vl",
        "LiquidAI/LFM3-VL-2B",
        "f0d0e1df7bbbfad5bee7ea013f07ab1e9045645e",
    ),
}
# The code of olmicro asks for this under the name that an older transformers gave it.
transformers.integrations.use_kernel_func_from_hub = transformers.integrations.use_kernel_forward_from_hub
# The classes that join or rename the tensors of the model's file.
OTHER_FILE = ["MiniCPM5MoeForCausalLM"]
MROPE = {"type": "mrope", "mrope_section": [1, 1, 2]}
# The text model of a Gemma 4 without inputs of its own for each layer.
GEMMA4 = {
    "attention_bias": False,
    "attention_dropout": 0.0,
    "attention_k_eq_v": True,
    "enable_moe_block": False,
    "final_logit_softcapping": 30.0,
    "global_head_dim": 16,
    "head_dim": 8,
    "hidden_activation": "gelu_pytorch_tanh",
    "hidden_size": 32,
    "hidden_size_per_layer_input": 0,
    "intermediate_size": 48,
    "layer_types": ["sliding_attention", "full_attention"] * 2,
    "max_position_embeddings": 64,
    "model_type": "gemma4_unified_text",
    "num_attention_heads": 4,
    "num_global_key_value_heads": 1,
    "num_hidden_layers": 4,
    "num_key_value_heads": 2,
    "num_kv_shared_layers": 0,
    "pad_token_id": 0,
    "rms_norm_eps": 1e-06,
    "rope_parameters": {
        "full_attention": {
            "partial_rotary_factor": 0.25,
            "rope_theta": 1000000.0,
            "rope_type": "proportional",
        },
        "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"},
    },
    "sliding_window": 5,
    "tie_word_embeddings": True,
    "use_bidirectional_attention": "vision",
    "vocab_size": V,
    "vocab_size_per_layer_input": V,
}

SMALL_VISION = {
    "hidden_size": 16,
    "intermediate_size": 16,
    "num_attention_heads": 2,
    "num_hidden_layers": 1,
    "num_key_value_heads": 2,
}
# The text model of an LFM3.
LFM3 = {
    "conv_L_cache": 7,
    "conv_bias": False,
    "head_dim": 16,
    "hidden_size": 32,
    "intermediate_size": 48,
    "layer_types": ["conv", "conv", "full_attention", "conv", "sliding_attention"],
    "max_position_embeddings": 64,
    "model_type": "lfm3",
    "norm_eps": 1e-05,
    "num_attention_heads": 4,
    "num_hidden_layers": 5,
    "num_key_value_heads": 2,
    "pad_token_id": 0,
    "rope_parameters": {
        "full_attention": {
            "partial_rotary_factor": 0.5,
            "rope_theta": 1000000.0,
            "rope_type": "default",
        },
        "sliding_attention": {"rope_theta": 10000, "rope_type": "default"},
    },
    "sliding_window": 5,
    "tie_word_embeddings": True,
    "use_sandwich_norm": True,
    "vocab_size": V,
}
LFM3_LINEAR = "q_proj k_proj v_proj o_proj in_proj out_proj w1 w2 w3".split()
# The text model of a Qwen 3.5: Gated DeltaNet and gated attention.
QWEN3_5 = {
    "attention_bias": False,
    "attention_dropout": 0.0,
    "head_dim": 16,
    "hidden_act": "silu",
    "hidden_size": 32,
    "intermediate_size": 48,
    "layer_types": ["linear_attention", "full_attention"],
    "linear_conv_kernel_dim": 4,
    "linear_key_head_dim": 8,
    "linear_num_key_heads": 4,
    "linear_num_value_heads": 4,
    "linear_value_head_dim": 8,
    "max_position_embeddings": 64,
    "model_type": "qwen3_5_text",
    "num_attention_heads": 4,
    "num_hidden_layers": 2,
    "num_key_value_heads": 2,
    "rms_norm_eps": 1e-06,
    "rope_parameters": {"partial_rotary_factor": 0.25, "rope_theta": 10000000, "rope_type": "default"},
    "tie_word_embeddings": True,
    "vocab_size": V,
}

# The name of a model, the class that computes it, its config.json and the
# linear layers that LoRA adapts.
MODELS = {
    "qwen2_5_vl": (
        "Qwen2_5_VLForConditionalGeneration",
        {
            **QWEN,
            "architectures": ["Qwen2_5_VLForConditionalGeneration"],
            "model_type": "qwen2_5_vl",
            "max_window_layers": 2,
            "rope_scaling": MROPE,
            "sliding_window": 64,
            "tie_word_embeddings": True,
            "use_sliding_window": False,
            "vision_config": VISION,
        },
        LLAMA,
    ),
    "qwen3_vl": (
        "Qwen3VLForConditionalGeneration",
        {
            "architectures": ["Qwen3VLForConditionalGeneration"],
            "model_type": "qwen3_vl",
            "text_config": {
                **QWEN,
                "attention_bias": False,
                "head_dim": 16,
                "model_type": "qwen3_vl_text",
                "rope_scaling": {"mrope_interleaved": True, "mrope_section": [3, 3, 2], "rope_type": "default"},
            },
            "tie_word_embeddings": False,
            "vision_config": {**VISION, "deepstack_visual_indexes": [0]},
        },
        LLAMA,
    ),
    "gpt2": (
        "GPT2LMHeadModel",
        {
            "activation_function": "gelu_new",
            "architectures": ["GPT2LMHeadModel"],
            "layer_norm_epsilon": 1e-05,
            "model_type": "gpt2",
            "n_embd": 32,
            "n_head": 4,
            "n_layer": 2,
            "n_positions": 16,
            "vocab_size": V,
        },
        ["c_attn", "c_proj", "c_fc"],
    ),
    "nanbeige": (
        "NanbeigeForCausalLM",
        {
            "architectures": ["NanbeigeForCausalLM"],
            "attention_bias": False,
            "attention_dropout": 0.0,
            "head_dim": 16,
            "hidden_act": "silu",
            "hidden_size": 32,
            "intermediate_size": 48,
            "loop_loss_weights": [],
            "max_position_embeddings": 64,
            "model_type": "nanbeige",
            "num_attention_heads": 4,
            "num_hidden_layers": 2,
            "num_key_value_heads": 2,
            "num_loops": 2,
            "pretraining_tp": 1,
            "rms_norm_eps": 1e-05,
            "rope_scaling": None,
            "rope_theta": 120000000,
            "skip_loop_final_norm": False,
            "tie_word_embeddings": False,
            "vocab_size": V,
        },
        LLAMA,
    ),
    "lfm3": (
        "Lfm3ForCausalLM",
        {**LFM3, "architectures": ["Lfm3ForCausalLM"]},
        LFM3_LINEAR,
    ),
    # Two models that put a text model above into a class of their own.
    "lfm3_vl": (
        "Lfm3VlForConditionalGeneration",
        {
            "architectures": ["Lfm3VlForConditionalGeneration"],
            "image_token_id": 31,
            "model_type": "lfm3_vl",
            "text_config": LFM3,
            "tie_word_embeddings": True,
            "video_token_id": 30,
            "vision_config": SMALL_VISION,
        },
        LFM3_LINEAR,
    ),
    "minicpm_ocr": (
        "MiniCPMOcrForConditionalGeneration",
        {
            "architectures": ["MiniCPMOcrForConditionalGeneration"],
            "model_type": "minicpm_ocr",
            "insert_layer_id": 0,
            "text_config": QWEN3_5,
            "tie_word_embeddings": True,
            "vision_config": SMALL_VISION,
        },
        LLAMA + ["in_proj_qkv", "out_proj"],
    ),
    "gemma4_12b": (
        "Gemma4UnifiedForConditionalGeneration",
        {
            "architectures": ["Gemma4UnifiedForConditionalGeneration"],
            "model_type": "gemma4_unified",
            "text_config": GEMMA4,
            "tie_word_embeddings": True,
        },
        LLAMA,
    ),
    "gemma4_experts": (
        "Gemma4ForCausalLM",
        {
            **GEMMA4,
            "architectures": ["Gemma4ForCausalLM"],
            "enable_moe_block": True,
            "model_type": "gemma4_text",
            "moe_intermediate_size": 24,
            "num_experts": 8,
            "top_k_experts": 2,
        },
        LLAMA,
    ),
}


def in_text(name):
    """Whether a tensor is not in a part that reads images or sound."""
    return not any(part in name for part in ["vis", "audio", "projector", "merger"])


def own_name(name):
    """The name that a tensor of a multimodal model has in its text model and that a
    layer of transformers has in the model's file."""
    return name.replace("language_model.", "").replace("q_gate_proj", "q_proj")


def filled(name, shape, dtype):
    n = torch.Size(shape).numel()
    return torch.tensor([value(name, i) for i in range(n)], dtype=torch.float64).float().to(dtype).view(shape)


class Lora(torch.nn.Module):
    """A linear layer with a LoRA update, scaled by 2 as `frugl new` does."""

    def __init__(self, name, base, rank=2):
        super().__init__()
        self.base = base
        # GPT-2 keeps a weight as [in, out].
        turned = type(base).__name__ == "Conv1D"
        o, i = base.weight.shape[::-1] if turned else base.weight.shape
        self.lora_a = torch.nn.Parameter(filled(f"{name}.lora_a", (rank, i), base.weight.dtype))
        self.lora_b = torch.nn.Parameter(filled(f"{name}.lora_b", (o, rank), base.weight.dtype))

    def forward(self, x):
        return self.base(x) + (x @ self.lora_a.T) @ self.lora_b.T * 2.0


def build(cls, config, dtype):
    if cls in ON_HUB:
        file, model, commit = ON_HUB[cls]
        # Its import prints notes, which are no part of the JSON.
        with contextlib.redirect_stdout(sys.stderr):
            cls = get_class_from_dynamic_module(f"{file}.{cls}", model, revision=commit)
    else:
        cls = getattr(transformers, cls)
    config = cls.config_class(**copy.deepcopy(config))
    # The faster code for experts takes no float64.
    config._experts_implementation = "eager"
    model = cls(config).to(dtype).eval()
    if cls.__name__ in OTHER_FILE:
        # transformers writes the file as it is on the Hub and reads it again.
        with tempfile.TemporaryDirectory() as path:
            model.save_pretrained(path)
            file = pathlib.Path(path, "model.safetensors")
            tensors = {n: filled(n, t.shape, torch.float32) for n, t in load_file(file).items()}
            save_file(tensors, file, {"format": "pt"})
            return cls.from_pretrained(path, experts_implementation="eager").to(dtype).eval()
    with torch.no_grad():
        # The scale of a layer of Gemma 4 is not a parameter.
        scales = [b for b in model.named_buffers() if b[0].endswith("layer_scalar")]
        for name, p in [*model.named_parameters(), *scales]:
            if in_text(name):
                p.copy_(filled(own_name(name), p.shape, dtype))
    return model


def digits(x):
    return [float(f"{v:.7g}") for v in x]


def check(cls, config, adapted):
    model = build(cls, config, torch.float32)
    run = lambda ids: model(torch.tensor(ids), use_cache=False).logits
    idx = [[(i * 7 + 3) % V for i in range(b * T, (b + 1) * T)] for b in range(B)]
    with torch.no_grad():
        out = {"config": config, "logits": digits(run(idx).flatten().tolist()), "greedy": []}
        for prompt in PROMPTS:
            ids = list(prompt)
            for _ in range(NEW):
                ids.append(int(run([ids])[0, -1].argmax()))
            out["greedy"].append(ids[len(prompt) :])

    model = build(cls, config, torch.float64).requires_grad_(False)
    for name, m in list(model.named_modules()):
        if in_text(name) and name.rsplit(".", 1)[-1] in adapted:
            at, last = name.rsplit(".", 1)
            setattr(model.get_submodule(at), last, Lora(own_name(name), m))
    tgt = torch.tensor([(i * 5 + 1) % V for i in range(B * T)])
    loss = torch.nn.functional.cross_entropy(run(idx).flatten(0, 1), tgt)
    loss.backward()
    some = lambda g: [g.norm().item(), *(g.flatten()[i * g.numel() // 3].item() for i in range(3))]
    grads = {own_name(n): digits(some(p.grad)) for n, p in model.named_parameters() if p.requires_grad}
    return {**out, "loss": loss.item(), "grads": grads}


if __name__ == "__main__":
    models = {name: check(*model) for name, model in MODELS.items()}
    # Each case has lines of its own, so a diff that adds one shows no other.
    cases = ({"prompts": PROMPTS} | models).items()
    print("{" + "\n,\n".join(f"{json.dumps(k)}:\n{json.dumps(v)}" for k, v in cases) + "\n}")
