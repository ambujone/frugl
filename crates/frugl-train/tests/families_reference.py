"""Writes what Hugging Face transformers computes for small models of families
whose layers are close to a Llama's, for the check in
crates/frugl-train/tests/families.rs.

    python families_reference.py > families_golden.json

Needs torch and transformers. The JSON holds for each model what
designs_reference.py describes.
"""

import json

from designs_reference import LLAMA, V, check

SMALL = {
    "attention_bias": False,
    "attention_dropout": 0.0,
    "hidden_act": "silu",
    "hidden_size": 32,
    "intermediate_size": 48,
    "max_position_embeddings": 64,
    "num_attention_heads": 4,
    "num_hidden_layers": 2,
    "num_key_value_heads": 2,
    "rms_norm_eps": 1e-05,
    "rope_scaling": None,
    "rope_theta": 10000.0,
    "vocab_size": V,
}

YARN = {
    "beta_fast": 32.0,
    "beta_slow": 1.0,
    "factor": 4.0,
    "original_max_position_embeddings": 4096,
    "rope_type": "yarn",
}

# The name of a model, the class that computes it, its config.json and the linear layers
# that LoRA adapts if they are not a Llama's.
MODELS = {
    "granite": (
        "GraniteForCausalLM",
        {
            **SMALL,
            "architectures": ["GraniteForCausalLM"],
            "attention_multiplier": 0.2,
            "embedding_multiplier": 12.0,
            "logits_scaling": 2.0,
            "mlp_bias": False,
            "model_type": "granite",
            "residual_multiplier": 0.5,
            "tie_word_embeddings": True,
        },
    ),
    # The second and the fourth layer have no RoPE.
    "smollm3": (
        "SmolLM3ForCausalLM",
        {
            **SMALL,
            "architectures": ["SmolLM3ForCausalLM"],
            "layer_types": ["full_attention"] * 4,
            "mlp_bias": False,
            "model_type": "smollm3",
            "no_rope_layer_interval": 2,
            "no_rope_layers": [1, 0, 1, 0],
            "num_hidden_layers": 4,
            "pad_token_id": None,
            "sliding_window": None,
            "tie_word_embeddings": True,
            "use_sliding_window": False,
        },
    ),
    "olmo2": (
        "Olmo2ForCausalLM",
        {
            **SMALL,
            "architectures": ["Olmo2ForCausalLM"],
            "model_type": "olmo2",
            "tie_word_embeddings": False,
        },
    ),
    # YaRN blends the frequencies of two of the 8 pairs of a head. Every fourth layer
    # has full attention.
    "olmo3": (
        "Olmo3ForCausalLM",
        {
            **SMALL,
            "architectures": ["Olmo3ForCausalLM"],
            "head_dim": 16,
            "model_type": "olmo3",
            "num_hidden_layers": 4,
            "rope_scaling": {**YARN, "attention_factor": 1.25},
            "rope_theta": 100.0,
            "sliding_window": 5,
            "tie_word_embeddings": False,
        },
    ),
    # The first layer has no experts. The bias of the router changes what it picks.
    "minicpm5_moe": (
        "MiniCPM5MoeForCausalLM",
        {
            **SMALL,
            "architectures": ["MiniCPM5MoEForCausalLM"],
            "first_k_dense_replace": 1,
            "head_dim": 16,
            "model_type": "minicpm5_moe",
            "moe_intermediate_size": 24,
            "n_routed_experts": 8,
            "n_shared_experts": 2,
            "num_experts_per_tok": 3,
            "num_hidden_layers": 3,
            "routed_scaling_factor": 3.66,
            "tie_word_embeddings": False,
            "use_gated_attention": True,
        },
        ["q_gate_proj", "k_proj", "v_proj", "o_proj"],
    ),
    "olmicro": (
        "OlmicroForCausalLM",
        {
            **SMALL,
            "architectures": ["OlmicroForCausalLM"],
            "embed_scale": 5.656854249492381,
            "embedding_norm_eps": 1e-06,
            "head_dim": 12,
            "layer_types": (["linear_attention"] * 4 + ["full_attention"]) * 2,
            "linear_allow_neg_eigval": True,
            "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": 10,
            "linear_num_key_heads": 3,
            "linear_num_value_heads": 3,
            "linear_value_head_dim": 14,
            "model_type": "olmicro",
            "num_hidden_layers": 10,
            "pad_token_id": None,
            "rms_norm_eps": 1e-06,
            "tie_word_embeddings": False,
            "use_attention_gate": True,
            "use_head_qk_norm": True,
        },
        ["up_proj", "down_proj"],
    ),
    "spark": (
        "Spark2_5ForCausalLM",
        {
            **SMALL,
            "architectures": ["Spark2_5ForCausalLM"],
            "head_dim": 16,
            "headwise_attn_output_gate": True,
            "hidden_act": "gelu",
            "layer_types": ["sliding_attention"] * 3 + ["full_attention"],
            "model_type": "spark2_5",
            "num_hidden_layers": 4,
            "rms_norm_eps": 1e-06,
            "rope_parameters": {
                "full_attention": {"partial_rotary_factor": 0.25, "rope_theta": 5000000},
                "sliding_attention": {"partial_rotary_factor": 1.0, "rope_theta": 10000},
            },
            "sliding_window": 5,
            "tie_word_embeddings": True,
        },
        ["q_k_v_proj", "out_proj"],
    ),
    "aion": (
        "AionInstructForCausalLM",
        {
            **{k: v for k, v in SMALL.items() if not k.startswith("rope_")},
            "architectures": ["AionInstructForCausalLM"],
            "head_dim": 16,
            "layer_types": ["sliding_attention", "full_attention", "sliding_attention"],
            "model_type": "aion_instruct",
            "num_hidden_layers": 3,
            "rope_parameters": {
                "full_attention": {**YARN, "rope_theta": 100.0},
                "sliding_attention": {"rope_theta": 500.0, "rope_type": "default"},
            },
            "sliding_window": 5,
            "tie_word_embeddings": True,
        },
    ),
}


if __name__ == "__main__":
    models = {name: check(*(*model, LLAMA)[:3]) for name, model in MODELS.items()}
    # Each model has lines of its own, so a diff that adds one shows no other.
    print("{" + "\n,\n".join(f"{json.dumps(k)}:\n{json.dumps(v)}" for k, v in models.items()) + "\n}")
