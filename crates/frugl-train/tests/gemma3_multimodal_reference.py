"""Writes what Hugging Face transformers computes for the text of a small
Gemma3ForConditionalGeneration, for the check in
crates/frugl-train/tests/gemma3_multimodal.rs.

    python gemma3_multimodal_reference.py > gemma3_multimodal_golden.json

The model is that of gemma3_multimodal_config.json, next to this file, which
leaves fields out as Google's config.json of Gemma 3 4B does. It needs no
weights file: value i of a tensor is `value(name, i)` of
qwen3_moe_reference.py, with the name that the tensor has in the text model
alone. Needs torch, transformers and safetensors.

The JSON holds the tokens `idx` of a batch of 2 rows of 8 tokens and for a
model whose LM head is `tied` and one whose head is `untied` the `logits` of
the batch, row by row, and for each of `prompts`, 3 tokens each, the 5 tokens
that greedy decoding adds, in `greedy`. The script checks that transformers
gives the same logits for both layouts of the tensors' names, and for the
text model alone, as `frugl export` writes it.
"""

import copy
import json
import math
import pathlib
import sys
import tempfile

import torch
from qwen3_moe_reference import B, NEW, PROMPTS, T, value
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, Gemma3ForCausalLM, Gemma3ForConditionalGeneration

# The layouts of the tensors' names: where the text model's `model.` and
# its LM head go, and the prefix of the other parts.
LAYOUTS = {
    "older": ("language_model.model.", "language_model.lm_head.weight", ""),
    "newer": ("model.language_model.", "lm_head.weight", "model."),
}


def load(cls, config, weights):
    with tempfile.TemporaryDirectory() as d:
        pathlib.Path(d, "config.json").write_text(json.dumps(config))
        save_file(weights, f"{d}/model.safetensors", {"format": "pt"})
        model, info = cls.from_pretrained(d, dtype=torch.float32, output_loading_info=True)
    assert not any(info[k] for k in ("missing_keys", "unexpected_keys", "mismatched_keys")), info
    return model.eval()


def main():
    here = pathlib.Path(__file__).parent
    config = json.loads((here / "gemma3_multimodal_config.json").read_text())
    v = config["text_config"]["vocab_size"]
    idx = torch.tensor([(i * 7 + 3) % (v - 3) for i in range(B * T)]).view(B, T)
    out = {"idx": idx.flatten().tolist(), "prompts": PROMPTS}
    for kind in ["tied", "untied"]:
        config = copy.deepcopy(config)
        if kind == "untied":
            config["tie_word_embeddings"] = config["text_config"]["tie_word_embeddings"] = False
        text_config = {**config["text_config"], "architectures": ["Gemma3ForCausalLM"]}
        shapes = {
            n: p.shape for n, p in Gemma3ForCausalLM(Gemma3ForCausalLM.config_class(**text_config)).named_parameters()
        }
        text = {}
        for name, shape in shapes.items():
            flat = [value(name, i) for i in range(math.prod(shape))]
            text[name] = torch.tensor(flat, dtype=torch.float64).float().view(shape)
        # The other parts, whose values do not matter for text.
        empty = Gemma3ForConditionalGeneration(Gemma3ForConditionalGeneration.config_class(**config))
        other = {
            n.removeprefix("model."): p.detach().clone()
            for n, p in empty.named_parameters()
            if "vision_tower" in n or "multi_modal_projector" in n
        }
        logits = load(AutoModelForCausalLM, text_config, text)(idx).logits
        for prefix, head, rest in LAYOUTS.values():
            names = {n: head if n == "lm_head.weight" else prefix + n.removeprefix("model.") for n in text}
            file = {names[n]: p for n, p in text.items()} | {rest + n: p for n, p in other.items()}
            model = load(Gemma3ForConditionalGeneration, config, file)
            assert torch.equal(model(idx).logits, logits), "the text model alone differs"
        greedy = []
        for prompt in PROMPTS:
            ids = list(prompt)
            for _ in range(NEW):
                ids.append(int(model(torch.tensor([ids])).logits[0, -1].argmax()))
            greedy.append(ids[len(prompt) :])
        out[kind] = {"logits": [float(f"{x:.9g}") for x in logits.flatten().tolist()], "greedy": greedy}
        print(sorted(other), file=sys.stderr)
    print(json.dumps(out))


if __name__ == "__main__":
    with torch.no_grad():
        main()
