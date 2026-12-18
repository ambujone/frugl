"""Writes what Hugging Face transformers computes for the text of a small
Qwen3_5MoeForConditionalGeneration, for the check in
crates/frugl-train/tests/qwen3_moe.rs.

    python qwen3_5_moe_reference.py > qwen3_5_moe_golden.json
    python qwen3_5_moe_reference.py --sigmoid > qwen4_gate_golden.json

The model is that of qwen3_5_moe_config.json, next to this file. Each layer
has a mixture of experts with a shared expert, and the experts of a layer are
in two tensors, `experts.gate_up_proj` and `experts.down_proj`. Value i of a
tensor is `value(name, i)` of qwen3_moe_reference.py, with the name that the
tensor has in the text model alone. The batch and the JSON are those of
qwen3_moe_reference.py. Needs torch and transformers.

With --sigmoid a sigmoid gates the output of each Gated DeltaNet in place of
SiLU, as `"output_gate_type": "sigmoid"` asks of Qwen4. transformers'
`Qwen4MoeTextRMSNormGated` is `Qwen3_5MoeRMSNormGated` with that activation.
"""

import json
import math
import pathlib
import sys

import torch
from qwen3_moe_reference import B, NEW, PROMPTS, T, value
from transformers import Qwen3_5MoeForCausalLM


def main():
    here = pathlib.Path(__file__).parent
    text = json.loads((here / "qwen3_5_moe_config.json").read_text())["text_config"]
    model = Qwen3_5MoeForCausalLM(Qwen3_5MoeForCausalLM.config_class(**text)).float().eval()
    if sys.argv[1:] == ["--sigmoid"]:
        for m in model.modules():
            if type(m).__name__ == "Qwen3_5MoeRMSNormGated":
                m.activation = "sigmoid"
    v = text["vocab_size"]
    with torch.no_grad():
        for name, p in model.named_parameters():
            flat = [value(name, i) for i in range(math.prod(p.shape))]
            p.copy_(torch.tensor(flat, dtype=torch.float64).float().view(p.shape))
        idx = torch.tensor([(i * 7 + 3) % v for i in range(B * T)]).view(B, T)
        logits = model(idx, use_cache=False).logits
        greedy = []
        for prompt in PROMPTS:
            ids = list(prompt)
            for _ in range(NEW):
                last = model(torch.tensor([ids]), use_cache=False).logits[0, -1]
                ids.append(int(last.argmax()))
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
