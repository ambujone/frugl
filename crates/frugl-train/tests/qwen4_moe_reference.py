"""Writes what Hugging Face transformers computes for the text of a small
Qwen4MoeForConditionalGeneration, for the check in
crates/frugl-train/tests/qwen4_moe.rs.

    python qwen4_moe_reference.py > qwen4_moe_golden.json
    python qwen4_moe_reference.py --long > qwen4_moe_long_golden.json

The model is that of qwen4_moe_config.json, next to this file. It needs no
weights file: value i of a tensor is `value(name, i)` of
qwen3_moe_reference.py, with the name that the tensor has in the text model
alone. The table of n-gram embeddings is one tensor there, whose values are
rounded to bf16. Needs torch and transformers 5.27.

The JSON holds the numbers of the table's hash, as strings, the tokens `idx`
of a batch of 2 rows of 11 tokens, the longest text whose tokens the sparse
attention of the model all reads and the `logits` of the batch, row by row.
`greedy` has the 5 tokens that greedy decoding adds to each of `prompts`, 3
tokens each, with and without a cache. `lora` is that of
qwen3_5_reference.py for LoRA updates of rank 2 on q, k, v and o.

With --long it has the tokens of 2 rows of 30, of which that attention leaves
some out, their `logits` in float64 and the 6 tokens that `greedy` decoding
adds to `prompts`, the first 20 and 9 of a row. Of blocks with the same score,
such as 0, the attention of transformers takes any, so this script has it take
the first, as its `deterministic` does and frugl.
"""

import json
import math
import pathlib
import sys

import torch
import qwen3_5_reference as reference
from qwen3_moe_reference import NEW, PROMPTS, value
from transformers import Qwen4MoeForCausalLM
from transformers.models.qwen4_moe import modeling_qwen4_moe as modeling

B, T, LONG = 2, 11, 30
TABLE = "model.layers.1.ple.ple_embedding."


def build(text):
    model = Qwen4MoeForCausalLM(Qwen4MoeForCausalLM.config_class(**text)).float().eval()
    with torch.no_grad():
        for name, p in model.named_parameters():
            flat = [value(name, i) for i in range(math.prod(p.shape))]
            p.copy_(torch.tensor(flat, dtype=torch.float64).float().view(p.shape))
            if name.startswith(TABLE):
                p.copy_(p.bfloat16().float())
    return model


def main():
    select = modeling.select_topk_indices
    modeling.select_topk_indices = lambda scores, budget: select(scores, budget, deterministic=True)
    here = pathlib.Path(__file__).parent
    text = json.loads((here / "qwen4_moe_config.json").read_text())["text_config"]
    model, v = build(text), text["vocab_size"]
    # Token 5 ends a text.
    tokens = [(i * 7 + 3) % v for i in range(B * T)]
    tokens[4] = tokens[T + 1] = tokens[T + 7] = tokens[T + 8] = 5
    idx = torch.tensor(tokens).view(B, T)
    with torch.no_grad():
        logits = model(idx, use_cache=False).logits
        greedy = []
        for prompt in PROMPTS:
            ids = list(prompt)
            for _ in range(NEW):
                last = model(torch.tensor([ids]), use_cache=False).logits[0, -1]
                ids.append(int(last.argmax()))
            cached = model.generate(torch.tensor([prompt]), max_new_tokens=NEW, do_sample=False, eos_token_id=-1)
            assert cached[0].tolist() == ids
            greedy.append(ids[len(prompt) :])
        # One token more and the attention leaves some out.
        longer = torch.tensor([(i * i * 5 + i * 7 + 3) % v for i in range(B * LONG)]).view(B, LONG)
        sparse = model(longer, use_cache=False).logits
        again = build({**text, "indexer_budget": 64})
        dense = again(longer, use_cache=False).logits
        assert torch.allclose(sparse[:, :T], dense[:, :T]) and not torch.allclose(sparse[:, T:], dense[:, T:])
        starts = [longer[0, :20], longer[1, :9]]
        more = [model.generate(x[None], max_new_tokens=6, do_sample=False, eos_token_id=-1)[0, len(x) :] for x in starts]
        assert torch.equal(again(idx, use_cache=False).logits, logits)
    table = model.model.layers[1].ple.ple_embedding
    out = {
        "multipliers": [str(x) for x in table.layer_multipliers.tolist()],
        "sizes": [str(x) for x in table.ngram_heads_vocab_sizes.tolist()],
        "offsets": [str(x) for x in table.ngram_heads_offsets.tolist()],
        "table": list(table.ngram_embedding.weight.shape),
        "idx": tokens,
        "logits": [float(f"{x:.9g}") for x in logits.flatten().tolist()],
        "prompts": PROMPTS,
        "greedy": greedy,
    }
    # The faster way to run the experts takes no float64.
    model.config._experts_implementation = "eager"
    model = model.double()
    with torch.no_grad():
        exact = model(longer, use_cache=False).logits
    if "--long" in sys.argv:
        long = {
            "idx": longer.flatten().tolist(),
            "prompts": [x.tolist() for x in starts],
            "greedy": [x.tolist() for x in more],
            "logits": [round(x, 6) for x in exact.flatten().tolist()],
        }
        return print(json.dumps(long))
    reference.ADAPTED = [n for n in reference.ADAPTED if not n.startswith(("gate", "up", "down"))]
    reference.add_lora(model, 2)
    tgt = torch.tensor([(i * 5 + 1) % v for i in range(B * T)]).view(B, T)
    loss, grads = reference.backward(model, idx, tgt)
    some = lambda g: [g.norm().item(), *(g.flatten()[i * g.numel() // 8].item() for i in range(8))]
    # The indexer picks tokens and has no gradient. The table is no param of
    # frugl's program.
    kept = {n: g for n, g in grads.items() if g is not None and not n.startswith(TABLE)}
    out["lora"] = {"loss": loss, "grads": {n: [float(f"{x:.6g}") for x in some(g)] for n, g in kept.items()}}
    print(json.dumps(out))


if __name__ == "__main__":
    main()
