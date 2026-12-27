"""Writes what Hugging Face transformers computes for the small ZAYA of
zaya_reference.py with the draft heads of ZAYA1.5-8B-Diffusion, for the
check in crates/frugl-train/tests/zaya.rs.

    python zaya_draft_reference.py > zaya_draft_golden.json

The heads guess a block of K tokens at once. For block j the model reads the
tokens before the block and then K mask tokens, as vLLM runs it: each mask
token reads those tokens and every mask token, and the convolutions and the
delayed values go on from the last token before the block. The scores of a
mask token are its last hidden state times the output layer plus the Markov
head of the token before it.

The JSON holds the tokens `idx` of a batch of 2 rows of 12 tokens, the
`logits` of the next token, row by row, and the `guesses` of each token of
each block, all in float64.
"""

import json
import math
import pathlib

import torch
from inkling2_reference import Wide
from qwen3_moe_reference import value
from transformers.models.zaya import modeling_zaya
from zaya_reference import build

B, T = 2, 12
K, RANK, MASK = 4, 8, 4
DRAFT = {"block_size": K, "draft_head_type": "dspark_markov", "markov_rank": RANK, "mask_token_id": MASK}


def head(name, shape):
    flat = [value(name, i) for i in range(math.prod(shape))]
    return torch.tensor(flat, dtype=torch.float64).float().double().view(shape)


def guesses(model, row, out_w, w1, w2):
    """The scores of each token of `row` from the block that guesses it."""
    rows = []
    for j in range(T // K):
        ids = torch.tensor([row[: j * K] + [MASK] * K])
        n = ids.shape[1]
        sees = torch.ones(n, n, dtype=torch.bool).tril()
        sees[j * K :, :] = True
        mask = torch.zeros(1, 1, n, n, dtype=torch.float64).masked_fill(~sees, -math.inf)
        h = model.model(ids, attention_mask={"hybrid": mask, "conv": None}, use_cache=False)
        h = h.last_hidden_state[0, j * K :]
        before = [row[q - 1] if q > 0 else None for q in range(j * K, j * K + K)]
        last = torch.stack([w1[t] if t is not None else torch.zeros(RANK, dtype=torch.float64) for t in before])
        rows.append(h @ out_w.T + last @ w2)
    return torch.cat(rows)


def main():
    here = pathlib.Path(__file__).parent
    config = json.loads((here / "zaya_config.json").read_text())
    model, v = build(config), config["vocab_size"]
    modeling_zaya.torch = Wide()
    model = model.double()
    idx = torch.tensor([(i * 7 + 3) % v for i in range(B * T)]).view(B, T)
    c = config["hidden_size"]
    out_w = head("diffusion_output_layer.weight", [v, c])
    w1 = head("diffusion_markov_head.w1", [v, RANK])
    w2 = head("diffusion_markov_head.w2", [RANK, v])
    with torch.no_grad():
        logits = model(idx, use_cache=False).logits
        guessed = torch.stack([guesses(model, row, out_w, w1, w2) for row in idx.tolist()])
    out = {
        "draft": DRAFT,
        "idx": idx.flatten().tolist(),
        "logits": [float(f"{x:.9g}") for x in logits.flatten().tolist()],
        "guesses": [float(f"{x:.9g}") for x in guessed.flatten().tolist()],
    }
    print(json.dumps(out))


if __name__ == "__main__":
    main()
