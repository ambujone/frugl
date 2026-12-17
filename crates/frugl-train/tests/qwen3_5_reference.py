"""Writes what Hugging Face transformers computes for the text of a small
Qwen3_5ForConditionalGeneration, for the check in
crates/frugl-train/tests/qwen3_5.rs.

    python qwen3_5_reference.py > qwen3_5_golden.json
    python qwen3_5_reference.py --model DIR TEXT

The model is that of qwen3_5_config.json, next to this file. It needs no
weights file: value i of a tensor is `value(name, i)` of
qwen3_moe_reference.py, with the name that the tensor has in the text model
alone. Needs torch, transformers and safetensors.

The JSON holds the tokens `idx` of a batch of 2 rows of 12 tokens and for a
model whose LM head is `tied` and one whose head is `untied` the `logits` of
the batch, row by row, and for each of `prompts`, 3 tokens each, the 5 tokens
that greedy decoding adds, in `greedy`.

With --model, DIR has the files of a model of the Hub and TEXT is a UTF-8
file of at least 1,200 tokens. DIR/prompts.bin then holds what transformers
gives for each of TEXTS and for the first 1,200 tokens of TEXT, in f32.
Little-endian: the number of prompts (u32) and for each prompt its length in
bytes (u32) and its UTF-8 bytes, its tokens, the positions checked, V (u32),
the logits at those positions as f32[n, V] and the tokens that greedy
decoding adds. A list of tokens or positions is its length and its values, as
u32. The positions are all of a short prompt, and every 64th and the last of
the long one.
"""

import copy
import json
import math
import pathlib
import struct
import sys

import torch
from qwen3_moe_reference import NEW, PROMPTS, value
from transformers import Qwen3_5ForCausalLM

B, T = 2, 12
TEXTS = [
    "The capital of France is",
    "def fibonacci(n):\n    if n < 2:\n        return n\n",
    "Once upon a time, there was a little dragon who lived in a cave and",
    "Die Hauptstadt von \u00d6sterreich ist Wien. \u4e2d\u56fd\u7684\u9996\u90fd\u662f",
    "\u092d\u093e\u0930\u0924 \u0915\u0940 \u0930\u093e\u091c\u0927\u093e\u0928\u0940 12,345 + 678 =",
]
LONG, NEW_TOKENS = 1200, 24


def main():
    here = pathlib.Path(__file__).parent
    text = json.loads((here / "qwen3_5_config.json").read_text())["text_config"]
    v = text["vocab_size"]
    idx = torch.tensor([(i * 7 + 3) % v for i in range(B * T)]).view(B, T)
    out = {"idx": idx.flatten().tolist(), "prompts": PROMPTS}
    for kind in ["tied", "untied"]:
        config = {**copy.deepcopy(text), "tie_word_embeddings": kind == "tied"}
        model = Qwen3_5ForCausalLM(Qwen3_5ForCausalLM.config_class(**config)).float().eval()
        with torch.no_grad():
            for name, p in model.named_parameters():
                flat = [value(name, i) for i in range(math.prod(p.shape))]
                p.copy_(torch.tensor(flat, dtype=torch.float64).float().view(p.shape))
            logits = model(idx, use_cache=False).logits
            greedy = []
            for prompt in PROMPTS:
                ids = list(prompt)
                for _ in range(NEW):
                    last = model(torch.tensor([ids]), use_cache=False).logits[0, -1]
                    ids.append(int(last.argmax()))
                greedy.append(ids[len(prompt) :])
        out[kind] = {"logits": [float(f"{x:.9g}") for x in logits.flatten().tolist()], "greedy": greedy}
    print(json.dumps(out))


def real(name, text):
    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

    tok = AutoTokenizer.from_pretrained(name)
    model, info = Qwen3_5ForConditionalGeneration.from_pretrained(
        name, dtype=torch.float32, output_loading_info=True
    )
    assert not info["missing_keys"], info
    model.eval()
    ids = tok(pathlib.Path(text).read_text(encoding="utf-8"))["input_ids"]
    assert len(ids) >= LONG, f"the text has {len(ids)} tokens"
    long = tok.decode(ids[:LONG])
    assert tok(long)["input_ids"] == ids[:LONG], "the cut text has other tokens"
    out = open(f"{name}/prompts.bin", "wb")
    u32s = lambda v: struct.pack(f"<I{len(v)}I", len(v), *v)
    out.write(struct.pack("<I", len(TEXTS) + 1))
    for p in [*TEXTS, long]:
        ids = tok(p)["input_ids"]
        n = len(ids)
        at = list(range(n)) if n < LONG else sorted({*range(63, n, 64), n - 1})
        with torch.no_grad():
            logits = model(torch.tensor([ids]), use_cache=False).logits[0, at]
            new = list(ids)
            for _ in range(NEW_TOKENS):
                last = model(torch.tensor([new]), use_cache=False).logits[0, -1]
                new.append(int(last.argmax()))
        out.write(struct.pack("<I", len(p.encode())) + p.encode() + u32s(ids) + u32s(at))
        out.write(struct.pack("<I", logits.shape[-1]) + logits.numpy().tobytes() + u32s(new[n:]))
        print(f"{p[:40]!r}: {n} tokens, largest logit {logits.abs().max():.2f} -> {tok.decode(new[n:])!r}")
    out.close()


if __name__ == "__main__":
    if sys.argv[1:2] == ["--model"]:
        real(*sys.argv[2:])
    else:
        main()
