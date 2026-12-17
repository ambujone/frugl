"""Writes what Hugging Face transformers computes for the text of a small
Gemma4ForConditionalGeneration, for the check in
crates/frugl-train/tests/gemma4.rs.

    python gemma4_reference.py > gemma4_golden.json
    python gemma4_reference.py --model DIR TEXT
    python gemma4_reference.py --grads DIR TEXT

The model is that of gemma4_config.json, next to this file. It needs no
weights file: value i of a tensor is `value(name, i)` of
qwen3_moe_reference.py, with the name that the tensor has in the text model
alone. The scale of a layer, which transformers keeps in a buffer, is a tensor
too. Needs torch and transformers.

The JSON holds the tokens `idx` of a batch of 2 rows of 12 tokens and for a
model whose LM head is `tied` and one whose head is `untied` the `logits` of
the batch, row by row, and for each of `prompts`, 3 tokens each, the 5 tokens
that greedy decoding adds, in `greedy`. For each of the two models with a LoRA
update of rank 2 on every linear layer that `frugl new --lora` adapts, `lora`
holds the `loss` of the batch, whose targets are the tokens (i * 5 + 1) % 64,
and the gradient in float64 of each tensor: its norm and 8 of its values,
evenly spaced from the first. The LoRA matrices of the layer `x.weight` are
`x.lora_a` and `x.lora_b` and have the values of the formula too.

With --model, DIR has the files of a model of the Hub and TEXT is a UTF-8
file of at least 1,200 tokens. DIR/prompts.bin then holds what transformers
gives for each of TEXTS after <bos> and for the first 1,200 tokens of <bos>
and TEXT, in f32.
Little-endian: the number of prompts (u32) and for each prompt its length in
bytes (u32) and its UTF-8 bytes, its tokens, the positions checked, V (u32),
the logits at those positions as f32[n, V] and the tokens that greedy
decoding adds. A list of tokens or positions is its length and its values, as
u32. The positions are all of a short prompt, and every 64th and the last of
the long one.

With --grads, DIR/grads.bin holds the gradients of LoRA updates of rank 16 on
the model of DIR, computed in float64 on one row of the first 1,025 tokens of
<bos> and TEXT: the tokens as above, the loss (f64), the number of tensors (u32) and for
each the length of its name (u32), the name, its number of values (u32) and
the values as f32. It also prints how far float32 is from float64.
"""

import copy
import json
import math
import pathlib
import struct
import sys

import torch
from qwen3_moe_reference import NEW, PROMPTS, value
from transformers import Gemma4ForCausalLM

B, T = 2, 12
TEXTS = [
    "The capital of France is",
    "def fibonacci(n):\n    if n < 2:\n        return n\n",
    "Once upon a time, there was a little dragon who lived in a cave and",
    "Die Hauptstadt von \u00d6sterreich ist Wien. \u4e2d\u56fd\u7684\u9996\u90fd\u662f",
    "\u092d\u093e\u0930\u0924 \u0915\u0940 \u0930\u093e\u091c\u0927\u093e\u0928\u0940 12,345 + 678 =",
]
LONG, NEW_TOKENS = 1200, 24
ADAPTED = "q_proj k_proj v_proj o_proj gate_proj up_proj down_proj".split()


class Lora(torch.nn.Module):
    """A linear layer with a LoRA update, scaled by 2 as `frugl new` does."""

    def __init__(self, name, base, rank):
        super().__init__()
        self.base = base
        for x, shape in [("a", (rank, base.in_features)), ("b", (base.out_features, rank))]:
            flat = [value(f"{name}.lora_{x}", i) for i in range(math.prod(shape))]
            p = torch.tensor(flat, dtype=torch.float32).to(base.weight.dtype).view(shape)
            setattr(self, f"lora_{x}", torch.nn.Parameter(p))

    def forward(self, x):
        return self.base(x) + (x @ self.lora_a.T) @ self.lora_b.T * 2.0


def add_lora(model, rank):
    for name, m in list(model.named_modules()):
        if isinstance(m, torch.nn.Linear) and name.endswith(tuple(ADAPTED)):
            at, last = name.rsplit(".", 1)
            setattr(model.get_submodule(at), last, Lora(name, m, rank))


def backward(model, idx, tgt):
    """The loss and the gradient of each tensor, by its name in the file."""
    logits = model(idx, use_cache=False).logits
    loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1), tgt.flatten())
    loss.backward()
    grads = {n.replace(".base.", "."): p.grad for n, p in model.named_parameters() if p.requires_grad}
    return loss.item(), grads


def main():
    here = pathlib.Path(__file__).parent
    text = json.loads((here / "gemma4_config.json").read_text())["text_config"]
    v = text["vocab_size"]
    idx = torch.tensor([(i * 7 + 3) % v for i in range(B * T)]).view(B, T)
    out = {"idx": idx.flatten().tolist(), "prompts": PROMPTS}
    for kind in ["tied", "untied"]:
        config = {**copy.deepcopy(text), "tie_word_embeddings": kind == "tied"}
        model = Gemma4ForCausalLM(Gemma4ForCausalLM.config_class(**config)).float().eval()
        with torch.no_grad():
            scales = [(n, b) for n, b in model.named_buffers() if n.endswith("layer_scalar")]
            for name, p in [*model.named_parameters(), *scales]:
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
        model = model.double()
        add_lora(model, 2)
        tgt = torch.tensor([(i * 5 + 1) % v for i in range(B * T)]).view(B, T)
        loss, grads = backward(model, idx, tgt)
        some = lambda g: [g.norm().item(), *(g.flatten()[i * g.numel() // 8].item() for i in range(8))]
        short = lambda g: [float(f"{x:.7g}") for x in some(g)]
        out[kind]["lora"] = {"loss": loss, "grads": {n: short(g) for n, g in grads.items()}}
    print(json.dumps(out))


def text_model(name):
    """The text model of a model of the Hub, in float32."""
    from transformers import Gemma4ForConditionalGeneration

    whole, info = Gemma4ForConditionalGeneration.from_pretrained(
        name, dtype=torch.float32, output_loading_info=True
    )
    assert not info["missing_keys"], info
    with torch.device("meta"):
        model = Gemma4ForCausalLM(whole.config.text_config)
    model.model, model.lm_head = whole.model.language_model, whole.lm_head
    return model.eval()


def real(name, text):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(name)
    model = text_model(name)
    # The tokenizer does not put the <bos> first that the model expects.
    ids = tok(tok.bos_token + pathlib.Path(text).read_text(encoding="utf-8"))["input_ids"]
    assert len(ids) >= LONG, f"the text has {len(ids)} tokens"
    long = tok.decode(ids[:LONG])
    assert tok(long)["input_ids"] == ids[:LONG], "the cut text has other tokens"
    out = open(f"{name}/prompts.bin", "wb")
    u32s = lambda v: struct.pack(f"<I{len(v)}I", len(v), *v)
    out.write(struct.pack("<I", len(TEXTS) + 1))
    for p in [*(tok.bos_token + t for t in TEXTS), long]:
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


def real_grads(name, text):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(name)
    ids = tok(tok.bos_token + pathlib.Path(text).read_text(encoding="utf-8"))["input_ids"][:1025]
    idx, tgt = torch.tensor([ids[:-1]]), torch.tensor([ids[1:]])
    got = {}
    for dtype in [torch.float32, torch.float64]:
        model = text_model(name).to(dtype)
        model.requires_grad_(False)
        add_lora(model, 16)
        got[dtype] = backward(model, idx, tgt)
    (near, rounded), (loss, grads) = got[torch.float32], got[torch.float64]
    worst = max(((rounded[n] - g).norm() / g.norm()).item() for n, g in grads.items())
    print(f"loss {loss:.7f}, {near:.7f} in float32, whose gradients are up to {worst:.2e} of their norm off")
    with open(f"{name}/grads.bin", "wb") as out:
        out.write(struct.pack(f"<I{len(ids)}I", len(ids), *ids) + struct.pack("<dI", loss, len(grads)))
        for n, g in grads.items():
            out.write(struct.pack("<I", len(n)) + n.encode() + struct.pack("<I", g.numel()))
            out.write(g.float().numpy().tobytes())


if __name__ == "__main__":
    if sys.argv[1:2] == ["--model"]:
        real(*sys.argv[2:])
    elif sys.argv[1:2] == ["--grads"]:
        real_grads(*sys.argv[2:])
    else:
        main()
