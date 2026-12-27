"""Writes what Hugging Face transformers computes for SmolLM2-135M, or
another model that `frugl new` writes a program for, for the checks in
crates/frugl-train/tests/smollm2.rs.

    python smollm2_reference.py MODEL TEXT OUT_DIR [B T]

MODEL is a directory with the model's files or its name on the Hub and TEXT
is a UTF-8 text file of at least B * T + 1 tokens. The batch is B rows of T
tokens, 4 of 128 by default. Needs torch and transformers.

OUT_DIR/reference.bin holds, little-endian: the i32 values B, T, V and the
number of gradients, then the tokens and targets as i32[B, T], the logits as
f32[B, T, V], the loss as f32, and each gradient as the length of its name
(u32), its name, the number of values (u32) and the f32 values. The
gradients are those of the embedding, the LM head if it is not tied, the
final norm and the first, middle and last layers: 0, 15 and 29 for
SmolLM2-135M.

OUT_DIR/encodings.bin holds strings and their tokens: for each string its
length in bytes (u32), its UTF-8 bytes, the number of tokens (u32) and the
tokens as u16. It is written only for a vocabulary of at most 65,536
tokens, as frugl's tokenizer holds.
"""

import random
import struct
import sys

import torch
from transformers import AutoModelForCausalLM, PreTrainedTokenizerFast


def reference(model, tok, text, out, B, T):
    ids = tok(text)["input_ids"]
    assert len(ids) > B * T, f"the text has {len(ids)} tokens, need {B * T + 1}"
    idx = torch.tensor(ids[: B * T]).view(B, T)
    tgt = torch.tensor(ids[1 : B * T + 1]).view(B, T)
    logits = model(idx).logits
    v = logits.shape[-1]
    loss = torch.nn.functional.cross_entropy(logits.view(-1, v), tgt.view(-1))
    loss.backward()
    n = model.config.num_hidden_layers
    layers = {str(l) for l in (0, n // 2, n - 1)}
    grads = [
        (name, p.grad)
        for name, p in model.named_parameters()
        if "layers." not in name or name.split(".")[2] in layers
    ]
    with open(out, "wb") as f:
        f.write(struct.pack("<4i", B, T, v, len(grads)))
        f.write(idx.to(torch.int32).numpy().tobytes())
        f.write(tgt.to(torch.int32).numpy().tobytes())
        f.write(logits.detach().numpy().tobytes())
        f.write(struct.pack("<f", loss.item()))
        for name, g in grads:
            f.write(struct.pack("<I", len(name)) + name.encode())
            f.write(struct.pack("<I", g.numel()) + g.numpy().tobytes())
    print(f"loss {loss.item():.6f}, largest logit {logits.abs().max().item():.2f}")


def strings(tok, text):
    """Lines, words and random slices of the text, every token of the
    vocabulary alone and after a space, random token sequences, and every
    Unicode character below U+30000 between letters, doubled after a space
    and between a digit and a space."""
    rng = random.Random(0)
    out = set(text.splitlines()) | set(text.split())
    for _ in range(2000):
        a = rng.randrange(len(text))
        out.add(text[a : a + rng.randrange(1, 200)])
    special = set(tok.all_special_ids)
    words = [tok.decode([i]) for i in range(len(tok)) if i not in special]
    out |= set(words) | {" " + w for w in words}
    for _ in range(5000):
        out.add("".join(rng.choice(words) for _ in range(rng.randrange(2, 12))))
    for code in range(1, 0x30000):
        if not 0xD800 <= code < 0xE000:
            c = chr(code)
            out |= {f"a{c}b", f" {c}{c}", f"1{c} x"}
    out |= {"", " ", "  ", "\n\n", "a  b", "1 2", " 12345 ", "x1y22z", "it's 5's", "tab\there",
            "<|endoftext|>", "a<|im_start|>b <|im_end|>", "<|endoftext", "end \n"}
    # U+FFFD stands for bytes that are not UTF-8, which the file cannot hold.
    return sorted(s for s in out if "\ufffd" not in s)


def main():
    name, text_path, out, *bt = sys.argv[1:]
    B, T = map(int, bt) if bt else (4, 128)
    torch.manual_seed(0)
    # AutoTokenizer of transformers 5 leaves out the rule for digits in the file.
    tok = PreTrainedTokenizerFast.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float32)
    text = open(text_path, encoding="utf-8").read()
    reference(model, tok, text, f"{out}/reference.bin", B, T)
    if len(tok) > 65536:
        print(f"no encodings.bin: the vocabulary has {len(tok)} tokens")
        return
    cases = strings(tok, text)
    with open(f"{out}/encodings.bin", "wb") as f:
        for s, ids in zip(cases, tok(cases)["input_ids"]):
            b = s.encode()
            f.write(struct.pack("<I", len(b)) + b)
            f.write(struct.pack(f"<I{len(ids)}H", len(ids), *ids))
    print(f"{len(cases)} strings")


if __name__ == "__main__":
    main()
