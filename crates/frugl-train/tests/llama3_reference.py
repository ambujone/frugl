"""Writes what Hugging Face transformers computes for Llama 3.2 1B, for the
check in crates/frugl-train/tests/llama3.rs.

    python llama3_reference.py MODEL TEXT OUT_DIR [B T]

MODEL is a directory with the model's files or its name on the Hub and TEXT
is a UTF-8 text file of at least B * T + 1 tokens. The batch is B rows of T
tokens, 1 of 128 by default. Needs torch and transformers.

OUT_DIR/reference.bin holds, little-endian: the i32 values B, T and V, the
tokens as i32[B, T] and the logits as f32[B, T, V]. Then the number of
prompts (u32) and for each prompt its length in bytes (u32), its UTF-8
bytes, the number of tokens that greedy decoding adds (u32), those tokens
as u32, the length of their text in bytes (u32) and the text. Like frugl,
decoding starts after <|begin_of_text|> and stops before <|end_of_text|>,
<|eom_id|> or <|eot_id|>.

OUT_DIR/encodings.bin holds strings and their tokens without the
<|begin_of_text|> that the post-processor puts first: for each string its
length in bytes (u32), its UTF-8 bytes, the same again (the tokenizer has
no normalizer), the number of tokens (u32) and the tokens as u32.
"""

import random
import struct
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

PROMPTS = [
    "The capital of France is",
    "def fibonacci(n):",
    "Once upon a time, there was a little dragon who",
    "中国的首都是",
]
NEW = 40
STOPS = ["<|end_of_text|>", "<|eom_id|>", "<|eot_id|>"]


def reference(model, tok, text, out, B, T):
    ids = tok(text)["input_ids"]
    assert len(ids) > B * T, f"the text has {len(ids)} tokens, need {B * T + 1}"
    idx = torch.tensor(ids[: B * T]).view(B, T)
    with torch.no_grad():
        logits = model(idx).logits
    with open(out, "wb") as f:
        f.write(struct.pack("<3i", B, T, logits.shape[-1]))
        f.write(idx.to(torch.int32).numpy().tobytes())
        f.write(logits.numpy().tobytes())
        f.write(struct.pack("<I", len(PROMPTS)))
        start = tok.convert_tokens_to_ids("<|begin_of_text|>")
        stops = set(tok.convert_tokens_to_ids(STOPS))
        for p in PROMPTS:
            prompt = tok(p, add_special_tokens=False)["input_ids"]
            new = greedy(model, [start] + prompt, stops)
            text = tok.decode(new).encode()
            f.write(struct.pack("<I", len(p.encode())) + p.encode())
            f.write(struct.pack(f"<I{len(new)}I", len(new), *new))
            f.write(struct.pack("<I", len(text)) + text)
            print(f"{p!r} -> {tok.decode(new)!r}")
    print(f"largest logit {logits.abs().max().item():.2f}")


def greedy(model, ids, stops):
    """Up to NEW tokens that follow `ids`, each the most likely one,
    without a token of `stops` and what would follow it."""
    ids = list(ids)
    start = len(ids)
    with torch.no_grad():
        for _ in range(NEW):
            logits = model(torch.tensor([ids])).logits[0, -1]
            if int(logits.argmax()) in stops:
                break
            ids.append(int(logits.argmax()))
    return ids[start:]


def strings(tok, text):
    """Lines, words and random slices of the text, every token of the
    vocabulary alone and after a space, random token sequences, numbers,
    every Unicode character below U+30000 in several contexts and Hangul
    letters."""
    rng = random.Random(0)
    out = set(text.splitlines()) | set(text.split())
    for _ in range(20000):
        a = rng.randrange(len(text))
        out.add(text[a : a + rng.randrange(1, 200)])
    special = set(tok.all_special_ids)
    words = [tok.decode([i]) for i in range(len(tok)) if i not in special]
    out |= set(words) | {" " + w for w in words}
    for _ in range(40000):
        out.add("".join(rng.choice(words) for _ in range(rng.randrange(2, 12))))
    # Runs of digits split into words of up to three.
    digits = "0123456789١٢½Ⅷ１"
    for n in range(1, 13):
        for _ in range(200):
            d = "".join(rng.choice(digits) for _ in range(n))
            out |= {d, f" {d}", f"x{d}y", f"{d}.{d[::-1]}", f"a {d}\n"}
    for code in range(1, 0x30000):
        if not 0xD800 <= code < 0xE000:
            c = chr(code)
            out |= {f"a{c}b", f" {c}{c}", f"1{c} x", f"{c}́", f"á{c}"}
    for l in range(0x1100, 0x1113):
        for v in range(0x1161, 0x1176):
            out |= {chr(l) + chr(v), chr(l) + chr(v) + chr(0x11A8 + rng.randrange(27))}
    out |= {"", " ", "  ", "\n\n", "a  b", "1 2", " 12345 ", "x1y22z", "it's 5's", "tab\there",
            "<|begin_of_text|>", "a<|eot_id|>b <|end_of_text|>", "<|begin_of_text", "end \n",
            "<|reserved_special_token_5|>x", "ẹ́ ṩ Å 각",
            "I'LL 'Re 'ſ"}
    # U+FFFD stands for bytes that are not UTF-8, which the file cannot hold.
    return sorted(s for s in out if "�" not in s)


def main():
    name, text_path, out, *bt = sys.argv[1:]
    B, T = map(int, bt) if bt else (1, 128)
    tok = AutoTokenizer.from_pretrained(name)
    text = open(text_path, encoding="utf-8").read()
    cases = strings(tok, text)
    assert tok.backend_tokenizer.normalizer is None
    with open(f"{out}/encodings.bin", "wb") as f:
        for s, ids in zip(cases, tok(cases, add_special_tokens=False)["input_ids"]):
            b = s.encode()
            f.write((struct.pack("<I", len(b)) + b) * 2)
            f.write(struct.pack(f"<I{len(ids)}I", len(ids), *ids))
    print(f"{len(cases)} strings")
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32)
    reference(model, tok, text, f"{out}/reference.bin", B, T)


if __name__ == "__main__":
    main()
