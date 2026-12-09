"""Writes what Hugging Face transformers computes for Qwen3-0.6B, for the
check in crates/frugl-train/tests/qwen3.rs.

    python qwen3_reference.py MODEL TEXT OUT_DIR [B T]

MODEL is a directory with the model's files or its name on the Hub and TEXT
is a UTF-8 text file of at least B * T + 1 tokens. The batch is B rows of T
tokens, 1 of 128 by default. Needs torch and transformers.

OUT_DIR/reference.bin holds, little-endian: the i32 values B, T and V, the
tokens as i32[B, T] and the logits as f32[B, T, V]. Then the number of
prompts (u32) and for each prompt its length in bytes (u32), its UTF-8
bytes, the number of tokens that greedy decoding adds (u32), those tokens
as u32, the length of their text in bytes (u32) and the text. Like frugl,
decoding continues the tokens of tok(prompt) and stops before a token of
the model's generation_config.json `eos_token_id`, as generate() does.

OUT_DIR/encodings.bin holds strings, their normalized text and their
tokens: for each string its length in bytes (u32), its UTF-8 bytes, the
same for the text after the tokenizer's normalizer, the number of tokens
(u32) and the tokens as u32.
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
    "<|im_start|>user\nWhat is the capital of France?<|im_end|>\n"
    "<|im_start|>assistant\n<think>\n\n</think>\n\n",
]
NEW = 40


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
        eos = model.generation_config.eos_token_id
        stops = set(eos if isinstance(eos, list) else [eos])
        for p in PROMPTS:
            new = greedy(model, tok(p)["input_ids"], stops)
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
    vocabulary alone and after a space, random token sequences, every
    Unicode character below U+30000 in several contexts and Hangul
    letters that compose into syllables."""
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
            out |= {f"a{c}b", f" {c}{c}", f"1{c} x", f"{c}́", f"á{c}"}
    for l in range(0x1100, 0x1113):
        for v in range(0x1161, 0x1176):
            out |= {chr(l) + chr(v), chr(l) + chr(v) + chr(0x11A8 + rng.randrange(27))}
    out |= {"", " ", "  ", "\n\n", "a  b", "1 2", " 12345 ", "x1y22z", "it's 5's", "tab\there",
            "<|endoftext|>", "a<|im_start|>b <|im_end|>", "<|endoftext", "end \n",
            "<think>x</think> <tool_call>", "<think",
            "ẹ́ ṩ Å क़ 각", "I'LL 'Re 'ſ"}
    # U+FFFD stands for bytes that are not UTF-8, which the file cannot hold.
    return sorted(s for s in out if "�" not in s)


def main():
    name, text_path, out, *bt = sys.argv[1:]
    B, T = map(int, bt) if bt else (1, 128)
    tok = AutoTokenizer.from_pretrained(name)
    text = open(text_path, encoding="utf-8").read()
    cases = strings(tok, text)
    norm = tok.backend_tokenizer.normalizer
    with open(f"{out}/encodings.bin", "wb") as f:
        for s, ids in zip(cases, tok(cases)["input_ids"]):
            for t in (s, norm.normalize_str(s)):
                b = t.encode()
                f.write(struct.pack("<I", len(b)) + b)
            f.write(struct.pack(f"<I{len(ids)}I", len(ids), *ids))
    print(f"{len(cases)} strings")
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32)
    reference(model, tok, text, f"{out}/reference.bin", B, T)


if __name__ == "__main__":
    main()
