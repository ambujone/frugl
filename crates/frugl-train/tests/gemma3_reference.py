"""Writes the tokens that greedy decoding in Hugging Face transformers
gives for Gemma 3, for the check in crates/frugl-train/tests/gemma3.rs.

    python gemma3_reference.py MODEL OUT_DIR

MODEL is a directory with the model's files or its name on the Hub. Needs
torch and transformers.

OUT_DIR/greedy.bin holds, little-endian: the number of prompts (u32) and
for each prompt the number of its tokens (u32), those tokens as u32, the
number of tokens that greedy decoding adds (u32) and those tokens as u32.
A prompt's tokens are those of tokenizer(prompt), which puts <bos> first.
Decoding stops before <eos> or <end_of_turn>, after at most 40 tokens.
"""

import struct
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

PROMPTS = [
    "The capital of France is",
    "Once upon a time, there was a little dragon who",
    "def fibonacci(n):",
    "ROMEO:",
]
NEW = 40


def main():
    name, out = sys.argv[1:]
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32)
    stops = tok.convert_tokens_to_ids(["<eos>", "<end_of_turn>"])
    with open(f"{out}/greedy.bin", "wb") as f:
        f.write(struct.pack("<I", len(PROMPTS)))
        for p in PROMPTS:
            ids = tok(p)["input_ids"]
            with torch.no_grad():
                gen = model.generate(
                    torch.tensor([ids]),
                    max_new_tokens=NEW,
                    do_sample=False,
                    eos_token_id=stops,
                    pad_token_id=tok.pad_token_id,
                )[0, len(ids) :].tolist()
            new = []
            for k in gen:
                if k in stops:
                    break
                new.append(k)
            f.write(struct.pack(f"<I{len(ids)}I", len(ids), *ids))
            f.write(struct.pack(f"<I{len(new)}I", len(new), *new))
            print(f"{p!r} -> {tok.decode(new)!r}")


if __name__ == "__main__":
    main()
