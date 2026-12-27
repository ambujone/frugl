#!/usr/bin/env python3
"""Writes a text or chats to a token file with a model's own tokenizer and chat
template, for `tokens("train.bin", B, T)` in a program.

    python3 examples/new-model/tokens.py OWNER/NAME train.jsonl train.bin

A .jsonl file has a chat on each line, as {"messages": [{"role": "user", "content":
"..."}, ...]}. Any other file is one text. `frugl encode` and `frugl train` do the
same without Python for the tokenizers that frugl knows. Needs transformers.
"""

import json
import pathlib
import struct
import sys

import transformers

if len(sys.argv) != 4:
    sys.exit(__doc__)
model, text, out = sys.argv[1:]
tokenizer = transformers.PreTrainedTokenizerFast.from_pretrained(model)
text = pathlib.Path(text)
if text.suffix == ".jsonl":
    chats = [json.loads(line)["messages"] for line in text.read_text().splitlines() if line.strip()]
    ids = [i for chat in chats for i in tokenizer(
        tokenizer.apply_chat_template(chat, tokenize=False), add_special_tokens=False
    ).input_ids]
else:
    ids = tokenizer(text.read_text()).input_ids
# The format of llm.c: a header of 256 numbers, then 16 bits for each token of a
# vocabulary of up to 65,536 tokens and 32 bits for a larger one.
short = len(tokenizer) <= 1 << 16
magic, version, kind = (20240520, 1, "H") if short else (20240801, 7, "I")
head = struct.pack("<256i", magic, version, len(ids), *[0] * 253)
pathlib.Path(out).write_bytes(head + struct.pack(f"<{len(ids)}{kind}", *ids))
print(f"wrote {len(ids)} tokens to {out}")
