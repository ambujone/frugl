"""Writes the conversations that src/chat.rs checks against transformers.

For each model directory given, with its tokenizer.json and its
tokenizer_config.json or chat_template.jinja, this writes the text and the
tokens that transformers' apply_chat_template gives for a list of
conversations, and the mask of the tokens that a fine-tune trains on: those
that end in the content of a reply or in the token that ends it. Llama 3's
date_string is set to the template's own date, 26 Jul 2024, as frugl sets
it.

    python chat_reference.py OUT.json DIR...

The directory's name names the model in OUT.json. The models checked are
HuggingFaceTB/SmolLM2-135M-Instruct, Qwen/Qwen2.5-0.5B-Instruct,
unsloth/Llama-3.2-1B-Instruct (the files of meta-llama/Llama-3.2-1B-Instruct)
and NousResearch/Meta-Llama-3-8B-Instruct (those of
meta-llama/Meta-Llama-3-8B-Instruct).
"""

import json
import os
import sys

import transformers
from transformers import AutoTokenizer

# Each case is the messages and whether the text ends with the start of a
# reply, as add_generation_prompt writes it.
CASES = [
    ([("user", "Hello!")], True),
    ([("system", "You are a pirate."), ("user", "What is 2+2?"), ("assistant", "Arr, 'tis 4!")], False),
    (
        [
            ("user", "Name a color."),
            ("assistant", "Blue."),
            ("user", "Another one?"),
            ("assistant", "Green, like the sea."),
        ],
        False,
    ),
    (
        [
            ("system", "  Answer briefly.\n"),
            ("user", "Where is Lima?"),
            ("assistant", "In Peru."),
            ("user", "And Quito?"),
        ],
        True,
    ),
    (
        [
            ("user", "Café crème, naïve: é or é. 日本語 and \U0001f980\U0001f9ea."),
            ("assistant", "  Leading spaces and a newline at the end\n"),
        ],
        False,
    ),
    ([("user", "Count: 1234567 and 3.14159"), ("assistant", "\n\nTwo newlines first.")], False),
    ([("user", "hi"), ("system", "A system message later on."), ("assistant", "")], False),
    ([("user", "\x1c padded　\x1f"), ("assistant", "\x1fok\x1c")], False),
    ([("system", ""), ("user", "An empty system message."), ("assistant", "Done.")], False),
    ([("user", "Tabs\tand\r\nCRLF lines"), ("assistant", "Fine.\r\n")], False),
]


def render(tok, messages, reply):
    return tok.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=reply, date_string="26 Jul 2024"
    )


def main():
    out, dirs = sys.argv[1], sys.argv[2:]
    models = []
    for d in dirs:
        tok = AutoTokenizer.from_pretrained(d)
        cases = []
        for pairs, reply in CASES:
            messages = [{"role": r, "content": c} for r, c in pairs]
            text = render(tok, messages, reply)
            enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
            tokens = enc["input_ids"]
            ids = tok.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=reply, date_string="26 Jul 2024"
            )
            if not isinstance(ids, list):
                ids = ids["input_ids"]
            assert ids == tokens, d
            # The text of each reply runs from the end of the text before
            # it, with the start of a reply, to its end token.
            end_token = "<|im_end|>" if "<|im_end|>" in text else "<|eot_id|>"
            spans = []
            for i, m in enumerate(messages):
                if m["role"] != "assistant":
                    continue
                start = len(render(tok, messages[:i], True))
                upto = render(tok, messages[: i + 1], False)
                end = upto.rindex(end_token) + len(end_token)
                assert upto[:start] == render(tok, messages[:i], True)
                spans.append((start, end))
            mask = [any(s < e <= t for s, t in spans) for _, e in enc["offset_mapping"]]
            cases.append(
                {
                    "messages": messages,
                    "reply": reply,
                    "text": text,
                    "tokens": tokens,
                    "mask": [int(m) for m in mask],
                }
            )
        models.append({"model": os.path.basename(os.path.normpath(d)), "cases": cases})
    with open(out, "w") as f:
        json.dump({"transformers": transformers.__version__, "models": models}, f, ensure_ascii=True)
        f.write("\n")


if __name__ == "__main__":
    main()
