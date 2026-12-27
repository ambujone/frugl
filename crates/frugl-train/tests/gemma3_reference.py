"""Writes what Hugging Face transformers gives for Gemma 3, for the check
in crates/frugl-train/tests/gemma3.rs, and the golden files of the unit
tests of crates/frugl-train/src/tokenizer.rs.

    python gemma3_reference.py MODEL OUT_DIR
    python gemma3_reference.py --long MODEL TEXT OUT_DIR [T]
    python gemma3_reference.py --golden OUT_DIR

MODEL is a directory with the model's files or its name on the Hub. Needs
torch and transformers.

OUT_DIR/greedy.bin holds, little-endian: the number of prompts (u32) and
for each prompt its length in bytes (u32) and its UTF-8 bytes, the number
of its tokens (u32), those tokens as u32, the number of tokens that greedy
decoding adds (u32), those tokens as u32, the length of their text in
bytes (u32) and the text. A prompt's tokens are those of tokenizer(prompt),
which puts <bos> first. Decoding stops before <eos> or <end_of_turn>, after
at most 40 tokens. The text is the one that follows the prompt's text.

With --long, OUT_DIR/long.bin holds what transformers gives at a context
longer than the sliding window, T tokens, 1024 by default. TEXT is a UTF-8
text file of at least T tokens. Little-endian: T and V (u32), the first T
tokens of tokenizer(text) as u32, the number of positions checked (u32),
those positions as u32 and the logits at them as f32[n, V]. Then a prompt
of about T - 64 tokens, a start of the text, in the format of a prompt of
greedy.bin, with up to 40 new tokens.

With --golden, the script needs only tokenizers. It writes
gemma3_tokenizer.json, a small tokenizer.json built the way Gemma 3's is,
with a vocabulary trained on a few sentences, and gemma3_tokens.json, the
tokens and text that tokenizers gives for some strings and token lists.
"""

import bisect
import json
import struct
import sys

PROMPTS = [
    "The capital of France is",
    "Once upon a time, there was a little dragon who",
    "def fibonacci(n):",
    "ROMEO:",
]
NEW = 40


def main():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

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
            before, after = tok.decode(ids[1:]), tok.decode(ids[1:] + new)
            assert after.startswith(before), (before, after)
            text = after[len(before) :].encode()
            f.write(struct.pack("<I", len(p.encode())) + p.encode())
            f.write(struct.pack(f"<I{len(ids)}I", len(ids), *ids))
            f.write(struct.pack(f"<I{len(new)}I", len(new), *new))
            f.write(struct.pack("<I", len(text)) + text)
            print(f"{p!r} -> {text.decode()!r}")


def long(name, text, out, t=1024):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t = int(t)
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32)
    with open(text, encoding="utf-8") as f:
        text = f.read()
    ids = tok(text)["input_ids"]
    assert len(ids) >= t, f"the text has {len(ids)} tokens, need {t}"
    ids = ids[:t]
    with torch.no_grad():
        logits = model(torch.tensor([ids])).logits[0]
    # Every 64th position and the last.
    at = sorted(set(range(63, t, 64)) | {t - 1})
    # The longest start of the text, cut at a line, with at most T - 64
    # tokens.
    lines = text.split("\n")
    tokens = lambda k: len(tok("\n".join(lines[:k]))["input_ids"])
    n = bisect.bisect_right(range(len(lines)), t - 64, key=tokens) - 1
    prompt = "\n".join(lines[:n])
    p = tok(prompt)["input_ids"]
    stops = tok.convert_tokens_to_ids(["<eos>", "<end_of_turn>"])
    with torch.no_grad():
        gen = model.generate(
            torch.tensor([p]),
            max_new_tokens=NEW,
            do_sample=False,
            eos_token_id=stops,
            pad_token_id=tok.pad_token_id,
        )[0, len(p) :].tolist()
    new = []
    for k in gen:
        if k in stops:
            break
        new.append(k)
    before, after = tok.decode(p[1:]), tok.decode(p[1:] + new)
    assert after.startswith(before), (before, after)
    gen_text = after[len(before) :].encode()
    with open(f"{out}/long.bin", "wb") as f:
        f.write(struct.pack("<2I", t, logits.shape[-1]))
        f.write(struct.pack(f"<{t}I", *ids))
        f.write(struct.pack(f"<I{len(at)}I", len(at), *at))
        f.write(logits[at].numpy().tobytes())
        f.write(struct.pack("<I", len(prompt.encode())) + prompt.encode())
        f.write(struct.pack(f"<I{len(p)}I", len(p), *p))
        f.write(struct.pack(f"<I{len(new)}I", len(new), *new))
        f.write(struct.pack("<I", len(gen_text)) + gen_text)
    print(f"{len(p)} prompt tokens -> {gen_text.decode()!r}")
    print(f"largest logit {logits[at].abs().max().item():.2f}")


# The text the golden tokenizer's merges are trained on.
CORPUS = [
    "The quick brown fox jumps over the lazy dog. The dog sleeps in the sun.",
    "Once upon a time, there was a little dragon who lived in a cave.",
    "def fibonacci(n):\n    return n if n < 2 else fibonacci(n - 1) + fibonacci(n - 2)",
    "<p>Hello <b>world</b></p> and <s>old</s> text",
    "中国的首都是北京。日本語のテキスト",
]
# The strings of the golden file.
GOLDEN = [
    "Hello world",
    " Hello",
    "  two  spaces",
    "trailing space ",
    "",
    " ",
    "line one\nline two\n\n\nline five\n",
    "tabs\t\tand\t\t\t\tmore",
    "a▁▁b ▁▁▁ literal ▁ runs",
    "<bos>hi<eos>",
    "<start_of_turn>user\nHi<end_of_turn>\n<start_of_turn>model\n",
    "<s>struck</s> and <b>bold</b>",
    "an <image_soft_token> here",
    "<unused0><unused1>x",
    "<bo<bos>s>",
    "café naïve 🤗 Ω",
    "中国的首都是北京",
    "def fibonacci(n):\n    return n",
    "\x01 control",
    "<0x41> is text",
]
# Token lists whose text the golden file records, by the tokens' texts.
DECODES = [
    ["<0xC3>", "<0xA9>"],
    ["<0xC3>"],
    ["<0xC3>", "▁", "<0xA9>"],
    ["<bos>", "▁the"],
    ["<image_soft_token>"],
    ["\n\n", "<s>", "▁▁"],
]


def golden(out):
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers

    # Words that start with ▁, as SentencePiece trains them.
    t = Tokenizer(models.BPE())
    t.pre_tokenizer = pre_tokenizers.Metaspace(prepend_scheme="never")
    trainer = trainers.BpeTrainer(vocab_size=400, show_progress=False)
    t.train_from_iterator(CORPUS, trainer)
    trained = json.loads(t.to_str())["model"]

    # As in Gemma's file: special tokens, then the 256 byte tokens, then
    # runs of line breaks, tabs and ▁ and HTML tags, which are also added
    # tokens, and the rest. The image token is past the vocabulary.
    added = ["<pad>", "<eos>", "<bos>", "<unk>", "<start_of_turn>", "<end_of_turn>", "<unused0>", "<unused1>"]
    added += ["\n" * n for n in range(1, 5)] + ["\t" * n for n in range(1, 4)] + ["▁" * n for n in range(2, 5)]
    added += ["<s>", "</s>", "<b>", "</b>"]
    vocab = {}
    for text in added[:8] + [f"<0x{b:02X}>" for b in range(256)] + added[8:]:
        vocab[text] = len(vocab)
    for text, _ in sorted(trained["vocab"].items(), key=lambda v: v[1]):
        vocab.setdefault(text, len(vocab))
    # Gemma's merges also join runs of line breaks, tabs and ▁, which are
    # added tokens and so never reach BPE.
    runs = [["\n" * (n - 1), "\n"] for n in range(2, 5)] + [["\t" * (n - 1), "\t"] for n in range(2, 4)]
    runs += [["▁" * (n - 1), "▁"] for n in range(3, 5)]
    merges = runs + [m if isinstance(m, list) else m.split(" ", 1) for m in trained["merges"]]
    for a, b in merges:
        vocab.setdefault(a + b, len(vocab))
    ids = dict(vocab)
    ids["<image_soft_token>"] = len(vocab)
    special = set(added[:8]) | {"<image_soft_token>"}
    spec = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": [
            {
                "id": ids[a],
                "content": a,
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": a in special,
            }
            for a in added + ["<image_soft_token>"]
        ],
        "normalizer": {"type": "Replace", "pattern": {"String": " "}, "content": "▁"},
        "pre_tokenizer": {"type": "Split", "pattern": {"String": " "}, "behavior": "MergedWithPrevious", "invert": False},
        "post_processor": {
            "type": "TemplateProcessing",
            "single": [{"SpecialToken": {"id": "<bos>", "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 0}}],
            "pair": [
                {"SpecialToken": {"id": "<bos>", "type_id": 0}},
                {"Sequence": {"id": "A", "type_id": 0}},
                {"SpecialToken": {"id": "<bos>", "type_id": 1}},
                {"Sequence": {"id": "B", "type_id": 1}},
            ],
            "special_tokens": {"<bos>": {"id": "<bos>", "ids": [ids["<bos>"]], "tokens": ["<bos>"]}},
        },
        "decoder": {
            "type": "Sequence",
            "decoders": [
                {"type": "Replace", "pattern": {"String": "▁"}, "content": " "},
                {"type": "ByteFallback"},
                {"type": "Fuse"},
            ],
        },
        "model": {
            "type": "BPE",
            "dropout": None,
            "unk_token": "<unk>",
            "continuing_subword_prefix": None,
            "end_of_word_suffix": None,
            "fuse_unk": True,
            "byte_fallback": True,
            "ignore_merges": False,
            "vocab": vocab,
            "merges": merges,
        },
    }
    text = json.dumps(spec, ensure_ascii=False, indent=1)
    tk = Tokenizer.from_str(text)
    with open(f"{out}/gemma3_tokenizer.json", "w", encoding="utf-8") as f:
        f.write(text + "\n")
    cases = []
    for s, e in zip(GOLDEN, tk.encode_batch(GOLDEN, add_special_tokens=False)):
        cases.append({"text": s, "ids": e.ids, "decoded": tk.decode(e.ids, skip_special_tokens=False)})
    decodes = []
    for d in DECODES:
        d = [ids[t] for t in d]
        decodes.append({"ids": d, "text": tk.decode(d, skip_special_tokens=False)})
    import tokenizers

    with open(f"{out}/gemma3_tokens.json", "w", encoding="utf-8") as f:
        f.write(f'{{\n"source": "gemma3_reference.py --golden, tokenizers {tokenizers.__version__}",\n')
        f.write('"cases": [\n')
        f.write(",\n".join(json.dumps(c, ensure_ascii=False) for c in cases))
        f.write('\n],\n"decodes": [\n')
        f.write(",\n".join(json.dumps(d, ensure_ascii=False) for d in decodes))
        f.write("\n]\n}\n")
    print(f"{len(ids)} tokens, {len(merges)} merges, {len(cases)} strings")


if __name__ == "__main__":
    if sys.argv[1] == "--golden":
        golden(*sys.argv[2:])
    elif sys.argv[1] == "--long":
        long(*sys.argv[2:])
    else:
        main()
