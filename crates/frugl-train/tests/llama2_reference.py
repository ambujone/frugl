"""Writes what Hugging Face transformers computes for TinyLlama-1.1B, a
Llama 2 model, for the checks in crates/frugl-train/tests/llama2.rs.

    python llama2_reference.py MODEL TEXT OUT_DIR [B T]
    python llama2_reference.py --golden MODEL OUT_FILE

MODEL is a directory with the model's files and TEXT is a UTF-8 text file
of at least B * T + 1 tokens. The batch is B rows of T tokens, 1 of 128 by
default. Needs torch and transformers. Without model.safetensors in MODEL,
the script writes only OUT_DIR/encodings.bin, which is enough to check the
tokenizer.json of another model, such as Mistral 7B or Gemma 3.

The tokens come from the tokenizer that tokenizer.json describes, which is
transformers' PreTrainedTokenizerFast. For a Llama tokenizer, transformers
5 builds AutoTokenizer from the vocabulary and the merges alone, with a
Metaspace pre-tokenizer in place of the file's normalizer. It then gives
other tokens for some strings, such as one that starts with a space, and the
script counts them.

OUT_DIR/reference.bin holds, little-endian: the i32 values B, T and V, the
tokens as i32[B, T] and the logits as f32[B, T, V]. Then the number of
prompts (u32) and for each prompt its length in bytes (u32), its UTF-8
bytes, the number of tokens that greedy decoding adds (u32), those tokens
as u32, the length of their text in bytes (u32) and the text. Like frugl,
decoding starts after <s> and the prompt's tokens and stops before </s>.
The text is the one that follows the prompt's text.

OUT_DIR/encodings.bin holds strings and their tokens without the <s> that
the post-processor puts first: for each string its length in bytes (u32)
and its UTF-8 bytes, then the same for the text of its tokens as the
decoder gives it without its Strip, then for the text that transformers'
decode gives, then the number of tokens (u32) and the tokens as u32.

With --golden, the script writes the small file that the unit tests of
crates/frugl-train/src/tokenizer.rs read: a few strings, their tokens for
six forms of the tokenizer and the part of the vocabulary and merges that
encoding them needs.
"""

import heapq
import json
import os
import random
import struct
import sys

from tokenizers import Tokenizer
from transformers import AutoTokenizer, PreTrainedTokenizerFast

PROMPTS = [
    "The capital of France is",
    "def fibonacci(n):",
    "Once upon a time, there was a little dragon who",
    "中国的首都是",
    "",
    "<|user|>\nWhat is the largest planet?</s>\n<|assistant|>\n",
]
NEW = 40


def reference(model, tok, text, out, B, T):
    import torch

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
        for p in PROMPTS:
            prompt = tok(p)["input_ids"]
            new = greedy(model, prompt, tok.eos_token_id)
            text = continuation(tok, prompt[1:], new).encode()
            f.write(struct.pack("<I", len(p.encode())) + p.encode())
            f.write(struct.pack(f"<I{len(new)}I", len(new), *new))
            f.write(struct.pack("<I", len(text)) + text)
            print(f"{p!r} -> {text.decode()!r}")
    print(f"largest logit {logits.abs().max().item():.2f}")


def greedy(model, ids, stop):
    """Up to NEW tokens that follow `ids`, each the most likely one, without
    `stop` and what would follow it."""
    import torch

    ids = list(ids)
    start = len(ids)
    with torch.no_grad():
        for _ in range(NEW):
            logits = model(torch.tensor([ids])).logits[0, -1]
            if int(logits.argmax()) == stop:
                break
            ids.append(int(logits.argmax()))
    return ids[start:]


def continuation(tok, prompt, new):
    """The text that `new` adds to the text of `prompt`: decode strips the
    space before the first word of a text, which a continuation keeps."""
    if not prompt:
        return tok.decode(new)
    before, after = tok.decode(prompt), tok.decode(prompt + new)
    assert after.startswith(before), (before, after)
    return after[len(before) :]


def strings(tok, text):
    """Lines, words and random slices of the text, the whole text, every
    token of the vocabulary alone and after a space, random token
    sequences, runs of spaces and digits, every Unicode character below
    U+30000 in several contexts, special tokens in context and Hangul
    letters."""
    rng = random.Random(0)
    out = set(text.splitlines()) | set(text.split()) | {text}
    for _ in range(40000):
        a = rng.randrange(len(text))
        out.add(text[a : a + rng.randrange(1, 300)])
    for _ in range(20):
        a = rng.randrange(len(text))
        out.add(text[a : a + rng.randrange(1000, 30000)])
    special = set(tok.all_special_ids)
    pieces = tok.convert_ids_to_tokens([i for i in range(len(tok)) if i not in special])
    words = [p.replace("▁", " ") for p in pieces]
    out |= set(words) | {" " + w for w in words} | set(pieces)
    for _ in range(60000):
        out.add("".join(rng.choice(words) for _ in range(rng.randrange(2, 12))))
    for n in range(1, 40):
        s = " " * n
        out |= {s, f"a{s}b", f"{s}x", f"x{s}", f"\n{s}\n", "\n" * n, "\t" * n, "▁" * n, f"a{'▁' * n}b"}
    digits = "0123456789١٢½Ⅷ１"
    for n in range(1, 13):
        for _ in range(200):
            d = "".join(rng.choice(digits) for _ in range(n))
            out |= {d, f" {d}", f"x{d}y", f"{d}.{d[::-1]}", f"a {d}\n"}
    for code in range(1, 0x30000):
        if not 0xD800 <= code < 0xE000:
            c = chr(code)
            out |= {f"a{c}b", f" {c}{c}", f"1{c} x", f"{c}́", f"á{c}"}
    for l in range(0x1100, 0x1113):
        for v in range(0x1161, 0x1176):
            out |= {chr(l) + chr(v), chr(l) + chr(v) + chr(0x11A8 + rng.randrange(27))}
    for t in sorted({"<s>", "</s>", "<unk>"} | set(tok.all_special_tokens)):
        for a in ["", " ", "a", "a ", " a", "\n", "▁"]:
            for b in ["", " ", "b", " b", "b ", "\n", "</s>", "<s>"]:
                out |= {a + t + b, t + a + t + b}
    out |= {"", "<0x0A>", "<0x41><0xFF>", "<0x0a>", "<s", "</s", "<unk", "▁▁▁x"}
    return sorted(out)


def write_encodings(tok, cases, path):
    """Writes the tokens of `cases` and their texts to `path`, and counts the
    strings for which AutoTokenizer gives other tokens."""
    encodings = tok(cases, add_special_tokens=False)["input_ids"]
    assert encodings == [e.ids for e in tok.backend_tokenizer.encode_batch(cases, add_special_tokens=False)]
    # The decoder without its Strip gives the text that frugl's decode does.
    spec = json.loads(tok.backend_tokenizer.to_str())
    decoders = spec["decoder"]["decoders"]
    spec["decoder"]["decoders"] = [d for d in decoders if d["type"] != "Strip"]
    unstripped = Tokenizer.from_str(json.dumps(spec))
    texts = unstripped.decode_batch(encodings, skip_special_tokens=False)
    decoded = tok.batch_decode(encodings)
    with open(path, "wb") as f:
        for s, ids, t, d in zip(cases, encodings, texts, decoded):
            for b in (s.encode(), t.encode(), d.encode()):
                f.write(struct.pack("<I", len(b)) + b)
            f.write(struct.pack(f"<I{len(ids)}I", len(ids), *ids))
    print(f"{len(cases)} strings")


def count_auto(name, tok, cases):
    auto = AutoTokenizer.from_pretrained(name)
    if type(auto) is type(tok):
        return
    mine = tok(cases, add_special_tokens=False)["input_ids"]
    theirs = auto(cases, add_special_tokens=False)["input_ids"]
    differ = [(s, a, b) for s, a, b in zip(cases, mine, theirs) if a != b]
    print(f"{type(auto).__name__} gives other tokens for {len(differ)} strings, such as")
    for s, a, b in differ[:3]:
        print(f"  {s!r}: tokenizer.json {a}, {type(auto).__name__} {b}")


# The strings of the golden file and the forms of the tokenizer it checks.
GOLDEN = [
    "Hello world",
    " Hello",
    "  two  spaces",
    "a" + " " * 17 + "b",
    "trailing space ",
    "",
    " ",
    "line one\nline two\n\nline four\n",
    "tab\tand\r\nCRLF",
    "Digits 0123456789, 3.14159 and 1,000,000",
    "emoji 🤗👍🏽 and 👨‍👩‍👧",
    "日本語のテキストと中国的首都是北京",
    "한국어 문장",
    "café naïve façade",
    "é combining",
    "\x01\x02 control",
    "<s>hi</s>",
    "x</s>y",
    "a </s> b",
    "</s>x",
    "<unk> stays",
    "a▁b ▁ literal",
    "<0x0A> is text",
    "def fibonacci(n):\n    return n if n < 2 else fibonacci(n - 1) + fibonacci(n - 2)",
    "  line separator",
    "𝔘𝔫𝔦𝔠𝔬𝔡𝔢 math letters",
]
# Token lists whose text the golden file records: bytes that form UTF-8,
# bytes that do not, a byte that is a space and added tokens.
DECODES = [
    [243, 162, 167, 154],
    [243, 162],
    [243, 162, 263, 167, 154],
    [35, 263],
    [1, 15043],
    [29871, 29871, 15043],
    [259, 15043],
    [13, 15043],
    [0, 263],
    [263, 2, 263],
    [2],
]


def forms(spec):
    """The forms of the tokenizer that the golden file checks: as
    TinyLlama's file has it, with normalized added tokens as Llama 2's has
    them, with Metaspace as Mistral's has it, with a Metaspace that splits,
    and without byte_fallback, with and without fuse_unk."""
    def form(edit):
        s = json.loads(json.dumps(spec))
        edit(s)
        return s

    def normalized(s):
        for a in s["added_tokens"]:
            a["normalized"] = True

    def metaspace(prepend, split):
        def edit(s):
            s["normalizer"] = None
            s["pre_tokenizer"] = {"type": "Metaspace", "replacement": "▁", "prepend_scheme": prepend, "split": split}
        return edit

    def unknown(fuse):
        def edit(s):
            s["model"]["byte_fallback"] = False
            s["model"]["fuse_unk"] = fuse
        return edit

    return {
        "llama2": spec,
        "normalized": form(normalized),
        "metaspace": form(metaspace("first", False)),
        "split": form(metaspace("always", True)),
        "unk": form(unknown(True)),
        "unfused": form(unknown(False)),
    }


def merges_used(spec, texts):
    """The merges that BPE applies to some form of `texts`, by
    tokenizers' algorithm. Missing one shows when the golden file is
    checked against the whole vocabulary."""
    model = spec["model"]
    vocab = model["vocab"]
    rank = {}
    for i, m in enumerate(model["merges"]):
        a, b = m if isinstance(m, list) else m.split(" ", 1)
        rank.setdefault((a, b), i)
    used = set()
    for word in texts:
        symbols = []
        for c in word:
            if c in vocab:
                symbols.append(c)
            else:
                symbols += [f"<0x{b:02X}>" for b in c.encode()]
        queue = [(rank[p], i, p) for i, p in enumerate(zip(symbols, symbols[1:])) if p in rank]
        heapq.heapify(queue)
        nxt = list(range(1, len(symbols) + 1))
        prv = list(range(-1, len(symbols) - 1))
        gone = [False] * len(symbols)
        while queue:
            _, i, p = heapq.heappop(queue)
            j = nxt[i]
            if gone[i] or j == len(symbols):
                continue
            pair = (symbols[i], symbols[j])
            if pair not in rank or "".join(pair) != "".join(p):
                continue
            used.add(pair)
            symbols[i] = "".join(pair)
            gone[j] = True
            nxt[i] = nxt[j]
            if nxt[i] < len(symbols):
                prv[nxt[i]] = i
            for k, l in [(prv[i], i), (i, nxt[i])]:
                if k >= 0 and l < len(symbols) and (symbols[k], symbols[l]) in rank:
                    q = (symbols[k], symbols[l])
                    heapq.heappush(queue, (rank[q], k, q))
    return used


def golden(name, out):
    spec = json.load(open(os.path.join(name, "tokenizer.json"), encoding="utf-8"))
    model = spec["model"]
    special = [a["content"] for a in spec["added_tokens"]]
    # Every piece of every string, with and without the ▁ that may go
    # before it, as the four forms can split them.
    pieces = set()
    for s in GOLDEN:
        parts = [s]
        for t in special:
            parts = [q for p in parts for q in p.split(t)]
        for p in parts + [s]:
            p = p.replace(" ", "▁")
            pieces |= {p, "▁" + p} | set(p.split("▁")) | {"▁" + q for q in p.split("▁")}
    used = merges_used(spec, pieces)
    merges = [m for m in model["merges"] if tuple(m if isinstance(m, list) else m.split(" ", 1)) in used]
    keep = {"".join(m) for m in used} | {a for m in used for a in m}
    keep |= {c for p in pieces for c in p if c in model["vocab"]}
    keep |= {f"<0x{b:02X}>" for p in pieces for c in p if c not in model["vocab"] for b in c.encode()}
    keep |= set(special)
    ids = {i for d in DECODES for i in d}
    vocab = {t: i for t, i in model["vocab"].items() if t in keep or i in ids}
    # Every other id gets a text that no string holds, as the unit test
    # gives it.
    small = dict(vocab)
    for i in set(range(len(model["vocab"]))) - set(vocab.values()):
        small[f"{i}"] = i
    cases = []
    for s in GOLDEN:
        cases.append({"text": s})
    for form, full in forms(spec).items():
        part = json.loads(json.dumps(full))
        part["model"]["vocab"] = small
        part["model"]["merges"] = merges
        whole = PreTrainedTokenizerFast(tokenizer_object=Tokenizer.from_str(json.dumps(full)))
        cut = PreTrainedTokenizerFast(tokenizer_object=Tokenizer.from_str(json.dumps(part)))
        ids = whole(GOLDEN, add_special_tokens=False)["input_ids"]
        assert ids == cut(GOLDEN, add_special_tokens=False)["input_ids"], form
        for case, i in zip(cases, ids):
            case[form] = i
    tok = PreTrainedTokenizerFast.from_pretrained(name)
    for case in cases:
        case["decoded"] = tok.decode(case["llama2"])
    # A normalized added token decodes as its normalized text.
    norm = PreTrainedTokenizerFast(tokenizer_object=Tokenizer.from_str(json.dumps(forms(spec)["normalized"])))
    decodes = [{"ids": ids, "text": tok.decode(ids), "normalized": norm.decode(ids)} for ids in DECODES]
    with open(out, "w", encoding="utf-8") as f:
        f.write('{\n"source": "TinyLlama/TinyLlama-1.1B-Chat-v1.0 tokenizer.json, ')
        f.write(f'transformers {__import__("transformers").__version__}, ')
        f.write(f'tokenizers {__import__("tokenizers").__version__}",\n')
        f.write('"vocab": {\n')
        f.write(",\n".join(f"{json.dumps(t, ensure_ascii=False)}: {i}" for t, i in sorted(vocab.items(), key=lambda v: v[1])))
        f.write('\n},\n"merges": [\n')
        f.write(",\n".join(json.dumps(m if isinstance(m, list) else m.split(" ", 1), ensure_ascii=False) for m in merges))
        f.write('\n],\n"cases": [\n')
        f.write(",\n".join(json.dumps(c, ensure_ascii=False) for c in cases))
        f.write('\n],\n"decodes": [\n')
        f.write(",\n".join(json.dumps(d, ensure_ascii=False) for d in decodes))
        f.write("\n]\n}\n")
    print(f"{len(vocab)} tokens, {len(merges)} merges, {len(cases)} strings")


def main():
    if sys.argv[1] == "--golden":
        return golden(*sys.argv[2:])
    name, text_path, out, *bt = sys.argv[1:]
    B, T = map(int, bt) if bt else (1, 128)
    tok = PreTrainedTokenizerFast.from_pretrained(name)
    # The tokenizer is the one that tokenizers reads from the file.
    spec = json.loads(Tokenizer.from_file(os.path.join(name, "tokenizer.json")).to_str())
    for part in ["normalizer", "pre_tokenizer", "decoder"]:
        assert json.loads(tok.backend_tokenizer.to_str())[part] == spec[part], part
    text = open(text_path, encoding="utf-8").read()
    cases = strings(tok, text)
    write_encodings(tok, cases, f"{out}/encodings.bin")
    count_auto(name, tok, cases)
    if not os.path.exists(os.path.join(name, "model.safetensors")):
        return
    import torch
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32)
    reference(model, tok, text, f"{out}/reference.bin", B, T)


if __name__ == "__main__":
    main()
