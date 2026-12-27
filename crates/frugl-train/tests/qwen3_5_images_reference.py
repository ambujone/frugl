"""Writes what Hugging Face transformers computes for pictures with a small
Qwen3_5ForConditionalGeneration, for the check in
crates/frugl-train/tests/qwen3_5_images.rs.

    python qwen3_5_images_reference.py > qwen3_5_images_golden.json
    python qwen3_5_images_reference.py --model DIR PICTURE=QUESTION...
    python qwen3_5_images_reference.py --pages DIR PAGES.json TOKENS

The model is that of qwen3_5_images_config.json, next to this file. It needs
no weights file: value i of a tensor is `value(name, i)` of
qwen3_moe_reference.py. A tensor of the text model has the name there that it
has in the text model alone. Needs torch, torchvision, transformers, pillow and
jinja2.

The JSON holds the names and the shapes of the model's `tensors`, the tokens
`idx` of a text with two pictures, whose pixels `picture` gives, the `vision`
vectors of both, the `logits` after each token and the 5 tokens that `greedy`
decoding adds. Each of `train` is a batch of two conversations that a LoRA of
rank 2 on every linear layer learns from in ten steps of AdamW, in float64:
the text of the `users`, where 1 and 2 stand for the first and the second
picture, the `replies`, the tokens of the `rows` and how many of the last are
`learned`, the `losses` of the steps and for each tensor its first gradient in
`grads` and how far the ten steps moved it in `moved`. Both hold the norm and 8
values, evenly spaced from the first. The LoRA has the values of the formula.

With --model, DIR has the files of a model of the Hub and each PICTURE is a
file with a picture. DIR/pictures.bin then holds what transformers gives in
f32 for each with its QUESTION. Little-endian, with u32 numbers: how many
there are and for each its width, its height and its bytes after the resize of
the processor, then the rows and columns of its tokens, the channels of their
vectors and the vectors, the tokens of the chat up to the reply, the positions
that are not of the picture, V, the logits at those positions as f32[n, V] and
the tokens that greedy decoding adds. A list is its length and its values.

With --pages, PAGES.json holds batches by name. Each is a list of lines of
train.jsonl, whose pictures take at most TOKENS tokens. DIR/pages.bin then has
for each batch what a LoRA of rank 16 on the model of DIR gets in float64:
their number and for each its name, its lines, the pictures as the path, the
width, the height and the bytes after the resize, the tokens of the longest
row, the loss (f64) and the gradients as in grads.bin of qwen3_5_reference.py.
A text is the length of its UTF-8 bytes and the bytes.
"""

import json
import math
import pathlib
import struct
import sys

import jinja2
import torch
from PIL import Image
from qwen3_5_reference import add_lora
from qwen3_moe_reference import value
from transformers import Qwen2VLImageProcessor, Qwen3_5ForConditionalGeneration
from transformers.models.qwen3_5 import modeling_qwen3_5

NEW, NEW_TOKENS = 5, 32
IMAGE, START, END = 60, 61, 62
PAD = 57
# The tokenizer of qwen3_5_images.rs: a token for each character and these.
CHARS = "abcdefghijklmnopqrstuvwxyz0123456789ABCDEFGHIJKLMNOP<>/ \n"
SPECIAL = {"<|im_start|>": 58, "<|im_end|>": 59, "<|image_pad|>": 60, "<|vision_start|>": 61, "<|vision_end|>": 62}
STEPS, RATE = 10, 1e-2
# Text, one picture in each row, two, and rows with pictures of other sizes.
TRAIN = {
    "text": (["read it", "what is the tax"], ["total 12", "3"]),
    "one picture": (["1read it", "read1"], ["total 12", "none"]),
    "two pictures": (["1read2it", "read it21"], ["total 12", "3 and 4"]),
    "sizes": (["2", "read1 and 2it"], ["tax 3", "total 12"]),
}


def picture(width, height):
    data = [(x * 7 + y * 13 + x * y + c * 50) % 256 for y in range(height) for x in range(width) for c in range(3)]
    return Image.frombytes("RGB", (width, height), bytes(data))


def run(model, inputs, new):
    """The output of the vision model, the logits and the greedy tokens."""
    n = inputs["input_ids"].shape[1]
    with torch.no_grad():
        vision = model.model.visual(inputs["pixel_values"], grid_thw=inputs["image_grid_thw"]).pooler_output
        logits = model(**inputs, use_cache=False).logits[0]
        for _ in range(new):
            last = model(**inputs, use_cache=False).logits[0, -1].argmax().view(1, 1)
            more = {"input_ids": last, "mm_token_type_ids": torch.zeros_like(last), "attention_mask": torch.ones_like(last)}
            for name, x in more.items():
                if name in inputs:
                    inputs[name] = torch.cat([inputs[name], x], 1)
    return vision, logits, inputs["input_ids"][0, n:].tolist()


def encode(text):
    out = []
    while text:
        name = next((n for n in SPECIAL if text.startswith(n)), text[0])
        out.append(SPECIAL.get(name) or CHARS.index(name))
        text = text[len(name) :]
    return out


def chat(user, reply):
    """The tokens of a conversation up to the end of the reply, one for each
    picture, and how many of the last are the reply."""
    source = (pathlib.Path(__file__).parent / "chat_templates" / "Qwen3.5-0.8B.jinja").read_text()
    env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True)
    parts = [{"type": "image"} if c in "12" else {"type": "text", "text": c} for c in user]
    asked = [{"role": "user", "content": parts}]
    render = lambda m, start: env.from_string(source).render(messages=m, add_generation_prompt=start)
    start = render(asked, True)
    whole = render([*asked, {"role": "assistant", "content": reply}], False).removesuffix("\n")
    assert whole.startswith(start)
    return encode(whole), len(encode(whole[len(start) :]))


def some(x):
    x = x.flatten()
    return [float(f"{v:.8g}") for v in [x.norm().item(), *(x[i * len(x) // 8].item() for i in range(8))]]


def exact():
    """The model class with f64 where transformers rounds to f32 in a model of
    any type: in RoPE, the norms, the softmax and the decay. That rounding alone
    moves a gradient of `two pictures` by 2e-4 of its norm. The code of the
    module is replaced, as the class finds the text model by its name."""
    module = modeling_qwen3_5
    source = pathlib.Path(module.__file__).read_text()
    for a, b in [("torch.float32", "torch.float64"), (".float()", ".double()"), ("dtype=torch.float)", "dtype=torch.float64)")]:
        assert a in source
        source = source.replace(a, b)
    exec(compile(source, module.__file__, "exec"), module.__dict__)
    return module.Qwen3_5ForConditionalGeneration


def train(weights, config, processor, users, replies):
    """Ten steps of AdamW on a batch of conversations with pictures."""
    model = exact()
    model = model(model.config_class(**config)).double().eval()
    model.load_state_dict(weights)

    def round_vectors(_, __, out):
        # frugl keeps what the vision model gives in f32.
        out.pooler_output = out.pooler_output.float().double()
        return out

    model.model.visual.register_forward_hook(round_vectors)
    model.requires_grad_(False)
    # The names that the tensors have in the text model alone.
    text = torch.nn.ModuleDict({"model": model.model.language_model})
    add_lora(text, 2)
    pictures, rows, learned = [picture(24, 16), picture(8, 24)], [], []
    order = [pictures[int(c) - 1] for user in users for c in user if c in "12"]
    for user, reply in zip(users, replies):
        ids, n = chat(user, reply)
        counts = iter([6, 3][int(c) - 1] for c in user if c in "12")
        rows.append([t for k in ids for t in [k] * (next(counts) if k == IMAGE else 1)])
        learned.append(n)
    longest = max(map(len, rows))
    idx = torch.tensor([r + [PAD] * (longest - len(r)) for r in rows])
    real = torch.tensor([[1] * len(r) + [0] * (longest - len(r)) for r in rows])
    counts = torch.tensor([[len(r) - n <= i < len(r) for i in range(longest)] for r, n in zip(rows, learned)])
    inputs = {"input_ids": idx, "attention_mask": real, "mm_token_type_ids": (idx == IMAGE).int()}
    if order:
        inputs |= processor(images=order, return_tensors="pt")
        inputs["pixel_values"] = inputs["pixel_values"].double()
    params = {n.replace(".base.", "."): p for n, p in text.named_parameters() if p.requires_grad}
    first = {n: p.detach().clone() for n, p in params.items()}
    adam = torch.optim.AdamW(params.values(), lr=RATE, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.0)
    losses, grads = [], None
    for _ in range(STEPS):
        logits = model(**inputs, use_cache=False).logits[:, :-1]
        loss = torch.nn.functional.cross_entropy(logits[counts[:, 1:]], idx[:, 1:][counts[:, 1:]])
        adam.zero_grad()
        loss.backward()
        grads = grads or {n: some(p.grad) for n, p in params.items()}
        adam.step()
        losses.append(loss.item())
    moved = {n: some(p.detach() - first[n]) for n, p in params.items()}
    return {"users": users, "replies": replies, "rows": rows, "learned": learned, "losses": losses, "grads": grads, "moved": moved}


def main():
    here = pathlib.Path(__file__).parent
    config = json.loads((here / "qwen3_5_images_config.json").read_text())
    model = Qwen3_5ForConditionalGeneration(Qwen3_5ForConditionalGeneration.config_class(**config)).float().eval()
    tensors = {}
    with torch.no_grad():
        for name, p in model.named_parameters():
            tensors[name] = list(p.shape)
            alone = name.replace("model.language_model.", "model.")
            flat = [value(alone, i) for i in range(math.prod(p.shape))]
            p.copy_(torch.tensor(flat, dtype=torch.float64).float().view(p.shape))
    half = [0.5] * 3
    processor = Qwen2VLImageProcessor(
        patch_size=4, merge_size=2, temporal_patch_size=2, do_resize=False, image_mean=half, image_std=half
    )
    pictures = processor(images=[picture(24, 16), picture(8, 24)], return_tensors="pt")
    assert pictures["image_grid_thw"].tolist() == [[1, 4, 6], [1, 6, 2]]
    idx = [3, 10, START, *[IMAGE] * 6, END, 17, 24, START, *[IMAGE] * 3, END, 31, 38]
    ids = torch.tensor([idx])
    inputs = {"input_ids": ids, "mm_token_type_ids": (ids == IMAGE).int(), **pictures}
    vision, logits, greedy = run(model, inputs, NEW)
    short = lambda x: [float(f"{v:.9g}") for v in x.flatten().tolist()]
    out = {"tensors": tensors, "idx": idx, "vision": short(vision), "logits": short(logits), "greedy": greedy}
    out["train"] = {name: train(model.state_dict(), config, processor, *rows) for name, rows in TRAIN.items()}
    print(json.dumps(out))


def real(name, *asked):
    from transformers import AutoTokenizer
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize

    tok = AutoTokenizer.from_pretrained(name)
    processor = Qwen2VLImageProcessor.from_pretrained(name)
    model, info = Qwen3_5ForConditionalGeneration.from_pretrained(name, dtype=torch.float32, output_loading_info=True)
    assert not info["missing_keys"], info
    model.eval()
    image = model.config.image_token_id
    out = open(f"{name}/pictures.bin", "wb")
    u32 = lambda *v: out.write(struct.pack(f"<{len(v)}I", *v))
    u32s = lambda v: u32(len(v), *v)
    u32(len(asked))
    for ask in asked:
        path, question = ask.split("=", 1)
        whole = Image.open(path).convert("RGB")
        size = processor.size
        height, width = smart_resize(
            whole.height, whole.width, 32, min_pixels=size["shortest_edge"], max_pixels=size["longest_edge"]
        )
        small = whole.resize((width, height), Image.Resampling.BICUBIC)
        pixels = processor(images=[small], do_resize=False, return_tensors="pt")
        rows, cols = (n // 2 for n in pixels["image_grid_thw"][0, 1:].tolist())
        content = [{"type": "image"}, {"type": "text", "text": question}]
        chat = tok.apply_chat_template(
            [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        ids = tok(chat.replace("<|image_pad|>", "<|image_pad|>" * (rows * cols)), return_tensors="pt")["input_ids"]
        inputs = {"input_ids": ids, "mm_token_type_ids": (ids == image).int(), **pixels}
        idx = ids[0].tolist()
        vision, logits, greedy = run(model, inputs, NEW_TOKENS)
        at = [p for p, k in enumerate(idx) if k != image]
        logits = logits[at]
        u32(width, height)
        out.write(small.tobytes())
        u32(rows, cols, vision.shape[1])
        out.write(vision.numpy().tobytes())
        u32s(idx)
        u32s(at)
        u32(logits.shape[1])
        out.write(logits.numpy().tobytes())
        u32s(greedy)
        print(
            f"{pathlib.Path(path).name}: {whole.width}x{whole.height} to {width}x{height}, {rows * cols} tokens, "
            f"largest vector value {vision.abs().max():.2f}, largest logit {logits.abs().max():.2f}\n"
            f"  {question} -> {tok.decode(greedy)!r}",
            flush=True,
        )
    out.close()


def pages(name, file, most):
    """The loss and the gradients of batches of pages with a model of the Hub."""
    from transformers import AutoTokenizer
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize

    tok = AutoTokenizer.from_pretrained(name)
    processor = Qwen2VLImageProcessor.from_pretrained(name)
    model = exact().from_pretrained(name, dtype=torch.float64).eval()
    model.requires_grad_(False)
    text = torch.nn.ModuleDict({"model": model.model.language_model})
    add_lora(text, 16)
    params = {n.replace(".base.", "."): p for n, p in text.named_parameters() if p.requires_grad}
    batches = json.loads(pathlib.Path(file).read_text())
    out = open(f"{name}/pages.bin", "wb")
    u32 = lambda *v: out.write(struct.pack(f"<{len(v)}I", *v))
    string = lambda s: (u32(len(s.encode())), out.write(s.encode()))
    u32(len(batches))
    for batch, lines in batches.items():
        string(batch)
        string("\n".join(map(json.dumps, lines)))
        rows, order = [], []
        for line in lines:
            user, reply = line["messages"]
            parts = user["content"]
            shown = [p["image_url"]["url"] for p in parts if p["type"] == "image_url"] if isinstance(parts, list) else []
            for path in shown:
                whole = Image.open(path).convert("RGB")
                least = processor.size["shortest_edge"]
                height, width = smart_resize(whole.height, whole.width, 32, min_pixels=least, max_pixels=int(most) * 32 * 32)
                order.append((path, whole.resize((width, height), Image.Resampling.BICUBIC)))
            render = lambda m, start: tok.apply_chat_template(m, tokenize=False, add_generation_prompt=start)
            start, whole = render([user], True), render([user, reply], False).removesuffix("\n")
            assert whole.startswith(start)
            for _, small in order[len(order) - len(shown) :]:
                cells = small.width * small.height // 32**2
                start, whole = (t.replace("<|image_pad|>", "<|cell|>" * cells, 1) for t in (start, whole))
            ids = [tok(t.replace("<|cell|>", "<|image_pad|>"))["input_ids"] for t in (whole, start)]
            rows.append((ids[0], len(ids[1])))
        longest = max(len(r) for r, _ in rows)
        idx = torch.tensor([r + [0] * (longest - len(r)) for r, _ in rows])
        counts = torch.tensor([[n <= i < len(r) for i in range(longest)] for r, n in rows])
        inputs = {"input_ids": idx, "mm_token_type_ids": (idx == model.config.image_token_id).int()}
        if order:
            inputs |= processor(images=[p for _, p in order], do_resize=False, return_tensors="pt")
            inputs["pixel_values"] = inputs["pixel_values"].double()
        for p in params.values():
            p.grad = None
        hidden = model.model(**inputs, use_cache=False).last_hidden_state[:, :-1]
        loss = torch.nn.functional.cross_entropy(model.lm_head(hidden[counts[:, 1:]]), idx[:, 1:][counts[:, 1:]])
        loss.backward()
        u32(len(order))
        for path, small in order:
            string(path)
            u32(small.width, small.height)
            out.write(small.tobytes())
        u32(longest)
        out.write(struct.pack("<dI", loss.item(), len(params)))
        for n, p in params.items():
            string(n)
            u32(p.numel())
            out.write(p.grad.float().numpy().tobytes())
        print(f"{batch}: rows of {[len(r) for r, _ in rows]} tokens, loss {loss.item():.6f}", flush=True)
    out.close()


if __name__ == "__main__":
    if sys.argv[1:2] == ["--model"]:
        real(*sys.argv[2:])
    elif sys.argv[1:2] == ["--pages"]:
        pages(*sys.argv[2:])
    else:
        main()
