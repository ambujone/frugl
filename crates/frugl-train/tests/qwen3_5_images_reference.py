"""Writes what Hugging Face transformers computes for pictures with a small
Qwen3_5ForConditionalGeneration, for the check in
crates/frugl-train/tests/qwen3_5_images.rs.

    python qwen3_5_images_reference.py > qwen3_5_images_golden.json
    python qwen3_5_images_reference.py --model DIR PICTURE=QUESTION...

The model is that of qwen3_5_images_config.json, next to this file. It needs
no weights file: value i of a tensor is `value(name, i)` of
qwen3_moe_reference.py. A tensor of the text model has the name there that it
has in the text model alone. Needs torch, torchvision, transformers and
pillow.

The JSON holds the names and the shapes of the model's `tensors`, the tokens
`idx` of a text with two pictures, whose pixels `picture` gives, the `vision`
vectors of both, the `logits` after each token and the 5 tokens that `greedy`
decoding adds.

With --model, DIR has the files of a model of the Hub and each PICTURE is a
file with a picture. DIR/pictures.bin then holds what transformers gives in
f32 for each with its QUESTION. Little-endian, with u32 numbers: how many
there are and for each its width, its height and its bytes after the resize of
the processor, then the rows and columns of its tokens, the channels of their
vectors and the vectors, the tokens of the chat up to the reply, the positions
that are not of the picture, V, the logits at those positions as f32[n, V] and
the tokens that greedy decoding adds. A list is its length and its values.
"""

import json
import math
import pathlib
import struct
import sys

import torch
from PIL import Image
from qwen3_moe_reference import value
from transformers import Qwen2VLImageProcessor, Qwen3_5ForConditionalGeneration

NEW, NEW_TOKENS = 5, 32
IMAGE, START, END = 60, 61, 62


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


if __name__ == "__main__":
    if sys.argv[1:2] == ["--model"]:
        real(*sys.argv[2:])
    else:
        main()
