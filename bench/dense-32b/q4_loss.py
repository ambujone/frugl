"""The loss of a Qwen3 that `frugl download --weights q4` rounded, on the rows of reference.py
and without a GPU. It has one layer at a time in memory and took 7.7 GiB for 32 billion
parameters. It shares no code with frugl but the tokens.

    pip install numpy
    cargo build --release -p frugl-train --example chat_tokens
    python3 bench/dense-32b/q4_loss.py MODEL_DIR

MODEL_DIR is the folder that `frugl download MODEL --weights q4` prints.
"""

import json
import pathlib
import struct
import sys

import numpy as np

from reference import T, loss, rows, show


class Files:
    """The tensors of a folder of safetensors files."""

    def __init__(self, folder):
        self.where = {}
        for file in sorted(folder.glob("*.safetensors")):
            with open(file, "rb") as f:
                size = struct.unpack("<Q", f.read(8))[0]
                head = json.loads(f.read(size))
            if head.pop("__metadata__", {}).get("frugl.weights") != "q4":
                sys.exit(f"{file} is not in q4. Use the folder that `frugl download MODEL --weights q4` prints")
            data = np.memmap(file, np.uint8, "r", 8 + size)
            self.where |= {name: (data, tensor) for name, tensor in head.items()}

    def get(self, name, part=slice(None)):
        """The rows `part` of a tensor in f32."""
        data, tensor = self.where[name]
        start, end = tensor["data_offsets"]
        x = data[start:end]
        if tensor["dtype"] == "BF16":
            return bf16(x).reshape(tensor["shape"])[part]
        # Blocks of 32 values: 16 bytes of codes, the first 16 in the low halves, and a bf16 scale.
        x = np.ascontiguousarray(x.reshape(tensor["shape"][0], -1, 18)[part])
        codes = np.concatenate([x[..., :16] & 15, x[..., :16] >> 4], -1).astype(np.float32) - 8
        return (codes * bf16(x[..., 16:])).reshape(len(x), -1)


def bf16(x):
    return (np.ascontiguousarray(x).view("<u2").astype(np.uint32) << 16).view(np.float32)


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    folder = pathlib.Path(sys.argv[1])
    files, config = Files(folder), json.loads((folder / "config.json").read_text())
    all_tokens, places = zip(*rows(folder))
    count = len(all_tokens)
    heads, shared, size = (config[k] for k in ("num_attention_heads", "num_key_value_heads", "head_dim"))
    angle = np.arange(T)[:, None] * config["rope_theta"] ** (-np.arange(0, size, 2) / size)
    cos, sin = np.cos(angle).astype(np.float32), np.sin(angle).astype(np.float32)
    mask = np.triu(np.full((T, T), -np.inf, np.float32), 1)

    def norm(x, name):
        return x / np.sqrt((x * x).mean(-1, keepdims=True) + config["rms_norm_eps"]) * files.get(name)

    def turn(x):
        a, b = np.split(x, 2, -1)
        return np.concatenate([a * cos - b * sin, a * sin + b * cos], -1)

    x = files.get("model.embed_tokens.weight", np.concatenate([t[:T] for t in all_tokens])).reshape(count, T, -1)
    for layer in range(config["num_hidden_layers"]):
        at = f"model.layers.{layer}."

        def split(x, name, n):
            return (x @ files.get(f"{at}self_attn.{name}_proj.weight").T).reshape(count, T, n, size)

        h = norm(x, at + "input_layernorm.weight")
        q = turn(norm(split(h, "q", heads), at + "self_attn.q_norm.weight").transpose(0, 2, 1, 3))
        k = turn(norm(split(h, "k", shared), at + "self_attn.k_norm.weight").transpose(0, 2, 1, 3))
        v = split(h, "v", shared).transpose(0, 2, 1, 3)
        k, v = (np.repeat(y, heads // shared, 1) for y in (k, v))
        scores = q @ k.transpose(0, 1, 3, 2) / np.float32(size**0.5) + mask
        scores = np.exp(scores - scores.max(-1, keepdims=True))
        a = (scores / scores.sum(-1, keepdims=True) @ v).transpose(0, 2, 1, 3).reshape(count, T, -1)
        x = x + a @ files.get(at + "self_attn.o_proj.weight").T
        h = norm(x, at + "post_attention_layernorm.weight")
        g = h @ files.get(at + "mlp.gate_proj.weight").T
        g = g / (1 + np.exp(np.minimum(-g, 80))) * (h @ files.get(at + "mlp.up_proj.weight").T)
        x = x + g @ files.get(at + "mlp.down_proj.weight").T
        print(f"layer {layer + 1} of {config['num_hidden_layers']}", file=sys.stderr, flush=True)
    x = norm(x, "model.norm.weight")
    head = "lm_head.weight" if "lm_head.weight" in files.where else "model.embed_tokens.weight"
    words = files.where[head][1]["shape"][0]
    parts = [files.get(head, slice(i, i + 16384)).T for i in range(0, words, 16384)]
    show([loss(np.concatenate([x[i, at] @ p for p in parts], 1), all_tokens[i], at)
          for i, at in enumerate(places)], places)


if __name__ == "__main__":
    main()
