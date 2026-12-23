"""Data for adapters.frugl and a file for each adapter that it trains.

    pip install numpy safetensors
    python3 adapters.py pack a.bin b.bin c.bin d.bin
    python3 adapters.py split learned.safetensors

`pack` reads the token file of each adapter, as `frugl encode` writes it. It
writes train.safetensors and val.safetensors with the columns `idx` and `tgt`
of adapters.frugl. The last tenth of each text goes to val. The longest text
sets the number of rows and the rows of a shorter one repeat. `split` writes
adapter-0.safetensors for the first adapter, adapter-1.safetensors for the
second one and so on.
"""

import sys

import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file

T = 128  # as in adapters.frugl


def read(file):
    """The tokens of a token file."""
    with open(file, "rb") as f:
        head, body = f.read(1024), f.read()
    # The number of the format and its version, as frugl reads them.
    kind = tuple(np.frombuffer(head[:8], "<i4")) if len(head) == 1024 else None
    if kind not in [(20240520, 1), (20240801, 7)]:
        raise SystemExit(f"{file} is no token file. Write it with `frugl encode`")
    tokens = np.frombuffer(body, "<u2" if kind[1] == 1 else "<u4")
    if len(tokens) <= 10 * T:
        raise SystemExit(f"{file} has {len(tokens)} tokens, but a text needs more than {10 * T}")
    return tokens


def windows(tokens):
    """The rows of T tokens in `tokens` and the token after each of them."""
    n = (len(tokens) - 1) // T
    return tokens[: n * T].reshape(n, T), tokens[1 : n * T + 1].reshape(n, T)


def pack(files):
    texts = [read(file) for file in files]
    for part in ["train", "val"]:
        rows = []
        for tokens in texts:
            cut = len(tokens) * 9 // 10
            rows.append(windows(tokens[:cut] if part == "train" else tokens[cut:]))
        # A row of the file holds one row of each adapter. The rows of a
        # shorter text start over until the longest text ends.
        n = max(len(idx) for idx, _ in rows)
        columns = [np.stack([np.resize(r[k], (n, T)) for r in rows], 1) for k in range(2)]
        save_file(dict(zip(["idx", "tgt"], [c.astype(np.int32) for c in columns])), f"{part}.safetensors")
        print(f"{part}.safetensors: {n} rows for each of {len(files)} adapters")


def split(file):
    with safe_open(file, "np") as f:
        params = {name: f.get_tensor(name) for name in f.keys()}
        # This tells frugl to read the rest from the model's own file.
        about = f.metadata()
    for k in range(next(iter(params.values())).shape[1]):
        out = f"adapter-{k}.safetensors"
        one = {name: x[:, k].copy() for name, x in params.items()}
        save_file(one, out, about)
        broken = not all(np.isfinite(x).all() for x in one.values())
        print(out + (": broken, it holds NaN or infinity. Train it with a smaller learning rate" if broken else ""))


match sys.argv[1:]:
    case ["pack", _, *_]:
        pack(sys.argv[2:])
    case ["split", file]:
        split(file)
    case _:
        raise SystemExit(__doc__)
