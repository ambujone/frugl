"""Checks the held-out loss of blocks.frugl with NumPy alone.

Reads the weights from a checkpoint of `frugl train`, runs the model of
blocks.frugl as plain NumPy in float64 on the windows of the held-out text
that `frugl score` reads and prints the loss of the next letter, that of the
guessed blocks and their sum, which `frugl score` gives.

    python3 check.py blocks.ck
"""

import sys

import numpy as np

B, T, BLOCK, NH = 16, 64, 16, 4
S = 2 * T


def read(path):
    """The characters and the params of a frugl checkpoint."""
    data = open(path, "rb").read()
    head, body = data.split(b"\nend\n", 1)
    params, at, chars = {}, 0, None
    for line in head.decode().split("\n")[2:]:
        f = line.split()
        if f[0] == "vocab":
            chars = [chr(int(c)) for c in f[2:]]
        if f[0] in ("param", "state"):
            shape = [int(n) for n in f[3:]]
            n = int(np.prod(shape))
            x = np.frombuffer(body, "<f4", n, at).astype(np.float64)
            at += 4 * n
            if f[0] == "param":
                params[f[1]] = x.reshape(shape)
    return chars, params


def sees():
    """1 where row r reads row c: rows 0..T are the text, T..2T the masks."""
    m = np.zeros((S, S))
    for r in range(S):
        for c in range(S):
            if r < T:
                m[r, c] = c <= r
            elif c < T:
                m[r, c] = c // BLOCK < (r - T) // BLOCK
            else:
                m[r, c] = (c - T) // BLOCK == (r - T) // BLOCK
    return m


def norm(x, w):
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-5) * w


def gelu(x):
    return 0.5 * x * (1 + np.tanh(0.7978845608 * (x + 0.044715 * x**3)))


def rope(x, cos, sin):
    h = x.shape[-1] // 2
    a, b = x[..., :h], x[..., h:]
    return np.concatenate([a * cos - b * sin, b * cos + a * sin], -1)


def forward(p, idx):
    """The logits of the next letter after each place, then of each guess."""
    c = p["wte"].shape[1]
    hd = c // NH
    place = np.concatenate([np.arange(T), np.arange(T)])
    angle = place[:, None] * 10000.0 ** (-np.arange(hd // 2) / (hd // 2))
    cos, sin, see = np.cos(angle), np.sin(angle), sees()
    mask = len(p["wte"]) - 1
    x = np.concatenate([p["wte"][idx], np.broadcast_to(p["wte"][mask], (len(idx), T, c))], 1)
    for l in range(len(p["n1"])):
        h = norm(x, p["n1"][l]) @ p["qkv"][l].T
        q, k, v = (h[..., i * c : (i + 1) * c].reshape(-1, S, NH, hd).transpose(0, 2, 1, 3) for i in range(3))
        s = rope(q, cos, sin) @ rope(k, cos, sin).transpose(0, 1, 3, 2) / np.sqrt(hd)
        s = np.where(see > 0, s, -np.inf)
        w = np.exp(s - s.max(-1, keepdims=True))
        w /= w.sum(-1, keepdims=True)
        x = x + (w @ v).transpose(0, 2, 1, 3).reshape(-1, S, c) @ p["out"][l].T
        x = x + gelu(norm(x, p["n2"][l]) @ p["up"][l].T) @ p["down"][l].T
    x = norm(x, p["n3"])
    return x[:, :T] @ p["head"].T, x[:, T:] @ p["guess"].T


def cross_entropy(logits, targets):
    m = logits.max(-1, keepdims=True)
    log = np.log(np.exp(logits - m).sum(-1)) + m[..., 0]
    return (log - np.take_along_axis(logits, targets[..., None], -1)[..., 0]).mean()


def main(ck, held_out="code_val.txt"):
    chars, p = read(ck)
    tokens = np.array([chars.index(ch) for ch in open(held_out, encoding="utf-8").read()])
    # As `frugl score`: up to 100 batches of windows spread over the text.
    batches = min(-(-len(tokens) // (B * T)), 100)
    rows = batches * B
    starts = [k * (len(tokens) - T - 1) // rows for k in range(rows)]
    parts = []
    for j in range(batches):
        at = np.array(starts[j * B : (j + 1) * B])[:, None] + np.arange(T)
        nxt, guess = forward(p, tokens[at])
        parts.append((cross_entropy(nxt, tokens[at + 1]), cross_entropy(guess, tokens[at])))
    nxt, guess = np.mean(parts, 0)
    print(f"next letter {nxt:.6f}, guessed blocks {guess:.6f}, sum {nxt + guess:.6f}")


if __name__ == "__main__":
    main(*sys.argv[1:])
