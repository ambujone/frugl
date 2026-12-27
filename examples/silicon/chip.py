"""Writes the hardware of one trained model of chip.frugl.

    python3 chip.py MODEL.safetensors TEXT_DIR OUT_DIR

MODEL.safetensors comes from `frugl export chip.frugl --load MODEL -o ...`.
TEXT_DIR holds the train.txt and val.txt that the model learned, which give
its characters. OUT_DIR gets rom.v, the weights as logic, and model.h, the
same whole numbers for ref.c. Only the Python standard library is used.
"""

import json
import math
import struct
import sys

V, C, H, L = 64, 64, 96, 2
TEMPERATURE = 0.8


def f32(x):
    """x rounded to the nearest f32, as the generated C step computes it."""
    return struct.unpack("<f", struct.pack("<f", x))[0]


def whole(x):
    """The nearest whole number, halves away from zero, as `whole` in chip.frugl."""
    return int(f32(x + (-0.5 if x < 0 else 0.5)))


def clamp(x, lim):
    return max(-lim, min(lim, x))


def read(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        head = json.loads(f.read(n))
        data = f.read()
    out = {}
    for name, d in head.items():
        if name == "__metadata__":
            continue
        if d["dtype"] != "F32":
            sys.exit(f"{path}: {name} is {d['dtype']}, export the model in f32")
        a, b = d["data_offsets"]
        out[name] = (d["shape"], struct.unpack(f"<{(b - a) // 4}f", data[a:b]))
    return out


def tensor(model, name, shape):
    if name not in model:
        sys.exit(f"the model has no param `{name}`: export a model of chip.frugl")
    got, values = model[name]
    if got != shape:
        sys.exit(f"`{name}` has the shape {got}, chip.frugl has {shape}")
    return values


def main():
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    model = read(sys.argv[1])
    texts = [open(f"{sys.argv[2]}/{n}", encoding="utf-8").read() for n in ("train.txt", "val.txt")]
    chars = sorted(set("".join(texts)))
    if len(chars) > V or any(ord(c) > 126 or (ord(c) < 32 and c != "\n") for c in chars):
        sys.exit("the text must have at most 64 characters, all of them ASCII")
    chars += [" "] * (V - len(chars))

    w8 = lambda x: whole(clamp(x, 0.875) * 8.0)  # noqa: E731
    emb = [w8(x) for x in tensor(model, "emb", [V, C])]
    wz = [w8(x) for x in tensor(model, "wz", [L, C, H])]
    wc = [w8(x) for x in tensor(model, "wc", [L, C, H])]
    wo = [w8(x) for x in tensor(model, "wo", [L, H, C])]
    head = [w8(x) for x in tensor(model, "head", [C, V])]
    # A bias has 11 bits in the chip: 4.0 becomes 1023 / 256, not 1024 / 256.
    b11 = lambda x: min(whole(clamp(x, 4.0) * 256.0), 1023)  # noqa: E731
    bz = [b11(x) for x in tensor(model, "bz", [L, H])]
    bc = [b11(x) for x in tensor(model, "bc", [L, H])]
    gumbel = [whole(1024 * TEMPERATURE * -math.log(-math.log((r + 0.5) / 256))) for r in range(256)]

    # The words of the ROM in the order chip.v reads them, 16 weights each.
    words = []
    for v in range(V):
        words += [[emb[v * C + k * 16 + i] for i in range(16)] for k in range(4)]
    for l in range(L):
        for j in range(H):
            for w in (wz, wc):
                words += [[w[(l * C + k * 16 + i) * H + j] for i in range(16)] for k in range(4)]
        for j in range(C):
            words += [[wo[(l * H + k * 16 + i) * C + j] for i in range(16)] for k in range(6)]
    for v in range(V):
        words += [[head[(k * 16 + i) * V + v] for i in range(16)] for k in range(4)]
    assert len(words) == 2816

    out = sys.argv[3]
    with open(f"{out}/model.h", "w") as f:
        f.write("/* Written by chip.py. */\n")
        for name, xs, kind in [("EMB", emb, "int8_t"), ("WZ", wz, "int8_t"), ("WC", wc, "int8_t"),
                               ("WO", wo, "int8_t"), ("HEAD", head, "int8_t"), ("BZ", bz, "int16_t"),
                               ("BC", bc, "int16_t"), ("GUMBEL", gumbel, "int16_t")]:
            f.write(f"static const {kind} {name}[{len(xs)}] = {{{','.join(map(str, xs))}}};\n")
        f.write(f"static const char CHARS[{V}] = {{{','.join(str(ord(c)) for c in chars)}}};\n")

    sv = lambda x, n: f"-{n}'sd{-x}" if x < 0 else f"{n}'sd{x}"  # noqa: E731
    with open(f"{out}/rom.v", "w") as f:
        f.write("// Written by chip.py: the weights and tables of one model.\n`default_nettype none\n\n")
        # One table for each lane, kept apart so that its logic sits next
        # to its lane: a single table of 64 bits is too many wires to route.
        f.write("module rom (input wire [11:0] a, output wire [63:0] w);\n")
        for i in range(16):
            f.write(f"  rom{i} r{i} (.a(a), .w(w[{4 * i + 3}:{4 * i}]));\n")
        f.write("endmodule\n\n")
        for i in range(16):
            f.write(f"(* keep_hierarchy *)\nmodule rom{i} (input wire [11:0] a, output reg [3:0] w);\n")
            f.write("  always @* case (a)\n")
            for a, ws in enumerate(words):
                f.write(f"    12'd{a}: w = 4'h{ws[i] & 15:x};\n")
            f.write("    default: w = 4'h0;\n  endcase\nendmodule\n\n")
        f.write("module bias (input wire [8:0] a, output reg signed [10:0] b);\n  always @* case (a)\n")
        for l in range(L):
            for k, bs in enumerate((bz, bc)):
                for j in range(H):
                    f.write(f"    9'd{l * 256 + k * 128 + j}: b = {sv(bs[l * H + j], 11)};\n")
        f.write("    default: b = 11'sd0;\n  endcase\nendmodule\n\n")
        f.write("module gumbel (input wire [7:0] r, output reg signed [13:0] g);\n  always @* case (r)\n")
        for r, g in enumerate(gumbel):
            f.write(f"    8'd{r}: g = {sv(g, 14)};\n")
        f.write("  endcase\nendmodule\n\n")
        f.write("module chars (input wire [6:0] c, output reg [5:0] t, input wire [5:0] u, output reg [6:0] d);\n")
        f.write("  always @* case (c)\n")
        for t, ch in enumerate(chars[: len(set(chars))]):
            f.write(f"    7'd{ord(ch)}: t = 6'd{t};\n")
        f.write("    default: t = 6'd0;\n  endcase\n  always @* case (u)\n")
        for t, ch in enumerate(chars):
            f.write(f"    6'd{t}: d = 7'd{ord(ch)};\n")
        f.write("  endcase\nendmodule\n")


main()
