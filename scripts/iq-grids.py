#!/usr/bin/env python3
"""scripts/iq-grids.py LLAMA OUT: the codes of llama.cpp's grids for IQ1, IQ2 and IQ3 as numbers of 16 bits, and a check that
they give the grids in ggml-common.h."""
import re, struct, sys
src = open(sys.argv[1] + "/ggml/src/ggml-quants.c").read(); com = open(sys.argv[1] + "/ggml/src/ggml-common.h").read()
def codes(name):
    t = re.search(r"\b" + name + r"\[\w+\] = \{(.*?)\};", src, re.S)[1]; return [int(x) for x in re.findall(r"\d+", t)]
def grid(name):
    t = re.search(r"GGML_TABLE_BEGIN\(uint\d+_t, " + name + r", \w+\)(.*?)GGML_TABLE_END", com, re.S)[1]
    return [int(x, 16) for x in re.findall(r"0x[0-9a-fA-F]+", t)]
two, three = [8, 25, 43], [4, 12, 20, 28, 36, 44, 52, 62]
out = b""
for name, k, bits, n, value in [("iq2xxs_grid", "kgrid_2bit_256", 2, 8, two), ("iq2xs_grid", "kgrid_2bit_512", 2, 8, two), ("iq2s_grid", "kgrid_2bit_1024", 2, 8, two),
                         ("iq1s_grid", "kgrid_1bit_2048", 2, 8, [255, 0, 1]), ("iq3xxs_grid", "kgrid_256", 3, 4, three), ("iq3s_grid", "kgrid_512", 3, 4, [1, 3, 5, 7, 9, 11, 13, 15])]:
    c, g = codes(k), grid(name)
    made = [sum(value[(x >> bits * i) & (2 ** bits - 1)] << 8 * i for i in range(n)) for x in c]
    print(name, len(c), made == g); assert made == g
    out += struct.pack(f"<{len(c)}H", *c)
open(sys.argv[2], "wb").write(out); print(len(out))
