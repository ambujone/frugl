#!/usr/bin/env python3
"""Draw the README's bars of peak memory, frugl next to PyTorch.

    python3 scripts/memory-chart/pytorch_bars.py
        writes assets/pytorch-memory-light.svg and assets/pytorch-memory-dark.svg

The numbers are those of docs/memory-planning.md#measured-against-pytorch.
"""

import os

from memory_chart import FRUGL_MEASURED, HERE, THEMES, TORCH_CHECKPOINT, TORCH_EAGER, TORCH_TUNED, line, text

OUT = os.path.join(HERE, "..", "..", "assets")
BARS = [
    ("PyTorch", TORCH_EAGER),
    ("PyTorch with checkpointing", TORCH_CHECKPOINT),
    ("PyTorch tuned by hand", TORCH_TUNED),
    ("frugl, %s GiB budget" % FRUGL_MEASURED[0], FRUGL_MEASURED[1]),
]
W, H, LEFT, RIGHT = 830, 262, 236, 750
FONT = "system-ui, -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif"


def draw(theme):
    c = THEMES[theme]
    label = "Peak memory to train GPT-2 124M: " + ", ".join("%s %.2f GiB" % b for b in BARS)
    s = ['<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d" viewBox="0 0 %d %d" '
         'font-family="%s" role="img" aria-label="%s">' % (W, H, W, H, FONT, label),
         '<rect width="%d" height="%d" rx="8" fill="%s"/>' % (W, H, c["surface"]),
         text("Peak memory to train GPT-2 124M", 24, 36, c["ink"], 18, weight=600),
         text("Same model and batch on the CPU of an M4 Mac. Shorter is better.", 24, 58, c["ink2"])]
    for i, (name, gib) in enumerate(BARS):
        top, ours = 82 + 42 * i, name.startswith("frugl")
        wide = (RIGHT - LEFT) * gib / TORCH_EAGER
        weight = 600 if ours else None
        s += [text(name, LEFT - 12, top + 19, c["ink"], 14, "end", weight),
              '<rect x="%d" y="%d" width="%.1f" height="28" rx="3" fill="%s"/>'
              % (LEFT, top, wide, c["frugl" if ours else "torch"]),
              text("%.2f GiB" % gib, LEFT + wide + 8, top + 19, c["ink"], 14, weight=weight)]
    s += [line(LEFT, 76, LEFT, 242, c["axis"]), "</svg>"]
    with open(os.path.join(OUT, "pytorch-memory-%s.svg" % theme), "w") as f:
        f.write("\n".join(s) + "\n")


if __name__ == "__main__":
    for theme in THEMES:
        draw(theme)
