#!/usr/bin/env python3
"""Draw the memory chart of docs/memory-planning.md from `frugl plan` runs.

The chart shows GPT-2 124M at batch 16x256 planned at a range of budgets,
next to the process peaks measured in docs/memory-planning.md.

    python3 scripts/memory-chart/memory_chart.py
        reads scripts/memory-chart/plans.txt and writes
        docs/img/memory-budget-light.svg and docs/img/memory-budget-dark.svg

    python3 scripts/memory-chart/memory_chart.py --rerun target/release/frugl
        runs `frugl plan` at each budget first and rewrites plans.txt

Run it from the root of the repository. It needs only the standard library.
"""

import argparse
import os
import re
import subprocess
import sys

PROGRAM = "examples/gpt2-124m/gpt2_16x256.frugl"
HERE = os.path.dirname(os.path.abspath(__file__))
PLANS = os.path.join(HERE, "plans.txt")
OUT = os.path.join(HERE, "..", "..", "docs", "img")
GIB = 1 << 30

# Budgets in GiB, from looser than the unbudgeted plan to one that fails.
BUDGETS = [round(10.5 - 0.1 * i, 1) for i in range(75)] + [3.0]

# Process peaks (max RSS) measured on the CPU of an Apple M4, from the
# table in docs/memory-planning.md#measured-against-pytorch.
TORCH_EAGER = 6.90
TORCH_CHECKPOINT = 5.32
TORCH_TUNED = 3.82
FRUGL_MEASURED = (3.1, 3.13)  # (--budget, max RSS)


def rerun(frugl):
    with open(PLANS, "w") as out:
        for b in ["none"] + ["%gGiB" % b for b in BUDGETS]:
            cmd = [frugl, "plan", PROGRAM, "--budget", b]
            print("frugl plan --budget", b, file=sys.stderr)
            r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            out.write("$ frugl plan %s --budget %s\n" % (PROGRAM, b))
            # Drop the progress line frugl prints when a search runs past 2
            # seconds, so a rerun on a busy machine gives the same file.
            out.write("".join(l for l in r.stdout.splitlines(True)
                              if not l.startswith("searching for a plan")))
            out.write("[exit %d]\n\n" % r.returncode)


def parse():
    """Return the no-budget plan, the plans that fit and the refusals."""
    text = open(PLANS).read()
    blocks = re.split(r"^\$ frugl plan \S+ --budget (\S+)\n", text, flags=re.M)[1:]
    base, fits, refused = None, [], []
    for budget, body in zip(blocks[0::2], blocks[1::2]):
        err = re.search(r"budget ([\d.]+) GiB, smallest plan ([\d.]+) GiB", body)
        if err:
            refused.append((float(err.group(1)), float(err.group(2))))
            continue
        total = int(re.search(r"^total planned .*\((\d+) bytes\)", body, re.M).group(1)) / GIB
        extra = re.search(r"\(\+([\d.]+)%\)", body)
        extra = float(extra.group(1)) if extra else 0.0
        if budget == "none":
            base = total
        else:
            fits.append((float(budget[:-3]), total, extra))
    return base, fits, refused


THEMES = {
    "light": dict(
        surface="#ffffff",
        ink="#191919",
        ink2="#666666",
        grid="#e7e7e7",
        axis="#c2c2c2",
        frugl="#257de0",
        torch="#8a8a8a",
        refused="#f3f3f3",
    ),
    "dark": dict(
        surface="#0d1117",
        ink="#efefef",
        ink2="#9c9c9c",
        grid="#262b33",
        axis="#474747",
        frugl="#338ced",
        torch="#8a8a8a",
        refused="#171c24",
    ),
}

W, H = 830, 520
LEFT, RIGHT = 64, 806
X_HI, X_LO = 10.5, 2.0  # budget axis runs from loose (left) to tight (right)
TOP = (116, 350, 0.0, 10.0)  # y0, y1, value at y1, value at y0
BOT = (398, 468, 0.0, 20.0)
FONT = "system-ui, -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif"


def x(b):
    return LEFT + (X_HI - b) / (X_HI - X_LO) * (RIGHT - LEFT)


def y(panel, v):
    y0, y1, lo, hi = panel
    return y1 - (v - lo) / (hi - lo) * (y1 - y0)


def text(s, tx, ty, fill, size=13, anchor="start", weight=None):
    w = ' font-weight="%s"' % weight if weight else ""
    return '<text x="%.1f" y="%.1f" fill="%s" font-size="%d" text-anchor="%s"%s>%s</text>' % (
        tx, ty, fill, size, anchor, w, s)


def line(x1, y1, x2, y2, stroke, width=1):
    return '<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" stroke="%s" stroke-width="%g"/>' % (
        x1, y1, x2, y2, stroke, width)


def steps(fits):
    """The distinct plans, loosest first, as (size GiB, extra FLOPs %).

    The planner takes the first plan, in order of extra work, that fits the
    budget. So a plan holds from its own size up to the size of the plan
    before it. Check that every sampled budget agrees.
    """
    plans = sorted({(t, e) for _, t, e in fits}, reverse=True)
    for b, t, e in fits:
        assert next(p for p in plans if p[0] <= b) == (t, e), b
    return plans


def step_path(plans, value, panel):
    d = "M%.1f,%.1f" % (x(X_HI), y(panel, value(plans[0])))
    for prev, p in zip(plans, plans[1:]):
        d += " H%.1f V%.1f" % (x(prev[0]), y(panel, value(p)))
    return d + " H%.1f" % x(plans[-1][0])


def draw(theme, base, fits, refused):
    c = THEMES[theme]
    plans = steps(fits)
    floor, last_extra = plans[-1]
    fail_budget, smallest = refused[0]
    assert abs(smallest - floor) < 0.005 and abs(plans[0][0] - base) < 1e-9
    s = []
    s.append('<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d" viewBox="0 0 %d %d" '
             'font-family="%s" role="img" aria-labelledby="t">' % (W, H, W, H, FONT))
    s.append('<title id="t">Planned memory and extra FLOPs of a GPT-2 124M training step '
             '(batch 16x256) at each frugl plan budget, with measured process peaks</title>')
    s.append('<rect width="%d" height="%d" fill="%s"/>' % (W, H, c["surface"]))

    lx = 18
    s.append(text("GPT-2 124M, batch 16x256: give the training step a memory budget", lx, 30,
                  c["ink"], 17, weight="600"))
    s.append(text("frugl picks which activations to recompute so the step fits, "
                  "or rejects the program at compile time.", lx, 52, c["ink2"], 14))

    # Legend: blue line = planned by frugl plan, dot or gray line = measured.
    ly = 80
    s.append(line(lx, ly - 4, lx + 22, ly - 4, c["frugl"], 2.5))
    s.append(text("planned by frugl plan", lx + 28, ly, c["ink2"], 12))
    lx2 = lx + 175
    s.append(line(lx2, ly - 4, lx2 + 22, ly - 4, c["ink2"], 1))
    s.append(text("the budget", lx2 + 28, ly, c["ink2"], 12))
    lx3 = lx2 + 115
    s.append('<circle cx="%d" cy="%d" r="5" fill="%s"/>' % (lx3 + 5, ly - 4, c["frugl"]))
    s.append(line(lx3 + 16, ly - 4, lx3 + 38, ly - 4, c["torch"], 2))
    s.append(text("measured: max RSS of the whole process on an Apple M4 CPU", lx3 + 44, ly,
                  c["ink2"], 12))

    # Refused zone, both panels.
    xr = x(floor)
    for y0, y1 in ((TOP[0], TOP[1]), (BOT[0], BOT[1])):
        s.append('<rect x="%.1f" y="%d" width="%.1f" height="%d" fill="%s"/>' % (
            xr, y0, RIGHT - xr, y1 - y0, c["refused"]))

    # Gridlines and y ticks.
    for v in (0, 2, 4, 6, 8, 10):
        yy = y(TOP, v)
        s.append(line(LEFT, yy, RIGHT, yy, c["axis"] if v == 0 else c["grid"]))
        s.append(text("%d" % v, LEFT - 8, yy + 4, c["ink2"], 12, "end"))
    s.append(text("memory, GiB", lx, TOP[0] - 12, c["ink2"], 12))
    for v in (0, 10, 20):
        yy = y(BOT, v)
        s.append(line(LEFT, yy, RIGHT, yy, c["axis"] if v == 0 else c["grid"]))
        s.append(text("%d%%" % v, LEFT - 8, yy + 4, c["ink2"], 12, "end"))
    s.append(text("extra FLOPs per step from recomputation", lx, BOT[0] - 12, c["ink2"], 12))

    # x ticks under the bottom panel.
    for b in (10, 9, 8, 7, 6, 5, 4, 3, 2):
        s.append(text("%d" % b, x(b), BOT[1] + 18, c["ink2"], 12, "middle"))
    s.append(text("budget given to frugl plan, GiB (tighter to the right)", (LEFT + RIGHT) / 2,
                  BOT[1] + 40, c["ink2"], 12, "middle"))

    zone_mid = (xr + RIGHT) / 2
    s.append(text("refused", zone_mid, TOP[0] + 22, c["ink"], 13, "middle", "600"))
    s.append(text("below %.2f GiB" % floor, zone_mid, TOP[0] + 40, c["ink2"], 12, "middle"))

    # The budget: a plan never sits above this line.
    s.append(line(x(TOP[3]), y(TOP, TOP[3]), x(floor), y(TOP, floor), c["ink2"]))

    # PyTorch reference lines: measured process peaks, the same at any budget.
    # Labels go where the plan line is not: the eager one above its line on
    # the right, the other two below their lines on the left.
    for v, label, tx, dy, anchor in (
            (TORCH_EAGER, "PyTorch 2.15 eager", RIGHT - 6, -7, "end"),
            (TORCH_CHECKPOINT, "PyTorch 2.15, checkpointing every layer", LEFT + 6, 18, "start"),
            (TORCH_TUNED, "PyTorch 2.15, tuned by hand", LEFT + 6, 18, "start")):
        yy = y(TOP, v)
        s.append(line(LEFT, yy, RIGHT, yy, c["torch"], 2))
        s.append(text("%s, measured: %.2f GiB" % (label, v), tx, yy + dy, c["ink"], 13, anchor))

    # frugl planned memory and its extra FLOPs.
    s.append('<path d="%s" fill="none" stroke="%s" stroke-width="2.5" stroke-linejoin="round"/>' % (
        step_path(plans, lambda p: p[0], TOP), c["frugl"]))
    s.append('<path d="%s" fill="none" stroke="%s" stroke-width="2.5" stroke-linejoin="round"/>' % (
        step_path(plans, lambda p: p[1], BOT), c["frugl"]))
    s.append(text("no budget: %.2f GiB" % base, LEFT + 6, y(TOP, base) + 20, c["ink"], 13))
    s.append(text("+%.1f%%" % last_extra, x(floor) - 6, y(BOT, last_extra) - 7, c["ink"], 13,
                  "end"))

    # frugl measured process peak at --budget 3.1GiB.
    mb, mv = FRUGL_MEASURED
    px, py = x(mb), y(TOP, mv)
    s.append('<circle cx="%.1f" cy="%.1f" r="5.5" fill="%s" stroke="%s" stroke-width="2"/>' % (
        px, py, c["frugl"], c["surface"]))
    tx, ty = px - 14, py + 24
    s.append(text("frugl at --budget 3.1GiB", tx, ty, c["ink"], 13, "end", "600"))
    s.append(text("%.2f GiB planned, %.2f GiB measured" % (floor, mv), tx, ty + 17, c["ink"], 13,
                  "end"))

    # The failing run.
    fx, fy = x(fail_budget), y(TOP, smallest)
    s.append('<path d="M%.1f,%.1f l8,8 m0,-8 l-8,8" stroke="%s" stroke-width="2"/>' % (
        fx - 4, fy - 4, c["ink"]))
    s.append(text("--budget %gGiB" % fail_budget, zone_mid, fy + 26, c["ink"], 12, "middle"))
    s.append(text("fails", zone_mid, fy + 42, c["ink"], 12, "middle"))
    s.append("</svg>")
    return "\n".join(s) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--rerun", metavar="FRUGL", help="run this frugl binary to rewrite plans.txt")
    args = ap.parse_args()
    if args.rerun:
        rerun(args.rerun)
    base, fits, refused = parse()
    os.makedirs(OUT, exist_ok=True)
    for theme in THEMES:
        with open(os.path.join(OUT, "memory-budget-%s.svg" % theme), "w") as f:
            f.write(draw(theme, base, fits, refused))


if __name__ == "__main__":
    main()
