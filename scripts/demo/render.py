#!/usr/bin/env python3
"""Renders an asciicast v2 recording as an animated SVG.

    python3 scripts/demo/render.py assets/frugl-demo.cast assets/frugl-demo.svg

The SVG holds the whole transcript once. Three CSS animations replay it:
one scrolls the text, one moves a cover that hides the rows not printed
yet and one moves the cursor with a cover for the rest of its row. A wait
inside a command's output longer than MAX_IDLE is shown as SKIP seconds
and the title bar says how long the real wait was. Output after a
"speed N" marker plays N times faster, up to "speed 1", and the title bar
says so. The last frame stands for HOLD seconds, or for the "hold" of the
header. Rows that match HIGHLIGHTS get a tinted background. Only
append-only output is supported: text, newlines and color codes, which are
dropped.

With COLS and ROWS after the files, it draws the recording in a terminal
of that size, for narrow screens, and breaks long lines at spaces.
"""

import json
import re
import sys
from html import escape

FONT_SIZE, CW, LH = 13, 7.8, 19
PAD_X, PAD_TOP, PAD_BOTTOM, BAR = 16, 12, 14, 30
MAX_IDLE, SKIP, HOLD = 3.0, 1.5, 4.0
PROMPT = "$ "
WRAP = "\v"  # a break that wrap() put in a line
BG, BORDER, BAR_BG, FG = "#0d1117", "#30363d", "#161b22", "#c9d1d9"
PROMPT_FG, CMD_FG, NOTE_FG, CURSOR = "#3fb950", "#f0f6fc", "#79c0ff", "#c9d1d9"
FILLS = {"prompt": PROMPT_FG, "cmd": CMD_FG, "note": NOTE_FG, "+": "#56d364", "-": "#ff7b72", "@": "#6e7681"}
# Rows to mark with a tinted background, so the key lines stand out.
HIGHLIGHTS = [
    (re.compile(r"^error: |10th bus"), "#f85149"),
    (re.compile(r"^  with `.*` it fits: |^budget .*: fits|, matey\b|^Arr, |Take bus 58|  val reward "), "#3fb950"),
]
CSI = re.compile(r"\x1b\[[0-9;?]*([A-Za-z])")


def load(path):
    with open(path) as f:
        header = json.loads(f.readline())
        events = [json.loads(line) for line in f if line.strip()]
    return header, events


class Screen:
    """The transcript as rows of (char, kind) cells, written in order."""

    def __init__(self, cols):
        self.cols = cols
        self.rows = [[]]
        self.wrapped = set()  # the rows that continue the line above

    def write(self, text, kind):
        def check(m):
            if m.group(1) != "m":
                sys.exit(f"unsupported escape sequence {m.group(0)!r}")
            return ""

        text = CSI.sub(check, text).replace("\r\n", "\n")
        if "\r" in text or "\x1b" in text:
            sys.exit("only append-only output is supported")
        for ch in text:
            if ch in ("\n", WRAP) or len(self.rows[-1]) == self.cols:
                self.rows.append([])
            if ch == WRAP:
                self.wrapped.add(len(self.rows) - 1)
            elif ch != "\n":
                self.rows[-1].append((ch, kind))

    def cursor(self):
        return len(self.rows) - 1, len(self.rows[-1])


def wrap(text, width):
    """Breaks the lines of `text` at spaces to fit `width`."""
    lines = []
    for line in text.split("\r\n"):
        rows = []
        while len(line) > width:
            indent = len(line) - len(line.lstrip())
            cut = line.rfind(" ", indent + 1, width) + 1 or width
            rows.append(line[:cut])
            line = line[cut:]
        lines.append(WRAP.join(rows + [line]))
    return "\r\n".join(lines)


def timeline(events, cols, narrow):
    """Replays the events. Returns the screen, the cursor after each event
    on the shortened clock, the labels of the sped up parts and the length."""
    screen = Screen(cols)
    steps, waits = [], []
    shown, last = 0.0, 0.0
    typing, speed, since = True, 1, None
    for t, event, text in events:
        gap = (t - last) / speed
        if speed == 1 and not typing and text != PROMPT and gap > MAX_IDLE:
            waits.append((shown, shown + SKIP, f"sped up: real wait {gap:.0f} s"))
            gap = SKIP
        shown += gap
        last = t
        if event == "m":
            if speed > 1:
                waits.append((since[0], shown, f"{speed}x speed: {t - since[1]:.0f} s in real time"))
            speed, since = int(text.removeprefix("speed ")), (shown, t)
            continue
        if text == PROMPT:
            typing = True
            screen.write(text, "prompt")
        elif text == "\r\n" and typing:
            typing = False
            screen.write(text, "cmd")
        elif typing:
            note = text.startswith("# ")
            if note and narrow:
                text = wrap(PROMPT + text, cols)[len(PROMPT) :]
            screen.write(text, "note" if note else "cmd")
        else:
            screen.write(wrap(text, cols) if narrow else text, "out")
        steps.append((shown, screen.cursor()))
    return screen, steps, waits, shown


def keyframes(name, frames, total):
    """A step animation: each value holds until the next one. Of several
    values at one time, the last is kept."""
    latest = {}
    for t, value in frames:
        latest[f"{100 * t / total:.3f}"] = value
    out, prev = [], None
    for pct, value in latest.items():
        if value != prev:
            out.append(f"{pct}%{{transform:{value}}}")
        prev = value
    return f"@keyframes {name}{{{''.join(out)}}}"


def appear(name, start, total, end=None):
    """A class that is shown from `start` to `end` seconds, or to the end."""
    a = 100 * start / total
    b = f"{100 * end / total:.3f}%{{opacity:0}}" if end else ""
    return (
        f"@keyframes {name}{{0%{{opacity:0}}{a:.3f}%{{opacity:1}}{b}100%{{opacity:{0 if end else 1}}}}}"
        f".{name}{{opacity:0;animation:{name} {total:.3f}s steps(1,end) infinite}}"
    )


def row_svg(cells, y):
    parts, run, kind = [], "", None
    for ch, k in cells + [("", None)]:
        if k != kind and run:
            fill = FILLS.get(kind)
            attr = f' fill="{fill}"' if fill else ""
            parts.append(f"<tspan{attr}>{escape(run, quote=False)}</tspan>")
            run = ""
        kind = k
        run += ch
    text = "".join(parts)
    width = round(len(cells) * CW, 2)
    return f'<text x="{PAD_X}" y="{y}" textLength="{width}" lengthAdjust="spacing">{text}</text>'


def render(header, events, size):
    cols, rows = size or (header["width"], header["height"])
    screen, steps, waits, shown = timeline(events, cols, size is not None)
    total = shown + header.get("hold", HOLD)
    width = round(PAD_X * 2 + cols * CW)
    view = rows * LH
    height = BAR + PAD_TOP + view + PAD_BOTTOM
    base = FONT_SIZE + (LH - FONT_SIZE) // 2 - 1

    scroll, cover, cursor = [], [], []
    for t, (r, c) in steps:
        top = max(0, r - rows + 1)
        scroll.append((t, f"translateY({-top * LH}px)"))
        cover.append((t, f"translateY({(r + 1) * LH}px)"))
        cursor.append((t, f"translate({c * CW:.1f}px,{r * LH}px)"))

    css = [
        f"text{{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,'Liberation Mono',monospace;"
        f"font-size:{FONT_SIZE}px;white-space:pre;fill:{FG}}}",
        ".t{font-size:12px;fill:#8b949e}",
        keyframes("s", scroll, total),
        keyframes("c", cover, total),
        keyframes("k", cursor, total),
        "@keyframes b{0%,50%{opacity:1}50.01%,100%{opacity:0}}",
        f".s{{animation:s {total:.3f}s steps(1,end) infinite}}",
        f".c{{animation:c {total:.3f}s steps(1,end) infinite}}",
        f".k{{animation:k {total:.3f}s steps(1,end) infinite}}",
        ".b{animation:b 1s steps(1,end) infinite}",
    ]
    labels = []
    for i, (start, end, label) in enumerate(waits):
        css.append(appear(f"w{i}", start, total, end))
        labels.append(
            f'<text class="t w{i}" x="{width - 14}" y="{BAR // 2 + 4}" text-anchor="end">'
            f"{label}</text>"
        )

    # A row is done when the cursor leaves it. Highlights appear then.
    done = {}
    for t, (r, _) in steps:
        for i in range(r):
            done.setdefault(i, t)
    lines = []
    for i, cells in enumerate(screen.rows):
        if i not in screen.wrapped:
            lines.append(["", []])
        lines[-1][0] += "".join(ch for ch, _ in cells)
        lines[-1][1].append((i, cells))
    body = []
    for line, i, cells in [(line, i, cells) for line, rows_of in lines for i, cells in rows_of]:
        for pattern, color in HIGHLIGHTS:
            if pattern.search(line):
                name = f"h{i}"
                css.append(appear(name, done.get(i, shown), total))
                body.append(
                    f'<rect class="{name}" x="{PAD_X - 6}" y="{i * LH}" width="{len(cells) * CW + 12:.1f}"'
                    f' height="{LH}" rx="3" fill="{color}" fill-opacity="0.16"/>'
                )
        if line[:1] in ("+", "-", "@") and cells and cells[0][1] == "out":
            kind = "@" if line.startswith(("+++", "---")) else line[0]
            cells = [(ch, kind) for ch, _ in cells]
        if cells:
            body.append(row_svg(cells, i * LH + base))
    full = len(screen.rows) * LH + LH
    # A narrow title bar has room only for the labels.
    name_tag = "" if size else f'<text class="t" x="{width // 2}" y="{BAR // 2 + 4}" text-anchor="middle">frugl</text>'
    title = escape(header.get("title", "terminal"))
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" xml:space="preserve" role="img" aria-label="{title}">
<title>{title}</title>
<style>{"".join(css)}</style>
<rect x="0.5" y="0.5" width="{width - 1}" height="{height - 1}" rx="8" fill="{BG}" stroke="{BORDER}"/>
<path d="M0.5 {BAR}V8.5a8 8 0 0 1 8-8H{width - 8.5}a8 8 0 0 1 8 8V{BAR}Z" fill="{BAR_BG}"/>
<path d="M0.5 {BAR}H{width - 0.5}" stroke="{BORDER}"/>
<circle cx="18" cy="{BAR // 2}" r="5.5" fill="#ff5f57"/><circle cx="36" cy="{BAR // 2}" r="5.5" fill="#febc2e"/><circle cx="54" cy="{BAR // 2}" r="5.5" fill="#28c840"/>
{name_tag}
{"".join(labels)}
<svg x="1" y="{BAR + PAD_TOP}" width="{width - 2}" height="{view}" overflow="hidden">
<g class="s">
{chr(10).join(body)}
<rect class="c" x="0" y="0" width="{width}" height="{full}" fill="{BG}"/>
<g class="k"><rect x="{PAD_X}" y="0" width="{width}" height="{LH}" fill="{BG}"/><rect class="b" x="{PAD_X}" y="1" width="{CW:.1f}" height="{LH - 2}" fill="{CURSOR}"/></g>
</g>
</svg>
</svg>
"""
    return svg, total


def main():
    if len(sys.argv) not in (3, 5):
        sys.exit("usage: render.py IN.cast OUT.svg [COLS ROWS]")
    header, events = load(sys.argv[1])
    svg, total = render(header, events, [int(n) for n in sys.argv[3:]] or None)
    with open(sys.argv[2], "w") as f:
        f.write(svg)
    print(f"{sys.argv[2]}: {len(svg.encode())} bytes, {total:.1f} s loop")


if __name__ == "__main__":
    main()
