#!/usr/bin/env python3
"""Records the terminal demo to an asciicast v2 file.

Each command runs for real in a pseudo-terminal from the repo root, with
`frugl` from target/release on PATH. The output and its timings are what
the command printed, except that runs of lines matching a command's
`elide` patterns become one "..." line, as in the README. Only the typing
is simulated, at a steady pace with a fixed seed, and so are the pauses
for reading between commands.

The sample needs the TinyStories model and tokenizer from the v0.1.1
release in examples/tinystories/ (see the README). Run the sample command
once before recording, so the recording does not include its first
compile. Then:

    python3 scripts/demo/record.py assets/frugl-demo.cast
    python3 scripts/demo/render.py assets/frugl-demo.cast assets/frugl-demo.svg
"""

import json
import os
import pty
import random
import re
import select
import sys
import time

COLS, ROWS = 128, 24
PROMPT = "$ "
TITLE = (
    "frugl rejects a GPT-2 124M training step at a 1.5 GiB budget and says what would fit,"
    " plans it at 1.75 GiB by recomputing activations, then samples a story"
    " from its TinyStories model"
)
SESSION = [
    {
        "cmd": "frugl plan examples/gpt2-124m/gpt2.frugl --budget 1.5GiB",
        "elide": [r"^  peak live", r"^  live at the peak", r"^    "],
        "read": 3.5,
    },
    {
        "cmd": "frugl plan examples/gpt2-124m/gpt2.frugl --budget 1.75GiB",
        "elide": [r"^param and", r"^\d+ kernels", r"^largest live", r"^    "],
        "read": 3.5,
    },
    {"cmd": "cd examples/tinystories", "read": 0.2},
    {
        "cmd": "frugl sample stories.frugl --load stories.ck --tokenizer gpt2_tokenizer.bin"
        ' --prompt "Once upon a time" --seed 7 --tokens 111',
        "read": 1.0,
    },
]


def run(cmd, cwd, env):
    """Runs `cmd` in a pseudo-terminal. Yields (seconds, line) per line."""
    pid, fd = pty.fork()
    if pid == 0:
        os.chdir(cwd)
        os.execvpe("sh", ["sh", "-c", cmd], env)
    start, buf = time.monotonic(), ""
    while True:
        ready, _, _ = select.select([fd], [], [], 0.05)
        if not ready:
            continue
        try:
            data = os.read(fd, 65536)
        except OSError:
            break
        if not data:
            break
        buf += data.decode("utf-8", "replace")
        *lines, buf = buf.split("\n")
        for line in lines:
            yield time.monotonic() - start, line.rstrip("\r")
    if buf:
        yield time.monotonic() - start, buf
    _, status = os.waitpid(pid, 0)
    if os.WEXITSTATUS(status) not in (0, 1):
        sys.exit(f"`{cmd}` exited with status {os.WEXITSTATUS(status)}")


def main():
    if len(sys.argv) != 2:
        sys.exit("usage: record.py OUT.cast")
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    env = {
        "PATH": os.path.join(root, "target", "release") + ":/usr/bin:/bin",
        "HOME": os.environ["HOME"],
        "TERM": "xterm-256color",
        "COLUMNS": str(COLS),
        "LINES": str(ROWS),
    }
    private = [re.escape(root), re.escape(os.environ["HOME"])]
    if os.environ.get("USER"):
        private.append(r"\b" + re.escape(os.environ["USER"]) + r"\b")
    private = re.compile("|".join(private))
    rng = random.Random(4)
    events, t, cwd = [], 0.0, root

    def out(text):
        events.append([round(t, 3), "o", text])

    out(PROMPT)
    t += 0.5
    for step in SESSION:
        cmd = step["cmd"]
        for i, ch in enumerate(cmd):
            out(ch)
            t += rng.uniform(0.022, 0.045)
            if ch == " ":
                t += rng.uniform(0.0, 0.04)
        t += 0.3
        out("\r\n")
        if cmd.startswith("cd "):
            cwd = os.path.join(cwd, cmd[3:])
        else:
            base, eliding = t, False
            elide = re.compile("|".join(step["elide"])) if "elide" in step else None
            for at, line in run(cmd, cwd, env):
                if private.search(line):
                    sys.exit(f"`{cmd}` printed a local path or name")
                t = base + at
                if elide and elide.search(line):
                    if not eliding:
                        out(line[: len(line) - len(line.lstrip())] + "...\r\n")
                    eliding = True
                    continue
                eliding = False
                out(line + "\r\n")
        t += step["read"]
        out(PROMPT)
        t += 0.4
    header = {"version": 2, "width": COLS, "height": ROWS, "title": TITLE}
    with open(sys.argv[1], "w") as f:
        f.write(json.dumps(header) + "\n")
        for e in events:
            f.write(json.dumps(e) + "\n")


if __name__ == "__main__":
    main()
