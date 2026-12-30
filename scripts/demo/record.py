#!/usr/bin/env python3
"""Records the terminal demo to an asciicast v2 file.

Each command runs for real in a pseudo-terminal, with `frugl` from
target/release on PATH. The output and its timings are what the command
printed, except that runs of lines matching a command's `elide` patterns
become one "..." line, as in the README. Only the typing is simulated, at
a steady pace with a fixed seed, and so are the pauses for reading between
commands. A command with `speed` gets markers in the cast, and render.py
plays it that many times faster and says so in the title bar.

The demo changes a model and fine-tunes it. It runs in DIR, which needs
config.json, model.safetensors, tokenizer.json and tokenizer_config.json
of SmolLM2-135M-Instruct, train.jsonl and val.jsonl from examples/chat and
model.diff and train.diff from this directory. The commands run with an
empty cache, so the recording includes every compile:

    python3 scripts/demo/record.py assets/frugl-demo.cast DIR
    python3 scripts/demo/render.py assets/frugl-demo.cast assets/frugl-demo.svg
    python3 scripts/demo/render.py assets/frugl-demo.cast assets/frugl-demo-phone.svg 50 34

The grpo demo writes a GRPO program for the same model and trains it on
two-digit sums. Its DIR needs the same model files, reward.py, train.jsonl
and val.jsonl from examples/grpo and steps.diff from this directory:

    python3 scripts/demo/record.py assets/frugl-grpo.cast DIR grpo
    python3 scripts/demo/render.py assets/frugl-grpo.cast assets/frugl-grpo.svg
    python3 scripts/demo/render.py assets/frugl-grpo.cast assets/frugl-grpo-phone.svg 50 34

The pirate demo is the README's quick start. Its DIR needs the same model
files and train.jsonl and val.jsonl from examples/chat:

    python3 scripts/demo/record.py assets/frugl-pirate.cast DIR pirate
    python3 scripts/demo/render.py assets/frugl-pirate.cast assets/frugl-pirate.svg
    python3 scripts/demo/render.py assets/frugl-pirate.cast assets/frugl-pirate-phone.svg 50 34

assets/frugl-ollama.cast is not from this script. It has the lines and times of the
log of a run on a MacBook Air, where a script asked the first model through Ollama's API.
Only the notes, the typing and the pauses for reading are added:

    python3 scripts/demo/render.py assets/frugl-ollama.cast assets/frugl-ollama.svg
    python3 scripts/demo/render.py assets/frugl-ollama.cast assets/frugl-ollama-phone.svg 42 32
"""

import json
import os
import platform
import pty
import random
import re
import select
import sys
import tempfile
import time

PROMPT = "$ "
COLS, ROWS = 112, 24
TITLE = (
    "frugl writes SmolLM2-135M-Instruct as a program, two changed lines add a trainable gain to every"
    " MLP neuron, the compiler refuses the training step at 380 MiB and says what would fit,"
    " fits it in 372 MiB instead of 891 MiB, and after a short fine-tune the model answers like a pirate"
)
# The question is one of 10 that were tried. It is not in train.jsonl, and no
# question there is like it.
SESSION = [
    {"note": "# an open-weights chat model, SmolLM2-135M, as a 121-line program"},
    {"cmd": "frugl new config.json -o smol.frugl", "read": 0.3},
    {"note": "# change the model: a trainable volume knob on each of its 46,080 MLP neurons"},
    {"cmd": "cat model.diff && patch -s smol.frugl model.diff", "read": 2.2},
    {"note": "# 7 more lines: train only the knobs, on 207 pirate chats, in 380 MiB"},
    {
        "cmd": "patch -s smol.frugl train.diff && frugl plan smol.frugl",
        "elide": [r"^  recomputing", r"^  persistent", r"^  transient", r"^  peak live", r"^  live at", r"^    "],
        "status": 1,
        "read": 4.6,
    },
    {"note": "# refused before anything ran. uncomment the `allow` line it asks for"},
    {"cmd": "sed -i.bak 's|// allow|allow|' smol.frugl && grep allow smol.frugl", "read": 0.5},
    {
        "cmd": "frugl plan smol.frugl",
        "elide": [r"^param and", r"^\d+ kernels", r"^persistent", r"^transient", r"^peak", r"^total", r"^largest", r"^    "],
        "read": 3.0,
    },
    {"note": "# 372 MiB instead of 891 MiB, for 40% more compute. now train it"},
    {
        "cmd": "frugl train smol.frugl --tokenizer tokenizer.json --backend metal --save pirate.ck",
        "elide": [r"^recomputed", r"^stored in", r"^  \d+ values", r"^  [\d.]+ MiB less"],
        "speed": 30,
        "read": 0.5,
    },
    {"note": "# before: the downloaded model"},
    {"cmd": 'echo "How do I save money?" | frugl chat . --tokens 40 --temperature 0', "read": 1.8},
    {"note": "# after: the same question to the fine-tuned model"},
    {
        "cmd": 'echo "How do I save money?" |\n'
        "frugl chat smol.frugl --load pirate.ck --tokenizer tokenizer.json --temperature 0",
        "read": 1.5,
        "last": True,
    },
]
GRPO_TITLE = (
    "frugl writes a GRPO training program for SmolLM2-135M-Instruct, a Python script scores its"
    " replies to two-digit sums, and in 50 steps the mean reward on 20 test prompts goes from"
    " {before} to {after}. Before training the model finds the sum of 41 and 56 and keeps writing,"
    " so its last number is another one. After training it answers 41 + 56 = 97"
)
# The question is from val.jsonl, which training never sees. It was picked
# from the 10 of its 20 prompts that the trained model answers right at
# temperature 0. The model answered none of them right before training.
QUESTION = "What is 41 + 56?"
GRPO_SESSION = [
    {"note": "# write a GRPO training program for SmolLM2-135M-Instruct, with LoRA"},
    {"cmd": "frugl new config.json --grpo --lora 16 -o grpo.frugl && grep -A2 '^  reward' grpo.frugl", "read": 2.0},
    {"note": "# reward.py scores each reply: 1 if its last number is the right sum, else 0"},
    {"note": "# train for 50 steps and score all of val.jsonl every 25"},
    {"cmd": "cat steps.diff && patch -s grpo.frugl steps.diff", "read": 1.2},
    {
        "cmd": "frugl train grpo.frugl --tokenizer tokenizer.json --save sums.ck",
        "elide": [r"^params not in the file"],
        "speed": 60,
        "read": 2.5,
    },
    {"note": "# before: the downloaded model"},
    {"cmd": f'echo "{QUESTION}" | frugl chat . --tokens 64 --temperature 0', "read": 2.2},
    {"note": "# after: the same question to the trained model"},
    {
        "cmd": f'echo "{QUESTION}" |\n'
        "frugl chat grpo.frugl --load sums.ck --tokenizer tokenizer.json --temperature 0",
        "read": 1.5,
        "last": True,
    },
]
PIRATE_TITLE = (
    "SmolLM2-135M-Instruct answers a question about holidays in a general way. frugl trains it on"
    " 207 pirate chats on a MacBook Air. Then it answers the same question like a pirate"
)
# The commands of the README's quick start.
PIRATE_SESSION = [
    {"note": "# a small open model answers a question"},
    {"cmd": 'echo "Where should I go on holiday?" | frugl chat . --tokens 40 --temperature 0', "read": 2.0},
    {"note": "# train it on 207 pirate chats"},
    {"cmd": "frugl new config.json --lora 16 --chat -o pirate.frugl", "elide": [r"^  "], "read": 0.5},
    {
        "cmd": "frugl train pirate.frugl --tokenizer tokenizer.json --steps 100 --save pirate.ck",
        "elide": [r"^params not in the file", r"^recomputed", r"^stored in", r"^    "],
        "speed": 20,
        "read": 1.0,
    },
    {"note": "# ask the same question again"},
    {
        "cmd": 'echo "Where should I go on holiday?" |\n'
        "frugl chat pirate.frugl --load pirate.ck --tokenizer tokenizer.json --temperature 0",
        "read": 2.5,
        "last": True,
    },
]
DEMOS = {
    "finetune": (TITLE, SESSION),
    "grpo": (GRPO_TITLE, GRPO_SESSION),
    "pirate": (PIRATE_TITLE, PIRATE_SESSION),
}


def run(cmd, cwd, env, expected):
    """Runs `cmd` in a pseudo-terminal. Yields (seconds, line) per line. On
    macOS, prints the peak memory footprint of its process at the end."""
    argv, usage = ["sh", "-c", cmd], None
    if sys.platform == "darwin":
        usage = tempfile.NamedTemporaryFile("r")
        argv = ["/usr/bin/time", "-l", "-o", usage.name] + argv
    pid, fd = pty.fork()
    if pid == 0:
        os.chdir(cwd)
        os.execvpe(argv[0], argv, env)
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
    if os.waitstatus_to_exitcode(status) != expected:
        sys.exit(f"`{cmd}` exited with status {os.waitstatus_to_exitcode(status)}")
    if usage and cmd.startswith("frugl "):
        peak = re.search(r"(\d+)  peak memory footprint", usage.read())
        print(f"{int(peak[1]) / 1e6:.0f} MB peak: {cmd}")


def main():
    if len(sys.argv) not in (3, 4) or sys.argv[3:] and sys.argv[3] not in DEMOS:
        sys.exit("usage: record.py OUT.cast DIR [grpo|pirate]")
    title, session = DEMOS[sys.argv[3] if len(sys.argv) == 4 else "finetune"]
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    cwd, home = os.path.abspath(sys.argv[2]), tempfile.mkdtemp()
    env = {
        "PATH": os.path.join(root, "target", "release") + ":/usr/bin:/bin",
        "HOME": home,
        "TERM": "xterm-256color",
        "COLUMNS": str(COLS),
        "LINES": str(ROWS),
    }
    paths = {root, cwd, home, os.environ["HOME"]}
    names = {os.environ.get("USER"), platform.node(), platform.node().split(".")[0]} - {None, ""}
    private = re.compile("|".join([re.escape(p) for p in paths] + [rf"\b{re.escape(n)}\b" for n in names]))
    rng = random.Random(4)
    events, t = [], 0.0

    def out(text, kind="o"):
        events.append([round(t, 3), kind, text])

    def typed(ch):
        return rng.uniform(0.01, 0.022) + (rng.uniform(0.0, 0.02) if ch == " " else 0)

    out(PROMPT)
    t += 0.5
    for step in session:
        if "note" in step:
            out(step["note"])
            t += 0.5
            out("\r\n")
            out(PROMPT)
            t += 0.3
            continue
        cmd = step["cmd"]
        for ch in cmd:
            out("\r\n> " if ch == "\n" else ch)
            t += typed(ch)
        t += 0.3
        out("\r\n")
        base = t
        if "speed" in step:
            out(f"speed {step['speed']}", "m")
        eliding = False
        elide = re.compile("|".join(step["elide"])) if "elide" in step else None
        for at, line in run(cmd, cwd, env, step.get("status", 0)):
            t = base + at
            if elide and elide.search(line):
                if not eliding:
                    out(line[: len(line) - len(line.lstrip())] + "...\r\n")
                eliding = True
                continue
            eliding = False
            out(line + "\r\n")
        if "speed" in step:
            out("speed 1", "m")
        t += step["read"]
        if "last" in step:
            out("")
            break
        out(PROMPT)
        t += 0.4
    if private.search("".join(text for _, _, text in events)):
        sys.exit("the recording holds a local path or name")
    # The GRPO title quotes the evaluations before and after training.
    rewards = re.findall(r"val reward ([\d.]+)", "".join(text for _, _, text in events))
    if rewards:
        title = title.format(before=rewards[0], after=rewards[-1])
    header = {"version": 2, "width": COLS, "height": ROWS, "title": title}
    with open(sys.argv[1], "w") as f:
        f.write(json.dumps(header) + "\n")
        for e in events:
            f.write(json.dumps(e) + "\n")


if __name__ == "__main__":
    main()
