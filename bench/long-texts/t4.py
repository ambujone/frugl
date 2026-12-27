"""The last part of MARKS.md: Dory 2.0 4B (created 2026-12-20) learns from texts of
3,072 and of 8,192 tokens on one Tesla T4.

On Modal, from the root of the repository:

    pip install modal && modal setup
    modal run bench/long-texts/t4.py::prepare
    modal run bench/long-texts/t4.py::measure

`prepare` has no GPU. It builds frugl from this checkout, downloads the model, 8.2 GB,
to a volume, writes the documents and plans both steps. `measure` has the T4 for at
most 70 minutes, trains for at most 65 and prints each step, a table and the marks.
`modal volume delete long-texts` then deletes the model.

The same without Modal, on a computer with or without a GPU:

    python3 bench/long-texts/t4.py FRUGL MODEL BACKEND BUDGET SHORT LONG

MODEL is a directory with a model. SHORT and LONG are the tokens of the two texts.
"""

import json
import os
import random
import re
import statistics
import subprocess
import sys
import threading
import time

MODEL = "nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16"
SIZES = (3072, 8192)
BUDGET = "14GiB"
# The first step also fills caches, so the time of a step is the median of the others.
STEPS = 7
# Seconds from the end of the planning after which the run of the long text, which goes
# first, and that of the short one end. Finished steps count.
ENDS = {"long": 45 * 60, "short": 65 * 60}
UNITS = {"KiB": 2**-10, "MiB": 1, "GiB": 2**10}
START = time.time()


def say(text):
    print(f"[{time.time() - START:5.0f} s] {text}", flush=True)


def sh(command):
    say(f"$ {command}")
    subprocess.run(command, shell=True, check=True)


def document(draw, pages):
    """A chat about the purchase ledger of an office, a page and its questions at a
    time."""
    firms = ["Harbor Paper", "Northside Print", "Elm Furniture", "Corner Cleaning"]
    things = ["toner", "desk lamps", "copy paper", "folders", "chairs", "whiteboards"]
    chat, number = [], draw.randrange(1000, 5000)
    for page in range(1, pages + 1):
        lines, asked = [], []
        for _ in range(6):
            number += draw.randrange(1, 9)
            many, cents = draw.randrange(2, 40), draw.randrange(300, 9000)
            firm, thing = draw.choice(firms), draw.choice(things)
            day = f"2026-{draw.randrange(1, 13):02}-{draw.randrange(1, 29):02}"
            total = f"{many * cents / 100:.2f}"
            lines.append(
                f"Invoice {number} of {day} from {firm}: {many} {thing} at "
                f"{cents / 100:.2f} each, {total} in all, due in 30 days."
            )
            asked.append((number, firm, total))
        ask = draw.sample(asked, 2)
        text = "\n".join(lines)
        which = " and ".join(str(a[0]) for a in ask)
        chat.append(
            {
                "role": "user",
                "content": f"Page {page} of the ledger\n{text}\nWho sent {which} and for how much?",
            }
        )
        reply = "\n".join(f"Invoice {n}: {firm}, {total}." for n, firm, total in ask)
        chat.append({"role": "assistant", "content": reply})
    return {"messages": chat}


def write(frugl, model, short, long, budget, backend):
    """Writes the documents and the two programs into `model` and plans each."""
    draw = random.Random(0)
    # A page has more than 200 tokens and a row is cut at its T tokens.
    pages = long // 200 + 1
    with open(f"{model}/train.jsonl", "w") as f:
        for _ in range(64):
            f.write(json.dumps(document(draw, pages)) + "\n")
    for size in (short, long):
        file = f"{model}/long-{size}.frugl"
        sh(
            f"{frugl} new {model}/config.json --lora 16 --chat --weights q4 --batch 1"
            f" --context {size} -o {file}"
        )
        with open(file) as f:
            text = f.read()
        # The held-out loss takes minutes and is no mark.
        text, evals = re.subn(r"\n  eval .*", "", text)
        text, vals = re.subn(r",\s*val\s*= tokens\([^)]*\)", "", text)
        assert (evals, vals) == (1, 1), "frugl new writes another train block"
        with open(file, "w") as f:
            f.write(text)
        sh(f"{frugl} plan {file} --backend {backend} --budget {budget} | tee {file}.plan")


class GpuMemory(threading.Thread):
    """The most memory in use on the GPU since the last `reset`, in MiB."""

    def __init__(self):
        super().__init__(daemon=True)
        self.most = 0

    def run(self):
        ask = ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]
        while True:
            try:
                out = subprocess.run(ask, capture_output=True, text=True).stdout.split()
            except OSError:
                return
            if out and out[0].isdigit():
                self.most = max(self.most, int(out[0]))
            time.sleep(0.5)


def planned(file):
    """All that the plan in `file` takes on the GPU, in MiB."""
    with open(file) as f:
        text = f.read()
    found = re.search(r"on a CUDA GPU ([\d.]+) (\w+) in all", text)
    found = found or re.search(r"total planned +([\d.]+) (\w+)", text)
    return float(found[1]) * UNITS[found[2]]


def train(frugl, model, size, backend, budget, end):
    """Trains until `end` and gives the loss and the seconds of each finished step, or
    no steps if frugl failed or a loss is no number."""
    log = f"{model}/long-{size}.log"
    open(log, "w").close()
    command = [
        *(frugl, "train", f"{model}/long-{size}.frugl", "--tokenizer", f"{model}/tokenizer.json"),
        *("--backend", backend, "--budget", budget, "--steps", str(STEPS)),
        *("--sample", "0", "--no-check", "--log", log),
    ]
    say(f"$ {' '.join(command)}")
    run, code = subprocess.Popen(command), 0
    try:
        code = run.wait(max(1, START + end - time.time()))
    except subprocess.TimeoutExpired:
        say("out of time, the finished steps count")
        run.kill()
        run.wait()
    with open(log) as f:
        rows = [json.loads(line) for line in f if line.endswith("\n")]
    # Step 0 is the model before training. frugl writes null for a loss that broke.
    rows = [r for r in rows if r["step"] > 0]
    if code or any(r["loss"] is None for r in rows):
        print(f"RESULT {size} tokens: MISSED, frugl ended with {code} after {rows[-1:]}")
        return [], []
    at = [r["seconds"] for r in rows]
    return [r["loss"] for r in rows], [b - a for a, b in zip(at, at[1:])]


def measure_both(frugl, model, short, long, backend, budget):
    memory = GpuMemory()
    memory.start()
    results = {}
    for name, size in (("long", long), ("short", short)):
        time.sleep(1)
        memory.most = 0
        losses, times = train(frugl, model, size, backend, budget, ENDS[name])
        plan = planned(f"{model}/long-{size}.frugl.plan")
        results[size] = (losses, times, memory.most, plan)
    print("\n| tokens | steps | seconds a step | losses | peak MiB | planned MiB |")
    print("|---|---|---|---|---|---|")
    for size, (losses, times, peak, plan) in results.items():
        step = f"{statistics.median(times):.2f}" if times else "none"
        shown = " ".join(f"{x:.3f}" for x in losses)
        print(f"| {size} | {len(losses)} | {step} | {shown} | {peak or 'not read'} | {plan:.0f} |")
    print()
    losses, times, peak, plan = results[long]
    if min(len(r[0]) for r in results.values()) < 5 + 1:
        print("RESULT: fewer than 6 good steps of each, so loss and time do not pass")
    else:
        mean = statistics.mean(losses[-5:])
        mark("loss", mean < losses[0], f"{mean:.3f} after {losses[0]:.3f}")
        each = {n: statistics.median(r[1]) / n for n, r in results.items()}
        ratio = each[long] / each[short]
        mark("time for each token", ratio <= 1.4, f"{ratio:.2f} times that at {short} (at most 1.4)")
    if peak:
        mark("memory", peak <= 1.03 * plan, f"{peak / plan:.3f} of the plan (at most 1.03)")
    else:
        print("RESULT memory: open, nvidia-smi gave no number")


def mark(name, good, text):
    print(f"RESULT {name}: {'PASS' if good else 'MISSED'}, {text}")


if __name__ == "__main__":
    if len(sys.argv) != 7:
        sys.exit("pass FRUGL MODEL BACKEND BUDGET SHORT LONG")
    frugl, model, backend, budget = sys.argv[1:5]
    short, long = map(int, sys.argv[5:])
    write(frugl, model, short, long, budget, backend)
    START = time.time()  # Planning takes no time from the steps.
    measure_both(frugl, model, short, long, backend, budget)
else:
    import modal

    ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    app = modal.App("long-texts")
    volume = modal.Volume.from_name("long-texts", create_if_missing=True)
    image = (
        modal.Image.debian_slim(python_version="3.12")
        .apt_install("build-essential", "curl", "python3-venv")
        .run_commands(
            "curl -fsSL https://sh.rustup.rs | sh -s -- -y --profile minimal",
            "python3 -m venv /root/.frugl-cuda",
            "/root/.frugl-cuda/bin/python3 -m pip install nvidia-cublas-cu12",
        )
        # frugl keeps its downloads and compiled steps there.
        .env({"XDG_CACHE_HOME": "/models"})
        .add_local_dir(ROOT, "/src", ignore=["target", ".git"])
    )

    def folder():
        """The directory of the model on the volume."""
        found = subprocess.run(
            ["/models/frugl", "download", MODEL], capture_output=True, text=True, check=True
        )
        return found.stdout.split()[-1]

    @app.function(image=image, volumes={"/models": volume}, cpu=4, memory=16384, timeout=5400)
    def prepare():
        sh(
            "cp -r /src /build && cd /build && /root/.cargo/bin/cargo build --release"
            " && cp target/release/frugl /models/"
        )
        sh(f"/models/frugl download {MODEL}")
        write("/models/frugl", folder(), *SIZES, BUDGET, "cuda")
        volume.commit()

    @app.function(
        image=image, volumes={"/models": volume}, gpu="T4", cpu=4, memory=32768, timeout=4200
    )
    def measure():
        sh("nvidia-smi && nproc && free -g")
        measure_both("/models/frugl", folder(), *SIZES, "cuda", BUDGET)
