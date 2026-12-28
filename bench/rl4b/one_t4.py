"""Tries to teach NavCoder-4B (2026-12-07) number puzzles from a score alone on one T4.

The check passed on 2026-12-28 and the learning did not, see MARKS.md.

In a Kaggle notebook with the accelerator GPU T4 x2, of which it takes one, and
the internet on, from the folder of this commit:

    !python3 -u bench/rl4b/one_t4.py

It runs these parts in order and stops at the first mark of MARKS.md that it misses:

    prepare   build frugl and download the model, 8 GB            30 minutes at most
    check     3 timed steps of 32 replies of up to 256 tokens     25 minutes at most
    learn     the same number of steps with the scores and with
              shuffled scores, one after the other                 4 hours at most

A step of over 90 s ends the run. The logs, the replies and the LoRAs go to
/kaggle/working/rl4b.

    python3 bench/rl4b/one_t4.py --try DIR

runs every command on a computer without a GPU in the new folder DIR, with a
small random model that the C backend trains, and plans the big one for the GPU.
It needs `frugl` and `cuda_times` in target/release:

    cargo build --release -p frugl-cli
    cargo build --release -p frugl-codegen-cuda --example cuda_times
"""

import json
import math
import os
import pathlib
import random
import re
import shutil
import signal
import statistics
import struct
import subprocess
import sys
import threading
import time

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TRY = sys.argv[1:2] == ["--try"] and len(sys.argv) == 3
if sys.argv[1:] and not TRY:
    sys.exit(__doc__)
OUT = pathlib.Path(sys.argv[2] if TRY else "/kaggle/working/rl4b").resolve()
HOME = OUT / "model" if TRY else pathlib.Path("/tmp/rl4b")
MODEL, REVISION = "Navaneeth123456789/NavCoder-4B", "4eb45b712aa485770f1e85f95aeb12b5f6f72692"
TARGET = ROOT / "target" if TRY else pathlib.Path("/tmp/target")
FRUGL, TIMES = TARGET / "release/frugl", TARGET / "release/examples/cuda_times"

# The marks. MARKS.md has them too.
STEP_SECONDS, PEAK_GIB, BETTER = 90, 14.0, 0.10
RIGHT = (0.03, 0.80)  # Of the untrained model. Outside it nothing can be learned or shown.
PREPARE, CHECK, LEARN = 30 * 60, 25 * 60, 4 * 3600
BUDGET, CONTEXT, REPLY = "13.4GiB", 512, 256
SHORT = (192, 16) if TRY else (CONTEXT, REPLY)  # What the runs take.
VAL, MOST_STEPS = (2, 4) if TRY else (40, 100)
SMALL = {"hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 2, "num_attention_heads": 2,
         "num_key_value_heads": 1, "head_dim": 16}


def stop(why):
    sys.exit(f"STOPPED: {why}")


def used():
    """The MiB in use on the GPU."""
    ask = ["nvidia-smi", "-i", "0", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]
    return int(subprocess.run(ask, capture_output=True, text=True, check=True, timeout=30).stdout)


def sh(*command, until, each=None, watch=None):
    """Runs a command, at the latest until `until`. `each` gets each line. `watch` runs each second and returns why
    the command has to end, if it has to."""
    print("$", *command, flush=True)
    run = subprocess.Popen([str(c) for c in command], cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           text=True, start_new_session=True)
    why = []

    def guard():
        while run.poll() is None:
            try:
                reason = watch() if watch else None
            except Exception as e:  # A mark that nobody reads is missed.
                reason = f"cannot check the marks: {e}"
            if time.time() > until:
                reason = "the time of this part is over"
            if reason:
                why.append(reason)
                os.killpg(run.pid, signal.SIGKILL)
                return
            time.sleep(1)

    threading.Thread(target=guard, daemon=True).start()
    try:
        for line in run.stdout:
            print(line, end="", flush=True)
            if each:
                each(line)
        if run.wait():
            stop(why[0] if why else f"`{command[0]}` ended with exit code {run.returncode}")
    finally:
        if run.poll() is None:
            os.killpg(run.pid, signal.SIGKILL)


def prepare():
    until = time.time() + PREPARE
    if not TRY:
        if not shutil.which("nvidia-smi") or "T4" not in subprocess.check_output(["nvidia-smi", "-L"], text=True):
            stop("the marks are for a T4. Pick the accelerator GPU T4 x2")
        if shutil.disk_usage("/tmp").free < 25e9:
            stop("the run needs 25 GB of disk in /tmp")
        os.environ["CARGO_TARGET_DIR"] = str(TARGET)
        os.environ["RUSTUP_INIT_SKIP_PATH_CHECK"] = "yes"  # The Rust of the machine can be too old.
        os.environ["PATH"] = f"{os.path.expanduser('~/.cargo/bin')}:/usr/local/cuda/bin:" + os.environ["PATH"]
        sh("bash", "-ec", """curl -sSf --retry 3 https://sh.rustup.rs | sh -s -- -y -q --profile minimal
command -v nvcc || python3 -m pip install -q nvidia-cublas-cu12
cargo build -q --release -p frugl-cli
cargo build -q --release -p frugl-codegen-cuda --example cuda_times""", until=until)
    files = ["config.json", "token*", "*.jinja"] + ([] if TRY else ["*.safetensors", "*.index.json"])
    get = "import sys, huggingface_hub as h; h.snapshot_download(sys.argv[1], revision=sys.argv[2], " \
          "local_dir=sys.argv[3], allow_patterns=sys.argv[4:])"
    sh(sys.executable, "-c", get, MODEL, REVISION, HOME, *files, until=until)
    if TRY:
        # The plan of the big model, then a small random one in its place.
        sh(FRUGL, "plan", program("big", 3, 40, size=(CONTEXT, REPLY)), "--backend", "cuda", "--budget",
           BUDGET, until=until)
        small()
    puzzles()


def small():
    """Makes the model in HOME small and random."""
    config = json.loads((HOME / "config.json").read_text()) | SMALL
    config.pop("layer_types", None)
    (HOME / "config.json").write_text(json.dumps(config))
    c, h, layers = (SMALL[k] for k in ("hidden_size", "intermediate_size", "num_hidden_layers"))
    q, kv = SMALL["num_attention_heads"] * 16, SMALL["num_key_value_heads"] * 16
    shapes = {"model.embed_tokens.weight": [config["vocab_size"], c], "model.norm.weight": [c]}
    for i in range(layers):
        at = f"model.layers.{i}."
        for name, shape in {"self_attn.q_proj": [q, c], "self_attn.k_proj": [kv, c], "self_attn.v_proj": [kv, c],
                            "self_attn.o_proj": [c, q], "self_attn.q_norm": [16], "self_attn.k_norm": [16],
                            "mlp.gate_proj": [h, c], "mlp.up_proj": [h, c], "mlp.down_proj": [c, h],
                            "input_layernorm": [c], "post_attention_layernorm": [c]}.items():
            shapes[f"{at}{name}.weight"] = shape
    header, data, rng = {}, bytearray(), random.Random(0)
    for name, shape in shapes.items():
        n = math.prod(shape)
        values = [1.0] * n if len(shape) == 1 else [rng.gauss(0, 0.02) for _ in range(n)]
        header[name] = {"dtype": "F32", "shape": shape, "data_offsets": [len(data), len(data) + 4 * n]}
        data += struct.pack(f"<{n}f", *values)
    text = json.dumps(header).encode()
    (HOME / "model.safetensors").write_bytes(struct.pack("<Q", len(text)) + text + data)


def puzzles():
    """Writes puzzles with four numbers. None of val.jsonl has the numbers of one in train.jsonl."""
    rng, seen = random.Random(0), set()
    for name, count in (("train", 2000), ("val", VAL)):
        lines = []
        while len(lines) < count:
            numbers = [rng.randint(2, 25) for _ in range(4)]
            if tuple(sorted(numbers)) in seen:
                continue
            total = numbers[0]
            for n, op in zip(numbers[1:], rng.choices("+-*", k=3)):
                total = {"+": total + n, "-": total - n, "*": total * n}[op]
            if not 10 <= total <= 200:
                continue
            seen.add(tuple(sorted(numbers)))
            rng.shuffle(numbers)
            a, b, c, d = numbers
            ask = (f"Use {a}, {b}, {c} and {d} once each with + - * / and brackets to make {total}. "
                   "Think briefly. End with one line like\nAnswer: (1 + 2) * 3 - 4")
            lines.append(json.dumps({"prompt": ask, "numbers": numbers, "target": total}))
        (HOME / f"{name}.jsonl").write_text("\n".join(lines) + "\n")


def program(name, steps, val, more="", size=SHORT):
    """Writes the program of a run and returns its path. `size` is the context and the most tokens of a reply."""
    path = HOME / f"{name}.frugl"
    sh(FRUGL, "new", HOME / "config.json", "--lora", 16, "--weights", "q4", "--grpo", "--batch", 8, "--context", size[0],
       "-o", path, until=time.time() + 60)
    text = path.read_text()
    command = f"python3 -I {HERE}/reward.py --log {OUT}/{name}.replies.jsonl{more}"
    for old, new in [(r'reward +"[^"]*";', f'reward    "{command}";'), (r"tokens T / 2,", f"tokens {size[1]},"),
                     (r"steps +\d+;", f"steps     {steps};"),
                     (r"eval +every \d+ on val batches \d+;", f"eval      every {steps} on val batches {val};")]:
        text, n = re.subn(old, lambda _: new, text)
        if n != 1:
            stop(f"{path} has {n} times `{old}`")
    path.write_text(text)
    return path


def train(name, steps, val, until, more=""):
    """Trains and returns the scores on new puzzles before and after, the seconds of the slowest step, the tokens of a
    reply and the most memory in use. The last step has an evaluation in it, so nothing times it."""
    path, log = program(name, steps, val, more), OUT / f"{name}.log.jsonl"
    log.write_text("")
    where = ["--backend", "c"] if TRY else ["--backend", "cuda", "--budget", BUDGET]
    vals, lengths, peak, seen = [], [], [0], [0, 0.0]  # `seen` has the rows of the log and when the last one came.

    def each(line):
        if m := re.search(r"val reward (-?[\d.]+)", line):
            vals.append(float(m[1]))
        if m := re.search(r"groups tied, ([\d.]+) tokens", line):
            lengths.append(float(m[1]))

    def times():
        ends = [json.loads(row)["seconds"] for row in log.read_text().split("\n")[:-1]]  # From step 0 on.
        return len(ends), [b - a for a, b in zip(ends, ends[1:steps])]

    def watch():
        if not TRY:
            peak.append(used() / 1024)
            if peak[-1] > PEAK_GIB:
                return f"{name} takes {peak[-1]:.2f} GiB, the mark is {PEAK_GIB}"
        rows, paces = times()
        if rows != seen[0]:
            seen[:] = rows, time.time()
        now = time.time() - seen[1] if 0 < rows < steps else 0
        slow = max([now, *paces])
        return f"a step of {name} takes {slow:.0f} s, the mark is {STEP_SECONDS}" if slow > STEP_SECONDS else None

    sh(FRUGL, "train", path, *where, "--tokenizer", HOME / "tokenizer.json", "--sample", 0, "--seed", 0, "--log", log,
       "--save", OUT / f"{name}.safetensors", until=until, each=each, watch=watch)
    rows, paces = times()
    if len(vals) != 2 or rows != steps + 1:
        stop(f"{name} has {len(vals)} evaluations and {rows - 1} of {steps} steps")
    if max(paces) > STEP_SECONDS:
        stop(f"a step of {name} took {max(paces):.0f} s, the mark is {STEP_SECONDS}")
    return vals, max(paces), statistics.mean(lengths), max(peak)


def check():
    """Three timed steps and one with an evaluation, and where the time of a training batch goes."""
    until = time.time() + CHECK
    vals, pace, length, most = train("check", 4, 1 if TRY else 4, until)
    print(f"RESULT check: {pace:.1f} s a step at {length:.0f} tokens a reply, {most:.2f} GiB, "
          f"{vals[0]:.0%} of the untrained replies are right", flush=True)
    lora = HOME / "lora.frugl"
    sh(FRUGL, "new", HOME / "config.json", "--lora", 16, "--weights", "q4", "--batch", 8, "--context",
       64 if TRY else 320, "-o", lora, until=until)
    how = ["--emulate", "--steps", 1] if TRY else ["--budget", 13721, "--steps", 2]
    sh(TIMES, lora, "--weights", "q4", "--top", 25, *how, until=until)
    if not TRY and not RIGHT[0] <= vals[0] <= RIGHT[1]:
        stop(f"the untrained model gets {vals[0]:.0%} right, the marks are {RIGHT[0]:.0%} to {RIGHT[1]:.0%}")
    return pace


def main():
    signal.signal(signal.SIGALRM, lambda *_: stop("the time for everything is over"))
    signal.alarm(PREPARE + CHECK + LEARN)
    os.environ.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES="0")  # The second GPU stays unused.
    OUT.mkdir(parents=True, exist_ok=True)
    HOME.mkdir(parents=True, exist_ok=True)
    prepare()
    pace = check()
    until = time.time() + LEARN
    # Two runs of the same length with 20 minutes each for the start and the evaluations.
    steps = 4 if TRY else min(MOST_STEPS, int((LEARN / 2 - 1200) / pace))
    print(f"RESULT each run takes {steps} steps", flush=True)
    before, after = train("score", steps, VAL, until)[0]
    chance = train("shuffled", steps, VAL, until, " --shuffle")[0][1]
    print(f"RESULT new puzzles right: {before:.1%} untrained, {after:.1%} trained, {chance:.1%} with shuffled scores")
    # In replies, since the scores are printed with 4 digits.
    if not TRY and round((after - max(before, chance)) * 8 * VAL) < round(BETTER * 8 * VAL):
        stop(f"the trained model is not {BETTER:.0%} of all replies better than both")
    print("PASS" if not TRY else "PASS: every command runs")


if __name__ == "__main__":
    main()
