"""Compares the copies of Flint's experts on one T4: all on the GPU against all in host memory.

In a Kaggle notebook with the accelerator GPU T4 x2, of which it takes one, and
the internet on, from this commit of frugl in the folder frugl:

    !python3 -u frugl/bench/flint-loss/one_t4.py

It takes the first 4 layers of RecursiveSI/flint-v1.1-nvfp4 (2026-12-01), 1.7 GB, and runs in order:

    machine   a T4 and 12 GB of disk            1 minute
    build     frugl from this folder           15 minutes
    download  the files of 4 layers             5 minutes
    compare   3 steps, twice                    9 minutes

It ends itself after 30 minutes and with the first mark that it misses (MARKS.md has them too).

    python3 bench/flint-loss/one_t4.py --try DIR

runs every command without a GPU: the steps with the C backend, the plans for the GPU, and the same
marks. It needs 12 GB of memory and `frugl` on the PATH, and keeps the files in DIR.
"""

import json
import pathlib
import re
import shutil
import signal
import subprocess
import sys
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[2]
TRY = sys.argv[1:2] == ["--try"] and len(sys.argv) == 3
if sys.argv[1:] and not TRY:
    sys.exit(__doc__)
HOME = pathlib.Path(sys.argv[2] if TRY else "/tmp/flint-4").resolve()
FILES = "https://huggingface.co/RecursiveSI/flint-v1.1-nvfp4/resolve/cfe46781e18094d2cd010f043dafb67c280e6ff1/"
LAYERS, STEPS = 4, 3
# The loss before the first step with the C backend and how far a T4 may be from it. How far the two
# runs may be apart before the first step and in the 3 steps. A budget that leaves no expert on the GPU.
WANT, APART, FIRST, LATER, SMALL = 50.3058, 0.01, 0.001, 0.1, "1.2GiB"


def stop(why):
    sys.exit(f"STOPPED: {why}")


def sh(command, minutes):
    """Runs a command in HOME, prints what it prints and returns it."""
    print("$", command, flush=True)
    try:
        run = subprocess.run(["bash", "-ec", command], cwd=HOME, timeout=minutes * 60, text=True,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    except subprocess.TimeoutExpired as e:
        stop(f"it took over {minutes} minutes\n{(e.stdout or b'').decode()[-3000:]}")
    print(run.stdout, flush=True)
    if run.returncode:
        stop(f"exit code {run.returncode}")
    return run.stdout


def machine():
    name = sh("nvidia-smi -i 0 --query-gpu=name,memory.used --format=csv,noheader", 1)
    if "T4" not in name:
        stop("the marks are for a T4. Pick the accelerator GPU T4 x2")
    if shutil.disk_usage("/tmp").free < 12e9:
        stop("the run needs 12 GB of disk in /tmp")


def build():
    sh(f"""export RUSTUP_INIT_SKIP_PATH_CHECK=yes
curl -sSf --retry 3 https://sh.rustup.rs | sh -s -- -y -q --profile minimal
cd {ROOT} && CARGO_TARGET_DIR=/tmp/target ~/.cargo/bin/cargo build -q --release -p frugl-cli
install -m 755 /tmp/target/release/frugl /usr/local/bin/frugl""", 15)


def fetch(name):
    if not (HOME / name).exists():
        sh(f"curl -sSfL --retry 5 -o '{name}.part' '{FILES}{name}' && mv '{name}.part' '{name}'", 5)


def download():
    """The first layers as a model of their own, and the rows of examples/chat."""
    def inside(name):
        layer = re.match(r"model\.layers\.(\d+)\.", name)
        return not layer or int(layer[1]) < LAYERS

    with urllib.request.urlopen(FILES + "config.json", timeout=60) as f:
        config = json.load(f)
    with urllib.request.urlopen(FILES + "model.safetensors.index.json", timeout=60) as f:
        index = {k: v for k, v in json.load(f)["weight_map"].items() if inside(k)}
    config["num_hidden_layers"] = LAYERS
    config["layer_types"] = config["layer_types"][:LAYERS]
    config["no_rope_layer_indices"] = [i for i in config["no_rope_layer_indices"] if i < LAYERS]
    (HOME / "config.json").write_text(json.dumps(config))
    (HOME / "model.safetensors.index.json").write_text(json.dumps({"weight_map": index}))
    for name in ["tokenizer.json", "tokenizer_config.json", "chat_template.jinja", *sorted(set(index.values()))]:
        fetch(name)
    for name, rows in ("train", 100), ("val", 4):
        lines = (ROOT / f"examples/chat/{name}.jsonl").read_text().splitlines()[:rows]
        (HOME / f"{name}.jsonl").write_text("\n".join(lines) + "\n")
    sh("frugl new config.json -o flint.frugl --batch 1 --context 1024 --lora 8 --lora-targets q,k,v,o --weights q4 --chat", 1)


def losses(budget):
    """The loss before the first step and those of the steps."""
    plan = sh(f"frugl plan flint.frugl --backend cuda --budget {budget}", 2) if TRY else ""
    device = "c" if TRY else "cuda"
    given = "none" if TRY else budget
    out = sh(f"CUDA_VISIBLE_DEVICES=0 frugl train flint.frugl --tokenizer tokenizer.json --backend {device} "
             f"--budget {given} --steps {STEPS} --sample 0 --log {budget}.jsonl", 5)
    waits = re.search(r"in host memory: .* of .*expert_gate_w, expert_up_w, expert_down_w", plan + out)
    if bool(waits) != (budget == SMALL):
        stop(f"with --budget {budget} the experts are not where they should be")
    rows = [json.loads(line) for line in (HOME / f"{budget}.jsonl").read_text().splitlines()]
    return [rows[0]["val"]] + [r["loss"] for r in rows if r["step"] > 0]


def compare():
    on_gpu, waiting = losses("none"), losses(SMALL)
    print(f"on the GPU      {on_gpu}\nin host memory  {waiting}\nC backend       {WANT}")
    if abs(waiting[0] - on_gpu[0]) > FIRST:
        stop(f"the losses before the first step are over {FIRST} apart: a copy of the experts is wrong")
    if abs(on_gpu[0] - WANT) > APART:
        stop(f"the loss before the first step is not within {APART} of the C backend")
    if any(abs(a - b) > LATER for a, b in zip(on_gpu, waiting)):
        stop(f"a step is not within {LATER} of the one with all experts on the GPU")
    if TRY:
        sys.exit("every command works. Only a T4 tells whether its copies are right")
    print("GO: a T4 trains with the experts in host memory as with all of them on the GPU")


signal.signal(signal.SIGALRM, lambda *_: stop("30 minutes are over"))
signal.alarm(30 * 60)
HOME.mkdir(parents=True, exist_ok=True)
if not TRY:
    machine()
    build()
download()
compare()
