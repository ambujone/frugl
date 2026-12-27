"""Trains Spark-X2.6-4B (2026-12-17) on one T4 with a program of 99 lines.

In a Kaggle notebook with the accelerator GPU T4 x2, of which it takes one, and
the internet on:

    !git clone -q --depth 1 https://github.com/ambujone/frugl
    !python3 -u frugl/bench/new-designs/one_t4.py

It runs these parts in order and stops at the first mark of MARKS.md that it misses:

    machine   a T4 and 25 GB of disk                                   1 minute
    build     frugl from this folder                                  15 minutes
    download  the model, 8.2 GB, and 8,792 math problems              15 minutes
    compare   the loss on 1,024 tokens with that of the PyTorch code  15 minutes
    train     200 steps of 1,024 tokens, weights in 4 bits            65 minutes

It ends itself after 120 minutes. The LoRA and the logs go to /kaggle/working/new-model.

    python3 bench/new-designs/one_t4.py --try DIR --code

runs every command on a computer without a GPU, with a small random model in the new folder DIR. It
takes the C backend and the same files, checks the same loss, trains 8 steps and plans the big model
for the GPU. --code says yes to running the Python code of the model's authors on your computer, as of
the commit REVISION below. Read it first.
"""

import json
import math
import os
import pathlib
import re
import shutil
import signal
import struct
import subprocess
import sys
import threading
import time
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[2]
NEW = ROOT / "examples/new-model"
MODEL, REVISION = "daydreamwarrior/Spark-X2.6-4B", "66731df0e04a86eff699a5191839b5ebead2a6c5"
PROBLEMS = "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/"
TRY = sys.argv[1:2] == ["--try"] and sys.argv[3:] == ["--code"]
if sys.argv[1:] and not TRY:
    sys.exit(__doc__)
OUT = pathlib.Path(sys.argv[2] if TRY else "/kaggle/working/new-model").resolve()
HOME = OUT / "model" if TRY else pathlib.Path("/tmp/new-model")

# The marks. MARKS.md has them too.
APART, PEAK, LOWER, MINUTES = 0.02, 8.0, 0.10, 120
CONTEXT, STEPS, KEPT = 1024, 8 if TRY else 200, 2 if TRY else 20
# The sizes of the small model, as fields of config.json and as constants of the program.
SMALL = {"hidden_size": 32, "intermediate_size": 48, "num_hidden_layers": 4, "num_attention_heads": 4,
         "num_key_value_heads": 2, "head_dim": 16, "sliding_window": 3,
         "layer_types": '["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"]'}
SIZES = {"C = 2560": "C = 32", "L = 36": "L = 4", "H = 10240": "H = 48", "NH = 16": "NH = 4", "NKV = 4": "NKV = 2",
         "HD = 256": "HD = 16", "WINDOW = 512": "WINDOW = 3"}


def stop(why):
    sys.exit(f"STOPPED: {why}")


def gpu(what):
    out = subprocess.run(["nvidia-smi", "-i", "0", f"--query-gpu={what}", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, check=True, timeout=30)
    return out.stdout.strip()


def sh(*command, minutes, used=None):
    """Runs a command and returns what it prints. `used` gets the MiB in use on the GPU each second."""
    print("$", *command, flush=True)
    run = subprocess.Popen([str(c) for c in command], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                           start_new_session=True)
    late = threading.Timer(minutes * 60, lambda: os.killpg(run.pid, signal.SIGKILL))
    late.start()

    def watch():
        while run.poll() is None:
            used.append(int(gpu("memory.used")))
            time.sleep(1)

    if used is not None and not TRY:
        threading.Thread(target=watch, daemon=True).start()
    out = []
    try:
        for line in run.stdout:
            out.append(line)
            print(line, end="", flush=True)
        if run.wait():
            stop(f"`{command[0]} {command[1]}` ended with exit code {run.returncode} or took over {minutes} minutes")
    finally:
        late.cancel()
        if run.poll() is None:  # The time for everything is over.
            os.killpg(run.pid, signal.SIGKILL)
    return "".join(out)


def machine():
    if not shutil.which("nvidia-smi") or "T4" not in gpu("name"):
        stop("the marks are for a T4. Pick the accelerator GPU T4 x2")
    print("GPU", gpu("name,memory.total,memory.used"))
    if shutil.disk_usage("/tmp").free < 25e9:
        stop("the run needs 25 GB of disk in /tmp")


def install():
    os.environ["CARGO_TARGET_DIR"] = "/tmp/target"
    os.environ["PATH"] = f"/tmp/target/release:{os.path.expanduser('~/.cargo/bin')}:/usr/local/cuda/bin:" + os.environ["PATH"]
    os.environ["RUSTUP_INIT_SKIP_PATH_CHECK"] = "yes"  # The Rust of the machine can be too old.
    sh("bash", "-ec", f"""cd {ROOT}
curl -sSf --retry 3 https://sh.rustup.rs | sh -s -- -y -q --profile minimal
command -v nvcc || python3 -m pip install -q nvidia-cublas-cu12
python3 -m pip install -q transformers==5.27.1
cargo build -q --release -p frugl-cli
frugl train examples/tiny/tiny.frugl --backend cuda --steps 2 --sample 0""", minutes=15)


def fetch():
    """The model in HOME and the problems as chats next to it."""
    from huggingface_hub import snapshot_download

    if TRY:
        big = program("big", "val.bin", "every 50 on val batches 20", small=False)
        for weights, budget in (("bf16", "13GiB"), ("q4", "7GiB")):
            sh("frugl", "plan", big, "--backend", "cuda", "--weights", weights, "--budget", budget, minutes=5)
        fields = [f"{name}={value}" for name, value in SMALL.items()]
        code = OUT / "authors"
        snapshot_download(MODEL, revision=REVISION, local_dir=code, allow_patterns=["*.py", "config.json"])
        sh(sys.executable, NEW / "original.py", code, HOME, *fields, "--code", minutes=5)

    some = ["*.py", "token*", "*.jinja"] + ([] if TRY else ["config.json", "*.safetensors", "*.index.json"])
    snapshot_download(MODEL, revision=REVISION, local_dir=HOME, allow_patterns=some)
    for name, file in (("train", "train.jsonl"), ("val", "test.jsonl")):
        with urllib.request.urlopen(PROBLEMS + file, timeout=60) as f:
            rows = [json.loads(line) for line in f.read().decode().splitlines()]
        chats = [[{"role": "user", "content": r["question"]}, {"role": "assistant", "content": r["answer"]}] for r in rows]
        with open(HOME / f"{name}.jsonl", "w") as f:
            f.writelines(json.dumps({"messages": c}) + "\n" for c in chats)
        sh(sys.executable, NEW / "tokens.py", HOME, HOME / f"{name}.jsonl", HOME / f"{name}.bin", minutes=5)


def program(name, val, evals, small=TRY):
    """The example with 1,024 tokens, its token files and a loss on `val`."""
    changes = {"T = 2048": f"T = {CONTEXT}", "lr = 1e-3": "lr = 2e-4",
               'train = tokens("train.jsonl", B, T);': f'train = tokens("train.bin", B, T), val = tokens("{val}", B, T);',
               "steps     200;": f"steps     {STEPS};\n  eval      {evals};"}
    if small:
        changes |= SIZES | {"model.safetensors.index.json": "model.safetensors"}
    text = (NEW / "spark-x2.6-4b.frugl").read_text()
    for old, new in changes.items():
        if text.count(old) != 1:
            stop(f"spark-x2.6-4b.frugl has no single `{old}`")
        text = text.replace(old, new)
    path = HOME / f"{name}.frugl"
    path.write_text(text)
    return path


def train(path, weights, budget, steps, minutes):
    """Trains and returns the losses on the text kept back and the most MiB in use."""
    sh("frugl", "plan", path, "--backend", "cuda", "--weights", weights, "--budget", budget, minutes=5)
    where = ["--backend", "c"] if TRY else ["--backend", "cuda", "--budget", budget]
    log, used = OUT / f"{path.stem}.log", []
    sh("frugl", "train", path, *where, "--weights", weights, "--steps", steps, "--seed", 0, "--sample", 0,
       "--log", log, "--save", OUT / f"{path.stem}.safetensors", minutes=minutes, used=used)
    rows = [json.loads(line) for line in log.read_text().splitlines()]
    val = [r["val"] for r in rows if r["val"] is not None]
    if any(r["loss"] is None for r in rows[1:]) or len(val) < 2 or not all(map(math.isfinite, val)):
        stop(f"a loss in {log} is missing")
    print(f"RESULT {path.stem}: {steps} steps in {rows[-1]['seconds'] / 60:.1f} minutes with the first load", flush=True)
    return val, max(used, default=0)


REFERENCE = """
import json, struct, sys, torch, transformers
home, where = sys.argv[1:]
data = open(home + "/one.bin", "rb").read()[1024:]
ids = torch.tensor(struct.unpack(f"<{len(data) // 4}I", data), device=where).view(1, -1)
model = transformers.AutoModelForCausalLM.from_pretrained(
    home, trust_remote_code=True, dtype=torch.bfloat16, attn_implementation="eager").to(where)
with torch.no_grad():
    logits = model(ids[:, :-1], use_cache=False).logits[0].float()
print("LOSS", torch.nn.functional.cross_entropy(logits, ids[0, 1:]).item())
"""


def compare():
    """The loss of the loaded model on one window, which is all that one.bin has."""
    tokens = (HOME / "val.bin").read_bytes()
    head = struct.unpack("<256i", tokens[:1024])
    if head[:2] != (20240801, 7):
        stop("val.bin has no tokens of 32 bits")
    size = 4 * (CONTEXT + 1)
    (HOME / "one.bin").write_bytes(struct.pack("<256i", *head[:2], CONTEXT + 1, *head[3:]) + tokens[1024 : 1024 + size])
    out = sh(sys.executable, "-c", REFERENCE, HOME, "cpu" if TRY else "cuda:0", minutes=8)
    want = float(re.search(r"^LOSS (\S+)", out, re.M)[1])
    got = train(program("one", "one.bin", "every 1 on val batches 1"), "bf16", "13GiB", 1, 10)[0][0]
    print(f"RESULT loss on {CONTEXT} tokens: frugl {got:.4f}, PyTorch {want:.4f}. The mark is {APART} apart", flush=True)
    if not abs(got - want) <= APART:
        stop("the loaded model is not the original")


def main():
    signal.signal(signal.SIGALRM, lambda *_: stop(f"{MINUTES} minutes are over"))
    signal.alarm(MINUTES * 60)
    os.environ.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES="0")  # The second GPU stays unused.
    OUT.mkdir(parents=True, exist_ok=True)
    HOME.mkdir(parents=True, exist_ok=True)
    if not TRY:
        machine()
        install()
    fetch()
    compare()
    job = program("job", "val.bin", f"every {STEPS // 4} on val batches {KEPT}")
    val, most = train(job, "q4", "7GiB", STEPS, 65)
    print(f"RESULT loss on problems kept back: {[round(v, 4) for v in val]}")
    print(f"RESULT most memory in use on the GPU: {most / 1024:.2f} GiB, the mark is {PEAK}", flush=True)
    if most / 1024 > PEAK:
        stop("the training took more memory than its mark")
    if not TRY and val[-1] > (1 - LOWER) * val[0]:
        stop(f"the loss fell by less than {LOWER:.0%}")
    print("PASS" if not TRY else "PASS: every command runs")


if __name__ == "__main__":
    main()
