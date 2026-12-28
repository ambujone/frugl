"""Teaches CodeV-T1-32B-RL (2026-12-21), a dense model with 32.8 billion parameters, to talk
like a pirate on one T4 with 16 GB. MARKS.md has the marks.

In a Kaggle notebook with the accelerator GPU T4 x2, of which it takes one, and the internet
on, from the folder of this commit:

    !python3 -u bench/dense-32b/one_t4.py

It runs these parts in order and stops at the first mark that it misses:

    prepare   build frugl and plan the step                          25 minutes at most
    time      3 steps with weights of zero, each kernel timed        40 minutes at most
    download  65.5 GB that take 24 GB of disk, as frugl rounds       45 minutes at most
    learn     the loss before, 50 steps of 512 tokens, the loss after  70 minutes at most

The log and the LoRA go to /kaggle/working/dense-32b.

    python3 bench/dense-32b/one_t4.py --try DIR

runs the frugl commands on a computer without a GPU in the new folder DIR. It plans the big
model for the GPU, times a tiny one whose CUDA code is built as C and trains Qwen3-0.6B for 6
steps with the C backend. It prints the marks and does not stop at them. It needs `frugl` and
`cuda_times` in target/release:

    cargo build --release -p frugl-cli
    cargo build --release -p frugl-codegen-cuda --example cuda_times
"""

import json
import os
import pathlib
import random
import re
import shutil
import signal
import statistics
import subprocess
import sys
import threading
import time

ROOT = pathlib.Path(__file__).resolve().parents[2]
TRY = sys.argv[1:2] == ["--try"] and len(sys.argv) == 3
OUT = pathlib.Path(sys.argv[2] if TRY else "/kaggle/working/dense-32b").resolve()
HOME = OUT / "model" if TRY else pathlib.Path("/tmp/dense-32b")
TARGET = ROOT / "target" if TRY else pathlib.Path("/tmp/target")
FRUGL, TIMES = TARGET / "release/frugl", TARGET / "release/examples/cuda_times"
BIG = "revy1/CodeV-T1-32B-RL"

# The model, its commit and its loss on the held-out rows in llama.cpp, from reference.py.
if TRY:
    MODEL, REVISION, REFERENCE = "Qwen/Qwen3-0.6B", "c1899de289a04d12100db370d81485cdf75e47ca", 3.8681
else:
    MODEL, REVISION, REFERENCE = BIG, "413454558e8c06cce107e9713a2c23923f1643e3", 2.6701

# The marks. MARKS.md has them too.
PLAN_GIB, HOST_GIB, DISK_GB, STEP_SECONDS, AWAY = 14.5, 26.0, 26.0, 17.2, 0.25
PREPARE, TIME, DOWNLOAD, LEARN = 25 * 60, 40 * 60, 45 * 60, 70 * 60
BUDGET_GIB, CONTEXT = 13.5, 512
STEPS, WARM = (6, 2) if TRY else (50, 2)
TRAIN_ROWS, VAL_ROWS = 64, 2
TINY = {"architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3", "vocab_size": 2048, "hidden_size": 256,
        "intermediate_size": 1280, "num_hidden_layers": 8, "num_attention_heads": 8, "num_key_value_heads": 1,
        "head_dim": 32, "rms_norm_eps": 1e-06, "rope_theta": 1000000, "tie_word_embeddings": False,
        "hidden_act": "silu", "max_position_embeddings": 512}


def stop(why):
    sys.exit(f"STOPPED: {why}")


def result(name, value, most, unit):
    """Prints a number next to its mark and stops if it is over."""
    good = value <= most
    print(f"RESULT {name}: {value:.2f} {unit}, the mark is {most:g} {unit}: {'PASS' if good else 'MISSED'}", flush=True)
    if not good and not TRY:
        stop(f"{name} missed its mark")


def group_gib(group):
    """The memory that the processes of a group hold, in GiB."""
    pages = 0
    for stat in pathlib.Path("/proc").glob("[0-9]*/stat"):
        try:
            if int(stat.read_text().rsplit(")", 1)[1].split()[2]) == group:
                pages += int((stat.parent / "statm").read_text().split()[1])
        except (OSError, IndexError):
            pass  # The process ended.
    return pages * os.sysconf("SC_PAGE_SIZE") / 2**30


def free_gib():
    return int(re.search(r"MemAvailable: +(\d+)", pathlib.Path("/proc/meminfo").read_text())[1]) / 2**20


def sh(*command, until, watch=None):
    """Runs a command until `until` at the latest and returns what it printed. `watch` gets its process group each
    second and returns why the command has to end, if it has to."""
    print("$", *command, flush=True)
    run = subprocess.Popen([str(c) for c in command], cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           text=True, start_new_session=True)
    why, lines = [], []

    def guard():
        while run.poll() is None:
            try:
                reason = watch(run.pid) if watch else None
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
            lines.append(line)
        if run.wait():
            stop(why[0] if why else f"`{command[0]}` ended with exit code {run.returncode}")
    finally:
        if run.poll() is None:
            os.killpg(run.pid, signal.SIGKILL)
    return "".join(lines)


def chats(name, rows):
    """Long conversations made of the short ones of examples/chat. Each has more tokens than a step reads."""
    lines = (ROOT / f"examples/chat/{name}.jsonl").read_text().splitlines()
    short = [json.loads(line)["messages"] for line in lines]
    draw = random.Random(0)
    made = []
    for row in range(rows):
        # The held-out rows share no conversation.
        some = short[row::rows] if name == "val" else draw.sample(short, 24)
        made.append({"messages": [message for chat in some for message in chat]})
    return made


def prepare():
    until = time.time() + PREPARE
    if not TRY:
        if not shutil.which("nvidia-smi") or "T4" not in subprocess.check_output(["nvidia-smi", "-L"], text=True):
            stop("the marks are for a T4. Pick the accelerator GPU T4 x2")
        if shutil.disk_usage("/tmp").free < 32e9:
            stop("the run needs 32 GB of disk in /tmp")
        os.environ["CARGO_TARGET_DIR"] = str(TARGET)
        os.environ["RUSTUP_INIT_SKIP_PATH_CHECK"] = "yes"  # The Rust of the machine can be too old.
        os.environ["PATH"] = f"{os.path.expanduser('~/.cargo/bin')}:/usr/local/cuda/bin:" + os.environ["PATH"]
        sh("bash", "-ec", """nvidia-smi; nproc; free -g; df -h /tmp
curl -sSf --retry 3 https://sh.rustup.rs | sh -s -- -y -q --profile minimal
command -v nvcc || python3 -m pip install -q nvidia-cublas-cu12
cargo build -q --release -p frugl-cli
cargo build -q --release -p frugl-codegen-cuda --example cuda_times""", until=until)
    big = program(BIG, "big", 50, until)
    text = sh(FRUGL, "plan", big, "--backend", "cuda", "--budget", f"{BUDGET_GIB}GiB", until=until)
    plan = re.search(r"on a CUDA GPU ([\d.]+) GiB in all", text)
    if not plan:
        stop("frugl plan does not say what the GPU holds")
    result("plan of the GPU memory", float(plan[1]), PLAN_GIB, "GiB")
    return big


def program(model, name, steps, until, context=CONTEXT):
    """Writes the program of a run and returns its path."""
    path = HOME / f"{name}.frugl"
    sh(FRUGL, "new", model, "--chat", "--lora", 16, "--weights", "q4", "--batch", 1, "--context", context, "-o", path,
       until=until)
    text = path.read_text()
    for old, new in [(r"steps +\d+;", f"steps     {steps};"),
                     (r"eval +every \d+ on val batches \d+;", f"eval      every {steps} on val batches {VAL_ROWS};")]:
        text, n = re.subn(old, new, text)
        if n != 1:
            stop(f"{path} has {n} times `{old}`")
    path.write_text(text)
    return path


def time_step(big):
    """Times the kernels of the step before the long download. The step reads weights of zero."""
    if not TRY and not shutil.which("nvcc"):
        print("no nvcc here, so the training times the step", flush=True)  # frugl train needs only cuBLAS.
        return
    how = ["--budget", int(BUDGET_GIB * 1024), "--steps", 3]
    if TRY:  # A tiny model whose weights wait in host memory too.
        config = HOME / "tiny.json"
        config.write_text(json.dumps(TINY))
        big, how = program(config, "tiny", STEPS, time.time() + 60, 64), ["--budget", 9, "--steps", 1, "--emulate"]
    text = sh(TIMES, big, "--weights", "q4", "--top", 40, *how, until=time.time() + TIME)
    result("step with weights of zero", float(re.search(r"([\d.]+) ms a step", text)[1]) / 1000, STEP_SECONDS, "s")


def size_gb(folder):
    """What the files of a folder take on the disk."""
    blocks = 0
    for file in folder.rglob("*"):
        try:
            blocks += file.lstat().st_blocks
        except OSError:
            pass  # frugl deleted it.
    return blocks * 512 / 1e9


def download():
    most = [0.0]

    def watch(_):
        most[0] = max(most[0], size_gb(HOME / "cache"))
        return f"the download takes {most[0]:.1f} GB of disk" if most[0] > DISK_GB and not TRY else None

    text = sh(FRUGL, "download", MODEL, "--weights", "q4", until=time.time() + DOWNLOAD, watch=watch)
    folder = pathlib.Path(text.split("\n")[-2])
    result("disk", most[0], DISK_GB, "GB")
    if (folder / ".commit").read_text().strip() != REVISION:
        stop(f"{MODEL} has a new commit and its loss in llama.cpp is of {REVISION}")
    return folder


def learn(folder):
    until = time.time() + LEARN
    path, log = program(folder / "config.json", "pirate", STEPS, until), OUT / "log.jsonl"
    # The program reads its files from its own folder.
    path = pathlib.Path(shutil.move(path, folder / "pirate.frugl"))
    for name, rows in ("train", TRAIN_ROWS), ("val", VAL_ROWS):
        (folder / f"{name}.jsonl").write_text("".join(json.dumps(chat) + "\n" for chat in chats(name, rows)))
    log.write_text("")
    started, host, gpu = free_gib(), [0.0], [0]

    def rows():
        return [json.loads(row) for row in log.read_text().split("\n")[:-1]]

    def paces(rows):
        """The seconds of each step after the first ones. The last has an evaluation in it."""
        ends = [row["seconds"] for row in rows]
        return [b - a for a, b in zip(ends, ends[1:STEPS])][WARM:]

    def away(rows):
        return abs(rows[0]["val"] - REFERENCE) if rows else 0.0

    def watch(group):
        # Memory that is pinned for the GPU may count for no process, so what the computer lost counts too.
        host[0] = max(host[0], group_gib(group), started - free_gib())
        if TRY:
            return None
        ask = ["nvidia-smi", "-i", "0", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]
        gpu[0] = max(gpu[0], int(subprocess.run(ask, capture_output=True, text=True, check=True, timeout=30).stdout))
        if host[0] > HOST_GIB:
            return f"frugl takes {host[0]:.1f} GiB of host memory, the mark is {HOST_GIB}"
        done = rows()
        if away(done) > AWAY:
            return f"the loss before training is {done[0]['val']}, llama.cpp has {REFERENCE}"
        times = paces(done)
        if len(times) >= 10 and statistics.median(times) > STEP_SECONDS:
            return f"a step takes {statistics.median(times):.1f} s, the mark is {STEP_SECONDS}"

    where = ["--backend", "c"] if TRY else ["--backend", "cuda", "--budget", f"{BUDGET_GIB}GiB"]
    sh(FRUGL, "train", path, *where, "--tokenizer", folder / "tokenizer.json", "--sample", 0, "--seed", 0, "--log", log,
       "--save", OUT / "pirate.safetensors", until=until, watch=watch)
    done = rows()
    if len(done) != STEPS + 1:
        stop(f"the log has {len(done) - 1} of {STEPS} steps")
    vals = [row["val"] for row in done if row["val"] is not None]
    print(f"RESULT most memory in use on the GPU: {gpu[0]} MiB")
    result("host memory", host[0], HOST_GIB, "GiB")
    result("median step", statistics.median(paces(done)), STEP_SECONDS, "s")
    result(f"loss {vals[0]:.4f} against {REFERENCE} in llama.cpp", away(done), AWAY, "apart")
    print(f"RESULT held-out loss: {vals[0]:.4f} before and {vals[-1]:.4f} after {STEPS} steps")
    if len(vals) != 2 or vals[1] >= vals[0]:
        stop("the held-out loss did not go down")


def main():
    if sys.argv[1:] and not TRY:
        sys.exit(__doc__)
    signal.signal(signal.SIGALRM, lambda *_: stop("the time for everything is over"))
    signal.alarm(3 * 3600)
    os.environ.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES="0")  # The second GPU stays unused.
    OUT.mkdir(parents=True, exist_ok=True)
    HOME.mkdir(parents=True, exist_ok=True)
    os.environ["XDG_CACHE_HOME"] = str(HOME / "cache")  # frugl keeps its downloads there.
    big = prepare()
    time_step(big)
    learn(download())
    print("DONE: the commands run" if TRY else "PASS")


if __name__ == "__main__":
    main()
