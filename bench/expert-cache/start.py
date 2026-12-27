"""The T4 marks of START.md: how long Qwen4-35B-A3B takes from the command to its
first token, with main and with this checkout, and if both write the same text.

On Modal, from the root of the repository:

    pip install modal && modal setup
    modal run bench/expert-cache/start.py::prepare
    modal run --detach bench/expert-cache/start.py::measure

`prepare` has no GPU. It builds main and this checkout, tries the whole
measurement on the CPU with a tiny model and downloads Qwen/Qwen4-35B-A3B-FP8
(created 2026-12-03), 60 GB, to a volume. `measure` has the T4 for at most 45
minutes, prints the marks and writes them to `start.log` on the volume.
`modal volume delete frugl-start` then deletes everything.

The part that measures needs only Python's standard library. On any computer:

    python3 bench/expert-cache/start.py MAIN NEW MODEL FOLDER [OPTIONS OF SERVE]

MAIN and NEW are two frugl programs, MODEL is the folder of a model and FOLDER
gets a cache for each program, 20 GB for a model of 35B.
"""

import json
import os
import signal
import subprocess
import sys
import threading
import time
import urllib.request

MODEL = "Qwen/Qwen4-35B-A3B-FP8"
# Created 2024-10-31. It only shows that every command runs.
TINY = "HuggingFaceTB/SmolLM2-135M-Instruct"
# main before frugl kept rounded weights.
BASE = "ee75d9cd960e592425bb9e76f021221d1e38d3d6"
OPTIONS = ["--weights", "q4", "--context", "1024", "--backend", "cuda", "--budget", "13GiB"]
PROMPTS = [
    "An invoice of 1,240 euros has 2% off within 10 days. What do I pay on day 7?",
    "Write a Python function that merges two sorted lists.",
    "Answer this ticket in two sentences: the export button does nothing.",
    "A train leaves at 9:40 and arrives at 13:05. It covers 287 km. How fast is it?",
]
PORT = 8123
# `measure` counts from its own start, so that the copy of the model is in it.
START = float(os.environ.get("START", time.time()))
# Seconds after which the starts end, so that the table still prints.
LAST = 42 * 60


class Late(BaseException):
    """No time is left. No `except` for a failed request takes it."""


def late(*_):
    raise Late


def say(text):
    print(f"[{time.time() - START:5.0f} s] {text}", flush=True)


def files(folder):
    paths = [os.path.join(at, f) for at, _, names in os.walk(folder) for f in names]
    return [p for p in paths if os.path.isfile(p)]


def forget(folders):
    """Takes the files out of the memory of the system, as after a restart. False
    if the first read of 1 GiB of the largest is about as fast as the second,
    which means that they stayed in memory."""
    paths = [p for folder in folders for p in files(folder)]
    for path in paths:
        with open(path, "rb") as f:
            os.fsync(f.fileno())
            os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    speeds = []
    with open(max(paths, key=os.path.getsize), "rb") as f:
        for _ in range(2):
            t, n = time.time(), f.seek(0)
            while n < 1 << 30 and (part := f.read(1 << 24)):
                n += len(part)
            speeds.append(n / (time.time() - t) / 1e9)
        os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    disk, held = speeds
    say(f"the disk gives {disk:.2f} GB/s and the memory {held:.2f} GB/s")
    return disk < 0.7 * held


class GpuMemory(threading.Thread):
    """The most memory in use on the GPU since the last `reset`, in MiB."""

    def __init__(self):
        super().__init__(daemon=True)
        self.most = 0

    def run(self):
        ask = ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]
        while True:
            try:
                out = subprocess.run(ask, capture_output=True, text=True, check=False).stdout.split()
            except OSError:
                return
            if out and out[0].isdigit():
                self.most = max(self.most, int(out[0]))
            time.sleep(0.5)


def ask(prompt, new):
    """The time of the first token and the text."""
    body = {
        "model": "any",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": new,
        "temperature": 0,
        "stream": True,
    }
    request = urllib.request.Request(
        f"http://127.0.0.1:{PORT}/v1/chat/completions",
        json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    first, text = None, ""
    with urllib.request.urlopen(request, timeout=600) as reply:
        for line in reply:
            if not line.startswith(b"data: {"):
                continue
            for choice in json.loads(line[6:]).get("choices", []):
                delta = choice["delta"]
                piece = delta.get("reasoning_content") or delta.get("content")
                if piece:
                    first = first or time.time()
                    text += piece
    return first or time.time(), text


def bytes_read(pid):
    """The bytes that the process has read from files, from memory or not."""
    try:
        with open(f"/proc/{pid}/io") as f:
            return int(f.readline().split()[1])
    except OSError:
        say("this system does not count what a process reads")
        return 0


def start(name, program, cache, model, options, memory):
    """Starts `program` with files that are not in memory and stops it again."""
    cold = forget([model, cache])
    memory.most = 0
    env = {**os.environ, "XDG_CACHE_HOME": cache}
    log = os.path.join(cache, f"{name.replace(' ', '-')}.log")
    began = time.time()
    with open(log, "w") as out:
        command = [program, "serve", model, "--port", str(PORT), *options]
        run = subprocess.Popen(command, env=env, stdout=out, stderr=subprocess.STDOUT)
    try:
        while True:
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{PORT}/v1/models", timeout=5).read()
                break
            except OSError:
                if run.poll() is not None:
                    with open(log, errors="replace") as f:
                        sys.exit(f"{name} did not start:\n{f.read()[-6000:]}")
                time.sleep(0.2)
        up = time.time() - began
        first, text = ask(PROMPTS[0], 64)
        first -= began
        read = bytes_read(run.pid) / 1e9
        texts = [text] + [ask(p, 64)[1] for p in PROMPTS[1:]]
    finally:
        run.terminate()
        run.wait()
    with open(log, errors="replace") as f:
        for line in f:
            if "rounded weights" in line:
                say(f"{name} says: {line.strip()}")
    say(f"{name}: up after {up:.1f} s, first token after {first:.1f} s, read {read:.2f} GB")
    say(f"{name} writes: {texts[0][:70]!r}")
    return {"first": first, "read": read, "gpu": memory.most, "texts": texts, "cold": cold}


def measure_all(main, new, model, folder, options):
    memory = GpuMemory()
    memory.start()
    caches = [os.path.join(folder, c) for c in ("cache-main", "cache-new")]
    for cache in caches:
        os.makedirs(cache, exist_ok=True)
        if any(f.endswith(".bin") for f in files(cache)):
            sys.exit(f"{cache} has kept weights. Take an empty folder")
    got = {}
    signal.signal(signal.SIGALRM, late)
    signal.alarm(max(1, int(START + LAST - time.time())))
    try:
        for name, program, cache in [
            ("main", main, caches[0]),
            ("first start", new, caches[1]),
            ("second start", new, caches[1]),
        ]:
            got[name] = start(name, program, cache, model, options, memory)
    except Late:
        say("no time is left")
    signal.alarm(0)
    print("\n| Start | First token, s | Read, GB | Peak on the GPU, MiB |\n|---|---|---|---|")
    for name, g in got.items():
        print(f"| {name} | {g['first']:.1f} | {g['read']:.2f} | {g['gpu']} |")
    if len(got) < 3:
        print("RESULT: not all starts ran in time, so there is no result")
        return
    m, a, b = got.values()
    if not all(g["cold"] for g in got.values()):
        print("The files stayed in memory, so the times say nothing about a start after a restart")
    marks = [
        ("second start in at most 90 s, from the disk", b["cold"] and b["first"] <= 90),
        ("second start reads less than main", b["read"] < 0.7 * m["read"]),
        ("first start at most 1.05 times main", a["first"] <= 1.05 * m["first"]),
        ("same replies", m["texts"] == a["texts"] == b["texts"]),
        ("GPU peak at most main and 32 MiB", max(a["gpu"], b["gpu"]) <= m["gpu"] + 32),
    ]
    for mark, ok in marks:
        print(f"{'PASS' if ok else 'MISSED'}: {mark}")
    print(f"RESULT {'PASS' if all(ok for _, ok in marks) else 'MISSED'}", flush=True)


def sh(command):
    say(f"$ {command}")
    subprocess.run(["bash", "-o", "pipefail", "-ec", command], check=True)


if __name__ == "__main__":
    if len(sys.argv) < 5:
        sys.exit("pass two frugl programs, the folder of a model and a folder for the caches")
    main, new, model, folder, *options = sys.argv[1:]
    measure_all(main, new, model, folder, options or OPTIONS)
else:
    import modal

    HERE = os.path.dirname(os.path.abspath(__file__))
    ROOT = os.path.dirname(os.path.dirname(HERE))
    app = modal.App("frugl-start")
    volume = modal.Volume.from_name("frugl-start", create_if_missing=True)
    image = (
        modal.Image.debian_slim(python_version="3.12")
        .apt_install("build-essential", "curl", "git", "libopenblas-dev")
        .run_commands(
            "curl -fsSL https://sh.rustup.rs | sh -s -- -y --profile minimal",
            "python3 -m venv /root/.frugl-cuda",
            "/root/.frugl-cuda/bin/python3 -m pip install nvidia-cuda-nvrtc-cu12 nvidia-cublas-cu12",
        )
    )
    # Only what builds frugl.
    for part in ("crates", "docs", "examples", "bench/expert-cache"):
        image = image.add_local_dir(f"{ROOT}/{part}", f"/src/{part}")
    for part in ("Cargo.toml", "Cargo.lock"):
        image = image.add_local_file(f"{ROOT}/{part}", f"/src/{part}")
    # Where `frugl download` puts a model below XDG_CACHE_HOME.
    AT = "/models/frugl/hf"
    MAIN, NEW, SCRIPT = "/models/frugl-main", "/models/frugl-new", "/models/start.py"

    @app.function(image=image, volumes={"/models": volume}, cpu=8, memory=16384, timeout=7200)
    def prepare():
        cargo = "/root/.cargo/bin/cargo build --release -p frugl-cli"
        sh(
            "git clone -q https://github.com/ambujone/frugl /main && cd /main"
            f" && git checkout -q {BASE} && {cargo} && cp target/release/frugl {MAIN}"
        )
        sh(f"cp -r /src /new && cd /new && {cargo} && cp target/release/frugl {NEW}")
        sh(f"cp /new/bench/expert-cache/start.py {SCRIPT} && {MAIN} version && {NEW} version")
        for model in (TINY, MODEL):
            sh(f"XDG_CACHE_HOME=/models {NEW} download {model}")
            sh(f"ls -lh {AT}/{model}")
            if model == TINY:
                say("tries every command. Weights this small are not kept, so one mark is missed")
                sh(f"mkdir -p /try && python3 {SCRIPT} {MAIN} {NEW} {AT}/{TINY} /try"
                   " --weights q4 --context 1024 --backend c")
        volume.commit()

    # 2 cores of Modal are the 4 CPUs of a free T4 machine.
    @app.function(
        image=image, volumes={"/models": volume}, gpu="T4", cpu=(2, 2), memory=65536, timeout=2700
    )
    def measure():
        sh("nvidia-smi && nproc && free -g && df -h /tmp")
        # To the disk of the machine, since the volume is a network away.
        sh(f"mkdir /tmp/run && time cp -rL {AT}/{MODEL} /tmp/run/model")
        try:
            sh(
                f"START={START} python3 {SCRIPT} {MAIN} {NEW} /tmp/run/model /tmp/run"
                " 2>&1 | tee /models/start.log"
            )
        finally:
            volume.commit()
