"""Part 3 of MARKS.md: Qwen/Qwen4-35B-A3B (created 2026-12-03) on one Tesla T4.

frugl on the CPU, frugl with a cache of experts on the GPU and llama.cpp with its
cache of experts answer the same short prompts with 256 new tokens, in turns, five
rounds with a prompt each. On Modal, from the root of the repository:

    pip install modal && modal setup
    modal run bench/expert-cache/t4.py::prepare
    modal run bench/expert-cache/t4.py::measure

`prepare` has no GPU. It builds frugl from this checkout and downloads the model of
both programs, 148 GB, to a volume. `measure` has the T4 for at most 40 minutes. It
prints a line for each answer and a table with the medians and the marks.
`modal volume delete expert-cache` then deletes the models.

The part that measures needs only Python's standard library and runs on any
computer:

    python3 bench/expert-cache/t4.py NAME=COMMAND...

The commands are servers with OpenAI's API on the port that takes the place of
{port}. The first one stays up and is the CPU. The others take the GPU in turns.
"""

import atexit
import json
import os
import shlex
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request

MODEL = "Qwen/Qwen4-35B-A3B"
GGUF = "unsloth/Qwen4-35B-A3B-GGUF"
GGUF_AT = "3260a77"
# The experts have 4.5 bits a weight, as in frugl's q4.
FILES = [
    f"UD-IQ4_NL/Qwen4-35B-A3B-UD-IQ4_NL-0000{i}-of-00002.gguf" for i in (1, 2)
] + ["MTP/mtp-Qwen4-35B-A3B-Q4_K.gguf"]
# llama.cpp b13719 of 2026-12-26 with CUDA 12.
IMAGE = (
    "ghcr.io/ggml-org/llama.cpp@"
    "sha256:791ae90666f8f02906e604782d519627770d0be32cf954c40fa3dff4f64e54c5"
)
# The first one fills the cache and does not count. Each round has its own, since a
# text that a server wrote before finds all its experts in the cache.
WARM, *PROMPTS = [
    "Explain step by step how a sailing boat can move against the wind.",
    "Write a short story about a lighthouse keeper who finds a letter.",
    "Write a Python function that merges two sorted lists, with tests.",
    "Why did the Roman Republic fall? Give the main reasons.",
    "Plan a vegetarian dinner for six people, with a shopping list.",
    "A train leaves at 9:40 and arrives at 13:05. It covers 287 km. How fast is it?",
]
NEW = 256
ROUNDS = len(PROMPTS)
# Seconds after which no other answer starts, so that the marks still print.
LAST = 35 * 60
START = time.time()


def say(text):
    print(f"[{time.time() - START:5.0f} s] {text}", flush=True)


class Server:
    """A server that answers on `port`, and the most memory it had."""

    def __init__(self, name, command, port):
        self.name, self.port = name, port
        self.log = tempfile.NamedTemporaryFile("w+", prefix=f"{name}-", suffix=".log")
        command = shlex.split(command.replace("{port}", str(port)))
        say(f"starts {name}: {shlex.join(command)}")
        self.run = subprocess.Popen(command, stdout=self.log, stderr=subprocess.STDOUT)
        # One that stays would answer the next run in place of its server.
        atexit.register(self.stop)
        while time.time() - START < LAST:
            if self.run.poll() is not None:
                break
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=5).read()
                return say(f"{name} is up")
            except OSError:
                time.sleep(1)
        self.stop()
        sys.exit(f"{name} did not start:\n{self.said()}")

    def said(self):
        with open(self.log.name, errors="replace") as f:
            return f.read()[-6000:]

    def answer(self, prompt, new=NEW):
        """The new tokens a second after the first, the seconds to the first, the
        new tokens and the text."""
        body = {
            "model": "any",
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": new,
            "temperature": 0,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        request = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/v1/chat/completions",
            json.dumps(body).encode(),
            {"Content-Type": "application/json"},
        )
        sent, times, text, tokens = time.time(), [], "", 0
        with urllib.request.urlopen(request, timeout=600) as reply:
            for line in reply:
                if not line.startswith(b"data: {"):
                    continue
                part = json.loads(line[6:])
                tokens = (part.get("usage") or {}).get("completion_tokens", tokens)
                for choice in part.get("choices", []):
                    delta = choice["delta"]
                    piece = delta.get("reasoning_content") or delta.get("content")
                    if piece:
                        times.append(time.time())
                        text += piece
        if len(times) < 2 or tokens < 2:
            sys.exit(f"{self.name} wrote {tokens} tokens:\n{self.said()}")
        return (tokens - 1) / (times[-1] - times[0]), times[0] - sent, tokens, text

    def host_mib(self):
        """The most memory of the computer that the process had."""
        try:
            with open(f"/proc/{self.run.pid}/status") as f:
                peak = next(line for line in f if line.startswith("VmHWM"))
            return int(peak.split()[1]) // 1024
        except (OSError, StopIteration):
            return 0

    def stop(self):
        self.run.terminate()
        try:
            self.run.wait(30)
        except subprocess.TimeoutExpired:
            self.run.kill()
            self.run.wait()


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


def rounds(commands):
    """Runs the servers of `commands` in turns and prints the marks."""
    names = list(commands)
    cpu, new, other = names
    memory = GpuMemory()
    memory.start()
    speeds = {name: [] for name in names}
    gpu, host = dict.fromkeys(names, 0), dict.fromkeys(names, 0)
    alone = Server(cpu, commands[cpu], 8100)
    alone.answer(WARM, 8)
    up = None
    for i, prompt in enumerate(PROMPTS):
        # The one that ran last starts the next round, so it loads half as often.
        for name in [cpu] + ([new, other] if i % 2 == 0 else [other, new]):
            if time.time() - START > LAST:
                break
            server = alone
            if name != cpu:
                if up is None or up.name != name:
                    if up:
                        up.stop()
                    memory.most = 0
                    up = Server(name, commands[name], 8101 + names.index(name))
                    # Compiles, fills the cache and counts for nothing.
                    up.answer(WARM)
                server = up
            speed, first, tokens, text = server.answer(prompt)
            speeds[name].append(speed)
            host[name] = max(host[name], server.host_mib())
            if name != cpu:
                gpu[name] = max(gpu[name], memory.most)
            say(
                f"round {i + 1} {name}: {speed:.2f} tokens/s, first after {first:.2f} s, "
                f"{tokens} tokens: {text[:60]!r}"
            )
    for server in [alone, up]:
        if server:
            say(f"{server.name} said:\n{server.said()}")
            server.stop()
    print("\n| Program | Tokens a second, median | Least to most | GPU MiB | Computer MiB |")
    print("|---|---|---|---|---|")
    for name in names:
        s = speeds[name] or [0.0]
        print(
            f"| {name} | {statistics.median(s):.2f} | {min(s):.2f} to {max(s):.2f} "
            f"| {gpu[name]} | {host[name]} |"
        )
    if any(len(s) < ROUNDS for s in speeds.values()):
        print(f"RESULT: not all {ROUNDS} rounds ran in time, so there is no result")
        return
    [slow, fast, theirs] = [statistics.median(speeds[n]) for n in names]
    says = "PASS" if fast >= 0.8 * theirs else "MISSED"
    says = "STOP" if fast < 2 * slow else says
    print(
        f"RESULT {says}: {fast / theirs:.2f} of {other} (PASS from 0.8), "
        f"{fast / slow:.2f} times {cpu} (STOP under 2)"
    )


def sh(command):
    say(f"$ {command}")
    subprocess.run(command, shell=True, check=True)


def best(commands):
    """The command of `commands` that answers fastest."""
    speeds = []
    for command in commands:
        server = Server("llama.cpp", command, 8100)
        server.answer(WARM)
        speeds.append(server.answer("Describe how a violin is made.")[0])
        say(f"{speeds[-1]:.2f} tokens/s")
        server.stop()
    return commands[speeds.index(max(speeds))]


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit("pass three servers: the CPU, the new one and the one to compare with")
    rounds(dict(arg.split("=", 1) for arg in sys.argv[1:]))
else:
    import modal

    ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    app = modal.App("expert-cache")
    volume = modal.Volume.from_name("expert-cache", create_if_missing=True)
    image = (
        modal.Image.from_registry(IMAGE, add_python="3.12")
        .entrypoint([])
        .apt_install("build-essential", "curl", "libopenblas-dev", "python3-venv")
        .run_commands(
            "curl -fsSL https://sh.rustup.rs | sh -s -- -y --profile minimal",
            "python3 -m venv /root/.frugl-cuda",
            "/root/.frugl-cuda/bin/python3 -m pip install nvidia-cublas-cu12",
        )
        # frugl keeps its downloads and compiled steps there.
        .env({"XDG_CACHE_HOME": "/models"})
        .add_local_dir(ROOT, "/src", ignore=["target", ".git"])
    )

    @app.function(image=image, volumes={"/models": volume}, cpu=4, memory=8192, timeout=5400)
    def prepare():
        sh(
            "cp -r /src /build && cd /build && /root/.cargo/bin/cargo build --release"
            " && cp target/release/frugl /models/"
        )
        sh(f"/models/frugl download {MODEL}")
        for file in FILES:
            to = f"/models/{os.path.basename(file)}"
            sh(f"curl -fL --retry 5 -C - -o {to} https://huggingface.co/{GGUF}/resolve/{GGUF_AT}/{file}")
        volume.commit()

    # 2 cores of Modal are the 4 CPUs of a free T4 machine. frugl on the CPU and on the
    # GPU each hold the weights in q4, 20 GB, next to the file that llama.cpp maps.
    @app.function(
        image=image, volumes={"/models": volume}, gpu="T4", cpu=(2, 2), memory=65536, timeout=2400
    )
    def measure():
        sh("nvidia-smi && nproc && free -g")
        frugl = f"/models/frugl serve {MODEL} --weights q4 --context 1024 --port {{port}}"
        theirs = (
            f"/app/llama-server -m /models/{os.path.basename(FILES[0])} --port {{port}}"
            " -c 1024 -np 1 -ngl 99 --moe-cache-fit -t 4"
        )
        draft = f" --spec-type draft-mtp -md /models/{os.path.basename(FILES[2])}"
        rounds(
            {
                "frugl on the CPU": f"{frugl} --backend c --threads 4",
                "frugl": f"{frugl} --backend cuda --memory 13GiB",
                "llama.cpp": best([theirs, theirs + draft]),
            }
        )
