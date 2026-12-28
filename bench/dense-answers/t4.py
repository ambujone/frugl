"""Answers of a dense 4-bit model on one Tesla T4: main, HEAD and llama.cpp in
turns. It decides part 3 of MARKS.md next to it.

    modal run --detach bench/dense-answers/t4.py

Commit first: it measures HEAD. The build and the download run on machines
without a GPU. The T4 then works for at most 45 minutes and stops by itself.
Everything goes to the volume frugl-dense-answers:

    modal volume get frugl-dense-answers measure.log -
"""

import json
import os
import shutil
import statistics
import subprocess
import sys
import time
import urllib.request

# The newest commit on GitHub that HEAD builds on.
BASE = "a5e488fe4ddc24e58aa5fc69fcca727bc0e8f7c9"
LLAMA = "358311e5fea241d3d7ab045218a7d758f88ca475"
# Created 2026-12-02. Qwen3 with 8 billion parameters, all layers dense.
MODEL = "Efficient-Large-Model/Agentic-LongLive-Planner-Qwen3-8B"
COMMIT = "2c19a33b980bbe694dde63d00f633d497b347f22"
CONTEXT = 4096
NEW = 256
PORT = 8099
# The rounds of each turn after its warm-up, five in all, and who goes first.
TURNS = [
    (2, ["main", "patch", "llama.cpp"]),
    (2, ["llama.cpp", "patch", "main"]),
    (1, ["patch", "main", "llama.cpp"]),
]
PROMPT = "Write a long story about a lighthouse keeper who finds a map in a bottle."
# Seconds after the start at which no new server starts.
LAST_START = 36 * 60


def say(text):
    print(f"[{time.time() - START:6.0f} s] {text}", flush=True)


def reply(prompt):
    """Asks the server on PORT. Returns its text, the new tokens and the
    tokens a second from the first streamed text to the last."""
    ask = {
        "model": "m",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": NEW,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    url = f"http://127.0.0.1:{PORT}/v1/chat/completions"
    head = {"Content-Type": "application/json"}
    request = urllib.request.Request(url, json.dumps(ask).encode(), head)
    text, times, tokens = "", [], 0
    with urllib.request.urlopen(request, timeout=300) as stream:
        for line in stream:
            if not line.startswith(b"data: {"):
                continue
            event = json.loads(line[6:])
            tokens = (event.get("usage") or {}).get("completion_tokens", tokens)
            for choice in event.get("choices", []):
                delta = choice.get("delta", {})
                part = (delta.get("reasoning_content") or "") + (delta.get("content") or "")
                if part:
                    text += part
                    times.append(time.perf_counter())
    if tokens < 2 or len(times) < 2:
        raise RuntimeError(f"a reply of {tokens} tokens in {len(times)} parts")
    return text, tokens, (tokens - 1) / (times[-1] - times[0])


def turn(name, command, rounds):
    """Starts a server, warms it up and returns its replies."""
    start = time.time()
    with open(f"{OUT}/{name}.log", "a") as log:
        server = subprocess.Popen(command, stdout=log, stderr=log)
        try:
            while True:
                try:
                    reply("Hello")
                    break
                except OSError:
                    if server.poll() is not None or time.time() - start > 420:
                        raise RuntimeError(f"{name} did not start, see {name}.log")
                    time.sleep(1)
            ready = time.time() - start
            reply(PROMPT)
            memory = gpu("memory.used")
            rows = [reply(PROMPT) for _ in range(rounds)]
        finally:
            server.terminate()
            server.wait()
    speeds = ", ".join(f"{r[2]:.2f}" for r in rows)
    say(f"{name}: {speeds} tokens a second, {rows[0][1]} tokens, {memory} MiB, ready in {ready:.0f} s")
    return rows


def gpu(what):
    if not shutil.which("nvidia-smi"):
        return "no GPU"
    query = ["nvidia-smi", f"--query-gpu={what}", "--format=csv,noheader,nounits"]
    return subprocess.run(query, capture_output=True, text=True).stdout.strip()


def answers(commands):
    """The rows of each engine, in turns on the same card."""
    rows = {name: [] for name in commands}
    for rounds, order in TURNS:
        for name in order:
            if time.time() - START > LAST_START:
                say("the time is over before all five rounds ran")
                return rows
            rows[name] += turn(name, commands[name], rounds)
    return rows


def verdict(rows, training):
    """Prints the marks of part 3 with what was measured."""
    if not all(rows.values()):
        say("RESULT NO VERDICT, an engine has no round")
        return
    speed = {n: statistics.median(r[2] for r in rs) for n, rs in rows.items()}
    for n, rs in rows.items():
        all_ = [r[2] for r in rs]
        say(f"RESULT {n}: median {speed[n]:.2f} tokens a second, {min(all_):.2f} to {max(all_):.2f}, {len(rs)} rounds")
    theirs, ours = speed["patch"] / speed["llama.cpp"], speed["patch"] / speed["main"]
    say(f"RESULT patch / llama.cpp {theirs:.3f}, patch / main {ours:.3f}")
    say(f"RESULT main / llama.cpp {speed['main'] / speed['llama.cpp']:.3f}")
    texts = {n: {r[0] for r in rs} for n, rs in rows.items()}
    same = texts["main"] == texts["patch"] and len(texts["patch"]) == 1
    say(f"RESULT main and patch give the same reply: {same}")
    if not same:
        a, b = sorted(texts["main"])[0], sorted(texts["patch"])[0]
        at = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
        say(f"they part after {at} of {len(a)} characters")
    say(f"RESULT training step, patch / main: {training:.3f}")
    whole = all(len(rs) == sum(r for r, _ in TURNS) for rs in rows.values())
    mark = "PASS" if theirs >= 0.95 else "PARTLY" if ours >= 1.25 else "STOP"
    if not (same and training <= 1.03):
        mark = "STOP"
    say(f"RESULT {mark if whole else 'NO VERDICT, not all five rounds ran'}")


def train_step(tree, program):
    """The median time of a training step of `program`, in ms."""
    command = [f"{tree}/target/release/examples/cuda_times", program]
    command += ["--weights", "q4", "--steps", "10", "--top", "1"]
    run = subprocess.run(command, cwd=tree, capture_output=True, text=True, timeout=240)
    line = next((l for l in run.stdout.splitlines() if "ms a step" in l), None)
    if run.returncode or not line:
        raise RuntimeError(f"cuda_times failed:\n{run.stdout[-2000:]}{run.stderr[-2000:]}")
    say(f"{tree}: {line}")
    return float(line.split(" ms a step")[0].split()[-1])


def frugl(tree, model, *more):
    base = [f"{tree}/target/release/frugl", "serve", model, "--weights", "q4"]
    return base + ["--context", str(CONTEXT), "--port", str(PORT), *more]


def measure():
    """All that runs on the T4."""
    say(f"{gpu('name,driver_version,clocks.max.sm,ecc.mode.current')}, in use {gpu('memory.used')} MiB")
    if gpu("name") != "Tesla T4":
        raise RuntimeError("this is not a Tesla T4")
    env = {**os.environ, "FRUGL_CUDA_NVCC": "1", "FRUGL_REQUIRE_TOOLS": "1"}
    for package, target, only in [
        ("frugl-codegen-cuda", "cuda_vs_interp", ["quantized", "independent_kernels"]),
        ("frugl-train", "all", ["cuda::queued"]),
    ]:
        test = ["cargo", "test", "--release", "-q", "-p", package, "--test", target, "--"]
        run = subprocess.run(
            test + ["--test-threads=1", *only],
            cwd="/patch",
            env=env,
            capture_output=True,
            text=True,
            timeout=420,
        )
        say(f"RESULT kernel tests of {package}: {'ok' if run.returncode == 0 else 'FAILED'}")
        if run.returncode:
            print(run.stdout[-6000:], run.stderr[-3000:])
            say("RESULT STOP, nothing was timed")
            return
    say("copying the weights to the local disk")
    shutil.copytree("/vol/model", "/tmp/model")
    shutil.copy("/vol/q4_0.gguf", "/tmp/q4_0.gguf")
    new = ["/main/target/release/frugl", "new", "/tmp/model/config.json", "-o", "/tmp/lora.frugl"]
    new += ["--batch", "1", "--context", "512", "--lora", "16"]
    subprocess.run(new, check=True)
    steps = {tree: [] for tree in ["/main", "/patch"]}
    for tree in ["/main", "/patch", "/patch", "/main"]:
        steps[tree].append(train_step(tree, "/tmp/lora.frugl"))
    llama = ["/llama/build/bin/llama-server", "-m", "/tmp/q4_0.gguf", "-ngl", "999"]
    llama += ["-c", str(CONTEXT), "-np", "1", "--jinja", "--cache-ram", "0", "--port", str(PORT)]
    rows = answers(
        {
            "main": frugl("/main", "/tmp/model", "--backend", "cuda"),
            "patch": frugl("/patch", "/tmp/model", "--backend", "cuda"),
            "llama.cpp": llama,
        }
    )
    verdict(rows, min(steps["/patch"]) / min(steps["/main"]))


def rehearse(tree, model):
    """The turns on the CPU with three frugl servers, to test this script:
    python3 bench/dense-answers/t4.py TREE MODEL"""
    command = frugl(tree, model, "--backend", "c")
    verdict(answers({"main": command, "patch": command, "llama.cpp": command}), 1.0)


START = time.time()
OUT = "/vol"

if __name__ == "__main__":
    import tempfile

    OUT = tempfile.mkdtemp()
    rehearse(*sys.argv[1:])
else:
    import modal

    app = modal.App("frugl-dense-answers")
    volume = modal.Volume.from_name("frugl-dense-answers", create_if_missing=True)
    image = (
        modal.Image.from_registry("nvidia/cuda:12.6.2-devel-ubuntu24.04", add_python="3.12")
        .apt_install("ca-certificates", "git", "cmake", "curl", "build-essential", "libopenblas-dev")
        .run_commands(
            "curl -fsSL https://sh.rustup.rs | sh -s -- -y --profile minimal",
            "git clone -q https://github.com/ambujone/frugl /main",
            f"git -C /main checkout -q {BASE}",
            "git clone -q https://github.com/ggml-org/llama.cpp /llama",
            f"git -C /llama checkout -q {LLAMA}",
            # The build machine has no GPU, so it names the T4's architecture.
            "cmake -S /llama -B /llama/build -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON"
            " -DCMAKE_CUDA_ARCHITECTURES=75 -DLLAMA_CURL=OFF > /dev/null",
            "cmake --build /llama/build -j 8 --target llama-server > /dev/null",
            # llama-quantize of the build with CUDA needs a driver.
            "cmake -S /llama -B /llama/cpu -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF > /dev/null",
            "cmake --build /llama/cpu -j 8 --target llama-quantize > /dev/null",
            "python -m pip install -q -r /llama/requirements/requirements-convert_hf_to_gguf.txt",
        )
        .env({"PATH": "/root/.cargo/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"})
    )
    build = "cargo build --release -q -p frugl-cli && cargo build --release -q -p frugl-codegen-cuda --example cuda_times"
    if modal.is_local():
        git = ["git", "-C", os.path.dirname(os.path.abspath(__file__))]
        diff = subprocess.run([*git, "diff", "--binary", BASE, "HEAD"], check=True, capture_output=True)
        with open("/tmp/frugl-dense-answers.diff", "wb") as f:
            f.write(diff.stdout)
        image = image.add_local_file("/tmp/frugl-dense-answers.diff", "/head.diff", copy=True)
    image = image.run_commands(
        "cp -r /main /patch && git -C /patch apply --index /head.diff",
        f"cd /main && {build}",
        f"cd /patch && {build}",
        "cd /patch && cargo test --release -q --no-run -p frugl-codegen-cuda --test cuda_vs_interp",
        "cd /patch && cargo test --release -q --no-run -p frugl-train --test all",
    )

    @app.function(image=image, volumes={"/vol": volume}, cpu=8, memory=32768, timeout=3600)
    def files():
        """Puts the model and its Q4_0 file on the volume, without a GPU."""
        if os.path.exists("/vol/q4_0.gguf"):
            return
        os.makedirs("/vol/model", exist_ok=True)
        about = f"https://huggingface.co/api/models/{MODEL}/revision/{COMMIT}"
        with urllib.request.urlopen(about) as r:
            names = [f["rfilename"] for f in json.load(r)["siblings"]]
        for name in names:
            if "/" not in name and not name.startswith("."):
                url = f"https://huggingface.co/{MODEL}/resolve/{COMMIT}/{name}"
                curl = ["curl", "-fsSL", "--retry", "5", "-o", f"/vol/model/{name}", url]
                subprocess.run(curl, check=True)
        convert = ["python", "/llama/convert_hf_to_gguf.py", "/vol/model"]
        subprocess.run([*convert, "--outtype", "bf16", "--outfile", "/tmp/bf16.gguf"], check=True)
        # Every matrix in 4 bits, as frugl's --weights q4 has them.
        quantize = ["/llama/cpu/bin/llama-quantize", "--output-tensor-type", "q4_0"]
        quantize += ["--token-embedding-type", "q4_0", "/tmp/bf16.gguf", "/tmp/q4_0.gguf", "Q4_0", "8"]
        subprocess.run(quantize, check=True)
        shutil.copy("/tmp/q4_0.gguf", "/vol/q4_0.gguf")
        volume.commit()

    @app.function(image=image, volumes={"/vol": volume}, gpu="T4", cpu=8, memory=49152, timeout=45 * 60)
    def job():
        global START
        START = time.time()
        # What is printed goes to the app's log and to the volume.
        tee = subprocess.Popen(["tee", "/vol/measure.log"], stdin=subprocess.PIPE)
        os.dup2(tee.stdin.fileno(), 1)
        os.dup2(1, 2)
        try:
            measure()
        except Exception as e:
            say(f"RESULT the script failed: {e}")
        finally:
            say("ended")
            time.sleep(2)
            volume.commit()

    @app.function(image=image, timeout=2 * 3600)
    def both():
        files.remote()
        job.remote()

    @app.local_entrypoint()
    def main():
        both.spawn()
        print("started. Read it with: modal volume get frugl-dense-answers measure.log -")
