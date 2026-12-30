"""Checks the CUDA backend on a Kaggle GPU. scripts/kaggle-cuda.sh runs this
file as a kernel, with four lines in front of it that set SHA, the commit,
BASE, a commit on GitHub, CHANGES, the diff from BASE to SHA as base64 of xz,
and STAGES, the checks to run:

    test    the tests of frugl-codegen-cuda and the CUDA tests of
            frugl-train and the CLI, built with nvcc
    cache   examples/tiny/tiny.frugl before and after an edit: the wait for
            the first step, and the losses against those of a run on an
            empty cache
    tiny    examples/tiny/tiny.frugl, CUDA step against the C step
    gpt3m   bench/gpt_3m.frugl, the same
    gpt2    GPT-2 124M at batch 4x64 for a few steps, the same
    torch   bench/torch_gpt.py on the same GPU
    driver  tiny and the CUDA tests of frugl-train without the CUDA toolkit:
            with NVIDIA's Python packages of CUDA 12 and, if the driver runs
            them, of CUDA 13. Compares the losses of tiny with those of the
            step that nvcc built
    lora    the time of each kernel of a step of a rank-16 LoRA: Qwen3-0.6B
            at batch 4x128 in f16 and q4 and at 2x2048 in f16, and Qwen3-8B
            at 4x128 in q4. It reads no weights.
    8gb     the same of Qwen3-8B at 4x512 in q4, with a budget that leaves
            1 GiB of a GPU with 8 GB for CUDA itself. It prints the GPU
            memory in use.
    host    a rank-16 LoRA of Qwen3-8B in q4 with a budget of 6.5 GiB, as for
            a card with 8 GB: first the memory in use at 1x2048 tokens, where
            frozen weights wait in host memory, then the tests of that and
            the time of a step at 1x512 with all weights on the GPU and with
            most of them in host memory. It reads no weights and ends within
            27 minutes of the start of the kernel.
    memory  the test that a run stays within --host-memory. It prints every
            mapping of the process with over 256 KiB in memory at the peak
            of loading and of the steps, with its size and its name, and
            stops after 10 minutes. It reads no weights.
    waits   the time that the GPU waits for copies from host memory in a step
            of a rank-16 LoRA of Qwen3-8B at 4x512 in q4 with a budget of 6.5
            GiB, against the commit that waited for the whole of each copy,
            and the time of the step of both. Then the tests that weights in
            host memory change no bit. It reads no weights and ends within 27
            minutes of the start.
    devices `--devices 2` against one GPU with `accumulate 2`: the tests of
            frugl-train/tests/devices.rs, the checkpoints of tiny with and
            without the CUDA toolkit, and the bits and the time of a step of
            tiny, GPT-2 124M and a LoRA of SmolLM2-135M. The line after the
            third step has to say so when one GPU is clearly faster, and may
            not say it when two are.
    overlap `--devices 2` against one GPU with `accumulate 2` for GPT-2 124M
            and SmolLM2-135M with all weights trained and a LoRA of
            SmolLM2-135M: the same losses, params and optimizer state to
            the bit. Two GPUs train the LoRA at least 1.75 times as fast as
            one. With all weights trained the link to the host decides how
            much the second GPU gains, so there the median of three turns
            may not be slower than that of BASE on the same machine.
    free    `frugl train` while another program holds memory of a GPU: it
            stops before it compiles and the `--budget` it names trains.
            Also the memory that CUDA takes besides the plan.
    q14b    a rank-16 LoRA of Qwen3-14B in q4 on rows of 1024 tokens: the
            tokens a second and the host memory on one GPU and on two. It
            downloads 30 GB.
    split30b
            a rank-8 LoRA on all layers and experts of Qwen3-30B-A3B in q4,
            10 steps on rows of 1024 tokens with its layers on two GPUs and
            10 on one GPU, where weights wait in host memory. The mark: the
            same losses to the bit, no GPU of the split uses over 256 MiB more
            than planned and its step takes under 9.0 s. It downloads 61 GB.
            Without the disk or the time for that it draws the weights, which
            takes as much memory and work.
    full4b  every weight of Dory 2.0-4B (2026-12-20) with AdamW, 40 steps on
            rows of 1024 tokens in a budget of 14 GiB, on one GPU. The marks:
            at most 14.5 GiB on the GPU, at most twice the time of a step of
            its LoRA and a loss that falls. Before it a small model whose
            states wait in host memory has to have the losses and the
            checkpoint of the step without, to the bit (`small4b`). It
            downloads 8 GB.
    moe     scripts/moe_lora_run.py small: LoRA on the experts of a small
            mixture against LoRA on its attention, in a run of its own of at
            most 25 minutes

devices, overlap, free, q14b and split30b need two GPUs. They and full4b print one RESULT
line each with what they measured and stop 25 minutes after the start.

A line starting with `RESULT` sums up each check. The script exits with an
error if a check fails.
"""

import base64
import glob
import json
import lzma
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
import time

START = time.time()
REPO = "https://github.com/ambujone/frugl"
WORK = "/tmp/frugl"
TRAIN = "target/release/examples/cuda_train"
# The same of BASE, for the stage overlap.
TRAIN_BASE = "/tmp/cuda_train_base"
TIMES = "target/release/examples/cuda_times"
# The last commit whose steps wait for the whole of each copy from host memory.
BLOCKING = "c74b2b9800babb7cd4cd37150ef0185e5c90ddf6"
RHYMES = "examples/tiny/rhymes.txt"
TINY = "examples/tiny/tiny.frugl"
FRUGL = "target/release/frugl"
EDITS = {
    "one more layer": ("const L = 2; ", "const L = 3; "),
    "ReLU squared": (
        "return 0.5 * x * (1.0 + tanh(0.7978845608 * (x + 0.044715 * x * x * x)));",
        "let r = max(x, 0.0); return r * r;",
    ),
}

failed = []


def sh(cmd, env=None, check=True):
    """Runs a shell command in the source tree and prints what it prints."""
    print(f"$ {cmd}", flush=True)
    start = time.time()
    code = subprocess.run(cmd, shell=True, cwd=WORK, env={**os.environ, **(env or {})}).returncode
    print(f"[{time.time() - start:.0f} s, exit {code}]", flush=True)
    if code != 0 and check:
        sys.exit(f"`{cmd}` failed")
    return code


def stage(name, cmd, env=None):
    code = sh(cmd, env, check=False)
    print(f"RESULT {name}: {'ok' if code == 0 else 'FAILED'}", flush=True)
    if code != 0:
        failed.append(name)


def without_toolkit():
    """The environment without the directories of the CUDA toolkit."""
    env = {}
    for name, files in [("PATH", ["nvcc"]), ("LD_LIBRARY_PATH", ["libcublas.so*", "libnvrtc.so*"])]:
        dirs = [d for d in os.environ.get(name, "").split(":") if d]
        env[name] = ":".join(d for d in dirs if not any(glob.glob(f"{d}/{f}") for f in files))
    if shutil.which("nvcc", path=env["PATH"]) or not shutil.which("cc", path=env["PATH"]):
        sys.exit("cannot take nvcc off the PATH and keep cc on it")
    return env


def losses(env=None):
    """Trains tiny on the GPU and returns the losses it prints, in order, and
    the paths of the libraries of NVIDIA it used. A failed run has no
    losses."""
    cmd = f"{TRAIN} {TINY} --no-c"
    print(f"$ {cmd}", flush=True)
    run = subprocess.run(cmd, shell=True, cwd=WORK, env=env, stdout=subprocess.PIPE, text=True)
    print(run.stdout, flush=True)
    # A line has the step, the loss, two dashes for the C step and, for
    # some steps, the loss on held-out text.
    rows = [line.split() for line in run.stdout.splitlines()]
    values = [float(x) for r in rows if r and r[0].isdigit() for x in r[1:] if x != "-"]
    if run.returncode != 0:
        print(f"exit code {run.returncode}")
        values = []
    return values, [r[1] for r in rows if r and r[0] == "library"]


def driver_only():
    """Compares tiny built with nvcc and without the CUDA toolkit."""
    # With flags for nvcc, NVRTC of the toolkit does not take its place.
    want, _ = losses({**os.environ, "NVCC_APPEND_FLAGS": "-w"})
    packages = {"CUDA 12": "nvidia-cublas-cu12"}
    query = "nvidia-smi --query-gpu=driver_version --format=csv,noheader"
    driver = subprocess.run(query, shell=True, stdout=subprocess.PIPE, text=True).stdout
    if int(driver.split(".")[0]) >= 580:
        packages["CUDA 13"] = "nvidia-cublas>=13,<14"
    else:
        print("the driver does not run CUDA 13, so only CUDA 12 is checked")
    for name, package in packages.items():
        home = tempfile.mkdtemp()
        # Kaggle's Python can lack the module that puts pip in the environment.
        sh(f"python3 -m venv --without-pip {home}")
        sh(f"python3 -m pip --python {home}/bin/python3 install -q '{package}'")
        env = {**os.environ, **without_toolkit()}
        env["PATH"] = f"{home}/bin:{env['PATH']}"
        # Empty, since sh() adds what the environment of this script has.
        env["PYTHONPATH"] = ""
        got, libraries = losses(env)
        ok = len(got) == len(want) > 0
        if ok:
            worst = max(abs(g - w) / abs(w) for g, w in zip(got, want))
            print(f"{len(got)} losses, the largest difference is {worst:.1e} relative (bound 1e-4)")
            # A NaN fails each comparison but max() may pass over it.
            ok = all(abs(g - w) <= 1e-4 * abs(w) for g, w in zip(got, want))
        if len(libraries) != 2 or not all(path.startswith(f"{home}/") for path in libraries):
            print(f"expected NVRTC and cuBLAS of {home} and got {libraries}")
            ok = False
        print(f"RESULT driver {name}: {'ok' if ok else 'FAILED'}", flush=True)
        if not ok:
            failed.append(f"driver {name}")
        env |= {"FRUGL_CUDA_NVCC": "1", "FRUGL_REQUIRE_TOOLS": "1"}
        run = "-- --test-threads=1 --nocapture"
        stage(f"driver test {name}", f"cargo test --release -q -p frugl-train --test all cuda:: {run}", env)


def left():
    """What stops a command 27 minutes after the start. Kaggle stops the
    kernel after 30."""
    return f"timeout {max(1, int(START + 27 * 60 - time.time()))} "


def lora_times(model, batch, context, options, within="", times=TIMES):
    """Times a step of a rank-16 LoRA with the example `times` and returns
    what that prints. `within` goes in front of the command."""
    name = f"{model}-{batch}x{context}"
    program = f"/tmp/qwen3-{name}.frugl"
    shape = f"--batch {batch} --context {context}"
    if not os.path.exists(program):
        sh(f"target/release/frugl new Qwen/Qwen3-{model} -o {program} --lora 16 {shape}")
    # What others hold on the GPU is missing for the step.
    sh("nvidia-smi --query-gpu=memory.used,memory.free --format=csv", check=False)
    sh("nvidia-smi --query-compute-apps=pid,name,used_memory --format=csv", check=False)
    log = f"{program}.log"
    cmd = f"set -o pipefail; {within}{times} {program} {options} 2>&1 | tee {log}"
    stage(f"lora {name} {options}", f"bash -c '{cmd}'")
    with open(log) as f:
        return f.read()


def host():
    """Checks steps with frozen weights in host memory."""
    out = lora_times("8B", 1, 2048, "--weights q4 --budget 6656 --steps 1 --top 5", left())
    # A card with 8 GB has about 7.2 GiB free.
    used = re.search(r"with (\d+) MiB of GPU memory in use", out)
    ok = used is not None and int(used[1]) <= 7372
    print(f"RESULT host memory: {'ok' if ok else 'FAILED'}", flush=True)
    if not ok:
        failed.append("host memory")
    host_test()
    for budget in ["", "--budget 3072 "]:
        lora_times("8B", 1, 512, f"--weights q4 {budget}--steps 2 --top 20", left())


def host_test():
    env = {"FRUGL_CUDA_NVCC": "1", "FRUGL_REQUIRE_TOOLS": "1"}
    test = "cargo test --release -q -p frugl-train --test all weights_in_host_memory"
    stage("host test", f"{left()}{test} -- --skip devices:: --skip short:: --test-threads=1 --nocapture", env)


def waits():
    """Compares the wait for copies from host memory and the time of a step
    with those of BLOCKING."""
    old = "/tmp/frugl-blocking"
    get = f"git fetch -q --depth 1 {REPO} {BLOCKING} && git checkout -q FETCH_HEAD"
    build = "cargo build --release -q -p frugl-codegen-cuda --example cuda_times"
    sh(f"git init -q {old} && cd {old} && {get} && {build}")
    # A GPU gets slower as it warms up. The first run only does that, and the
    # order of the others gives both versions the same share of the rest.
    ms, steps = {"new": [], "old": []}, {"new": [], "old": []}
    for i, name in enumerate(["new", "old", "new", "new", "old"]):
        times = TIMES if name == "new" else f"{old}/{TIMES}"
        options = "--weights q4 --budget 6656 --steps 3 --top 9999"
        out = lora_times("8B", 4, 512, options, left(), times)
        rows = re.findall(r"^ *([\d.]+) .*  (?:fetch |wait for copies)", out, re.M)
        step = re.search(r"([\d.]+) ms a step, the median", out)
        if i > 0 and rows and step:
            ms[name].append(sum(map(float, rows)))
            steps[name].append(float(step[1]))
    ok = all(len(x) == 2 for x in ms.values()) and 0 < min(ms["old"]) / 2 >= max(ms["new"])
    print(f"RESULT waits: {'ok' if ok else 'FAILED'}, ms a step: {ms}", flush=True)
    if not ok:
        failed.append("waits")
    # One in a hundred is within what two runs of one version differ by.
    ok = all(len(x) == 2 for x in steps.values()) and sum(steps["new"]) <= 1.01 * sum(steps["old"])
    print(f"RESULT step: {'ok' if ok else 'FAILED'}, ms: {steps}", flush=True)
    if not ok:
        failed.append("step")
    host_test()


def output(cmd, env=None, code=0):
    """What a shell command prints, which is printed here too. It has to end
    with `code` within 25 minutes of the start."""
    left = max(1, START + 25 * 60 - time.time())
    print(f"$ {cmd}", flush=True)
    start = time.time()
    # `timeout` also stops what the shell started.
    run = subprocess.Popen(
        ["timeout", "-k", "5", f"{left:.0f}", "bash", "-c", cmd],
        cwd=WORK,
        env={**os.environ, **(env or {})},
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    lines = []
    # Each line as it comes, so that a run that is cut off leaves its numbers.
    for line in run.stdout:
        lines.append(line)
        print(line, end="", flush=True)
    ended = run.wait()
    print(f"[{time.time() - start:.0f} s, exit {ended}]", flush=True)
    if ended != code:
        raise RuntimeError(f"`{cmd[:80]}` ended with {ended}, not {code}")
    return "".join(lines)


def result(name, check, *args):
    """Runs `check`, which adds what it measured to a list, and prints it."""
    said = []
    try:
        check(said, *args)
        ok = "ok"
    except Exception as e:
        ok = f"FAILED, {e}"
        failed.append(name)
    print(f"RESULT {name}: {ok}: {', '.join(said)}", flush=True)


def devices(said, download):
    """Two GPUs train as one and say when one is faster."""
    env = {"FRUGL_CUDA_NVCC": "1", "FRUGL_REQUIRE_TOOLS": "1"}
    output("cargo test --release -q -p frugl-train --test all devices:: -- --test-threads=1", env)
    with open(f"{WORK}/{TINY}") as f:
        source = f.read()
    with open(f"{WORK}/examples/tiny/one.frugl", "w") as f:
        f.write(source.replace("  steps ", "  accumulate 2;\n  steps ", 1))
    home = tempfile.mkdtemp()
    output(f"python3 -m venv --without-pip {home}")
    output(f"python3 -m pip --python {home}/bin/python3 install -q nvidia-cublas-cu12")
    alone = without_toolkit()
    alone |= {"PATH": f"{home}/bin:{alone['PATH']}", "PYTHONPATH": ""}
    for name, env in [("nvcc", {}), ("NVRTC", alone)]:
        for gpus, program in [(1, "examples/tiny/one.frugl"), (2, TINY)]:
            train = f"{FRUGL} train {program} --backend cuda --sample 0 --devices {gpus}"
            to = f"{home}/{gpus}.ck"
            text = output(f"{train} --steps 20 --save {to}", env)
            if f"with {name}" not in text:
                raise RuntimeError(f"{name} did not compile the step")
            output(f"{train} --steps 10 --load {to} --save {to}2", env)
        output(f"cmp {home}/1.ck {home}/2.ck && cmp {home}/1.ck2 {home}/2.ck2")
        said.append(f"same checkpoints with {name}")
    # The download would slow the steps down.
    if download:
        download.join()
    wrong = []
    for name, args in [
        ("tiny", f"{TINY} --steps 40"),
        ("GPT-2", f"examples/gpt2-124m/gpt2.frugl --text {RHYMES} --steps 12"),
        ("LoRA", f"examples/lora/lora.frugl --text {RHYMES} --steps 12"),
    ]:
        # It fails if a bit differs.
        text = output(f"{TRAIN} {args} --devices 2")
        two, one, times = map(float, re.search(r"([\d.]+) ms per step against ([\d.]+) on one \(([\d.]+)x\)", text).groups())
        line = re.search(r"note: a step on 2 GPUs took .*", text)[0]
        advises = "One GPU" in line
        guess = "line says one GPU is faster" if advises else "line names no faster way"
        said.append(f"{name} {two} ms on two and {one} on one ({times}x), {guess}")
        # The line says nothing when it is close.
        if (advises and times > 1) or (not advises and times < 0.75):
            wrong.append(name)
    if wrong:
        raise RuntimeError(f"the line after the third step is wrong for {' and '.join(wrong)}")


def on_two(train, program):
    """The ms per step on two GPUs and on one, how many times as fast two are
    and how their step spends its time."""
    # It fails if a bit differs.
    text = output(f"{train} {program} --text {RHYMES} --steps 12 --devices 2")
    found = re.search(r"([\d.]+) ms per step against ([\d.]+) on one \(([\d.]+)x\)", text)
    spent = re.search(r"took [\d.]+ ms: (.*?)(\. One GPU|$)", text, re.M)[1]
    return *map(float, found.groups()), spent


def overlap(said):
    """Two GPUs train as one to the bit, with all weights no slower than BASE
    and a LoRA at least 1.75 times as fast as one GPU."""
    slow = []
    two, one, times, spent = on_two(TRAIN, "examples/lora/lora.frugl")
    said.append(f"SmolLM2 LoRA {two} ms on two and {one} on one ({times}x, mark 1.75x; {spent})")
    if times < 1.75:
        slow.append("SmolLM2 LoRA")
    for name, program in [
        ("GPT-2", "examples/gpt2-124m/gpt2.frugl"),
        ("SmolLM2", "crates/frugl-train/tests/models/smollm2.frugl"),
    ]:
        base, new, one = [], [], []
        for turn in range(3):
            builds = [(TRAIN_BASE, base), (TRAIN, new)]
            for train, got in builds[:: -1 if turn % 2 else 1]:
                ms, alone, _, _ = on_two(train, program)
                got.append(ms)
                one.append(alone)
        said.append(f"{name} {new} ms on two, {base} with BASE and {one} on one")
        if statistics.median(new) > statistics.median(base):
            slow.append(name)
    if slow:
        raise RuntimeError(f"too slow: {' and '.join(slow)}")


# Holds all but argv[2] MiB of the memory of GPU argv[1] until it is killed.
HOLD = """
import sys, time, torch
gpu, leave = int(sys.argv[1]), int(sys.argv[2])
x = torch.empty(1, device=f"cuda:{gpu}")
more = torch.cuda.mem_get_info(gpu)[0] - (leave << 20)
y = torch.empty(more, dtype=torch.uint8, device=f"cuda:{gpu}")
print("holds", flush=True)
time.sleep(1500)
"""


def used():
    """The MiB in use on each GPU."""
    query = "nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits"
    return [int(x) for x in subprocess.check_output(query, shell=True, text=True).split()]


def watched(cmd):
    """What `cmd` prints, and the most MiB that it used on each GPU."""
    before = used()
    peak, done = list(before), threading.Event()

    def watch():
        while not done.wait(0.05):
            peak[:] = map(max, peak, used())

    thread = threading.Thread(target=watch)
    thread.start()
    try:
        text = output(cmd)
    finally:
        done.set()
        thread.join()
    return text, [p - b for p, b in zip(peak, before)]


def free(said):
    """A run that does not fit in what a GPU has free stops at once and names
    a budget that does."""
    with open(f"{WORK}/{TINY}") as f:
        source = f.read()
    # 3.5 GiB planned and 0.9 GiB at the least.
    for old, new in [
        ("const C = 32;", "const C = 768;"),
        ("const L = 2;", "const L = 12;"),
        ("const B = 8;", "const B = 16;"),
        ("const T = 16;", "const T = 256;"),
        ("const maxT = 16;", "const maxT = 256;"),
        ("  budget    64 MiB;", "  budget    none;"),
    ]:
        assert old in source, f"{TINY} no longer has `{old}`"
        source = source.replace(old, new, 1)
    with open(f"{WORK}/examples/tiny/big.frugl", "w") as f:
        f.write(source)
    train = f"{FRUGL} train examples/tiny/big.frugl --backend cuda --steps 20 --sample 0"
    for gpu, leave, gpus in [(0, 1024, 1), (0, 2560, 1), (1, 2560, 2)]:
        cmd = f"{train} --devices {gpus}"
        hold = subprocess.Popen(["python", "-c", HOLD, str(gpu), str(leave)], stdout=subprocess.PIPE)
        try:
            if not hold.stdout.readline():
                raise RuntimeError(f"nothing holds the memory of GPU {gpu}")
            start = time.time()
            text = output(cmd, code=1)
            said.append(f"{leave} MiB free on GPU {gpu} stops in {time.time() - start:.1f} s")
            if leave == 1024:
                assert "The smallest plan takes" in text, "it does not say that no plan fits"
                continue
            budget = re.search(r"--budget (\d+)MiB", text)[1]
            _, peak = watched(f"{cmd} --budget {budget}MiB")
            said.append(f"--budget {budget}MiB trains there in {peak[gpu]} MiB")
        finally:
            hold.kill()
            hold.wait()


MODEL = "/tmp/qwen3-14b"
MOE = "/tmp/qwen3-30b"
DORY = "/tmp/dory"
# What a kernel leaves there can be downloaded.
LOGS = "/kaggle/working"
# Prints the most host memory that the run held at once.
PEAK = "python3 -c 'import resource, subprocess, sys; code = subprocess.call(sys.argv[1:]); "
PEAK += 'print("host peak", resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss >> 10); sys.exit(code)\''


def fetch(model, to, patterns, seconds):
    """Downloads files of a model. It fails if that takes too long."""
    get = "from huggingface_hub import snapshot_download; "
    get += f"snapshot_download('{model}', local_dir='{to}', allow_patterns={patterns})"
    return subprocess.run(["timeout", str(seconds), "python", "-c", get]).returncode == 0


def write_program(model, options, name="lora"):
    """A program on rows of 1024 tokens in the folder `model`, with data."""
    text = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
    program = f"{model}/{name}.frugl"
    encode = f"{FRUGL} encode {model}/input.txt --tokenizer {model}/tokenizer.json"
    output(
        f"{FRUGL} new {model}/config.json {options} --batch 1 --context 1024 -o {program} && "
        f"curl -fsSL {text} -o {model}/input.txt && {encode} -o {model}/train.bin && "
        f"cp {model}/train.bin {model}/val.bin"
    )
    return program


def q14b(said, download):
    """The tokens a second of a LoRA of Qwen3-14B on one T4 and on two."""
    download.join()
    output(f"ls {MODEL}/*.safetensors")
    program = write_program(MODEL, "--lora 16 --weights q4")
    train = f"{PEAK} {FRUGL} train {program} --backend cuda --budget 13.5GiB --steps 5 --warmup 2 --sample 0"
    rates = []
    for gpus in [1, 2]:
        text = output(f"{train} --devices {gpus}")
        rates.append(float(re.search(r"warmup steps: .* ([\d.]+) tokens/s", text)[1]))
        host = re.search(r"host peak (\d+)", text)[1]
        said.append(f"{rates[-1]:.0f} tokens/s on {gpus} with {host} MiB of host memory")
    said.append(f"{rates[1] / rates[0]:.2f}x")


def on_each_gpu(text, peak):
    """The planned and the used MiB of each GPU of a split."""
    plans = re.findall(r"GPU \d, layers? (.*): on a CUDA GPU ([\d.]+) GiB in all", text)
    if len(plans) != 2:
        raise RuntimeError("frugl did not split the step")
    return [(layers, float(gib) * 1024, used) for (layers, gib), used in zip(plans, peak)]


def split30b(said, download):
    """Qwen3-30B-A3B split over two T4s trains to the bit as on one, where
    weights wait in host memory."""
    download.join()
    program = write_program(MOE, "--lora 8 --lora-targets all --weights q4")
    if not os.path.exists(f"{MOE}/whole"):
        with open(program) as f:
            source = f.read()
        assert ' from "model.safetensors"' in source, f"{program} reads no weights"
        with open(program, "w") as f:
            f.write(source.replace(' from "model.safetensors"', "", 1))
        said.append("drawn weights")
    seconds, losses, over = [], [], []
    for gpus in [2, 1]:
        log = f"{MOE}/{gpus}.jsonl"
        train = f"{FRUGL} train {program} --backend cuda --steps 10 --warmup 2 --sample 0"
        text, peak = watched(f"{train} --devices {gpus} --budget 13.5GiB --log {log}")
        if gpus == 2:
            for gpu, (layers, plan, most) in enumerate(on_each_gpu(text, peak)):
                said.append(f"GPU {gpu} with layers {layers} planned {plan:.0f} MiB and used {most}")
                if most > plan + 256:
                    over.append(gpu)
        else:
            assert "in host memory: " in text, "all weights fit on one GPU"
        seconds.append(float(re.search(r"warmup steps: .*?([\d.]+) ms/step", text)[1]) / 1000)
        said.append(f"{seconds[-1]:.2f} s a step on {gpus}")
        with open(log) as f:
            losses.append([(x.get("step"), x.get("loss"), x.get("val")) for x in map(json.loads, f)])
    said.append(f"two copies would train {2 * seconds[0] / seconds[1]:.2f}x the rows of the split")
    if over:
        raise RuntimeError(f"GPU {over[0]} used more than planned")
    if losses[0] != losses[1] or not any(loss for _, loss, _ in losses[0]):
        raise RuntimeError(f"the losses differ: {losses}")
    said.append("same losses")
    if seconds[0] >= 9.0:
        raise RuntimeError("a step takes 9.0 s or more")


def small4b(said):
    """A small model trains to the bit as on the GPU alone while its states
    wait in host memory."""
    with open(f"{WORK}/{TINY}") as f:
        small = f.read()
    for old, new in [
        ("const L = 2; ", "const L = 12; "),
        ("  budget    64 MiB;\n", "  store     bf16 for params;\n  clip_grad_norm 1.0;\n"),
        ("  allow     store bf16 for activations, store int8 for optimizer;\n", ""),
    ]:
        assert small.count(old) == 1, f"{TINY} has no {old}"
        small = small.replace(old, new)
    with open(f"{WORK}/examples/tiny/small.frugl", "w") as f:
        f.write(small)
    runs = []
    for name, budget in [("plain", ""), ("waits", "--budget 1.5MiB")]:
        log, saved = f"/tmp/{name}.jsonl", f"/tmp/{name}.ck"
        text = output(
            f"{FRUGL} train examples/tiny/small.frugl --backend cuda --steps 40 --sample 0"
            f" {budget} --log {log} --save {saved}"
        )
        waits = "optimizer states and gradients in host memory" in text
        assert waits == (name == "waits"), f"{name}: the states wait in the wrong place"
        with open(log) as f, open(saved, "rb") as g:
            rows = [(x.get("step"), x.get("loss"), x.get("val")) for x in map(json.loads, f)]
            runs.append((rows, g.read()))
    assert any(loss for _, loss, _ in runs[0][0]), "it printed no loss"
    assert runs[0][0] == runs[1][0], "other losses with the states in host memory"
    assert runs[0][1] == runs[1][1], "another checkpoint with the states in host memory"
    said.append("the same losses and checkpoint")


def full4b(said, download):
    """Trains every weight of Dory 2.0-4B on one T4, against its LoRA."""
    download.join()
    output(f"ls {DORY}/*.safetensors && free -m && df -h /tmp")
    output("nvidia-smi --query-gpu=memory.total,memory.used,memory.free --format=csv")
    with open(f"{DORY}/config.json") as f:
        config = json.load(f)
    with open(f"{DORY}/config.json", "w") as f:
        json.dump({**config, "n_recurrent_loops": 2}, f)

    def say(what):
        """Notes what was measured, also for a run that is cut off later."""
        said.append(what)
        print(f"MEASURED {what}", flush=True)

    seconds = []
    for name, options, steps in [("lora", "--lora 16 --weights q4", 10), ("full", "--weights bf16", 40)]:
        program = write_program(DORY, options, name)
        train = f"{PEAK} {FRUGL} train {program} --backend cuda --budget 14GiB --warmup 2 --sample 0"
        log = f"{LOGS}/{name}.jsonl"
        text, peak = watched(f"{train} --steps {steps} --log {log}")
        seconds.append(float(re.search(r"warmup steps: .*?([\d.]+) ms/step", text)[1]) / 1000)
        host = int(re.search(r"host peak (\d+)", text)[1]) / 1024
        say(f"{name}: {seconds[-1]:.2f} s a step, {peak[0]} MiB of the GPU, {host:.2f} GiB of host memory")
    with open(log) as f:
        rows = [json.loads(line) for line in f]
    losses = [x["loss"] for x in rows if x.get("loss") is not None]
    first, last = (statistics.mean(part) for part in [losses[:5], losses[-5:]])
    say(f"{len(losses)} losses, the first five {first:.4f} and the last five {last:.4f} on average")
    say(f"{seconds[1] / seconds[0]:.2f} times the LoRA step")
    missed = [
        # The plan has 13.97 GiB without what CUDA takes, so less was not measured.
        (peak[0] < 13.5 * 1024, "nvidia-smi did not see the memory of the step"),
        (peak[0] > 14.5 * 1024, "the step takes more than 14.5 GiB"),
        (seconds[1] > 2 * seconds[0], "a step takes more than twice the LoRA step"),
        # A NaN is not below anything.
        (len(losses) < 40 or not last < first, "the loss does not fall"),
    ]
    missed = [why for bad, why in missed if bad]
    if missed:
        raise RuntimeError(" and ".join(missed))


def download_moe():
    """Gets the weights of the 30B if the disk has room, or only its shape."""
    model, room = "Qwen/Qwen3-30B-A3B", shutil.disk_usage("/tmp").free / 1e9
    print(f"{room:.0f} GB are free in /tmp and the weights take 61", flush=True)
    if not fetch(model, MOE, ["*.json"], 120):
        return
    if room > 70 and fetch(model, MOE, ["*.safetensors"], 600):
        open(f"{MOE}/whole", "w").close()


def unpack():
    """Puts the source of BASE in WORK."""
    print(f"commit {SHA}", flush=True)
    os.makedirs(WORK)
    sh(f"git init -q && git fetch -q --depth 1 {REPO} {BASE} && git checkout -q FETCH_HEAD")


def change():
    """Makes the source in WORK that of SHA."""
    changes = lzma.decompress(base64.b64decode(CHANGES))
    if changes:
        subprocess.run(["git", "apply"], input=changes, cwd=WORK, check=True)


def train(program, cache):
    """Trains `program` with compiled code in the directory `cache` only.
    Returns the seconds until the loss of step 1 and all losses."""
    log = f"{cache}/log"
    # The driver keeps the code it compiles for the GPU in a cache too.
    env = {**os.environ, "XDG_CACHE_HOME": cache, "CUDA_CACHE_PATH": f"{cache}/driver"}
    cmd = ["target/release/frugl", "train", program, "--backend", "cuda"]
    cmd += ["--steps", "50", "--sample", "0", "--log", log]
    start = time.time()
    wait = None
    with subprocess.Popen(cmd, cwd=WORK, env=env, stdout=subprocess.PIPE, text=True) as run:
        for line in run.stdout:
            if wait is None and line.split()[:1] == ["1"]:
                wait = time.time() - start
    if run.returncode != 0 or wait is None:
        raise RuntimeError(f"training {program} failed")
    with open(log) as lines:
        return wait, [json.loads(line)["loss"] for line in lines]


def cache():
    """Trains tiny, then an edit of it on the same cache and on an empty one."""
    with open(f"{WORK}/{TINY}") as f:
        source = f.read()
    ok = True
    for name, (old, new) in EDITS.items():
        assert old in source, f"{TINY} no longer has `{old}`"
        edited = f"{WORK}/examples/tiny/edited.frugl"
        with open(edited, "w") as f:
            f.write(source.replace(old, new))
        with tempfile.TemporaryDirectory() as used, tempfile.TemporaryDirectory() as empty:
            before, _ = train(TINY, used)
            after, losses = train(edited, used)
            alone, want = train(edited, empty)
        same = losses == want and len(want) == 50
        ok &= same
        print(f"{name}: step 1 after {before:.1f} s, after the edit {after:.1f} s", flush=True)
        print(f"  on an empty cache {alone:.1f} s, same losses: {same}", flush=True)
    print(f"RESULT cache: {'ok' if ok else 'FAILED'}", flush=True)
    if not ok:
        failed.append("cache")


def main():
    stages = STAGES.split()
    unpack()
    download = None
    # It takes minutes, in which the rest is built and checked.
    if "q14b" in stages:
        get = ("Qwen/Qwen3-14B", MODEL, ["*.json", "*.safetensors"], 900)
        download = threading.Thread(target=fetch, args=get, daemon=True)
        download.start()
    elif "full4b" in stages:
        get = ("nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16", DORY, ["*.json", "*.safetensors"], 900)
        download = threading.Thread(target=fetch, args=get, daemon=True)
        download.start()
    elif "split30b" in stages:
        download = threading.Thread(target=download_moe, daemon=True)
        download.start()
    sh("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv")
    sh("nvcc --version | tail -2; nproc; cc --version | head -1")
    if not shutil.which("cargo"):
        sh("curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal -q")
        os.environ["PATH"] = os.path.expanduser("~/.cargo/bin") + ":" + os.environ["PATH"]
    # With OpenBLAS the C step runs its default GEMM on Linux.
    sh("apt-get install -y -q libopenblas-dev > /dev/null 2>&1", check=False)
    if "overlap" in stages:
        sh("cargo build --release -q -p frugl-codegen-cuda --example cuda_train")
        shutil.copy(f"{WORK}/{TRAIN}", TRAIN_BASE)
    change()
    if stages not in (["moe"], ["full4b"], ["memory"]):
        sh("cargo build --release -q -p frugl-codegen-cuda --example cuda_train")
    if "test" in stages:
        env = {"FRUGL_CUDA_NVCC": "1", "FRUGL_REQUIRE_TOOLS": "1"}
        run = "-- --test-threads=1 --nocapture"
        stage("test", f"cargo test --release -q -p frugl-codegen-cuda {run}", env)
        stage("test train", f"cargo test --release -q -p frugl-train --test all cuda:: {run}", env)
        stage("test cli", f"cargo test --release -q -p frugl-cli --test cli cuda_backend {run}", env)
    if "memory" in stages:
        env = {"FRUGL_CUDA_NVCC": "1", "FRUGL_REQUIRE_TOOLS": "1"}
        test = "cargo test --release -q -p frugl-train --test all cuda::loading_and_steps_stay"
        stage("memory", f"timeout 600 {test} -- --test-threads=1 --nocapture", env)
    if "cache" in stages:
        sh("cargo build --release -q -p frugl-cli")
        try:
            cache()
        except RuntimeError as e:
            print(f"{e}\nRESULT cache: FAILED", flush=True)
            failed.append("cache")
    if "tiny" in stages:
        stage("tiny", f"{TRAIN} examples/tiny/tiny.frugl")
    if "gpt3m" in stages:
        # The losses of this model are sensitive to rounding: the two steps
        # agree to 1e-6 at first and drift apart over the 200 steps.
        stage("gpt3m", f"{TRAIN} bench/gpt_3m.frugl --tol 5e-2")
    if "gpt2" in stages:
        stage("gpt2", f"{TRAIN} examples/gpt2-124m/gpt2.frugl --text {RHYMES} --steps 8")
    if "torch" in stages:
        sh("python -c 'import torch; print(torch.__version__, torch.cuda.is_available())'", check=False)
        stage("torch 3m", "python bench/torch_gpt.py --device cuda --config 3m")
        stage("torch 124m", "python bench/torch_gpt.py --device cuda --config gpt2-4x64 --steps 12 --warmup 2 --eval-every 10")
    if "driver" in stages:
        driver_only()
    if {"lora", "8gb", "host", "waits"} & set(stages):
        sh("cargo build --release -q -p frugl-cli")
        sh("cargo build --release -q -p frugl-codegen-cuda --example cuda_times")
    if "host" in stages:
        host()
    if "waits" in stages:
        waits()
    if "lora" in stages:
        lora_times("0.6B", 4, 128, "--weights f16 --steps 20")
        lora_times("0.6B", 4, 128, "--weights q4 --steps 20")
        lora_times("0.6B", 2, 2048, "--weights f16 --steps 4 --budget 11000")
        lora_times("8B", 4, 128, "--weights q4 --steps 4")
    if "8gb" in stages:
        lora_times("8B", 4, 512, "--weights q4 --steps 2 --budget 7168")
    if len({"q14b", "split30b", "full4b"} & set(stages)) > 1:
        sys.exit("run q14b, split30b and full4b one at a time")
    if {"devices", "overlap", "free", "q14b", "split30b", "full4b"} & set(stages):
        sh("cargo build --release -q -p frugl-cli")
    if "overlap" in stages:
        result("overlap", overlap)
    if "free" in stages:
        result("free", free)
    if "devices" in stages:
        result("devices", devices, download)
    if "q14b" in stages:
        result("q14b", q14b, download)
    if "split30b" in stages:
        result("split30b", split30b, download)
    if "full4b" in stages:
        result("small4b", small4b)
        result("full4b", full4b, download)
    if "moe" in stages:
        stage("moe", "python scripts/moe_lora_run.py small")
    if failed:
        sys.exit(f"failed: {', '.join(failed)}")


main()
