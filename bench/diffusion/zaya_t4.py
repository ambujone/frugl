"""Teaches ZAYA1.5-8B-Diffusion (created 2026-12-09) a support job on ONE T4
with LoRA, then lets it write the kind of each request 16 tokens a pass.

The job is Banking77: a customer writes to a bank and the model names one of 77
kinds of request. The training text is requests and their kinds, and the
model learns the next token and the guesses of each block of 16 tokens at once.
The questions of the score are from the test set, which the training never
reads. `frugl sample` writes by blocks and says how many tokens came in how
many passes of the model.

The marks are below and go to marks.json before anything else runs. The run
stops at the first one that it misses.

    KAGGLE_USERNAME=you bench/inkling/kaggle.sh FOLDER bench/diffusion/zaya_t4.py
    kaggle kernels push -p FOLDER --accelerator NvidiaTeslaT4 -t 2400

    python3 bench/diffusion/zaya_t4.py --tiny
                                a rehearsal on a CPU in a checkout of frugl,
                                with a tiny ZAYA of the same kind that it
                                makes itself. Its weights are random, so
                                what it learns and answers is not marked
"""

import base64
import csv
import json
import lzma
import os
import random
import re
import resource
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time

REPO = "https://github.com/ambujone/frugl"
MODEL = "Zyphra/ZAYA1.5-8B-Diffusion"  # created 2026-12-09, 19.0 GB
BANK = "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data"
LONGEST = 160  # characters of a request
STEPS = 60  # of one row of 512 tokens, about 17 requests each
BUDGET = "14GiB"
MARKS = {
    "GPU MiB free at the start, at least": 14700,
    "host GiB free at the start, at least": 24,
    "disk GB free at the start, at least": 24,
    "GiB on the GPU in the plan, at most": 14.0,
    "GPU MiB in use, at most": 14900,
    # Both losses added. A model whose weights were read wrongly starts at
    # about 2 ln(V) = 25.
    "loss on kept back rows before training, at most": 12.0,
    "loss on kept back rows after training, at most this part of the one before": 0.9,
    "seconds a step, at most": 15,
    "right kinds after training, at least": 4,
    "tokens a pass when writing by blocks, at least": 1.5,
    "minutes in all, at most": 40,
}
TINY = sys.argv[1:] == ["--tiny"]
QUESTIONS = 3 if TINY else 12  # of the test set
# What a rehearsal on a CPU with random weights cannot reach.
NOT_TINY = {
    "GPU MiB free at the start, at least",
    "host GiB free at the start, at least",
    "disk GB free at the start, at least",
    "loss on kept back rows before training, at most",
    "loss on kept back rows after training, at most this part of the one before",
    "right kinds after training, at least",
    "tokens a pass when writing by blocks, at least",
}
OUT = tempfile.mkdtemp() if TINY else "/kaggle/working"
WORK = os.getcwd() if TINY else "/tmp/frugl"
FRUGL = f"{WORK}/target/release/frugl"
BACKEND = "c" if TINY else "cuda"
CONTEXT = 64 if TINY else 512
START = time.time()
found = {}


def mark(name, value):
    """Writes `value` down and stops the run if it misses the mark `name`."""
    most = MARKS[name]
    ok = value >= most if name.endswith("at least") else value <= most
    skipped = TINY and name in NOT_TINY
    found[name] = {"mark": most, "found": value, "ok": ok or skipped}
    with open(f"{OUT}/results.json", "w") as f:
        json.dump(found, f, indent=1)
    said = "not marked in a rehearsal" if skipped else "ok" if ok else "MISSED"
    print(f"RESULT {name} {most}: {value:.4g}, {said}", flush=True)
    if not ok and not skipped:
        sys.exit(f"STOP: {name} {most}, found {value:.4g}")


def used():
    """The MiB in use on the GPU."""
    if TINY:
        return 0
    ask = "nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits"
    return int(subprocess.run(ask, shell=True, capture_output=True, text=True).stdout.split()[0])


def sh(cmd, slow=None):
    """Runs a command, prints what it prints and returns that. `slow` is asked
    each second, with the lines so far, for a mark that the command misses and
    its value."""
    print(f"$ {cmd}", flush=True)
    start = time.time()
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "0"}
    run = subprocess.Popen(
        cmd,
        shell=True,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    )
    out, missed, most = [], [], [0]

    def watch():
        while run.poll() is None:
            most[0] = max(most[0], used())
            late = (time.time() - START) / 60
            miss = slow and slow(list(out))
            if late > MARKS["minutes in all, at most"]:
                miss = ("minutes in all, at most", late)
            if most[0] > MARKS["GPU MiB in use, at most"]:
                miss = ("GPU MiB in use, at most", most[0])
            if miss:
                missed.append(miss)
                os.killpg(run.pid, signal.SIGKILL)
                return
            time.sleep(1)

    watcher = threading.Thread(target=watch)
    watcher.start()
    for line in run.stdout:
        out.append(line)
        print(line, end="", flush=True)
    code = run.wait()
    watcher.join()
    host = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 2**20
    print(
        f"[{time.time() - start:.0f} s, exit {code}, {most[0]} MiB of the GPU,"
        f" {host:.2f} GiB of host memory at the most so far]",
        flush=True,
    )
    if missed:
        mark(*missed[0])
    if code != 0:
        sys.exit(f"STOP: `{cmd}` failed")
    return "".join(out)


def pace(path, name, lines):
    """Asks if the lines of the file `path` come slower than the mark `name` on
    average, up to its last of `lines`. The model may take 10 minutes to load
    and a line 2 minutes, in which a loss on the rows kept back is computed."""
    seen, first, last = 0, 0, time.time()

    def slow(_):
        nonlocal seen, first, last
        have, now = 0, time.time()
        if os.path.exists(path):
            with open(path, "rb") as f:
                have = f.read().count(b"\n")
        if have > seen:
            first = first or now
            seen, last = have, now
        if seen >= lines:
            return None
        if now - last > (120 if seen else 600):
            return name, now - last
        each = (last - first) / max(seen - 1, 1)
        return (name, each) if seen > 5 and each > MARKS[name] else None

    return slow


def machine():
    with open("/proc/meminfo") as f:
        host = int(re.search(r"MemAvailable:\s+(\d+)", f.read())[1]) / 2**20
    disk = shutil.disk_usage("/tmp").free / 1e9
    free = 0
    if not TINY:
        out = sh("nvidia-smi -i 0 --query-gpu=name,memory.free --format=csv,noheader,nounits; nproc")
        free = int(re.search(r", (\d+)", out)[1])
    mark("GPU MiB free at the start, at least", free)
    mark("host GiB free at the start, at least", host)
    mark("disk GB free at the start, at least", disk)


def build():
    """Builds the frugl of the commit SHA: BASE from GitHub with CHANGES."""
    print(f"commit {SHA}", flush=True)
    if not shutil.which("cargo"):
        sh("curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal -q")
        os.environ["PATH"] = os.path.expanduser("~/.cargo/bin") + ":" + os.environ["PATH"]
    get = f"git fetch -q --depth 1 {REPO} {BASE} && git checkout -q FETCH_HEAD"
    sh(f"git init -q {WORK} && cd {WORK} && {get}")
    changes = lzma.decompress(base64.b64decode(CHANGES))
    subprocess.run(["git", "apply"], input=changes, cwd=WORK, check=True)
    sh(f"cd {WORK} && cargo build --release -q -p frugl-cli")


def stand_in(home):
    """A tiny ZAYA with draft heads in `home`: its config, a byte-level
    tokenizer and random weights under the names of the published files."""
    os.makedirs(home)
    with open("crates/frugl-train/tests/zaya_config.json") as f:
        config = json.load(f)
    config["vocab_size"] = 257
    config["single_forward"] = {"block_size": 16, "draft_head_type": "dspark_markov", "markov_rank": 8}
    with open(f"{home}/config.json", "w") as f:
        json.dump(config, f)
    # The 256 bytes as GPT-2 writes them, then the token that ends a text.
    shown = [*range(33, 127), *range(161, 173), *range(174, 256)]
    chars = [chr(b) if b in shown else chr(256 + sum(c not in shown for c in range(b))) for b in range(256)]
    vocab = {c: i for i, c in enumerate(chars)} | {"<|endoftext|>": 256}
    level = {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": True}
    end = {"id": 256, "content": "<|endoftext|>", "special": True, "single_word": False}
    end |= {"lstrip": False, "rstrip": False, "normalized": False}
    tokenizer = {
        "version": "1.0",
        "added_tokens": [end],
        "normalizer": None,
        "pre_tokenizer": level,
        "post_processor": None,
        "decoder": level,
        "model": {"type": "BPE", "unk_token": None, "vocab": vocab, "merges": []},
    }
    with open(f"{home}/tokenizer.json", "w") as f:
        json.dump(tokenizer, f)
    # frugl starts the params of a program without weights from their
    # initial values. One step of it and an export give the weights.
    gen = f"{home}/gen.frugl"
    sh(f"{FRUGL} new {home}/config.json --batch 1 --context {CONTEXT} -o {gen}")
    edit(gen, '  model     Zaya from "model.safetensors";', "  model     Zaya;")
    text = f"{home}/gen.txt"
    with open(text, "w") as f:
        f.write("Request: where is my card?\nKind: card_arrival\n\n" * 40)
    for name in ["train", "val"]:
        sh(f"{FRUGL} encode {text} --tokenizer {home}/tokenizer.json -o {home}/{name}.bin")
    sh(f"cd {home} && {FRUGL} train gen.frugl --steps 1 --sample 0 --save start.ck")
    sh(f"{FRUGL} export {gen} --load {home}/start.ck -o {home}/model.safetensors")


def rows(name):
    """The requests of a file of Banking77 and their kinds, mixed."""
    if TINY:
        kinds = ["card_arrival", "lost_or_stolen_card", "exchange_rate", "top_up_failed"]
        return [(f"I have a question number {i} about my account", kinds[i % 4]) for i in range(40)]
    path = f"{OUT}/{name}.csv"
    sh(f"curl -sSfL --retry 5 -o {path} {BANK}/{name}.csv")
    with open(path) as f:
        all = [(r["text"].strip(), r["category"]) for r in csv.DictReader(f)]
    all = [r for r in all if len(r[0]) <= LONGEST]
    random.Random(0).shuffle(all)
    return all


def edit(path, old, new):
    with open(path) as f:
        text = f.read()
    if text.count(old) != 1:
        sys.exit(f"STOP: {path} has no single `{old}`")
    with open(path, "w") as f:
        f.write(text.replace(old, new))


def ask(text):
    return f"Request: {text}\nKind:"


def answers(home, name, load, test):
    """The kinds that the model with the params `load` writes for the
    requests, and the tokens and the passes that it took."""
    right, tokens, passes = 0, 0, 0
    for text, kind in test:
        out = sh(
            f"{FRUGL} sample {home}/tune.frugl --load {load} --backend {BACKEND}"
            f" --tokenizer {home}/tokenizer.json --prompt {shlex.quote(ask(text))}"
            " --temperature 0 --tokens 16"
        )
        n, k = map(int, re.search(r"note: the model wrote (\d+) tokens in (\d+) passes", out).groups())
        tokens, passes = tokens + n, passes + k
        said = out.split(ask(text), 1)[-1].strip().split("\n")[0].strip()
        right += said == kind
        print(f"  {text!r}: {said!r}, right is {kind!r}", flush=True)
    print(f"RESULT {name}: {right} of {len(test)} right, {tokens} tokens in {passes} passes", flush=True)
    return right, tokens / max(passes, 1)


def main():
    with open(f"{OUT}/marks.json", "w") as f:
        json.dump(MARKS, f, indent=1)
    print(f"marks in {OUT}/marks.json: {json.dumps(MARKS, indent=1)}", flush=True)
    machine()
    if TINY:
        home = f"{OUT}/model"
        stand_in(home)
    else:
        build()
        os.environ["XDG_CACHE_HOME"] = "/tmp/cache"

    # The plan needs only the config, so it comes before the download.
    config = f"{home}/config.json" if TINY else MODEL
    tune = f"{OUT}/tune.frugl"
    sh(f"{FRUGL} new {config} -o {tune} --lora 16 --weights q4 --batch 1 --context {CONTEXT}")
    out = sh(f"{FRUGL} plan {tune} --backend cuda --budget {BUDGET}")
    needs = float(re.search(r"on a CUDA GPU ([\d.]+) ([GM])iB in all", out)[1])
    needs /= 1024 if "MiB in all" in out else 1
    mark("GiB on the GPU in the plan, at most", needs)

    asked, learned = rows("test")[:QUESTIONS], rows("train")
    if not TINY:
        home = sh(f"{FRUGL} download {MODEL}").strip().split("\n")[-1]
    kept = min(300, len(learned) // 4)
    for name, part in [("val", learned[:kept]), ("train", learned[kept:])]:
        with open(f"{home}/{name}.txt", "w") as f:
            f.writelines(f"{ask(text)} {kind}\n\n" for text, kind in part)
        sh(f"{FRUGL} encode {home}/{name}.txt --tokenizer {home}/tokenizer.json -o {home}/{name}.bin")
    shutil.copy(tune, home)
    steps = 6 if TINY else STEPS
    edit(f"{home}/tune.frugl", "every 50 on val batches 10", f"every {steps // 2} on val batches 4")

    index = f"{home}/model.safetensors.index.json"
    start = index if os.path.exists(index) else f"{home}/model.safetensors"
    log, lora = f"{OUT}/steps.jsonl", f"{OUT}/lora.safetensors"
    slow = pace(log, "seconds a step, at most", steps)
    out = sh(
        f"cd {home} && {FRUGL} train tune.frugl --backend {BACKEND} --steps {steps} --sample 0"
        f" --budget {BUDGET} --tokenizer tokenizer.json --log {log} --save {lora}",
        slow,
    )
    vals = [float(v) for v in re.findall(r"val ([\d.]+)", out)]
    print(f"RESULT loss on the rows kept back: {vals}", flush=True)
    mark("loss on kept back rows before training, at most", vals[0])
    mark("loss on kept back rows after training, at most this part of the one before", vals[-1] / vals[0])
    with open(log) as f:
        at = [json.loads(line)["seconds"] for line in f]
    took = sorted(b - a for a, b in zip(at[1:], at[2:]))
    mark("seconds a step, at most", took[len(took) // 2])

    right, each = answers(home, "after", lora, asked)
    mark("right kinds after training, at least", right)
    mark("tokens a pass when writing by blocks, at least", each)
    mark("minutes in all, at most", (time.time() - START) / 60)
    end = "The rehearsal is through" if TINY else "GO, on one T4"
    print(f"{end}: {right} of {len(asked)} right, {each:.2f} tokens a pass", flush=True)


main()
