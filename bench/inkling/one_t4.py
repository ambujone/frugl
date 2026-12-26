"""Teaches Inkling-2-Mini a job on ONE T4 and counts its right answers before
and after. `bench/inkling/kaggle.sh FOLDER` packs this file as a Kaggle kernel.

The job is Banking77: a customer writes to a bank and the model names one of 77
kinds of request. An answer is right if it is the kind to the letter. The
questions of the score are from the test set, which the training never reads.

The marks are below and go to marks.json before anything else runs. The run
stops at the first one that it misses.

    python3 run.py              on Kaggle with a T4
    python3 one_t4.py --tiny DIR
                                a rehearsal on a CPU in a checkout of frugl, with
                                a tiny model of the same shape in DIR. Its weights
                                are random, so what it answers is not marked
"""

import base64
import csv
import json
import lzma
import os
import random
import re
import resource
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time

REPO = "https://github.com/ambujone/frugl"
MODEL = "thinkingmachines/Inkling-2-Mini"
BANK = "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data"
ASK = 'Name the kind of this request to a bank in the style of "card_arrival":\n'
LONGEST = 160  # characters of a request, so that a row of 80 tokens holds it
SHAPE = "--lora 8 --chat --weights q4 --context 80"
STEPS = 400  # of 6 rows, about 31 rows of each kind
BUDGET = "9.4GiB"
MARKS = {
    "GPU MiB free at the start, at least": 14700,
    "host GiB free at the start, at least": 26,
    "disk GB free at the start, at least": 24,
    "GiB on the GPU in the plan, at most": 10.29,
    "GPU MiB in use, at most": 14900,
    "seconds a step, at most": 10,
    "seconds an answer, at most": 20,
    "loss on kept back rows before training, at most": 5.0,
    "answers before training that look like a kind, at least": 50,
    "right answers after training, at least": 60,
    "more right answers than before, at least": 30,
    "minutes in all, at most": 100,
}
TINY = len(sys.argv) == 3 and sys.argv[1] == "--tiny"
QUESTIONS = 6 if TINY else 100  # of the test set
# What a rehearsal on a CPU with random weights cannot reach.
NOT_TINY = {
    "GPU MiB free at the start, at least",
    "host GiB free at the start, at least",
    "disk GB free at the start, at least",
    "loss on kept back rows before training, at most",
    "answers before training that look like a kind, at least",
    "right answers after training, at least",
    "more right answers than before, at least",
}
OUT = tempfile.mkdtemp() if TINY else "/kaggle/working"
WORK = os.getcwd() if TINY else "/tmp/frugl"
FRUGL = f"{WORK}/target/release/frugl"
BACKEND = "c" if TINY else "cuda"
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
    average, up to its last of `lines`. The model may take 15 minutes to load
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
        if now - last > (120 if seen else 900):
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


def rows(name):
    """The requests of a file of Banking77 and their kinds, mixed."""
    path = f"{OUT}/{name}.csv"
    sh(f"curl -sSfL --retry 5 -o {path} {BANK}/{name}.csv")
    with open(path) as f:
        all = [(r["text"].strip(), r["category"]) for r in csv.DictReader(f)]
    all = [r for r in all if len(r[0]) <= LONGEST]
    random.Random(0).shuffle(all)
    return all


def write(path, rows, answers):
    """Writes a conversation a line, with the right answer if `answers`."""
    with open(path, "w") as f:
        for text, kind in rows:
            messages = [{"role": "user", "content": ASK + text}]
            if answers:
                messages.append({"role": "assistant", "content": kind})
            f.write(json.dumps({"messages": messages}) + "\n")


def edit(path, old, new):
    with open(path) as f:
        text = f.read()
    if text.count(old) != 1:
        sys.exit(f"STOP: {path} has no single `{old}`")
    with open(path, "w") as f:
        f.write(text.replace(old, new))


def answers(home, name, load, test):
    """The answers of the model with the params `load` to the questions."""
    path = f"{OUT}/{name}.jsonl"
    # The longest kind has 15 tokens.
    sh(
        f"{FRUGL} sample {home}/score.frugl --load {load} --backend {BACKEND} --rows 1"
        f" --tokenizer {home}/tokenizer.json --prompts {home}/questions.jsonl --temperature 0"
        f" --tokens 20 -o {path}",
        pace(path, "seconds an answer, at most", len(test)),
    )
    with open(path) as f:
        said = [json.loads(line)["text"].strip() for line in f]
    if len(said) != len(test):
        sys.exit(f"STOP: {len(said)} answers to {len(test)} questions")
    for (text, kind), answer in list(zip(test, said))[:5]:
        print(f"  {text!r}: {answer!r}, right is {kind!r}", flush=True)
    right = sum(answer == kind for answer, (_, kind) in zip(said, test))
    print(f"RESULT {name}: {right} of {len(test)} right", flush=True)
    return said, right


def main():
    with open(f"{OUT}/marks.json", "w") as f:
        json.dump(MARKS, f, indent=1)
    print(f"marks in {OUT}/marks.json: {json.dumps(MARKS, indent=1)}", flush=True)
    machine()
    if TINY:
        home = f"{OUT}/model"
        shutil.copytree(sys.argv[2], home)
    else:
        build()

    # The plan needs only the config, so it comes before the download.
    if not TINY:
        os.environ["XDG_CACHE_HOME"] = "/tmp/cache"
    config = f"{home}/config.json" if TINY else MODEL
    train, score = f"{OUT}/train.frugl", f"{OUT}/score.frugl"
    sh(f"{FRUGL} new {config} -o {train} {SHAPE} --batch 6")
    sh(f"{FRUGL} new {config} -o {score} {SHAPE} --batch 1")
    out = sh(f"{FRUGL} plan {train} --backend cuda --budget {BUDGET}")
    needs = float(re.search(r"on a CUDA GPU ([\d.]+) ([GM])iB in all", out)[1])
    needs /= 1024 if "MiB in all" in out else 1
    mark("GiB on the GPU in the plan, at most", needs)

    asked, learned = rows("test")[:QUESTIONS], rows("train")
    known = {text for text, _ in asked}
    learned = [r for r in learned if r[0] not in known]
    if not TINY:
        home = sh(f"{FRUGL} download {MODEL}").strip().split("\n")[-1]
    write(f"{home}/questions.jsonl", asked, False)
    write(f"{home}/val.jsonl", learned[:60], True)
    write(f"{home}/train.jsonl", learned[60:], True)
    for program in [train, score]:
        shutil.copy(program, home)
    train = f"{home}/train.frugl"
    edit(train, "lr = 1e-3", "lr = 3e-4")
    steps = 6 if TINY else STEPS
    edit(train, "every 50 on", f"every {steps // 2} on")
    if not TINY:
        # The published file and the ones below go to the same reader.
        sh(f"ls -l {home}")

    index = f"{home}/model.safetensors.index.json"
    start = index if os.path.exists(index) else f"{home}/model.safetensors"
    before, right = answers(home, "before", start, asked)
    kinds = sum(bool(re.fullmatch(r"[A-Za-z]+(_[A-Za-z']+)+\??", a)) for a in before)
    mark("answers before training that look like a kind, at least", kinds)

    log, lora = f"{OUT}/steps.jsonl", f"{OUT}/lora.safetensors"
    slow = pace(log, "seconds a step, at most", steps)
    loss = "loss on kept back rows before training, at most"

    def wrong(out):
        """Asks for the loss before the first step, then for the pace."""
        val = re.search(r"val ([\d.]+)", "".join(out))
        if val and float(val[1]) > MARKS[loss] and not (TINY and loss in NOT_TINY):
            return loss, float(val[1])
        return slow(out)

    out = sh(
        f"{FRUGL} train {train} --backend {BACKEND} --steps {steps} --sample 0"
        f" --budget {BUDGET} --tokenizer {home}/tokenizer.json --log {log} --save {lora}",
        wrong,
    )
    vals = [float(v) for v in re.findall(r"val ([\d.]+)", out)]
    print(f"RESULT loss on the rows kept back: {vals}", flush=True)
    mark(loss, vals[0])
    with open(log) as f:
        at = [json.loads(line)["seconds"] for line in f]
    took = sorted(b - a for a, b in zip(at[1:], at[2:]))
    mark("seconds a step, at most", took[len(took) // 2])

    _, after = answers(home, "after", lora, asked)
    mark("right answers after training, at least", after)
    mark("more right answers than before, at least", after - right)
    mark("minutes in all, at most", (time.time() - START) / 60)
    end = "The rehearsal is through" if TINY else "GO, on one GPU"
    print(f"{end}: {right} of {len(asked)} right before and {after} after", flush=True)


main()
