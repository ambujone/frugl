"""Does LoRA on the experts of a mixture pay? Runs on a machine with an NVIDIA
GPU, in a checkout of frugl.

    python3 scripts/moe_lora_run.py small   one or two T4s
    python3 scripts/moe_lora_run.py 30b     one 24 GB card

small   wikimind-moe-3B-A0.9B learns to sort Banking77's questions to a bank
        into 77 kinds, with LoRA of rank 16 on its attention or of rank 4 on
        its attention and every expert, each at two learning rates. The rate is picked
        by the loss on rows kept back. The score is on 500 questions of the
        test set. LoRA on the experts pays if it gets 15 more of them right
        or more. The run fails if the loss before training is not near the one
        transformers gives or if no question is right.
        `scripts/kaggle-cuda.sh moe` runs it. It stops after 22 minutes and
        trains for as long as leaves time for the score.
30b     Qwen3-30B-A3B with LoRA of rank 4 on the attention and every expert,
        on one row of 1,024 tokens. Everything that can fail is tried before
        the download of 61 GB. The run stops at the first step that takes
        over 10 s and each part at its limit:

            the machine: GPU, disk, memory and tools     1 minute
            build frugl                                  8 minutes
            write the program and plan it                2 minutes
            compile the step and time it on zeros        8 minutes
            download the model and the data             20 minutes
            load the model and train 20 steps           15 minutes

        That is 54 minutes at the most.
"""

import csv
import json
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

FRUGL = "target/release/frugl"
BANK = "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data"
DOLLY = (
    "https://huggingface.co/datasets/databricks/databricks-dolly-15k/resolve/main/"
    "databricks-dolly-15k.jsonl"
)
SECONDS = 240  # of training for each of the four runs, at the most
SCORING = 240  # seconds kept for the scores
SMALL = 22 * 60  # seconds that `small` takes at the most
SLOW = 10  # seconds of a step that end the 30B run
BUDGET = 22016  # MiB for the 30B step, 21.5 GiB
STEPS = 20  # of the 30B run
# The losses of the small model before training, as transformers gives them with
# bf16 weights: on PROSE as the replies and on the rows kept back. A model that
# knows nothing has ln(151936) = 11.9 on both. q4 weights moved them by up to
# 0.4 on a CPU.
UNTRAINED = {"plain English": 3.25, "the job": 8.35}
NEAR = 0.8
PROSE = [
    "The capital of France is Paris, and the capital of Italy is Rome.",
    "Water boils at one hundred degrees Celsius at sea level.",
    "She opened the door and walked slowly into the dark room.",
    "The company said on Monday that it would close two of its factories.",
    "Plants use sunlight to turn water and carbon dioxide into sugar.",
    "He put the book back on the shelf and went to bed.",
    "The train leaves the station every morning at half past seven.",
    "In the winter the days are short and the nights are long.",
]
START = time.time()


def sh(cmd, gpu=0, check=True, limit=None, watch=None):
    """Runs a command on one GPU for at most `limit` seconds, prints what it
    prints at once and returns that. `watch` gets a function that stops it."""
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)}
    start = time.time()
    limit = limit or max(SMALL - (start - START), 0)
    print(f"$ {cmd}", flush=True)
    # A group of its own, so that what the shell started stops too.
    run = subprocess.Popen(
        cmd,
        shell=True,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    )
    why = []

    def stop(reason):
        why.append(reason)
        try:
            os.killpg(run.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass

    timer = threading.Timer(limit, stop, [f"it took over {limit / 60:.1f} minutes"])
    timer.start()
    if watch:
        threading.Thread(target=watch, args=(stop, run), daemon=True).start()
    out = []
    for line in run.stdout:
        out.append(line)
        print(line, end="", flush=True)
    code = run.wait()
    timer.cancel()
    took = time.time() - start
    print(f"[{took:.0f} s, exit {code}: {cmd[:100]}]", flush=True)
    if why:
        print(f"stopped, since {why[0]}: {cmd[:100]}", flush=True)
    if check and code != 0:
        sys.exit(f"`{cmd}` failed")
    return "".join(out)


def step_ms(log):
    """The median time of the steps in a `--log` file but the first two."""
    with open(log) as f:
        at = [json.loads(line)["seconds"] for line in f]
    took = sorted(b - a for a, b in zip(at[2:], at[3:]))
    return took[len(took) // 2] * 1e3


def edit(path, changes):
    with open(path) as f:
        text = f.read()
    for old, new in changes:
        assert text.count(old) == 1, f"{path} has no single `{old}`"
        text = text.replace(old, new)
    with open(path, "w") as f:
        f.write(text)


def small():
    gpus = len(sh("nvidia-smi --query-gpu=name --format=csv,noheader").split("\n")) - 1
    sh("cargo build --release -q -p frugl-cli")
    dir = tempfile.mkdtemp()
    job = f"{dir}/job"
    for name in ["train", "test"]:
        sh(f"curl -sSfL -o {dir}/{name}.csv {BANK}/{name}.csv")
    sh(
        f"{FRUGL} new {dir}/train.csv --job answers --text text --label category"
        f" --model wikimind/wikimind-moe-3B-A0.9B --context 64 -o {job}"
    )
    # This base model never learned <|im_end|>. Its row in the frozen head is that
    # of 296 other tokens, so no LoRA can teach it to end a reply. With the ids
    # exchanged a reply ends with the token that ended its training texts.
    ends = ['"<|endoftext|>"', '"<|im_end|>"', '"<|swap|>"']
    edit(f"{job}/tokenizer.json", [(ends[0], ends[2]), (ends[1], ends[0]), (ends[2], ends[1])])
    # The programs differ in the targets and the rate only.
    ways = {"attention": "--lora 16", "experts": "--lora 4 --lora-targets all"}
    runs = [(way, rate) for way in ways for rate in ["1e-3", "3e-4"]]
    for way, rate in runs:
        program = f"{job}/{way}-{rate}.frugl"
        sh(f"{FRUGL} new {job}/config.json -o {program} --chat --batch 8 --context 64 {ways[way]}")
        edit(program, [("lr = 1e-3", f"lr = {rate}"), ("on val batches 10;", "on val batches 25;")])
    with open(f"{job}/val.jsonl") as f:
        kept = f.read()
    # The first runs score plain English, which a wrong model cannot guess.
    write_chats(f"{job}/val.jsonl", [("Write a sentence.", text) for text in PROSE] * 25)
    ms, english = {}, []
    began = time.time()

    def first(gpu):
        for way in list(ways)[gpu :: min(gpus, 2)]:
            log = f"{job}/{way}.log"
            path = f"{job}/{way}-1e-3.frugl --tokenizer {job}/tokenizer.json --log {log}"
            train = f"{FRUGL} train {path} --backend cuda --weights q4 --steps 12 --sample 0"
            out = sh(train, gpu, check=False)
            if "12 steps in" in out:
                ms[way] = step_ms(log)
                english.append(float(re.search(r"val ([\d.]+)", out)[1]))

    both(first, gpus)
    if len(ms) < len(ways):
        sys.exit("a first run failed")
    untrained("plain English", english)
    with open(f"{job}/val.jsonl", "w") as f:
        f.write(kept)
    # Each of the four runs takes about as long to start as the first ones
    # did, and the scores need time too.
    turns = 2 if gpus > 1 else 4
    start = (time.time() - began) * 2 / turns
    seconds = min(SECONDS, (SMALL - SCORING - (time.time() - START)) / turns - start)
    if seconds < 60:
        sys.exit(f"{seconds:.0f} s are left to train each program, too few to compare them")
    # As many steps for each, so that all learn from the same rows.
    steps = min(1200, int(seconds * 1e3 / max(ms.values())))
    print(f"RESULT steps: {steps} of 8 rows, {ms['attention']:.0f} and {ms['experts']:.0f} ms")
    for way, rate in runs:
        edit(
            f"{job}/{way}-{rate}.frugl",
            [("eval      every 50 on", f"eval      every {steps} on")],
        )
    losses, before = {}, []

    def train(gpu):
        for way, rate in runs[gpu :: min(gpus, 2)]:
            path = f"{job}/{way}-{rate}"
            out = sh(
                f"{FRUGL} train {path}.frugl --backend cuda --weights q4 --steps {steps}"
                f" --sample 0 --tokenizer {job}/tokenizer.json --save {path}.safetensors",
                gpu,
                check=False,
            )
            vals = re.findall(r"val ([\d.]+)", out)
            # The first is from before the training.
            if f"{steps} steps in" in out and len(vals) == 2:
                before.append(float(vals[0]))
                losses[way, rate] = float(vals[-1])

    both(train, gpus)
    untrained("the job", before)
    with open(f"{dir}/test.csv") as f:
        rows = list(csv.DictReader(f))
    random.Random(0).shuffle(rows)
    write_chats(f"{job}/val.jsonl", [(r["text"].strip(), r["category"]) for r in rows[:500]])
    best = {
        way: min((losses[w, r], r) for w, r in losses if w == way)
        for way in ways
        if any(w == way for w, _ in losses)
    }

    scores = {}

    def score(gpu):
        for way in list(best)[gpu :: min(gpus, 2)]:
            path = f"{job}/{way}-{best[way][1]}"
            # Both have the same model before training, so one asks it.
            once = "" if way == "attention" else " --no-untrained"
            out = sh(
                f"{FRUGL} score {path}.frugl --load {path}.safetensors --backend cuda"
                f" --weights q4 --tokenizer {job}/tokenizer.json{once}",
                gpu,
                check=False,
            )
            right = re.search(r"^(\d+ of \d+) right", out, re.M)
            if right:
                scores[way] = right[1]

    both(score, gpus)
    for (way, rate), loss in sorted(losses.items()):
        print(f"RESULT {way} at {rate}: loss {loss} on the rows kept back")
    for way, right in scores.items():
        print(f"RESULT {way} at {best[way][1]}: {right} questions right")
    if len(losses) < len(runs) or len(scores) < len(ways):
        sys.exit("a run failed")
    for way, right in scores.items():
        if right.startswith("0 "):
            sys.exit(f"{way}: no question is right, so the scores compare nothing")


def untrained(what, losses):
    """Stops unless the losses before training are close to the reference."""
    want = UNTRAINED[what]
    print(f"RESULT untrained on {what}: loss {losses}, transformers {want}", flush=True)
    if any(abs(loss - want) > NEAR for loss in losses):
        sys.exit(f"the model is wrong before any training: its loss on {what} is not near {want}")


def both(work, gpus):
    """Runs `work` on each of up to two GPUs at once."""
    threads = [threading.Thread(target=work, args=(gpu,)) for gpu in range(min(gpus, 2))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()


def big():
    ask = "nvidia-smi -i 0 --query-gpu=name,memory.total,memory.free --format=csv,noheader,nounits"
    name, total, free = sh(ask, limit=30).strip().split(", ")
    for tool, what in [("cargo", "Rust from https://rustup.rs"), ("nvcc", "the CUDA toolkit")]:
        if not shutil.which(tool):
            sys.exit(f"there is no `{tool}` on the PATH. Install {what} or rent a machine with it")
    cache = os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache")
    os.makedirs(cache, exist_ok=True)
    model = "Qwen/Qwen3-30B-A3B"
    here = f"{cache}/frugl/hf/{model}"
    have = sum(f.stat().st_size for f in os.scandir(here)) / 1e9 if os.path.isdir(here) else 0
    disk, memory = shutil.disk_usage(cache).free / 1e9, host_memory()
    print(f"{name}: {free} of {total} MiB free, {disk:.0f} GB of disk, {memory:.0f} GiB of memory")
    if disk + have < 70:
        sys.exit(f"{cache} has {disk:.0f} GB free and the model needs {70 - have:.0f} GB")
    if memory < 24:
        sys.exit(f"{memory:.0f} GiB of memory are free and loading the model needs 24 GiB")

    build = "cargo build --release -q -p"
    sh(f"{build} frugl-cli && {build} frugl-codegen-cuda --example cuda_times", limit=480)

    dir = tempfile.mkdtemp()
    program = f"{dir}/experts.frugl"
    lora = "--lora 4 --lora-targets all --batch 1 --context 1024"
    sh(f"{FRUGL} new {model} -o {program} --chat --weights q4 {lora}", limit=30)
    out = sh(f"{FRUGL} plan {program} --backend cuda --weights q4 --budget {BUDGET}MiB", limit=90)
    needs = float(re.search(r"on a CUDA GPU ([\d.]+) GiB in all", out)[1]) * 1024
    print(f"RESULT 30b planned: {needs:.0f} MiB, {free} MiB are free", flush=True)
    if needs > int(free):
        sys.exit("the GPU has too little memory free for the plan")

    # With weights of zero all tokens pick the same experts. This spreads them
    # over all, so that the step makes as many calls as a real one or more.
    timing = shutil.copy(program, f"{dir}/timing.frugl")
    spread = "cos(arange(T).reshape(T, 1) * 37.0 + arange(E) * 11.0)"
    logits = "h @ m.router_w[l].T"
    edit(timing, [(f"softmax({logits}, -1)", f"softmax({logits} + {spread}, -1)")])
    times = "target/release/examples/cuda_times"
    out = sh(f"{times} {timing} --weights q4 --budget {BUDGET} --steps 2", limit=480)
    ms = float(re.search(r"([\d.]+) ms a step", out)[1])
    print(f"RESULT 30b on zeros: {ms:.0f} ms a step", flush=True)
    if ms > SLOW * 1e3:
        sys.exit("a step is too slow, so the model is not downloaded")

    until = time.time() + 1200
    # The program reads the weights from its own directory.
    home = sh(f"{FRUGL} download {model}", limit=1200).strip().split("\n")[-1]
    sh(f"curl -sSfL {DOLLY} -o {dir}/dolly.jsonl", limit=max(until - time.time(), 1))
    with open(f"{dir}/dolly.jsonl") as f:
        rows = [json.loads(line) for line in f]
    # Rows of more than 1,024 tokens, so that each step computes all of them.
    rows = [(f"{r['instruction']}\n{r['context']}".strip(), r["response"]) for r in rows]
    rows = [r for r in rows if len(r[0]) < 2500 and len(r[0]) + len(r[1]) > 6000]
    random.Random(0).shuffle(rows)
    for name, part in [("train", rows[2:]), ("val", rows[:2])]:
        write_chats(f"{home}/{name}.jsonl", part)
    program = shutil.copy(program, home)
    edit(program, [("every 50 on val batches 10;", "every 1000 on val batches 2;")])
    log = f"{dir}/log"
    most = [0]
    out = sh(
        f"{FRUGL} train {program} --backend cuda --weights q4 --budget {BUDGET}MiB --steps {STEPS}"
        f" --sample 0 --tokenizer {home}/tokenizer.json --log {log} --save {dir}/lora.safetensors",
        limit=900,
        watch=lambda stop, run: follow(log, stop, run, most),
    )
    if f"{STEPS} steps in" not in out:
        sys.exit("the training failed")
    host = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 2**20
    print(
        f"RESULT 30b: {step_ms(log):.0f} ms a step, {most[0]} MiB of GPU memory at the most and"
        f" {needs:.0f} planned, {host:.1f} GiB of host memory,"
        f" {(time.time() - START) / 60:.0f} minutes"
    )


def host_memory():
    """The GiB of memory that a program can still take, also in a container."""
    with open("/proc/meminfo") as f:
        free = int(re.search(r"MemAvailable:\s+(\d+)", f.read())[1]) / 2**20
    try:
        with open("/sys/fs/cgroup/memory.max") as most:
            free = min(free, int(most.read()) / 2**30)
    except (OSError, ValueError):
        pass  # no container, or one without a limit
    return free


def follow(log, stop, run, most):
    """Prints the time of each step in `log` as it ends and the GPU memory in
    use, keeps the most of that and stops the run at a slow step."""
    seen, last = 0, None
    while run.poll() is None:
        query = "nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0"
        used = subprocess.run(query, shell=True, capture_output=True, text=True).stdout
        most[0] = max([most[0], *map(int, used.split()[:1])])
        lines = []
        if os.path.exists(log):
            with open(log) as f:
                lines = f.read().split("\n")[:-1]
        at = [json.loads(line) for line in lines]
        for a, b in zip(at[max(seen - 1, 0) :], at[max(seen, 1) :]):
            took = b["seconds"] - a["seconds"]
            print(f"RESULT step {b['step']}: {took:.2f} s, {most[0]} MiB in use", flush=True)
            # The first step also loads the kernels.
            if b["step"] > 1 and took > SLOW:
                stop(f"step {b['step']} took {took:.1f} s")
        if len(at) > seen:
            seen, last = len(at), time.time()
        # After the last step the run saves, which takes as long as the disk needs.
        done = at[-1]["step"] if at else 0
        if 1 <= done < STEPS and time.time() - last > SLOW:
            stop(f"step {done + 1} takes over {SLOW} s")
        time.sleep(0.5)


def write_chats(path, rows):
    """Writes a conversation for each question and its answer."""
    with open(path, "w") as f:
        for asked in rows:
            roles = zip(["user", "assistant"], asked)
            messages = [{"role": role, "content": text} for role, text in roles]
            f.write(json.dumps({"messages": messages}) + "\n")


stages = {"small": small, "30b": big}
if sys.argv[1:] not in [[name] for name in stages]:
    sys.exit(__doc__)
stages[sys.argv[1]]()
