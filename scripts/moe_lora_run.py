"""Does LoRA on the experts of a mixture pay? Runs on a machine with an NVIDIA
GPU, in a checkout of frugl.

    python3 scripts/moe_lora_run.py small   one or two T4s, about 25 minutes
    python3 scripts/moe_lora_run.py 30b     one 24 GB card

small   wikimind-moe-3B-A0.9B learns to sort Banking77's questions to a bank
        into 77 kinds, with LoRA of rank 16 on its attention or of rank 4 on
        its attention and every expert, each at two learning rates. The rate is picked
        by the loss on rows kept back. The score is on 500 questions of the
        test set. LoRA on the experts pays if it gets 15 more of them right
        or more. `scripts/kaggle-cuda.sh moe` runs it.
30b     Qwen3-30B-A3B with LoRA of rank 4 on the attention and every expert:
        the plan and 20 steps on one row of 1,024 tokens, then 10 steps on
        the attention only at 4 x 128 tokens, which took 4.94 s each on an
        A10. It downloads 61 GB and needs 70 GB of disk and 24 GB of memory
        besides the GPU's.
"""

import csv
import json
import os
import random
import re
import resource
import shutil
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
SECONDS = 240  # of training for each of the four runs


def sh(cmd, gpu=0, check=True):
    """Runs a command on one GPU, prints it with what it prints and returns that."""
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)}
    start = time.time()
    print(f"$ {cmd}", flush=True)
    run = subprocess.run(
        cmd, shell=True, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
    )
    took = time.time() - start
    print(f"{run.stdout}[{took:.0f} s, exit {run.returncode}: {cmd[:100]}]", flush=True)
    if check and run.returncode != 0:
        sys.exit(f"`{cmd}` failed")
    return run.stdout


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
    # The programs differ in the targets and the rate only.
    ways = {"attention": "--lora 16", "experts": "--lora 4 --lora-targets all"}
    runs = [(way, rate) for way in ways for rate in ["1e-3", "3e-4"]]
    for way, rate in runs:
        program = f"{job}/{way}-{rate}.frugl"
        sh(f"{FRUGL} new {job}/config.json -o {program} --chat --batch 8 --context 64 {ways[way]}")
        edit(program, [("lr = 1e-3", f"lr = {rate}"), ("on val batches 10;", "on val batches 25;")])
    ms = {}
    for way in ways:
        first = f"{job}/{way}-1e-3.frugl --tokenizer {job}/tokenizer.json --log {job}/{way}.log"
        sh(f"{FRUGL} train {first} --backend cuda --weights q4 --steps 12 --sample 0")
        ms[way] = step_ms(f"{job}/{way}.log")
    # As many steps for each, so that all learn from the same rows.
    steps = min(1200, int(SECONDS * 1e3 / max(ms.values()) * min(gpus, 2) / 2))
    print(f"RESULT steps: {steps} of 8 rows, {ms['attention']:.0f} and {ms['experts']:.0f} ms")
    for way, rate in runs:
        edit(
            f"{job}/{way}-{rate}.frugl",
            [("eval      every 50 on", f"eval      every {steps} on")],
        )
    losses = {}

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
                losses[way, rate] = float(vals[-1])

    both(train, gpus)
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


def both(work, gpus):
    """Runs `work` on each of up to two GPUs at once."""
    threads = [threading.Thread(target=work, args=(gpu,)) for gpu in range(min(gpus, 2))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()


def big():
    sh("nvidia-smi; free -g; df -h .")
    sh("cargo build --release -q -p frugl-cli")
    model = "Qwen/Qwen3-30B-A3B"
    ways = {
        "experts": ("--lora 4 --lora-targets all --batch 1 --context 1024", 20),
        "attention": ("--lora 16 --batch 4 --context 128", 10),
    }
    options = "--backend cuda --weights q4 --budget 21.5GiB"
    plan = tempfile.mkdtemp()
    for way, (lora, _) in ways.items():
        sh(f"{FRUGL} new {model} -o {plan}/{way}.frugl --chat --weights q4 {lora}")
        sh(f"{FRUGL} plan {plan}/{way}.frugl {options}")
    # The programs read the weights from their own directory.
    dir = sh(f"{FRUGL} download {model}").strip().split("\n")[-1]
    sh(f"curl -sSfL {DOLLY} -o {plan}/dolly.jsonl")
    with open(f"{plan}/dolly.jsonl") as f:
        rows = [json.loads(line) for line in f]
    # Rows that fill most of the 1,024 tokens.
    rows = [(f"{r['instruction']}\n{r['context']}".strip(), r["response"]) for r in rows]
    rows = [r for r in rows if 2500 < len(r[0]) + len(r[1]) < 3500]
    random.Random(0).shuffle(rows)
    for name, part in [("train", rows[20:]), ("val", rows[:20])]:
        write_chats(f"{dir}/{name}.jsonl", part)
    for way, (_, steps) in ways.items():
        program = shutil.copy(f"{plan}/{way}.frugl", dir)
        edit(program, [("every 50 on val batches 10;", f"every {steps} on val batches 5;")])
        out, most = peak(
            f"{FRUGL} train {program} {options} --steps {steps} --sample 0"
            f" --tokenizer {dir}/tokenizer.json --log {plan}/{way}.log --save {plan}/{way}.safetensors"
        )
        if f"{steps} steps in" not in out:
            sys.exit(f"the training of {way} failed")
        print(
            f"RESULT 30b {way}: {step_ms(f'{plan}/{way}.log'):.0f} ms a step, {most} MiB of GPU"
            " memory at the most",
            flush=True,
        )
    host = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 2**20
    print(f"RESULT 30b: {host:.1f} GiB of host memory at the most")


def write_chats(path, rows):
    """Writes a conversation for each question and its answer."""
    with open(path, "w") as f:
        for asked in rows:
            roles = zip(["user", "assistant"], asked)
            messages = [{"role": role, "content": text} for role, text in roles]
            f.write(json.dumps({"messages": messages}) + "\n")


def peak(cmd):
    """What `cmd` prints and the most MiB of GPU memory in use while it runs."""
    most = [0]
    done = threading.Event()

    def watch():
        while not done.wait(0.5):
            query = "nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0"
            used = subprocess.run(query, shell=True, capture_output=True, text=True).stdout
            most[0] = max([most[0], *map(int, used.split()[:1])])

    watcher = threading.Thread(target=watch)
    watcher.start()
    out = sh(cmd, check=False)
    done.set()
    watcher.join()
    return out, most[0]


stages = {"small": small, "30b": big}
if sys.argv[1:] not in [[name] for name in stages]:
    sys.exit(__doc__)
stages[sys.argv[1]]()
