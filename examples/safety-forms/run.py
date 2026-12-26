"""Teaches granite-4.2-3b one job on a T4 with 16 GB and scores it on sealed rows.

Run with: python3 run.py JOB        JOB is injuries or side-effects

1. It trains for 15 minutes and asks the model 100 rows. Below the early mark in JOB/marks.json it stops.
2. It trains on until two hours of training are over and saves every 10 minutes.
3. It asks the trained model and its rivals the 500 sealed rows. With a second GPU the rivals run during step 2.

A run that was cut off goes on from its last save when you start it again. All results are in JOB/out.
"""
import argparse
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time

from lib import HERE, download, rows

MODEL = "https://huggingface.co/ibm-granite/granite-4.2-3b/resolve/4e9c275e232f10211ec88644d106a1f6a1b60e06/"
FILES = {
    "chat_template.jinja": "f0ba43f79b3cabca5e5a7584c77aec92f49feae45cdf7779c87d9fc54cd90258",
    "config.json": "e4f44b9c6924a283f1d1d36057a89f1a04404bf1561fc2c0b64cf98180e72915",
    "generation_config.json": "1b9baf0a7959d31d7fb58ff6b506c27d09a73d395cadccc7e6dd1d4b7e43fd9d",
    "model-00001-of-00002.safetensors": "db39eb2776b5404dbfd0696cf7fe5ec671f0dad0e0918c62c5aea9e2eb5825d7",
    "model-00002-of-00002.safetensors": "8fba6ea17551d5d129eac519dbd70237139221c7fd0b89623ef54d9711062505",
    "model.safetensors.index.json": "e030cfbb2b2dbe4489a522c5d65e73b63c69dc50b4fd23195e1e7b3227247d48",
    "tokenizer.json": "883975314d58743726347caaf2c32ac89afd5ad57222cffbc4f052f2ab27b2d7",
    "tokenizer_config.json": "2007f26df166ed10a2d6fa881c1c8f3cdd151e451469f59b274897f14449835f",
}
BUDGET = "13GiB"
BACKEND = "cuda"
CHECK = 15 * 60  # Seconds of training before the early check, with compiling.
LIMIT = 2 * 60 * 60  # Seconds of training in all.
TOKENS = {"injuries": 40, "side-effects": 160}


def gpu(n):
    return {**os.environ, "CUDA_VISIBLE_DEVICES": str(n)}


def sh(command, env=None):
    print("$", *command, flush=True)
    subprocess.run(command, check=True, env=env)


def train(job, steps, seconds):
    """Trains until `steps` more steps are done or the time is over. Ctrl-C makes frugl save and stop."""
    command = ["frugl", "train", "base/job.frugl", "--backend", BACKEND, "--budget", BUDGET, "--sample", "0",
               "--tokenizer", "base/tokenizer.json", "--steps", str(steps), "--save", f"{job}/out/job.ck",
               "--log", f"{job}/out/log-{int(time.time())}.jsonl"]
    if os.path.exists(f"{job}/out/job.ck"):
        command += ["--load", f"{job}/out/job.ck"]
    print("$", *command, flush=True)
    start, run = time.time(), subprocess.Popen(command, env=gpu(0))
    try:
        code = run.wait(timeout=seconds)
    except subprocess.TimeoutExpired:
        run.send_signal(signal.SIGINT)
        code = run.wait()
    if not os.path.exists(f"{job}/out/job.ck"):
        sys.exit(f"frugl train ended with {code} and saved nothing")
    return time.time() - start


def progress(job):
    """The last step of all logs, and the seconds a step took in the last one."""
    logs = sorted(f for f in os.listdir(f"{job}/out") if f.startswith("log-"))
    lines = [x for x in rows(f"{job}/out/{logs[-1]}") if x["step"]]
    late = lines[len(lines) // 2:]
    return lines[-1]["step"], (late[-1]["seconds"] - late[0]["seconds"]) / max(late[-1]["step"] - late[0]["step"], 1)


def ask(job, program, load, name, device, count=None):
    """Writes the replies to the prompts of data/NAME.jsonl. Returns the process and what finishes the file."""
    prompts = f"{job}/data/{name}.jsonl"
    if count:
        with open(prompts, encoding="utf-8") as f, open(f"{job}/out/{name}.jsonl", "w", encoding="utf-8") as out:
            out.writelines(f.readlines()[:count])
        prompts = f"{job}/out/{name}.jsonl"
    command = ["frugl", "sample", program, "--load", load, "--tokenizer", "base/tokenizer.json", "--weights", "q4",
               "--backend", BACKEND, "--temperature", "0", "--tokens", str(TOKENS[job]), "--rows", "8",
               "--prompts", prompts, "-o", f"{job}/out/{name}.replies.part"]
    print("$", *command, flush=True)
    run = subprocess.Popen(command, env=gpu(device))

    def finish():
        if run.wait():
            sys.exit(f"the command that asks {name} failed")
        shutil.move(f"{job}/out/{name}.replies.part", f"{job}/data/{name}.replies.jsonl")
    return finish


def rivals(job, device):
    for name in ("test-four", "test-near"):
        if not os.path.exists(f"{job}/data/{name}.replies.jsonl"):
            ask(job, "base/ask.frugl", "base/model.safetensors.index.json", name, device)()


def early_score(job):
    out = subprocess.run([sys.executable, "score.py", job, "--set", "dev"], check=True, capture_output=True, text=True).stdout
    print(out, flush=True)
    return float(re.search(r"after the training\s+([\d.]+)", out)[1])


def set_steps(steps):
    with open("base/job.frugl", encoding="utf-8") as f:
        text = f.read()
    with open("base/job.frugl", "w", encoding="utf-8") as f:
        f.write(re.sub(r"const STEPS = \d+;", f"const STEPS = {steps};", text, count=1))


def main():
    args = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    args.add_argument("job", choices=TOKENS)
    args.add_argument("--only-rivals", type=int, metavar="GPU", help=argparse.SUPPRESS)
    args = args.parse_args()
    job = args.job
    os.chdir(HERE)
    if args.only_rivals is not None:
        return rivals(job, args.only_rivals)
    if not shutil.which("frugl"):
        sys.exit("frugl is not on the PATH")
    with open(f"{job}/marks.json", encoding="utf-8") as f:
        marks = json.load(f)
    os.makedirs(f"{job}/out", exist_ok=True)
    for name, sha256 in FILES.items():
        download(MODEL + name, f"base/{name}", sha256)
    if not os.path.exists(f"{job}/data/test-near.jsonl"):
        sh([sys.executable, f"{job}/prepare.py"])
    sh([sys.executable, f"{job}/plain.py", "test"])
    for name in ("train", "val"):
        shutil.copy(f"{job}/data/{name}.jsonl", f"base/{name}.jsonl")
    shutil.copy(f"{job}/train.frugl", "base/job.frugl")
    sh(["frugl", "new", "base/config.json", "--chat", "--batch", "1", "--context", "4096", "-o", "base/ask.frugl"])
    with open(f"{job}/train.frugl", encoding="utf-8") as f:
        planned = int(re.search(r"const STEPS = (\d+);", f.read())[1])

    # The state says what is done, so a second start goes on.
    state = {"seconds": 0, "steps": planned, "checked": False}
    if os.path.exists(f"{job}/out/state.json"):
        with open(f"{job}/out/state.json") as f:
            state = json.load(f)

    def keep(**new):
        state.update(new)
        with open(f"{job}/out/state.json", "w") as f:
            json.dump(state, f)

    second = None
    if not state["checked"]:
        if not state["seconds"]:
            keep(seconds=train(job, planned, CHECK))
        ask(job, "base/job.frugl", f"{job}/out/job.ck", "dev-taught", 0, 100)()
        score = early_score(job)
        if score < marks["early"]:
            sys.exit(f"STOPPED after the check: {score} and the early mark is {marks['early']}. Do not start it again "
                     "with other settings.")
        done, each = progress(job)
        fits = done + max(0, int((LIMIT - state["seconds"] - 120) / each))
        print(f"{score} is over the early mark. {done} steps are done, a step takes {each:.2f} s and {fits} fit in two hours.")
        keep(checked=True, steps=min(planned, fits))
    set_steps(state["steps"])
    if len(subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.splitlines()) > 1:
        second = subprocess.Popen([sys.executable, "run.py", job, "--only-rivals", "1"])
    done = progress(job)[0]
    if done < state["steps"] and state["seconds"] < LIMIT:
        keep(seconds=state["seconds"] + train(job, state["steps"] - done, LIMIT - state["seconds"]))
    os.makedirs(f"{job}/out/adapter", exist_ok=True)
    sh(["frugl", "export", "base/job.frugl", "--load", f"{job}/out/job.ck", "-o", f"{job}/out/adapter/adapter_model.safetensors"])
    # With the name of its model anyone can run the adapter by its own name.
    with open(f"{job}/out/adapter/adapter_config.json", encoding="utf-8") as f:
        config = json.load(f)
    config["base_model_name_or_path"] = "ibm-granite/granite-4.2-3b"
    with open(f"{job}/out/adapter/adapter_config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)
    ask(job, "base/job.frugl", f"{job}/out/job.ck", "test-taught", 0)()
    if second:
        if second.wait():
            print("the rivals stopped on the second GPU. They run again on the first.")
    rivals(job, 0)
    sh([sys.executable, "score.py", job])


if __name__ == "__main__":
    main()
