"""Teaches Dory 2.0-4B to fill in the four code numbers of a safety form on a T4 with 16 GB and scores it on sealed rows.

Run with: python3 run.py

1. It trains for 15 minutes and asks the model 100 rows. Below the early mark in marks.json it stops.
2. It trains on until two hours of training are over and saves every 10 minutes.
3. It asks the trained model and its rivals the 500 sealed rows. With a second GPU the rivals run during step 2.

A run that was cut off goes on from its last save when you start it again. All results are in out/.
A model that passes is in out/model, ready for `frugl chat out/model --weights q4`.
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

MODEL = "https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16/resolve/d6a003a0790b0bf3b9b03a3b3f9e452b4b50d5be/"
FILES = {
    "chat_template.jinja": "82753bef5cedc4932c1ed509b5c9a12be680fd86d1adb65bc3f7398d11c8eebc",
    "config.json": "7fb26c7c33532b8274c150c00b412e771c2d8cd051cf92dbd269efbda3ee8105",
    "generation_config.json": "a6bd505cb66d4a5a24150c04d73123c6782e2dcde32288a1f306acdab23ff196",
    "model-00001-of-00002.safetensors": "70f5fb2adc2f8669d6911e2c8c0cc727cd71d9de1add331210d93b37776a04d5",
    "model-00002-of-00002.safetensors": "8c114c5b2c4ea0a2b40894339b61589da09624ce678a693e006e6163cd5da478",
    "model.safetensors.index.json": "5af39daa3a27f1f9faa1f59aa29c1780faf7e579b9ccaf734714b713e878c23f",
    "tokenizer.json": "623c34567aebb18582765289fbe23d901c62704d6518d71866e0e58db892b5b7",
    "tokenizer_config.json": "10f93eabcb9b1602fbb991d6308e787ce1df28ee9cd7a1c6d1e8c3f338b957bc",
}
BUDGET = "13GiB"
BACKEND = "cuda"
CHECK = 15 * 60  # Seconds of training before the early check, with compiling.
LIMIT = 2 * 60 * 60  # Seconds of training in all.
LOOPS = 2  # How often the middle layers run. NVIDIA says to start with 2.
STEPS = 3000  # Fewer if they do not fit in two hours.
TOKENS = 40  # The four lines take at most 28.
CONTEXT = 160  # A step pads every row to this. 97 of 100 training rows fit whole.
ASK = 256  # The longest question has 194 tokens.


def gpu(n):
    return {**os.environ, "CUDA_VISIBLE_DEVICES": str(n)}


def sh(command, env=None):
    print("$", *command, flush=True)
    subprocess.run(command, check=True, env=env)


def write_program(path, *changes):
    """Changes the program that `frugl new` wrote to `path`."""
    with open(path, encoding="utf-8") as f:
        text = f.read()
    for old, new in (("const K = 4;", f"const K = {LOOPS};"), *changes):
        if text.count(old) != 1:
            sys.exit(f"{path} does not hold {old!r} once. Use the commit of frugl that kaggle.sh names.")
        text = text.replace(old, new)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def write_job(steps):
    """Writes base/job.frugl: LoRA on the model in 4 bits. The rate rises over 50 steps and falls to a twentieth.

    base/answer.frugl is the same model with room for the longest question and its answer."""
    sh(["frugl", "new", "base/config.json", "--chat", "--lora", "16", "--weights", "q4", "--batch", "8",
        "--context", str(CONTEXT), "-o", "base/job.frugl"])
    write_program("base/job.frugl",
                  ("const V = ", f"const STEPS = {steps};  const WARMUP = 50;\nconst V = "),
                  ("    p = p - lr * ",
                   "    let rate = lr * min(t / WARMUP, max(1.0 - t / STEPS, 0.05));\n    p = p - rate * "),
                  ("AdamW(lr = 1e-3)", "AdamW(lr = 2e-4)"),
                  ("  steps     200;\n  eval      every 50 on val batches 10;",
                   "  steps     STEPS;\n  eval      every 250 on val batches 8;"))
    with open("base/job.frugl", encoding="utf-8") as f:
        text = f.read()
    if text.count(f"const T = {CONTEXT};") != 1:
        sys.exit(f"base/job.frugl does not hold const T = {CONTEXT}; once")
    with open("base/answer.frugl", "w", encoding="utf-8") as f:
        f.write(text.replace(f"const T = {CONTEXT};", f"const T = {ASK};"))


def train(steps, seconds):
    """Trains until `steps` more steps are done or the time is over. Ctrl-C makes frugl save and stop."""
    command = ["frugl", "train", "base/job.frugl", "--backend", BACKEND, "--budget", BUDGET, "--sample", "0",
               "--tokenizer", "base/tokenizer.json", "--steps", str(steps), "--save", "out/job.ck",
               "--log", f"out/log-{int(time.time())}.jsonl"]
    if os.path.exists("out/job.ck"):
        command += ["--load", "out/job.ck"]
    print("$", *command, flush=True)
    start, run = time.time(), subprocess.Popen(command, env=gpu(0))
    try:
        code = run.wait(timeout=seconds)
    except subprocess.TimeoutExpired:
        run.send_signal(signal.SIGINT)
        code = run.wait()
    if code:  # Ctrl-C ends it with 0. The save of a failed run is of a model that is not done.
        sys.exit(f"frugl train ended with {code}. Its reason is above. Start this again to go on from the last save.")
    return time.time() - start


def progress():
    """The last step of all logs, and the seconds a step took in the last one."""
    logs = sorted(f for f in os.listdir("out") if f.startswith("log-"))
    lines = [x for x in rows(f"out/{logs[-1]}") if x["step"]]
    late = lines[len(lines) // 2:]
    return lines[-1]["step"], (late[-1]["seconds"] - late[0]["seconds"]) / max(late[-1]["step"] - late[0]["step"], 1)


def ask(program, load, name, device, count=None):
    """Writes the replies to the prompts of data/NAME.jsonl. Returns the process and what finishes the file."""
    prompts = f"data/{name}.jsonl"
    if count:
        with open(prompts, encoding="utf-8") as f, open(f"out/{name}.jsonl", "w", encoding="utf-8") as out:
            out.writelines(f.readlines()[:count])
        prompts = f"out/{name}.jsonl"
    command = ["frugl", "sample", program, "--load", load, "--tokenizer", "base/tokenizer.json", "--weights", "q4",
               "--backend", BACKEND, "--temperature", "0", "--tokens", str(TOKENS), "--rows", "8",
               "--prompts", prompts, "-o", f"out/{name}.replies.part"]
    print("$", *command, flush=True)
    run = subprocess.Popen(command, env=gpu(device))

    def finish():
        if run.wait():
            sys.exit(f"the command that asks {name} failed")
        shutil.move(f"out/{name}.replies.part", f"data/{name}.replies.jsonl")
    return finish


def rivals(device):
    for name in ("test-four", "test-near"):
        if not os.path.exists(f"data/{name}.replies.jsonl"):
            ask("base/ask.frugl", "base/model.safetensors.index.json", name, device)()


def early_score():
    out = subprocess.run([sys.executable, "score.py", "--set", "dev"], check=True, capture_output=True, text=True).stdout
    print(out, flush=True)
    return float(re.search(r"after the training\s+([\d.]+)", out)[1])


def main():
    args = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    args.add_argument("--only-rivals", type=int, metavar="GPU", help=argparse.SUPPRESS)
    args = args.parse_args()
    os.chdir(HERE)
    if args.only_rivals is not None:
        return rivals(args.only_rivals)
    if not shutil.which("frugl"):
        sys.exit("frugl is not on the PATH")
    with open("marks.json", encoding="utf-8") as f:
        marks = json.load(f)
    os.makedirs("out", exist_ok=True)
    for name, sha256 in FILES.items():
        download(MODEL + name, f"base/{name}", sha256)
    if not os.path.exists("data/test-near.jsonl"):
        sh([sys.executable, "prepare.py"])
    sh([sys.executable, "plain.py", "test"])
    for name in ("train", "val"):
        shutil.copy(f"data/{name}.jsonl", f"base/{name}.jsonl")
    sh(["frugl", "new", "base/config.json", "--chat", "--batch", "1", "--context", "4096", "-o", "base/ask.frugl"])
    write_program("base/ask.frugl")
    planned = STEPS

    # The state says what is done, so a second start goes on.
    state = {"seconds": 0, "steps": planned, "checked": False}
    if os.path.exists("out/state.json"):
        with open("out/state.json") as f:
            state = json.load(f)

    def keep(**new):
        state.update(new)
        with open("out/state.json", "w") as f:
            json.dump(state, f)

    second = None
    if not state["checked"]:
        write_job(planned)
        if not state["seconds"]:
            keep(seconds=train(planned, CHECK))
        ask("base/answer.frugl", "out/job.ck", "dev-taught", 0, 100)()
        score = early_score()
        if score < marks["early"]:
            sys.exit(f"STOPPED after the check: {score} and the early mark is {marks['early']}. Do not start it again "
                     "with other settings.")
        done, each = progress()
        fits = done + max(0, int((LIMIT - state["seconds"] - 120) / each))
        print(f"{score} is over the early mark. {done} steps are done, a step takes {each:.2f} s and {fits} fit in two hours.")
        keep(checked=True, steps=min(planned, fits))
    write_job(state["steps"])
    if len(subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.splitlines()) > 1:
        second = subprocess.Popen([sys.executable, "run.py", "--only-rivals", "1"])
    done = progress()[0]
    if done < state["steps"] and state["seconds"] < LIMIT:
        keep(seconds=state["seconds"] + train(state["steps"] - done, LIMIT - state["seconds"]))
    ask("base/answer.frugl", "out/job.ck", "test-taught", 0)()
    if second:
        if second.wait():
            print("the rivals stopped on the second GPU. They run again on the first.")
    rivals(0)
    result = subprocess.run([sys.executable, "score.py"], check=True, capture_output=True, text=True).stdout
    print(result, flush=True)
    if result.splitlines()[-1] == "PASSED":
        os.makedirs("out/model", exist_ok=True)
        sh(["frugl", "export", "base/job.frugl", "--load", "out/job.ck", "--merge-lora", "-o",
            "out/model/model.safetensors"])


if __name__ == "__main__":
    main()
