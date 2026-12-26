"""The whole GPU run for one free Kaggle T4: train, score the sealed rows, stop at a missed mark.

Put this file and the rest of examples/skills in a Kaggle notebook with one T4 and run:

    !python3 kaggle.py --rehearse      # the same script end to end with a tiny model, ~10 minutes
    !python3 kaggle.py                 # the real run, under 4 hours

It downloads the model and its chat template, counts how long the answers take
before it trains, trains a LoRA with frugl and scores the 500 sealed rows against
the same model untrained with examples in its prompt. The marks are in
../screen/MARKS.md. The script stops at the first one it misses and says which.
"""

import argparse, json, os, re, shutil, subprocess, sys, time, urllib.error, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
MODEL = "Nanbeige/Nanbeige4.3-3B"  # published 8 December 2026, Apache-2.0, 3B params without the embedding
TINY = "HuggingFaceTB/SmolLM2-135M-Instruct"  # only to rehearse this script, never measured
FILES = ("config.json", "tokenizer.json", "tokenizer_config.json")
MAYBE = ("generation_config.json",)  # Not every model has these.
HOURS = 4.0
STEPS = 1200
MARKS = {"over the best simple method": 10.0, "over the same model with examples": 10.0}


def run(command, where=None, quiet=False):
    print("$", " ".join(command), flush=True)
    done = subprocess.run(command, cwd=where, text=True, capture_output=quiet)
    if done.returncode:
        if quiet:
            print(done.stdout or "", done.stderr or "")
        raise SystemExit(f"that command failed with {done.returncode}")
    return done.stdout or ""


def frugl():
    found = shutil.which("frugl") or os.path.join(HERE, "..", "..", "target", "release", "frugl")
    if not os.path.exists(found) and not shutil.which("frugl"):
        raise SystemExit("frugl is not installed. See docs/guide.md#install")
    return found


def fetch(model, folder):
    """The model's files, the chat template among them, which the score needs."""
    os.makedirs(folder, exist_ok=True)
    index = f"https://huggingface.co/{model}/resolve/main/"
    names = list(FILES)
    try:
        with urllib.request.urlopen(index + "model.safetensors.index.json", timeout=120) as answer:
            weights = sorted({part for part in json.load(answer)["weight_map"].values()})
        names.append("model.safetensors.index.json")
    except urllib.error.HTTPError:
        weights = ["model.safetensors"]
    for name in names + weights + list(MAYBE):
        path = os.path.join(folder, name)
        if os.path.exists(path):
            continue
        print("downloading", name, flush=True)
        try:
            urllib.request.urlretrieve(index + name, path + ".part")
        except urllib.error.HTTPError:
            if name in MAYBE:
                continue
            raise SystemExit(f"{model} has no {name}, which this run needs")
        os.replace(path + ".part", path)
    if not os.path.exists(os.path.join(folder, "tokenizer_config.json")):
        raise SystemExit("the model has no tokenizer_config.json, so its chat template is missing")
    return folder


def how_long(program, folder, rows, backend):
    """How long an answer takes, counted before the run and not after it.

    It asks the model before training, with the chat template the run needs, so a
    missing template shows up in a minute instead of after four hours. Its answers
    run to the 64 tokens asked for, while a trained answer stops after a few, so the
    number it gives is on the high side.
    """
    few = os.path.join(folder, "few.jsonl")
    with open(few, "w", encoding="utf-8") as out:
        for line in list(open(os.path.join(DATA, "sealed-chat.jsonl"), encoding="utf-8"))[:10]:
            row = json.loads(line)
            row["messages"] = [m for m in row["messages"] if m["role"] != "assistant"]
            out.write(json.dumps(row) + "\n")
    index = os.path.join(folder, "model.safetensors.index.json")
    weights = index if os.path.exists(index) else os.path.join(folder, "model.safetensors")
    start = time.time()
    run([frugl(), "sample", program, "--load", weights, "--tokenizer", os.path.join(folder, "tokenizer.json"),
         "--backend", backend, "--prompts", few, "--tokens", "64",
         "-o", os.path.join(folder, "few.out.jsonl")], quiet=True)
    each = (time.time() - start) / 10
    print(f"an answer takes at most about {each:.1f} s, so {rows} rows take about {each * rows / 60:.0f} min")
    return each


def with_examples(folder, args):
    """The same model untrained, with the task in words and finished examples in its prompt."""
    served = subprocess.Popen(
        [frugl(), "serve", folder, "--backend", args.backend, "--weights", "q4", "--port", "8099"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    out = os.path.join(folder, "prompted.jsonl")
    try:
        for _ in range(60):
            time.sleep(5)
            try:
                urllib.request.urlopen("http://127.0.0.1:8099/v1/models", timeout=5).read()
                break
            except OSError:
                continue
        rows = ["--limit", "20"] if args.rehearse else []
        run([sys.executable, os.path.join(HERE, "ask.py"), "--base-url", "http://127.0.0.1:8099/v1",
             "--model", "frugl", "--out", out, *rows])
    finally:
        served.terminate()
    run([sys.executable, os.path.join(HERE, "score.py"), out, "--out", os.path.join(folder, "prompted.json")])
    return json.load(open(os.path.join(folder, "prompted.json"), encoding="utf-8")).get("trained")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rehearse", action="store_true", help="run it all with a tiny model first")
    parser.add_argument("--backend", default="cuda")
    parser.add_argument("--out", help="where the numbers go (default: gpu-result.json of the run)")
    args = parser.parse_args()
    began = time.time()
    model = TINY if args.rehearse else MODEL
    steps = 20 if args.rehearse else STEPS
    folder = os.path.join(HERE, "rehearsal" if args.rehearse else "run")
    args.out = args.out or os.path.join(folder, "gpu-result.json")
    if not os.path.exists(os.path.join(DATA, "sealed-chat.jsonl")):
        run([sys.executable, os.path.join(HERE, "prepare.py")])
    fetch(model, folder)

    program = os.path.join(folder, "tune.frugl")
    run([frugl(), "new", os.path.join(folder, "config.json"), "--chat", "--lora", "16", "--weights", "q4",
         "--batch", "8", "--context", "256", "-o", program])
    shutil.copy(os.path.join(DATA, "train-chat.jsonl"), os.path.join(folder, "train.jsonl"))
    shutil.copy(os.path.join(DATA, "val-chat.jsonl"), os.path.join(folder, "val.jsonl"))
    text, steps_set = re.subn(r"\n  steps *\d+;", f"\n  steps     {steps};", open(program, encoding="utf-8").read(), 1)
    text, budget_set = re.subn(r"\n  budget *[^;]+;", "\n  budget    13GiB;", text, 1)
    if not steps_set or not budget_set:
        raise SystemExit(f"{program} has no `steps` or no `budget` line to set")
    open(program, "w", encoding="utf-8").write(text)

    each = how_long(program, folder, 1000, args.backend)  # 500 sealed rows, each asked of two models.
    if not args.rehearse and each * 1000 / 3600 > HOURS / 2:
        raise SystemExit(f"STOP: the answers alone would take {each * 1000 / 3600:.1f} h of the {HOURS} h")

    started = time.time()
    tokenizer = os.path.join(folder, "tokenizer.json")
    learned = os.path.join(folder, "learned.ck")
    left = HOURS * 3600 - (time.time() - began) - each * 1000 - 600  # What the answers and a little over leave.
    training = subprocess.Popen([frugl(), "train", program, "--tokenizer", tokenizer, "--backend", args.backend,
                                 "--save", learned, "--save-every", "10"])
    try:
        training.wait(timeout=max(left, 60))
    except subprocess.TimeoutExpired:
        print(f"the {HOURS} h are nearly gone, so the run stops and scores what it saved", flush=True)
        training.terminate()
        training.wait(timeout=300)
    if not os.path.exists(learned):
        raise SystemExit("STOP: training saved nothing to score")
    trained_hours = (time.time() - started) / 3600
    print(f"training took {trained_hours:.2f} h")

    answers = os.path.join(folder, "sealed.out.jsonl")
    run([frugl(), "score", program, "--load", learned, "--tokenizer", tokenizer, "--backend", args.backend,
         "--test", os.path.join(DATA, "sealed-chat.jsonl"), "-o", answers])
    run([sys.executable, os.path.join(HERE, "score.py"), answers, "--out", os.path.join(folder, "sealed.json")])
    numbers = json.load(open(os.path.join(folder, "sealed.json"), encoding="utf-8"))
    prompted = with_examples(folder, args)
    run([sys.executable, os.path.join(HERE, "baseline.py"), "--sealed"])
    simple = json.load(open(os.path.join(DATA, "baseline-sealed.json"), encoding="utf-8"))
    best = max(simple.values())

    result = {
        "model": model,
        "hours": round(trained_hours, 2),
        "trained": numbers.get("trained"),
        "untrained with examples": prompted,
        "untrained without examples": numbers.get("untrained"),
        "best simple method": best,
        "simple methods": simple,
    }
    missed = []
    if numbers.get("trained") is None:
        missed.append("the model gave no answers")
    else:
        if numbers["trained"] - best < MARKS["over the best simple method"]:
            missed.append(f"{numbers['trained']} is less than {best} + 10 over the best simple method")
        if prompted is not None and numbers["trained"] - prompted < MARKS["over the same model with examples"]:
            missed.append(f"{numbers['trained']} is less than {prompted} + 10 over the same model with examples")
    result["missed"] = missed
    with open(args.out, "w", encoding="utf-8") as out:
        json.dump(result, out, indent=1)
    print(json.dumps(result, indent=1))
    if missed and not args.rehearse:
        raise SystemExit("STOP: " + "; ".join(missed))
    print("every mark met" if not args.rehearse else "the rehearsal ran to the end")


if __name__ == "__main__":
    main()
