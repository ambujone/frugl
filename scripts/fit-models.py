#!/usr/bin/env python3
"""Writes crates/frugl-cli/src/fit/models.txt, the list of `frugl fit` without a model.

    cargo build --release
    python3 scripts/fit-models.py           # after a change of the planner or of MODELS
    python3 scripts/fit-models.py --check   # says if the file is out of date

Each model has two lines. The first has its id, the day it was created on Hugging Face, its billions
of weights, the bytes to download and for each way to store the weights the GiB of the smallest plan
of a LoRA step on one text of 1024, 2048 and 4096 tokens. The last is the smallest plan of the first
on a card with q4 weights that wait in the memory next to it. The second line is its config.json. Only
the config.json downloads. It takes about 40 minutes on 4 cores.
"""
import concurrent.futures, json, math, os, pathlib, re, subprocess, sys, tempfile, time, urllib.error, urllib.request

ROOT = pathlib.Path(__file__).resolve().parent.parent
LIST = ROOT / "crates/frugl-cli/src/fit/models.txt"
FRUGL = ROOT / "target/release/frugl"
# One of each size, the newest that frugl has trained or compared with transformers and that asks
# for no login. A model can come and go here and nowhere else.
MODELS = [
    "HuggingFaceTB/SmolLM2-135M-Instruct",
    "Qwen/Qwen3-0.6B",
    "Qwen/Qwen3-1.7B",
    "Qwen/Qwen3.5-4B",
    "Qwen/Qwen3-8B",
    "Qwen/Qwen3.5-9B",
    "Qwen/Qwen3-14B",
    "Qwen/Qwen3.8-27B",
    "Qwen/Qwen4-35B-A3B-FP8",
    "unsloth/Llama-3.3-70B-Instruct",
]
CONTEXTS = (1024, 2048, 4096)
UNITS = {"KiB": 2**-20, "MiB": 2**-10, "GiB": 1}


def get(url):
    for wait in (5, 20, 60, 120):
        try:
            with urllib.request.urlopen(url, timeout=60) as page:
                return json.load(page)
        except urllib.error.HTTPError as e:
            if e.code != 429:
                raise
            time.sleep(wait)
    sys.exit(f"{url}: the server is busy. Try again later")


def frugl(*args):
    run = subprocess.run([FRUGL, *map(str, args)], capture_output=True, text=True)
    return run.returncode == 0, run.stdout + run.stderr


def least(program, weights, *more):
    """The smallest budget in GiB that `frugl plan` accepts, rounded up to two digits."""
    said = r"(?:smallest plan|smallest budget that fits is) ([\d.]+) (KiB|MiB|GiB)"
    budget = 1 / 1024
    for _ in range(3):
        ok, text = frugl("plan", program, "--weights", weights, "--budget", f"{budget:.3f}GiB", *more)
        if ok:
            return f"{budget:.2f}"
        found = re.search(said, text)
        if not found:
            sys.exit(text)
        budget = math.floor(float(found[1]) * UNITS[found[2]] * 100 + 1.5) / 100
    sys.exit(f"{program}: no budget fits:\n{text}")


def model(id, folder, pool):
    about = get(f"https://huggingface.co/api/models/{id}?blobs=true")
    config = get(f"https://huggingface.co/{id}/resolve/main/config.json")
    # 48 kB of names in an FP8 model that a plan does not read.
    config.get("quantization_config", {}).pop("modules_to_not_convert", None)
    size = sum(f["size"] for f in about["siblings"] if re.fullmatch(r"model[^/]*\.safetensors|(tokenizer-compat/)?tokenizer\.json", f["rfilename"]))
    here = pathlib.Path(folder) / id.replace("/", "-")
    here.mkdir()
    (here / "config.json").write_text(json.dumps(config))
    write = lambda name, *more: frugl("new", here / "config.json", *more, "-o", here / name)
    write("whole.frugl")
    values = int(re.search(r"\((\d+) values\)", frugl("check", here / "whole.frugl")[1])[1])
    plans = {}
    for t in CONTEXTS:
        write(f"{t}.frugl", "--lora", 16, "--chat", "--batch", 1, "--context", t)
        # A job reads four texts a step.
        program = (here / f"{t}.frugl").read_text()
        (here / f"{t}.frugl").write_text(program.replace("\n  steps ", "\n  accumulate 4;\n  steps ", 1))
        for w in ("bf16", "q8", "q4"):
            plans[w, t] = pool.submit(least, here / f"{t}.frugl", w)
    card = pool.submit(least, here / f"{CONTEXTS[0]}.frugl", "q4", "--backend", "cuda")
    of = lambda w: w + "=" + ",".join(plans[w, t].result() for t in CONTEXTS)
    line = f"{id} {about['createdAt'][:10]} {values / 1e9:.{1 if values >= 1e9 else 2}f}B {size} {of('bf16')} {of('q8')} {of('q4')} card={card.result()}"
    print(line, flush=True)
    return f"{line}\n{json.dumps(config, separators=(',', ':'))}\n"


def main():
    with tempfile.TemporaryDirectory() as folder, concurrent.futures.ThreadPoolExecutor(os.cpu_count()) as pool:
        text = "".join(model(id, folder, pool) for id in MODELS)
    if "--check" not in sys.argv:
        LIST.write_text(text)
    elif LIST.read_text() != text:
        sys.exit(f"{LIST.relative_to(ROOT)} is out of date. Run `python3 scripts/fit-models.py` and commit the file.")


main()
