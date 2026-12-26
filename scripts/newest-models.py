#!/usr/bin/env python3
"""Writes the table in docs/newest-models.md.

    cargo build --release
    python3 scripts/newest-models.py           # after a change of the planner or of MODELS
    python3 scripts/newest-models.py --check   # says if the page is out of date

The dates are `createdAt` on Hugging Face. The memory is what `frugl plan` prints for the program
that `frugl new` writes. Only the config.json of each model is downloaded. It takes a minute.
"""
import concurrent.futures, json, pathlib, re, subprocess, sys, tempfile, urllib.request

ROOT = pathlib.Path(__file__).resolve().parent.parent
PAGE = ROOT / "docs/newest-models.md"
FRUGL = ROOT / "target/release/frugl"
CASCADE = ROOT / "examples/nemotron/cascade-3.frugl"
# The name, the id and the `--budget` of the LoRA step: the smallest that its GPU size below takes.
MODELS = [
    ("Dory 2.0 4B", "nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16", "10GiB"),
    ("Nemotron Cascade 3 30B", "nvidia/Nemotron-Labs-Cascade-3-30B-A3B", "14GiB"),
    ("Muse Glimmer 1.5 30B", "meta-models/Muse-Glimmer-1.5-30B", "6.5GiB"),
    ("Nanbeige 4.3 3B", "Nanbeige/Nanbeige4.3-3B", "10GiB"),
    ("Sico-GUI 0.8B", "microsoft/Sico-GUI-0.8B", "6.5GiB"),
    ("Qwen4 35B", "Qwen/Qwen4-35B-A3B", "6.5GiB"),
    ("ZAYA1.5 8B", "Zyphra/ZAYA1.5-8B-Diffusion", "6.5GiB"),
    ("Flint 1.1 40B", "RecursiveSI/flint-v1.1-nvfp4", "6.5GiB"),
]
CARDS = {"6.5GiB": "8 GB", "10GiB": "12 GB", "14GiB": "16 GB"}
HEAD = "| Model | Released | Download | Memory to chat | GPU memory for LoRA | Your GPU | `--budget` |\n|---|---|---|---|---|---|---|\n"


def frugl(*args):
    run = subprocess.run([FRUGL, *map(str, args)], capture_output=True, text=True)
    if run.returncode:
        sys.exit(f"frugl {' '.join(map(str, args))} failed:\n{run.stdout}{run.stderr}")
    return run.stdout + run.stderr


def program(model, folder, tokens, *options):
    file = pathlib.Path(folder) / f"{model.split('/')[1]}-{tokens}.frugl"
    if "Cascade" in model:  # its program is an example and holds the LoRA too
        file.write_text(re.sub(r"\bT = \d+", f"T = {tokens}", CASCADE.read_text(), count=1))
    else:
        frugl("new", model, "--batch", 1, "--context", tokens, *options, "-o", file)
    return file


def row(entry, folder):
    name, model, budget = entry
    with urllib.request.urlopen(f"https://huggingface.co/api/models/{model}?blobs=true", timeout=30) as page:
        about = json.load(page)
    released = about["createdAt"][:10]
    size = sum(f["size"] for f in about["siblings"] if re.fullmatch(r"[^/]*\.safetensors", f["rfilename"]))
    chat = frugl("plan", program(model, folder, 2048), "--sample", "--weights", "q4")
    tune = program(model, folder, 1024, "--lora", 16, "--chat", "--weights", "q4")
    lora = frugl("plan", tune, "--weights", "q4", "--backend", "cuda", "--budget", budget)
    chat = re.search(r"^total planned +([\d.]+ \w+)", chat, re.M)[1]
    lora = re.search(r"^on a CUDA GPU ([\d.]+ \w+) in all", lora, re.M)[1]
    return released, f"| [{name}](https://huggingface.co/{model}) | {released} | {size / 1e9:.1f} GB | {chat} | {lora} | {CARDS[budget]} | {budget} |\n"


def main():
    with tempfile.TemporaryDirectory() as folder, concurrent.futures.ThreadPoolExecutor(3) as pool:
        rows = sorted(pool.map(lambda entry: row(entry, folder), MODELS), reverse=True)
    table = HEAD + "".join(line for _, line in rows)
    page = PAGE.read_text()
    new = re.sub(r"\| Model \| Released.*?\n(?=\n)", lambda _: table, page, count=1, flags=re.S)
    # The first line of the page has the memory of Nanbeige.
    memory = re.search(r"Nanbeige 4\.3.*? GB \| ([\d.]+ \w+)", table)[1]
    new = re.sub(r"(4 billion parameters in )[\d.]+ \w+", rf"\g<1>{memory}", new, count=1)
    if table not in new:
        sys.exit(f"{PAGE.name} has no table that starts with `| Model | Released`. Put its first line back.")
    if "--check" not in sys.argv:
        PAGE.write_text(new)
    elif new != page:
        sys.exit("docs/newest-models.md is out of date. Run `python3 scripts/newest-models.py` and commit the page.")


main()
