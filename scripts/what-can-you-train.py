#!/usr/bin/env python3
"""Writes the numbers in docs/what-can-you-train.html.

    cargo build --release
    python3 scripts/what-can-you-train.py           # after a change of the planner or of a list below
    python3 scripts/what-can-you-train.py --check   # plans all of it again
    python3 scripts/what-can-you-train.py --check --quick   # a quick check

A pull request checks the page only if it changes the code that the numbers come from
(.github/workflows/numbers-page.yml). Then it has to write the page again.

Each number is what `frugl fit` or `frugl plan` says about a LoRA on one text of 1,024 tokens, in
3/4 of the memory as `frugl app` does. It tries weights in 16, 8 and 4 bits in that order. The
command on the page trains on 4 short texts at once, so the script also makes sure that this step
fits. Nothing is trained here. What was measured is quoted from a page in docs and has to be there.
--quick leaves out that step and the plans that did not fit, which take most of the time.
"""
import concurrent.futures, json, os, pathlib, re, subprocess, sys, tempfile, urllib.request

ROOT = pathlib.Path(__file__).resolve().parent.parent
PAGE = ROOT / "docs/what-can-you-train.html"
FRUGL = ROOT / "target/release/frugl"
# The configs of the list of docs/app.html, and of the models that only this page has.
SHARED, OWN = ROOT / "scripts/app-configs.json", ROOT / "scripts/what-can-you-train.json"
MEMORIES = (8, 16, 24, 32, 64)
T4 = "an NVIDIA T4 with 16 GB"
AIR = "a MacBook Air with 16 GB"

# The name, the id, and for a model that was trained with a LoRA: where, the peak of the memory
# and the words of the page in docs that say so.
MODELS = [
    ("Qwen3 30B A3B", "Qwen/Qwen3-30B-A3B", ("an NVIDIA A10 with 24 GB", "22,363 MiB", "from 2.506 to 1.537 in 22,363 MiB")),
    ("Qwen3.8 27B", "Qwen/Qwen3.8-27B", ("an NVIDIA A10 with 24 GB", "20,720 MiB", "this took 20,720 MiB of GPU memory")),
    ("Qwen3.5 9B", "Qwen/Qwen3.5-9B", ("an NVIDIA A10G with 24 GB", "9,451 MiB", "| Qwen3.5-9B | q4 | 9GiB | 9,451 MiB |")),
    ("Qwen3 8B", "Qwen/Qwen3-8B", (T4, "13,363 MiB", "The GPU peaked at 13,363 MiB")),
    ("Gemma 4 E4B", "google/gemma-4-E4B-it", ("an NVIDIA L4 with 24 GB", "16,147 MiB", "on an NVIDIA L4 with 24 GB and took 16,147 MiB")),
    ("Gemma 4 E2B", "google/gemma-4-E2B-it", (T4, "11,856 MiB", "in 42 seconds and 11,856 MiB")),
    ("Qwen3.5 4B", "Qwen/Qwen3.5-4B", (T4, "13,247 MiB", "| Qwen3.5-4B | bf16 | 13GiB | 13,247 MiB |")),
    ("Qwen3 4B", "Qwen/Qwen3-4B", None),
    ("Gemma 3 4B", "google/gemma-3-4b-it", (T4, None, "from 14.584 to 1.069 in 30 steps on a Tesla T4 with q4 weights")),
    ("Llama 3.2 3B", "meta-llama/Llama-3.2-3B-Instruct", None),
    ("Qwen3.5 2B", "Qwen/Qwen3.5-2B", (T4, "7,298 MiB", "| Qwen3.5-2B | bf16 | 7GiB | 7,298 MiB |")),
    ("Qwen3 1.7B", "Qwen/Qwen3-1.7B", None),
    ("SmolLM2 1.7B", "HuggingFaceTB/SmolLM2-1.7B-Instruct", None),
    ("Llama 3.2 1B", "meta-llama/Llama-3.2-1B-Instruct", None),
    ("Gemma 3 1B", "google/gemma-3-1b-it", None),
    ("Qwen3.5 0.8B", "Qwen/Qwen3.5-0.8B", (T4, "9,799 MiB", "The most GPU memory in use was 9,799 MiB")),
    ("Qwen3 0.6B", "Qwen/Qwen3-0.6B", (T4, "3,352 MiB", "166.4 ms with a peak of 3,352 MiB")),
    ("SmolLM2 360M", "HuggingFaceTB/SmolLM2-360M-Instruct", (AIR, "2.58 GB", "peaked at a 2.58 GB memory footprint")),
    ("SmolLM2 135M", "HuggingFaceTB/SmolLM2-135M-Instruct", (AIR, "1.63 GB", "| process peak | 1.63 GB |")),
]
# Example programs that start from nothing and need no download.
TINY = ["questions", "names", "tiny"]
UNITS = {"KiB": 2**-20, "MiB": 2**-10, "GiB": 1}


def frugl(*args):
    run = subprocess.run([FRUGL, *map(str, args)], capture_output=True, text=True)
    return run.returncode == 0, run.stdout + run.stderr


def size(pattern, text):
    """The size in GiB after `pattern`."""
    found = re.search(pattern + r"\s+([\d.]+) (KiB|MiB|GiB)", text)
    if not found:
        raise SystemExit(f"frugl did not say `{pattern}`:\n{text}")
    return float(found[1]) * UNITS[found[2]]


def configs():
    shared, own = (json.loads(p.read_text()) if p.exists() else {} for p in (SHARED, OWN))
    new = [id for _, id, _ in MODELS if id not in shared and id not in own]
    for id in new:
        with urllib.request.urlopen(f"https://huggingface.co/{id}/resolve/main/config.json") as reply:
            own[id] = {"id": id, "config": json.load(reply)}
    if new:
        OWN.write_text("{\n" + ",\n".join(f"{json.dumps(k)}:{json.dumps(v, separators=(',', ':'))}" for k, v in own.items()) + "\n}\n")
    return shared | own


class Planner:
    """Asks for the plans of one model on the CPU (`c`, also on a Mac) or on an NVIDIA GPU (`cuda`)."""

    def __init__(self, folder, values, backend, known):
        self.folder, self.values, self.backend, self.known = folder, values, backend, known

    def ask(self, bits, budget, short=False):
        """Whether the step fits in `budget` GiB, and what frugl says."""
        weights = {16: "f16" if self.backend == "cuda" else "bf16", 8: "q8", 4: "q4"}[bits]
        if self.backend == "c" and not short:
            return frugl("fit", self.folder / "config.json", "--task", "lora", "--weights", weights, "--budget", f"{budget}GiB")
        program = self.folder / ("short.frugl" if short else "long.frugl")
        return frugl("plan", program, "--backend", self.backend, "--weights", weights, "--budget", f"{budget}GiB")

    def planned(self, text):
        return size("planned", text) if self.backend == "c" else size("on a CUDA GPU", text)

    def all(self):
        """[GiB, bits] for each memory where it fits."""
        fits, least = {}, {}
        last, last_short = None, None  # What the next larger memory took.
        for memory in reversed(MEMORIES):
            limit = memory * 3 / 4
            tries = (16, 8, 4)
            if self.known is not None:
                tries = [self.known[str(memory)][1]] if str(memory) in self.known else []
            for bits in tries:
                # A plan that also fits in the smaller memory stays the same there.
                if not (last and last[1] == bits and last[0] <= limit):
                    if limit < least.get(bits, 0):
                        continue
                    ok, text = self.ask(bits, limit)
                    if not ok:
                        least[bits] = size("smallest plan(?: is)?", text)
                        continue
                    # The page names what the card holds. Fewer bits copy less. In 4 bits a value
                    # takes 17/32 of a byte.
                    if "in host memory: " in text and (bits > 4 or self.values * 17 / 32 > limit * 2**30):
                        continue
                    last = [round(self.planned(text), 2), bits]
                fits[memory] = last
                if self.known is None and not (last_short and last_short[1] == bits and last_short[0] <= limit):
                    ok, text = self.ask(bits, limit, short=True)
                    if not ok:
                        raise SystemExit(f"The command does not fit in {memory} GB:\n{text}")
                    last_short = [size("total planned" if self.backend == "c" else "on a CUDA GPU", text), bits]
                break
        return dict(sorted(fits.items()))


def model(name, id, ran, found, tmp, known):
    folder = tmp / id.replace("/", "-")
    folder.mkdir()
    (folder / "config.json").write_text(json.dumps(found["config"]))
    for file, batch, context in (("long", 1, 1024), ("short", 4, 128)):
        ok, text = frugl("new", folder / "config.json", "--lora", 16, "--chat", "--batch", batch, "--context", context, "-o", folder / f"{file}.frugl")
        if not ok:
            raise SystemExit(text)
    frugl("new", folder / "config.json", "-o", folder / "whole.frugl")
    values = int(re.search(r"\((\d+) values\)", frugl("check", folder / "whole.frugl")[1])[1])
    row = {"name": name, "id": found["id"], "values": values}
    if ran:
        row["ran"] = [w for w in ran[:2] if w]
    return row | {b: Planner(folder, values, b, known and known[b]).all() for b in ("c", "cuda")}


def tiny(name):
    file = ROOT / f"examples/{name}/{name}.frugl"
    plan = {b: frugl("plan", file, "--backend", b)[1] for b in ("c", "cuda")}
    return {
        "name": name,
        "values": int(re.search(r"\((\d+) values\)", frugl("check", file)[1])[1]),
        "c": round(size("total planned", plan["c"]) * 1024, 1),
        "cuda": round(size("on a CUDA GPU", plan["cuda"]) * 1024, 1),
    }


def main():
    guide = " ".join(" ".join(page.read_text() for page in (ROOT / "docs").glob("*.md")).split())
    for name, _, ran in MODELS:
        if ran and ran[2] not in guide:
            raise SystemExit(f"no page in docs says `{ran[2]}` about {name}")
    old = PAGE.read_text()
    start, end = '<script type="application/json" id="plans">', "</script>"
    head, rest = old.split(start)
    plans, rest = rest.split(end, 1)
    known = {}
    if "--quick" in sys.argv:
        known = {m["name"]: m for m in json.loads(plans)["models"]}
    found = configs()
    with tempfile.TemporaryDirectory() as tmp, concurrent.futures.ThreadPoolExecutor(os.cpu_count()) as pool:
        rows = list(pool.map(lambda m: model(*m, found[m[1]], pathlib.Path(tmp), known.get(m[0])), MODELS))
    rows.sort(key=lambda r: -r["values"])
    data = "\n".join(json.dumps(r, separators=(",", ":")) + "," for r in rows)[:-1]
    small = ",\n".join(json.dumps(tiny(n), separators=(",", ":")) for n in TINY)
    new = f'{head}{start}\n{{"models":[\n{data}\n],"tiny":[\n{small}\n]}}\n{end}{rest}'
    if "--check" not in sys.argv:
        PAGE.write_text(new)
    elif new != old:
        raise SystemExit(f"{PAGE.relative_to(ROOT)} is old. Run python3 scripts/what-can-you-train.py")


main()
