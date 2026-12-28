"""Compares the memory that `frugl serve` takes on one NVIDIA GPU with its plan.

    python3 t4.py FRUGL [--try]

One T4 is enough. It takes 40 minutes at most, with the download of about 15 GB, and
stops by itself. `--try` runs every command for 20 seconds each on the CPU, with no GPU.
The callers send long prompts, tools, agents' conversations, large schemas and requests
to /v1/responses, see load.py.

Marks, written before the first run. For each model:
- the most that the GPU has more than before the start is at most the plan and
  512 MiB, which CUDA takes for itself,
- the most in the last third of the run is at most 1% above that in the second,
- the server still answers after the floods.
"""

import json, os, pathlib, subprocess, sys, tempfile, time

HERE = pathlib.Path(__file__).parent
LIMIT, MINUTES = 40 * 60, 6
# All created on Hugging Face in December 2026: on the 8th, 4th, 20th and 26th.
MODELS = [
    ("vnillix/Chefir-1-Lite", "--rows", "4"),
    ("microsoft/Sico-GUI-0.8B", "--image-tokens", "1024"),
    ("nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16", "--weights", "q4"),
    ("SlayerLab/Wrobel-Cwir-1.7B-v0.4", "--rows", "4"),
]


def main():
    frugl, dry = os.path.abspath(sys.argv[1]), "--try" in sys.argv
    folder, missed = pathlib.Path(tempfile.mkdtemp()), 0
    start = time.time()
    for model, *_ in MODELS:
        try:
            subprocess.run([frugl, "download", model], timeout=max(LIMIT - (time.time() - start), 1), check=True)
        except (subprocess.SubprocessError, OSError) as e:
            sys.exit(f"MISSED: the download of {model}: {type(e).__name__}")
    print("results in", folder, flush=True)
    for model, *options in MODELS:
        out = folder / (model.split("/")[1] + ".json")
        minutes, backend = (1 / 3, "c") if dry else (MINUTES, "cuda")
        left = LIMIT - (time.time() - start)
        command = [sys.executable, HERE / "load.py", frugl, model, out, minutes, "--backend", backend, *options]
        try:
            subprocess.run([str(c) for c in command], timeout=max(left, 1), check=True)
        except (subprocess.SubprocessError, OSError) as e:
            print(f"MISSED {model}: {type(e).__name__}", flush=True)
            missed += 1
            continue
        r = json.loads(out.read_text())
        rows = [(t / r["ran"], m.get("gpu", m.get("VmHWM", 0))) for t, m in r["rows"]]
        top = lambda a, b: max([m for t, m in rows if a <= t < b], default=0)
        peak, plan = top(0, 99), r["plan"]
        over, grown = (peak - plan) / 2**20, top(2 / 3, 1) / max(top(1 / 3, 2 / 3), 1) - 1
        fine = over <= 512 and (dry or grown <= 0.01) and r["alive"] and all(r[f"after {k}"] == 200 for k in ["flood", "idle", "schemas"])
        missed += not fine
        print(
            f"{'ok' if fine else 'MISSED'} {model}: plan {plan / 2**20:.0f} MiB, peak {peak / 2**20:.0f} MiB, "
            f"{over:+.0f} MiB, grown {grown:.2%}, answers after the floods {r['after flood']} {r['after idle']} {r['after schemas']}",
            flush=True,
        )
    sys.exit(f"{missed} marks missed" if missed else "all marks hold")


main()
