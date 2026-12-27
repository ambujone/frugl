"""The marks of the checker: python measure.py FOLDER

Reads the models, chats and templates in FOLDER and runs target/release/frugl.
"""

import json, os, subprocess, sys, time

W = sys.argv[1]
FRUGL = __file__.rsplit("/bench/", 1)[0] + "/target/release/frugl"
MODELS = json.load(open(W + "/models.json"))
PAGE = W + "/measure.html"
# The template of each issue, its chat, how the author answered and what the
# checker has to say.
FAULTS = [
    ("TRL 8182", "trl8182", "trl", [], "TRL also learns `<think>"),
    ("mlx-lm 2062", "mlx2062", "ling", ["--answer-with", "thinking_option=off"],
     "the model reads ` off"),
    ("mlx-lm 2118", "mlx2118", "gemma", [], "leaves out the `reasoning_content` of the last reply"),
    ("axolotl 4318", "axolotl4318", "axolotl", [], "Reply 4 is empty. axolotl"),
    ("Unsloth 23522", "unsloth23522", "unsloth", [], "Unsloth starts each chat with `<s>`"),
]
RIGHT = [1, 5, 6, 7, 11]


def check(model, chat, *more):
    start = time.perf_counter()
    out = subprocess.run([FRUGL, "check", model, "--chat", chat, "--page", PAGE, *more],
                         capture_output=True, text=True)
    return out, time.perf_counter() - start


for name, model, chat, more, want in FAULTS:
    out, _ = check(f"{W}/faults/{model}", f"{W}/chats/{chat}.json", *more)
    print("fault", name, "named" if want in out.stdout else "MISSED " + out.stderr)
for n in RIGHT:
    model = MODELS[n - 1]
    out, _ = check(model["dir"], f"{W}/ref/chat_{n}_plain.json")
    ok = out.returncode == 0 and "warning:" not in out.stdout
    print("right", model["id"], model.get("created", ""), "no warning" if ok else "ALARM " + out.stdout)

ask = [
    {"role": "user", "content": "What does invoice 2041 cost with 19% tax on 1,000 euros net?"},
    {"role": "assistant", "content": "The tax is 190 euros, so invoice 2041 costs 1,190 euros. " * 4},
]
long = W + "/twenty.json"
json.dump({"messages": ask * 10}, open(long, "w"))
times = []
for model in MODELS[:20]:
    runs = [check(model["dir"], long) for _ in range(3)]
    bad = next((o.stderr for o, _ in runs if o.returncode), None)
    times.append((max(t for _, t in runs), model["id"], bad))
for t, name, bad in sorted(times, reverse=True):
    print(f"time {t:.2f} s {name}", bad or "")
