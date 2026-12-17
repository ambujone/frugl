#!/usr/bin/env python3
"""Records a real run of `frugl app` for docs/app.html, which plays it back.

    python3 scripts/app-recording.py requests "a cloud computer with 8 processor cores" docs/app/requests.json

Run it on the computer that the second argument names, with frugl on the PATH. It starts
`frugl app`, presses the buttons of the page with one of its examples and the smallest model
and saves what the page is told until the run is done. Then it asks the model the questions
that were kept aside, before and after the training. Nobody picks the answers.
"""
import datetime, json, pathlib, re, subprocess, sys, time, urllib.request

MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"
# How many of the kept questions it asks. The requests have right and wrong answers to count.
QUESTIONS = {"requests": None, "pirates": 3}
PORT = 8097
URL = f"http://127.0.0.1:{PORT}"


def page():
    """The page of `frugl app`, once it has started."""
    for _ in range(100):
        try:
            return urllib.request.urlopen(URL).read().decode()
        except OSError:
            time.sleep(0.1)
    sys.exit("frugl app did not start")


def ask(token, path, body=None):
    request = urllib.request.Request(URL + path, body, {"X-Frugl-Token": token})
    return json.load(urllib.request.urlopen(request))


def chat(question, *args):
    command = ["frugl", "chat", *args, "--temperature", "0"]
    done = subprocess.run(command, input=question, capture_output=True, text=True, check=True)
    return done.stdout.strip()


def record(example):
    token = re.search(r'name="token" content="(\w+)"', page())[1]
    before = ask(token, "/api/own-example", json.dumps({"example": example}).encode())
    while any(m["fits"] is None for m in before["models"]):
        time.sleep(0.2)
        before = ask(token, "/api/state")
    start, frames, seen = time.time(), [], None
    state = ask(token, "/api/train", json.dumps({"model": MODEL}).encode())
    while True:
        run = state["run"]
        # The points of the curve only grow, so their number is enough.
        now = [run["phase"], run["have"], run["step"], run["left"], len(run["loss"]), len(run["kept"])]
        if now != seen:
            frames.append([round(time.time() - start, 2), *now])
            seen = now
        if run["phase"] not in ("download", "prepare", "train"):
            break
        time.sleep(0.1)
        state = ask(token, "/api/state")
    if run["phase"] != "done":
        sys.exit(f"the run ended as {run['phase']}: {run['error']}")
    return before, run, frames


def main():
    example, machine, out = sys.argv[1:]
    app = subprocess.Popen(["frugl", "app", "--no-open", "--port", str(PORT)])
    try:
        before, run, frames = record(example)
    finally:
        app.terminate()
        app.wait()
    folder = pathlib.Path(run["dir"])
    kept = [json.loads(line)["messages"] for line in open(folder / "val.jsonl")][:QUESTIONS[example]]
    system = folder / "system.txt"
    told = ["--system", system.read_text().strip()] if system.exists() else []
    learned = [str(folder / "model.frugl"), "--load", str(folder / "learned.safetensors"),
               "--tokenizer", str(folder / "tokenizer.json")]
    answers = [{"question": q, "right": a, "before": chat(q, MODEL, *told), "after": chat(q, *learned, *told)}
               for q, a in ((messages[-2]["content"], messages[-1]["content"]) for messages in kept)]
    recording = {
        "machine": machine,
        "day": datetime.date.today().isoformat(),
        "frugl": subprocess.run(["frugl", "--version"], capture_output=True, text=True).stdout.strip(),
        "seconds": frames[-1][0],
        "state": {k: before[k] for k in ("cc", "mac", "dir", "models", "examples")},
        "run": run,
        "frames": frames,
        "answers": answers,
    }
    text = json.dumps(recording, ensure_ascii=False, separators=(",", ":"))
    # The page shows folders of this computer, which nobody else needs to know.
    text = text.replace(str(pathlib.Path.home()), "~")
    pathlib.Path(out).write_text(text + "\n")


if __name__ == "__main__":
    main()
