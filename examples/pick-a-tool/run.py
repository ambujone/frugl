"""Teaches Qwen3-0.6B to pick tools with frugl and scores it before and after on tools that it never saw.

Run with: python3 run.py
It makes the data, downloads the model (1.5 GB), asks it the test, trains it, asks it again and prints the
scores. The answers go to runs/ and the tuned model to runs/tuned. What is done already is not done again.
"""
import argparse, contextlib, json, os, shutil, socket, subprocess, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

from prepare import HERE, SYSTEM, download
from score import report, right, rows

QWEN = "https://huggingface.co/Qwen/Qwen3-0.6B/resolve/c1899de289a04d12100db370d81485cdf75e47ca"
PORT = 8099
RULES = SYSTEM + """
- Copy a value from the request as the user wrote it. If the argument has an enum, use the value of the enum that means the same.
- Never invent a value. A call without arguments is right when the user gave none.
- Do not ask questions back. Call the tool even if details are missing.
- Reply none when every tool in the list is for another job."""
EXAMPLES = RULES + """

Examples with tools that you may not have:
Request: Can you find me a dentist? -> {"name": "FindDentist", "arguments": {}}
Request: Reserve a tennis court in Oslo for two people -> {"name": "ReserveCourt", "arguments": {"city": "Oslo", "players": "2"}}
Request: What is the tallest mountain? (the tools only book courts and find dentists) -> none"""
NONE = {"name": "none", "description": "Take this if no other tool in the list does what the user asks", "parameters": {"type": "object", "properties": {}}}
# The prompt and whether the model has to call a tool. Then it also gets a tool for "none". "taught" is what the
# model learned with.
STYLES = {"plain": ("", False), "taught": (SYSTEM, False), "rules": (RULES, False), "examples": (EXAMPLES, False),
          "forced": (EXAMPLES, True)}


def sh(*command):
    print("$", *command, flush=True)
    subprocess.run(command, check=True)


@contextlib.contextmanager
def serve(args, model, log):
    """Runs `frugl serve` until the block ends."""
    with socket.socket() as s:
        if s.connect_ex(("127.0.0.1", PORT)) == 0:
            sys.exit(f"Port {PORT} is in use. Stop the program that uses it and run this again.")
    command = [args.frugl, "serve", model, "--backend", args.backend, "--context", "6144", "--port", str(PORT)]
    command += ["--rows", "8"] if args.backend == "cuda" else ["--weights", "f32"]
    print("$", *command, flush=True)
    with open(log, "w") as out:
        server = subprocess.Popen(command, stdout=out, stderr=subprocess.STDOUT)
    try:
        for _ in range(900):
            if server.poll() is not None:
                sys.exit(f"frugl serve stopped. The reason is in {log}")
            with contextlib.suppress(OSError):
                urllib.request.urlopen(f"http://127.0.0.1:{PORT}/v1/models", timeout=5).read()
                break
            time.sleep(1)
        else:
            sys.exit(f"frugl serve did not start in 15 minutes. Its output is in {log}")
        yield
    finally:
        server.terminate()
        server.wait()


def ask(row, style):
    """The call that the model makes, or None if it makes none, and its text."""
    system, forced = STYLES[style]
    own = [m["content"] for m in row["messages"] if m["role"] == "system"]
    system = "\n\n".join(filter(None, [system] + own))
    body = {"messages": ([{"role": "system", "content": system}] if system else []) + [m for m in row["messages"] if m["role"] != "system"],
            "tools": [{"type": "function", "function": t} for t in row["tools"] + [NONE] * forced], "temperature": 0, "max_tokens": 200}
    if forced:
        body["tool_choice"] = "required"
    request = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=900) as reply:
        message = json.load(reply)["choices"][0]["message"]
    if not message.get("tool_calls"):
        return None, message["content"]
    call = message["tool_calls"][0]["function"]
    if forced and call["name"] == "none":
        return None, None
    try:
        return {"name": call["name"], "arguments": json.loads(call["arguments"])}, None
    except ValueError:  # cut off or no JSON
        return {"name": call["name"], "arguments": None}, call["arguments"]


def test(name, style, who, limit=None):
    path = f"runs/{who}-{style}-{name}.jsonl"
    cases = rows(f"data/{name}.jsonl")[:limit]
    if not os.path.exists(path) or len(rows(path)) < len(cases):
        with ThreadPoolExecutor(8) as pool:
            answers = list(pool.map(lambda r: ask(r, style), cases))
        with open(path, "w", encoding="utf-8") as f:
            for r, (call, text) in zip(cases, answers):
                f.write(json.dumps({"id": r["id"], "asked": r["messages"][-1]["content"], "call": call, "text": text,
                                    "right": r["right"], "ok": right(call, r["right"])}, ensure_ascii=False) + "\n")
    report(f"{who}, {style}, {name}", [(r["call"], r["right"]) for r in rows(path)[:limit]])


def main():
    args = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    args.add_argument("--backend", default="cuda", choices=("cuda", "metal", "c"))
    args.add_argument("--steps", type=int, help="train for fewer steps to try the setup")
    args.add_argument("--rows", type=int, help="ask only this many rows of each test")
    args = args.parse_args()
    args.frugl = shutil.which(os.environ.get("FRUGL", "frugl"))
    if not args.frugl:
        sys.exit("frugl is not on the PATH. Install it as README.md says or set FRUGL to its path.")
    os.chdir(HERE)
    os.makedirs("runs", exist_ok=True)
    if not os.path.exists("data/bfcl.jsonl"):  # prepare.py writes it last.
        sh(sys.executable, "prepare.py")
    for name in ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "model.safetensors"):
        download(f"{QWEN}/{name}", f"base/{name}")

    with serve(args, "base", "runs/serve-base.log"):
        test("test", "examples", "untrained", args.rows)
        test("test", "forced", "untrained", args.rows)
        test("bfcl", "plain", "untrained", args.rows)

    if not os.path.exists("runs/tuned/model.safetensors"):
        steps = ["--steps", str(args.steps)] if args.steps else []
        budget = ["--budget", "13GiB"] if args.backend == "cuda" else []
        sh(args.frugl, "train", "pick-a-tool.frugl", "--backend", args.backend, *budget, *steps, "--sample", "0",
           "--tokenizer", "base/tokenizer.json", "--save", "runs/pick-a-tool.safetensors")
        os.makedirs("runs/tuned", exist_ok=True)
        for name in ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json"):
            shutil.copy(f"base/{name}", f"runs/tuned/{name}")
        sh(args.frugl, "export", "pick-a-tool.frugl", "--load", "runs/pick-a-tool.safetensors", "--merge-lora",
           "-o", "runs/tuned/model.safetensors")
    with serve(args, "runs/tuned", "runs/serve-tuned.log"):
        test("test", "taught", "tuned", args.rows)
        test("bfcl", "taught", "tuned", args.rows)
    sh(sys.executable, "rules.py", "test")


if __name__ == "__main__":
    main()
