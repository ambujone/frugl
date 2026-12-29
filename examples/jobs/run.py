"""Teaches Qwen3-0.6B a job with frugl and asks it every test case before and after.

Run with: python3 run.py JOB
JOB is receipt, sql, assistant or report. The settings are in jobs.json. The
replies go to JOB/replies.json and the tuned model to JOB/tuned. Each command
is printed before it runs.
"""
import argparse, contextlib, json, os, shutil, socket, subprocess, sys, time, urllib.request

from lib import HERE, QWEN, download, rows

PORT = 8099


def sh(*command):
    print("$", *command, flush=True)
    subprocess.run(command, check=True)


def messages(case, prompts, style):
    """taught: what the model was trained with. instructions: the task in words. examples: also finished
    examples. notes: also advice on the cases that are easy to get wrong."""
    if style == "taught":
        return [{"role": "system", "content": prompts["taught_system"]}, {"role": "user", "content": case["input"]}]
    parts = [prompts["system"]]
    if style in ("examples", "notes"):
        shown = "\n\n".join(f"Example {i}\n{e['input']}\nAnswer:\n{e['right']}" for i, e in enumerate(prompts["examples"], 1))
        parts.append("Here are finished examples.\n\n" + shown)
    if style == "notes":
        parts.append(prompts["notes"])
    return [{"role": "system", "content": "\n\n".join(parts)}, {"role": "user", "content": case["input"]}]


@contextlib.contextmanager
def serve(model, context, log):
    """Runs `frugl serve` until the block ends."""
    with socket.socket() as s:
        if s.connect_ex(("127.0.0.1", PORT)) == 0:
            sys.exit(f"Port {PORT} is in use. Stop the program that uses it and run this again.")
    command = ["frugl", "serve", model, "--backend", "cuda", "--context", str(context), "--port", str(PORT)]
    print("$", *command, flush=True)
    with open(log, "a") as out:
        server = subprocess.Popen(command, stdout=out, stderr=subprocess.STDOUT)
    try:
        for _ in range(600):
            if server.poll() is not None:
                sys.exit(f"frugl serve stopped. The reason is in {log}")
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{PORT}/v1/models", timeout=5).read()
                break
            except OSError:
                time.sleep(1)
        else:
            sys.exit(f"frugl serve did not start in 10 minutes. Its output is in {log}")
        yield
    finally:
        server.terminate()
        server.wait()


def ask(cases, prompts, style, max_tokens):
    texts = []
    for case in cases:
        body = {"messages": messages(case, prompts, style), "temperature": 0, "max_tokens": max_tokens}
        r = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", json.dumps(body).encode(),
                                   {"Content-Type": "application/json"})
        with urllib.request.urlopen(r, timeout=600) as reply:
            texts.append(json.load(reply)["choices"][0]["message"]["content"] or "")
        if len(texts) % 50 == 0 or len(texts) == len(cases):
            print(f"{style}: {len(texts)} of {len(cases)}", flush=True)
    return texts


def main():
    os.chdir(HERE)
    with open("jobs.json") as f:
        jobs = json.load(f)
    args = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    args.add_argument("job", choices=jobs)
    args.add_argument("--steps", type=int, help="train for fewer steps to try the setup")
    args = args.parse_args()
    job, set_ = args.job, jobs[args.job]
    steps = args.steps or set_["steps"]
    if not shutil.which("frugl"):
        sys.exit("frugl is not on the PATH. The README shows how to install it.")

    if not os.path.exists(f"{job}/data/prompts.json"):
        sh(sys.executable, f"{job}/prepare.py")
    for name in ("config.json", "generation_config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json"):
        download(f"{QWEN}/{name}", f"base/{name}")
    test = rows(f"{job}/data/test.jsonl")
    with open(f"{job}/data/prompts.json", encoding="utf-8") as f:
        prompts = json.load(f)
    replies = {}

    def save(style):
        replies[style] = ask(test, prompts, style, set_["answer_tokens"])
        with open(f"{job}/replies.json", "w", encoding="utf-8") as f:
            json.dump(replies, f, indent=1, ensure_ascii=False)

    with serve("base", set_["serve_context"], f"{job}/serve.log"):
        save("instructions")
        save(set_["long_prompt"])

    program = f"base/{job}.frugl"
    sh("frugl", "new", "base/config.json", "--lora", "16", "--chat", "--batch", str(set_["batch"]),
       "--context", str(set_["context"]), "-o", program)
    with open(program, encoding="utf-8") as f:
        text = f.read()
    # A lower learning rate and fewer checks on the validation cases.
    for old, new in (("lr = 1e-3", "lr = 2e-4"), ("every 50 on val batches 10", "every 300 on val batches 10")):
        assert old in text, f"{program} has no '{old}'. Look at what `frugl new` writes now and change it here."
        text = text.replace(old, new)
    with open(program, "w", encoding="utf-8") as f:
        f.write(text)
    for name in ("train.jsonl", "val.jsonl"):  # The program reads them from its own folder.
        shutil.copy(f"{job}/data/{name}", f"base/{name}")
    sh("frugl", "train", program, "--backend", "cuda", "--budget", "13GiB", "--tokenizer", "base/tokenizer.json",
       "--steps", str(steps), "--seed", "0", "--save", f"{job}.ck")
    os.makedirs(f"{job}/tuned", exist_ok=True)
    sh("frugl", "export", program, "--load", f"{job}.ck", "--merge-lora", "-o", f"{job}/tuned/model.safetensors")
    os.remove(f"{job}.ck")

    with serve(f"{job}/tuned", set_["serve_context"], f"{job}/serve.log"):
        save("taught")
    sh(sys.executable, "score.py", job)


if __name__ == "__main__":
    main()
