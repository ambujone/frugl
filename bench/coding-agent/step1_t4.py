"""Measures how fast frugl reads the prompts of a coding agent with a 35B model on one T4.

In a Kaggle notebook with the accelerator GPU T4 x2, of which it takes one, and the internet
on, from a frugl that has this file:

    !python3 -u frugl/bench/coding-agent/step1_t4.py

It runs these parts in order and ends itself after 88 minutes. Each part has a limit:

    machine    a T4, 66 GB of disk, 24 GiB of memory      1 minute
    build      frugl from this folder                    15 minutes
    serve      plans 32,768 tokens of context in 13 GiB  65 minutes
               and ends here if they do not fit, then
               downloads Qwen/Qwen4-35B-A3B-FP8, 60 GB,
               and loads it
    ask        a first prompt of 13,000 tokens and two    the rest
               more requests of the same conversation

It prints one RESULT line for each mark of MARKS.md and stops at the first miss that makes
the rest pointless. The answers and the log go to /kaggle/working/agent-step1.

    python3 bench/coding-agent/step1_t4.py --try FOLDER

runs the same commands without a GPU on the small model in FOLDER, to check the script. It
says nothing about speed or about the marks.
"""
import atexit, glob, json, os, re, shutil, signal, subprocess, sys, tempfile, threading, time, urllib.error, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
MODEL = "Qwen/Qwen4-35B-A3B-FP8"  # created on 2026-12-03
TRY = sys.argv[2] if sys.argv[1:2] == ["--try"] and len(sys.argv) == 3 else None
OUT = tempfile.mkdtemp() if TRY else "/kaggle/working/agent-step1"
PORT = 8099

# The marks.
CONTEXT, ON_CARD = 32768, 15.0  # tokens and GiB
FIRST, FIRST_SECONDS, NEXT_SECONDS = 13000, 60, 5
# What the run needs and how it runs.
DISK, MEMORY, BUDGET = 66, 24, "13GiB"  # GB, GiB
ALL = 88 * 60
RUNS = ["--weights", "q4", "--context", str(CONTEXT)] + (["--backend", "c"] if TRY else ["--backend", "cuda", "--budget", BUDGET])
START = time.time()

FEE = 4275  # what the first answer has to find
LIMITS = f'''"""The limits of the billing service."""

REMINDERS = 3
LATE_FEE_CENTS = {FEE}
GRACE_DAYS = 14
'''
SYSTEM = """You are a coding agent in a terminal. You work in the folder of a Python project and use tools to
read, search and change its files and to run commands. Look at a file before you change it. Make the
smallest change that does the job, run the tests after it and say in one sentence what you did."""


def tool(name, what, **fields):
    properties = {k: {"type": "string", "description": v} for k, v in fields.items()}
    return {"type": "function", "function": {"name": name, "description": what, "parameters": {"type": "object", "properties": properties, "required": list(fields)}}}


TOOLS = [
    tool("read_file", "Returns the text of a file.", path="the file, from the folder of the project"),
    tool("edit_file", "Replaces a text that occurs once in a file.", path="the file", old="the text to replace", new="the new text"),
    tool("search", "Returns the lines of all files that match a regular expression.", pattern="the expression"),
    tool("run", "Runs a command in a shell and returns what it prints.", command="the command"),
]


waiting = None  # What an answer is awaited for, its mark in seconds and since when.


def stop(why):
    if waiting and time.time() - waiting[2] > waiting[1]:
        result(waiting[0], "no answer", f"{waiting[1]} s", False)
    sys.exit(f"STOPPED after {(time.time() - START) / 60:.1f} minutes: {why}")


def result(what, value, mark, held):
    note = " (a try on a CPU, which says nothing)" if TRY else ""
    print(f"RESULT {what}: {value}, the mark is {mark}: {'HELD' if held else 'MISSED'}{note}", flush=True)
    return held or bool(TRY)


def sh(*command, limit):
    """Runs a command for at most `limit` seconds, shows what it prints and returns it."""
    print("$", *command, flush=True)
    run = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True)
    late = threading.Timer(limit, os.killpg, (run.pid, signal.SIGKILL))
    late.start()
    out = []
    try:
        for text in run.stdout:
            out.append(text)
            print(text, end="", flush=True)
        code = run.wait()
    except BaseException:  # The time for everything is over.
        os.killpg(run.pid, signal.SIGKILL)
        raise
    finally:
        late.cancel()
    if code:
        stop(f"`{' '.join(command)[:100]}` ended with exit code {code}" + (f", its limit is {limit / 60:.0f} minutes" if code == -9 else ""))
    return "".join(out)


def gpu(what):
    """What nvidia-smi says of the first GPU, the only one that the run takes."""
    out = subprocess.run(["nvidia-smi", "-i", "0", f"--query-gpu={what}", "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True, timeout=30)
    return out.stdout.strip()


def available():
    with open("/proc/meminfo") as f:
        return int(re.search(r"MemAvailable:\s+(\d+)", f.read())[1]) / 2**20


def machine():
    """Stops on a machine that is too small and returns the folder for the model."""
    if not shutil.which("nvidia-smi"):
        stop("this needs a GPU. Pick the accelerator GPU T4 x2")
    if "T4" not in gpu("name"):
        stop(f"the marks are for a T4 and this is a {gpu('name')}. Pick the accelerator GPU T4 x2")
    places = [p for p in ("/kaggle/temp", "/tmp", "/root") if os.path.isdir(p) or not os.makedirs(p, exist_ok=True)]
    place = max(places, key=lambda p: shutil.disk_usage(p).free)
    free = shutil.disk_usage(place).free / 1e9
    print(f"GPU {gpu('name,memory.total,memory.free')}, {free:.0f} GB of disk free in {place}, {available():.1f} GiB of memory", flush=True)
    if free < DISK or available() < MEMORY:
        stop(f"the run needs {DISK} GB of disk and {MEMORY} GiB of memory. Start a new session to get another machine")
    return place


def install(place):
    os.environ["XDG_CACHE_HOME"] = f"{place}/cache"
    os.environ["CARGO_TARGET_DIR"] = f"{place}/target"
    os.environ["PATH"] = f"{place}/target/release:{os.path.expanduser('~/.cargo/bin')}:/usr/local/cuda/bin:" + os.environ["PATH"]
    os.environ["RUSTUP_INIT_SKIP_PATH_CHECK"] = "yes"  # The Rust of the machine can be too old.
    script = f"""cd {ROOT}
curl -sSf --retry 3 https://sh.rustup.rs | sh -s -- -y -q --profile minimal
command -v nvcc || python3 -m pip install -q nvidia-cublas-cu12
cargo build -q --release -p frugl-cli
frugl --version"""
    sh("bash", "-ec", script, limit=900)


def text_of(tokenizer):
    """Python files of this repo with at least FIRST tokens, and the limits among them."""
    files = sorted(p for p in glob.glob(f"{ROOT}/examples/**/*.py", recursive=True))
    parts = []
    for i, path in enumerate(files):
        with open(path, encoding="utf-8") as f:
            parts.append((os.path.relpath(path, ROOT), f.read()))
        if i == 1:
            parts.append(("billing/limits.py", LIMITS))
    lines = "".join(f"\n==> {name} <==\n{text}" for name, text in parts).splitlines(keepends=True)
    few, many = 0, len(lines)
    while many - few > 1:  # The fewest lines that have as many tokens.
        half = (few + many) // 2
        few, many = (few, half) if tokens("".join(lines[:half]), tokenizer) >= FIRST else (half, many)
    text = "".join(lines[:many])
    if LIMITS not in text or tokens(text, tokenizer) < FIRST:
        stop("the files of examples/ are too few for the prompt")
    return text


def tokens(text, tokenizer):
    with open(f"{OUT}/text.txt", "w", encoding="utf-8") as f:
        f.write(text)
    subprocess.run(["frugl", "encode", f"{OUT}/text.txt", "--tokenizer", tokenizer, "-o", f"{OUT}/text.bin"], check=True, capture_output=True, timeout=60)
    # A header of 1024 bytes, then 4 bytes for each token.
    return (os.path.getsize(f"{OUT}/text.bin") - 1024) // 4


class Peak(threading.Thread):
    """The most memory of the GPU that is in use, in GiB, looked at twice a second."""

    def __init__(self):
        super().__init__(daemon=True)
        self.most, self.fails = 0, 0

    def run(self):
        while not TRY:
            try:
                self.most = max(self.most, int(gpu("memory.used")) / 1024)
            except (subprocess.SubprocessError, ValueError):
                self.fails += 1
            time.sleep(0.5)


def serve():
    command = ["frugl", "serve", TRY or MODEL, *RUNS, "--port", str(PORT), "--temperature", "0"]
    print("$", *command, flush=True)
    log = open(f"{OUT}/serve.log", "w")
    run = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
    atexit.register(run.kill)  # However this script ends, the server ends too.
    began = time.time()
    while True:
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{PORT}/v1/models", timeout=5).read()
            break
        except OSError:
            if run.poll() is not None or time.time() - began > 65 * 60:
                with open(f"{OUT}/serve.log") as f:
                    said = f.read()[-3000:]
                if "does not fit" in said or "out of memory" in said:
                    result(f"{CONTEXT} tokens of context", "they do not fit", f"{ON_CARD} GiB", False)
                stop(f"frugl serve did not start. It said:\n{said}")
            time.sleep(1)
    print(f"the server was ready after {time.time() - began:.0f} s", flush=True)
    return run


def ask(messages, most, what=None, mark=0):
    """Sends a request, whose answer the mark `what` awaits for `mark` seconds. Returns the seconds to the first piece of the answer, the reply and what the prompt took."""
    body = {"messages": messages, "tools": TOOLS, "temperature": 0, "max_tokens": most, "stream": True, "stream_options": {"include_usage": True}}
    request = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    began, first, reply, usage = time.time(), None, {"role": "assistant", "content": ""}, None
    calls = {}
    global waiting
    waiting = (what, mark, began) if what else None
    try:
        with urllib.request.urlopen(request, timeout=1200) as stream:
            for line in stream:
                if not line.startswith(b"data: {"):
                    continue
                piece = json.loads(line[6:])
                if "error" in piece:
                    stop(f"frugl serve answered {piece['error']}")
                usage = piece.get("usage") or usage
                for delta in (c["delta"] for c in piece.get("choices", [])):
                    if first is None and any(delta.get(k) for k in ("content", "reasoning_content", "tool_calls")):
                        first, waiting = time.time() - began, None
                    for k in ("content", "reasoning_content"):
                        if delta.get(k):
                            reply[k] = reply.get(k, "") + delta[k]
                    for call in delta.get("tool_calls") or []:
                        kept = calls.setdefault(call.get("index", 0), {"id": "", "type": "function", "function": {"name": "", "arguments": ""}})
                        kept["id"] = call.get("id") or kept["id"]
                        for k, v in (call.get("function") or {}).items():
                            kept["function"][k] += v or ""
    except urllib.error.HTTPError as e:
        waiting = None
        stop(f"frugl serve answered {e.code}: {e.read().decode()[:1000]}")
    except OSError as e:
        stop(f"frugl serve gave no whole answer: {e}")
    if calls:
        reply["tool_calls"] = [calls[i] for i in sorted(calls)]
    if usage is None or first is None:
        stop("the answer has no text or does not say how long the prompt was")
    cached = usage["prompt_tokens_details"]["cached_tokens"]
    took = time.time() - began
    print(f"{usage['prompt_tokens']} prompt tokens, {cached} of them in the cache, first piece after {first:.2f} s, "
          f"{usage['completion_tokens']} tokens written in {took - first:.1f} s more", flush=True)
    print(json.dumps(reply)[:1500], flush=True)
    return first, reply, usage["prompt_tokens"], cached


def called(reply, number):
    """The reply with one call of read_file, as an agent sends it back."""
    if len(reply.get("tool_calls", [])) != 1:
        print("the model did not call one tool, so the script writes the call")
        call = {"id": f"call_{number}", "type": "function", "function": {"name": "read_file", "arguments": '{"path": "billing/late.py"}'}}
        reply = {"role": "assistant", "content": f"LATE_FEE_CENTS is {FEE}.", "tool_calls": [call]}
    return reply


def result_of(reply, text):
    return {"role": "tool", "tool_call_id": reply["tool_calls"][0]["id"], "content": text}


def code(lines, start=0):
    """Lines of Python, each different."""
    names = ["customer", "invoice", "reminder", "payment", "account", "period", "rate", "balance"]
    return "".join(f"    {names[i % 8]}_{i} = max({names[(i + 3) % 8]}s[{i}], {i * 7 % 90})\n" for i in range(start, start + lines))


def main():
    if sys.argv[1:] and not TRY:
        sys.exit(__doc__)
    os.environ.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES="0")  # The second GPU stays unused.
    signal.signal(signal.SIGALRM, lambda *_: stop(f"{ALL // 60} minutes are over"))
    signal.alarm(ALL)
    os.makedirs(OUT, exist_ok=True)
    if not TRY:
        install(machine())
    peak = Peak()
    peak.start()
    run = serve()
    try:
        home = TRY or sh("frugl", "download", MODEL, limit=60).strip().split("\n")[-1]  # It is there already.
        text = text_of(glob.glob(f"{home}/**/tokenizer.json", recursive=True)[0])
        messages = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"These are files of the project:\n{text}\n\nWhat is LATE_FEE_CENTS in billing/limits.py? Say it in one short sentence "
                                        "and then call read_file for billing/late.py."},
        ]
        first, reply, size, _ = ask(messages, 20 if TRY else 600, "first prompt", FIRST_SECONDS)
        if size < FIRST:
            stop(f"the first prompt has {size} tokens and not {FIRST}")
        found = str(FEE) in json.dumps(reply)
        print(f"RESULT the answer has the number from the prompt: {'yes' if found else 'NO'}", flush=True)
        if not found and not TRY:
            stop("the model did not find the number in its prompt, so its speed proves nothing")
        fast = result(f"first prompt of {size} tokens", f"{first:.1f} s", f"{FIRST_SECONDS} s", first <= FIRST_SECONDS)
        reply = called(reply, 1)
        messages += [reply, result_of(reply, "def late(invoices, customers):\n" + code(18))]
        then, reply, whole, cached = ask(messages, 20 if TRY else 300, "next request", NEXT_SECONDS)
        soon = result(f"next request with {whole - cached} new tokens", f"{then:.1f} s", f"{NEXT_SECONDS} s", then <= NEXT_SECONDS)
        if fast and soon:
            reply = called(reply, 2)
            messages += [reply, result_of(reply, "def all_of_them(invoices, customers):\n" + code(70, 18))]
            third, _, whole, cached = ask(messages, 20 if TRY else 100)
            print(f"RESULT a request with {whole - cached} new tokens: {third:.1f} s, without a mark", flush=True)
    finally:
        run.terminate()
        run.wait()
        with open(f"{OUT}/serve.log") as f:
            print("serve.log:\n" + f.read()[-4000:])
    if peak.fails > 5 or (not TRY and not peak.most):
        stop("nvidia-smi gave no answer, so the memory on the card is not known")
    small = result(f"{CONTEXT} tokens of context", f"{peak.most:.2f} GiB on the card", f"{ON_CARD} GiB", peak.most <= ON_CARD)
    print(f"{'step 1 PASSED' if fast and soon and small else 'step 1 MISSED'} after {(time.time() - START) / 60:.0f} minutes")


if __name__ == "__main__":
    main()
