"""Teaches NVIDIA's Nemotron-Labs-Cascade-3-30B-A3B your tool call format on one free 16 GB GPU.

In a Kaggle notebook with the accelerator GPU T4 x2, of which it takes one, and
the internet on:

    !curl -sSfLO https://raw.githubusercontent.com/ambujone/frugl/main/examples/nemotron/one_t4.py
    !python3 -u one_t4.py

The model gets a list of tools and a request. It learns to answer with one line,
the name of the tool and its arguments:

    create_virtual_environment {"project_path": "/srv/app", "python_version": "3.8"}

The score is on requests whose tools it never saw in training. MARKS.md has the
marks. The script ends itself after 135 minutes at the most. All that it
measures goes to /kaggle/working/results.txt at once, all that it prints to
log.txt there, the answers to answers.jsonl and the adapter to lora.safetensors.
"""
import ast, json, math, os, random, re, shutil, signal, socket, statistics, subprocess, sys, threading, time, urllib.request

MODEL = "nvidia/Nemotron-Labs-Cascade-3-30B-A3B"
COMMIT = "aa0fee93b4bf716c24d595a9dc905304ab9bd833"  # built if the newest release cannot round a download
ROWS = "https://huggingface.co/datasets/NousResearch/hermes-function-calling-v1/resolve/dae3e1d28cfbcf4b915c04ea1e072030529b4bda/func-calling-singleturn.json"  # Apache-2.0
OUT, PLACE = "/kaggle/working", "/tmp/cascade"
TRAIN_ON = ["--backend", "cuda", "--budget", "13.5GiB", "--matmul", "f32"]  # some values of this model are too large for f16
ANSWER_ON = ["--backend", "cuda", "--budget", "13GiB"]
CONTEXT, ROOM = 1024, 256  # tokens of a training row, and those that an answer may add to one
STEPS, TEST = 300, 60
LIMIT, SAVING = 135 * 60, 4 * 60  # seconds for everything, and those of them that are kept to stop and save
TRAINING, AFTER = 45 * 60, 20 * 60  # seconds of training at the most, and those kept for the answers after it
ASKING = 35 * 60  # seconds for the answers before the training
DISK, MEMORY = 40, 24  # GB and GiB that have to be free
GPU_PEAK, SLOWEST, AHEAD = 14.5, 60, 20  # the marks: GiB, seconds and points
ENOUGH = 40  # rows with answers from before and after, under which the points say nothing
PORT = 8099
WRITTEN = "results.txt log.txt test.jsonl answers.jsonl serve.log train.log lora.safetensors lora.safetensors.status".split()

TASK = "You pick the tool for a coding agent. These are the tools, one on each line:\n{tools}\n\nAnswer with the one tool call that does what the user asks."
FORMAT = '\n\nWrite one line and nothing else: the name of the tool, a space and its arguments as a JSON object, such as\nread_file {"path": "src/main.rs", "lines": 40}'

START = time.time()
children = []


class Stop(Exception):
    pass


def left():
    """The seconds until the script has to begin to stop."""
    return START + LIMIT - SAVING - time.time()


def say(text):
    print(text, flush=True)
    with open(f"{OUT}/log.txt", "a") as f:
        f.write(text + "\n")


def result(text):
    say("RESULT " + text)
    with open(f"{OUT}/results.txt", "a") as f:
        f.write(f"[{(time.time() - START) / 60:5.1f} min] {text}\n")
        f.flush()
        os.fsync(f.fileno())


def memory():
    """The memory of the computer that is free, in GiB."""
    with open("/proc/meminfo") as f:
        return int(re.search(r"MemAvailable:\s+(\d+)", f.read())[1]) / 2**20


def gpu(what):
    """What nvidia-smi says of the first GPU, the only one that the run takes."""
    out = subprocess.run(["nvidia-smi", f"--query-gpu={what}", "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True, timeout=30)
    return out.stdout.strip().split("\n")[0]


class Peak:
    """The most memory of the GPU in use while it runs, in GiB, with what the driver keeps for itself."""

    def __enter__(self):
        self.most, self.over = 0, threading.Event()
        self.thread = threading.Thread(target=self.watch, daemon=True)
        self.thread.start()
        return self

    def watch(self):
        while not self.over.wait(0.5):
            try:
                total, free = map(int, gpu("memory.total,memory.free").split(","))
                self.most = max(self.most, (total - free) / 1024)
            except (subprocess.SubprocessError, ValueError):
                pass

    def __exit__(self, *_):
        self.over.set()
        self.thread.join()


def interrupt(run):
    """Ctrl-C, on which frugl saves what it trained. A second one would end it before it has saved."""
    if run.poll() is None and not getattr(run, "interrupted", False):
        run.interrupted = True
        run.send_signal(signal.SIGINT)


def end(run, patience):
    """Ctrl-C and after `patience` seconds the hard way."""
    if run.poll() is None:
        interrupt(run)
        try:
            run.wait(patience)
        except subprocess.TimeoutExpired:
            os.killpg(run.pid, signal.SIGKILL)
            run.wait()


def sh(*command, limit, soft=None):
    """Runs a command, prints what it prints at once and returns that. After `soft` seconds it gets a Ctrl-C and
    after `limit` seconds the script stops."""
    say("$ " + " ".join(command)[:300])
    limit = min(limit, max(left(), 1))
    run = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace", start_new_session=True)
    children.append(run)
    late = []
    timers = [threading.Timer(limit, lambda: (late.append(True), end(run, 120)))]
    if soft:
        timers.append(threading.Timer(max(min(soft, limit - 1), 1), lambda: interrupt(run)))
    for t in timers:
        t.daemon = True
        t.start()
    out = []
    for line in run.stdout:
        out.append(line)
        say(line.rstrip("\n"))
    code = run.wait()
    for t in timers:
        t.cancel()
    children.remove(run)
    if late or code:
        raise Stop(f"`{' '.join(command)[:120]}` {f'took over {limit / 60:.0f} minutes' if late else f'ended with exit code {code}'}")
    return "".join(out)


def machine():
    if not shutil.which("nvidia-smi"):
        raise Stop("this needs a GPU. Pick the accelerator GPU T4 x2")
    disk = shutil.disk_usage(PLACE).free / 1e9
    result(f"machine: {gpu('name,memory.total')} MiB, {disk:.0f} GB of disk and {memory():.1f} GiB of memory free, {os.cpu_count()} CPUs")
    if "T4" not in gpu("name"):
        raise Stop("the marks are for a T4. Pick the accelerator GPU T4 x2")
    if disk < DISK or memory() < MEMORY:
        raise Stop(f"the run needs {DISK} GB of disk in {PLACE} and {MEMORY} GiB of free memory. Restart the session")


def rounds():
    """Whether there is a frugl that can round a model while it downloads."""
    return shutil.which("frugl") and "--weights" in subprocess.run(["frugl", "download", "--help"], capture_output=True, text=True).stdout


def install():
    """The frugl that is there, else the newest release, or the commit above if neither can round a model while it downloads."""
    if not rounds():
        sh(sys.executable, "-m", "pip", "install", "-q", "-U", "frugl", limit=300)
    sh(sys.executable, "-m", "pip", "install", "-q", "tokenizers<1", limit=300)  # 1.0 has other names for all of it.
    if not shutil.which("nvcc"):
        sh(sys.executable, "-m", "pip", "install", "-q", "nvidia-cublas-cu12", limit=300)
    if not rounds():
        os.environ["PATH"] = f"{PLACE}/cargo/bin:{os.environ['PATH']}"
        os.environ.update(CARGO_HOME=f"{PLACE}/cargo", RUSTUP_HOME=f"{PLACE}/rustup", CARGO_TARGET_DIR=f"{PLACE}/target")
        sh("bash", "-ec", f"""curl -sSf --retry 3 https://sh.rustup.rs | sh -s -- -y -q --profile minimal --no-modify-path
git init -q {PLACE}/frugl && cd {PLACE}/frugl
git fetch -q --depth 1 https://github.com/ambujone/frugl {COMMIT} && git checkout -q FETCH_HEAD
cargo build -q --release -p frugl-cli""", limit=1200)
        os.environ["PATH"] = f"{PLACE}/target/release:{os.environ['PATH']}"
    result("frugl: " + sh("frugl", "--version", limit=60).strip() + " at " + shutil.which("frugl"))


def parse(text):
    """A call as JSON or, as some rows have it, as a Python dict with JSON's true, false and null."""
    try:
        return json.loads(text)
    except ValueError:
        names = {"true": True, "false": False, "null": None}

        class Names(ast.NodeTransformer):
            def visit_Name(self, name):
                return ast.Constant(names[name.id])

        return ast.literal_eval(Names().visit(ast.parse(text.strip(), mode="eval")))


def fetch(url):
    """The JSON at `url`. Hugging Face answers 429 to a machine that asks often, so it tries for five minutes."""
    for wait in (10, 20, 40, 80, 150, 0):
        try:
            with urllib.request.urlopen(url, timeout=120) as f:
                return json.load(f)
        except (OSError, ValueError) as e:
            if not wait:
                raise Stop(f"{url} did not download: {e}")
            say(f"{e}, trying again in {wait} s")
            time.sleep(wait)


def data(source, tokenizer):
    """Writes the rows of `source` to train.jsonl and val.jsonl in PLACE and returns the held-out ones."""
    cases = []
    for row in source:
        said = {m["from"]: m["value"] for m in row["conversations"]}
        calls = re.findall(r"<tool_call>\s*(.*?)\s*</tool_call>", said["gpt"], re.S)
        try:
            call, = map(parse, calls)
            tools = [t.get("function", t) for t in parse(row["tools"])]
            tools = {t["name"]: json.dumps({k: t[k] for k in ("name", "description", "parameters") if k in t}, ensure_ascii=False) for t in tools}
            if call["name"] in tools and isinstance(call["arguments"], dict):
                cases.append({"ask": said["human"].strip(), "tools": tools, "tool": call["name"], "arguments": call["arguments"]})
        except (ValueError, SyntaxError, KeyError, TypeError):
            continue  # No call, several of them or one that cannot be read.
    rng = random.Random(20261230)
    rng.shuffle(cases)
    # Rows that share a tool stay on one side, so that no held-out tool is in the training.
    held, tools_held = [], set()
    for c in cases:
        if len(held) < TEST * 3 // 2 and not tools_held & set(c["tools"]):
            held.append(c)
            tools_held |= set(c["tools"])
    learn = [c for c in cases if not tools_held & set(c["tools"])]

    def filled(side):
        """Each case with tools of other cases of its side added, until the row has close to CONTEXT tokens."""
        others = {name: text for c in side for name, text in c["tools"].items()}
        size = {name: len(tokenizer.encode(text).ids) + 1 for name, text in others.items()}
        for c in side:
            line = f"{c['tool']} {json.dumps(c['arguments'], ensure_ascii=False)}"
            tools = dict(c["tools"])
            chat = lambda: f"<|im_start|>system\n{TASK.format(tools=chr(10).join(tools.values()))}<|im_end|>\n<|im_start|>user\n{c['ask']}<|im_end|>\n<|im_start|>assistant\n<think></think>{line}<|im_end|>\n"
            count = lambda: len(tokenizer.encode(chat(), add_special_tokens=False).ids)
            room = CONTEXT - count()
            if room < 0 or len(tokenizer.encode(line).ids) >= ROOM:
                continue
            names = sorted(set(others) - set(tools))
            rng.shuffle(names)
            while fits := [n for n in names if size[n] <= room and n not in tools]:
                # The last one is the one that leaves the least room.
                name = fits[0] if room > 400 else max(fits, key=size.get)
                tools[name] = others[name]
                room = CONTEXT - count()
            order = sorted(tools)
            rng.shuffle(order)
            yield {**c, "line": line, "system": TASK.format(tools="\n".join(tools[n] for n in order)), "tokens": CONTEXT - room}

    learn, held = list(filled(learn)), list(filled(held))[:TEST]
    for name, part in (("train", learn), ("val", learn[:1])):  # Nothing reads val.jsonl, but the program names it.
        with open(f"{PLACE}/{name}.jsonl", "w") as f:
            for c in part:
                f.write(json.dumps({"messages": [{"role": "system", "content": c["system"]}, {"role": "user", "content": c["ask"]},
                                                 {"role": "assistant", "content": c["line"]}]}, ensure_ascii=False) + "\n")
    with open(f"{OUT}/test.jsonl", "w") as f:
        f.writelines(json.dumps(c, ensure_ascii=False) + "\n" for c in held)
    sizes = sorted(c["tokens"] for c in learn)
    result(f"data: {len(learn)} rows to learn from with {sizes[0]} to {sizes[-1]} tokens, median {sizes[len(sizes) // 2]}, and {len(held)} held-out rows with other tools")
    return held


def same(a, b):
    """Whether two arguments are equal, apart from capitals and spaces around a text."""
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(map(same, a, b))
    if isinstance(a, str) and isinstance(b, str):
        return a.strip().lower() == b.strip().lower()
    return a == b and isinstance(a, bool) == isinstance(b, bool)


def read(text):
    """The tool and the arguments of an answer in the format, or None."""
    name, _, arguments = text.strip().partition(" ")
    try:
        arguments = json.loads(arguments)
    except ValueError:
        return None
    return (name, arguments) if "\n" not in text.strip() and re.fullmatch(r"[\w.-]+", name) and isinstance(arguments, dict) else None


def right(text, case):
    call = read(text)
    return call is not None and call[0] == case["tool"] and same(call[1], case["arguments"])


class Serve:
    def __init__(self, *model):
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", PORT)) == 0:
                raise Stop(f"port {PORT} is in use. Restart the session")
        command = ["frugl", "serve", *model, "--weights", "q4", "--port", str(PORT), *ANSWER_ON]
        say("$ " + " ".join(command))
        self.log = open(f"{OUT}/serve.log", "a")
        self.run = subprocess.Popen(command, stdout=self.log, stderr=subprocess.STDOUT, start_new_session=True)
        children.append(self.run)
        until = time.time() + min(900, max(left(), 1))
        while True:
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{PORT}/v1/models", timeout=5).read()
                return
            except OSError:
                if self.run.poll() is not None or time.time() > until:
                    raise Stop(f"frugl serve did not start. The reason is in {OUT}/serve.log")
                time.sleep(1)

    def ask(self, system, text, seconds):
        body = json.dumps({"messages": [{"role": "system", "content": system}, {"role": "user", "content": text}], "temperature": 0, "max_tokens": ROOM}).encode()
        request = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", body, {"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=seconds) as reply:
            return json.load(reply)["choices"][0]["message"]["content"] or ""

    def __enter__(self):
        return self

    def __exit__(self, *_):
        end(self.run, 20)
        children.remove(self.run)
        self.log.close()


def ask_all(model, held, ways, seconds):
    """Asks row by row in each of the `ways`, a name and what it adds to the prompt, and gives which answers are right.
    When the time is over it ends with the answers that it has."""
    marks, until = {name: [] for name in ways}, time.time() + min(seconds, left() - 90)
    with Peak() as peak, Serve(*model) as serve:
        result(f"the model answers, {(time.time() - START) / 60:.0f} minutes after the start")
        begin = time.time()
        for i, c in enumerate(held):
            if time.time() > until:
                break
            for name, more in ways.items():
                try:
                    text = serve.ask(c["system"] + more, c["ask"], max(until + 30 - time.time(), 1))
                except OSError as e:
                    result(f"no answer to row {i}, {name}: {e!r}")
                    until = 0
                    break
                marks[name].append(right(text, c))
                with open(f"{OUT}/answers.jsonl", "a") as f:
                    f.write(json.dumps({"row": i, "way": name, "right": marks[name][-1], "in_format": read(text) is not None, "answer": text, "label": c["line"]}, ensure_ascii=False) + "\n")
            if i % 10 == 9:
                result("so far " + ", ".join(f"{name} {sum(m)} of {len(m)}" for name, m in marks.items()))
        took = (time.time() - begin) / max(sum(map(len, marks.values())), 1)
    for name, m in marks.items():
        result(f"{name}: {sum(m)} of {len(m)} right, {took:.1f} s an answer, {peak.most:.2f} GiB of the GPU at the most")
    return marks


def try_steps(home):
    """Two steps before anything else, so that a fault shows early."""
    log = f"{PLACE}/first.log"
    with Peak() as peak:
        sh("frugl", "train", f"{home}/tune.frugl", *TRAIN_ON, "--sample", "0", "--steps", "2", "--seed", "0", "--tokenizer", f"{home}/tokenizer.json", "--log", log, limit=15 * 60)
    with open(log) as f:
        loss = [s["loss"] for s in map(json.loads, f) if s["loss"] is not None]
    if len(loss) != 2 or not all(map(math.isfinite, loss)):
        raise Stop(f"the first two steps gave the losses {loss}")
    result(f"two steps run, losses {loss[0]:.4f} and {loss[1]:.4f}, {peak.most:.2f} GiB of the GPU at the most")


def train(home):
    log, lora = f"{OUT}/train.log", f"{OUT}/lora.safetensors"
    seconds = min(TRAINING, left() - AFTER)
    if seconds < 900:  # Reading the weights and compiling take a part of it.
        raise Stop("no time is left to train")
    program = f"{home}/tune.frugl"
    cut = None
    with Peak() as peak:
        try:
            sh("frugl", "train", program, *TRAIN_ON, "--sample", "0", "--steps", str(STEPS), "--seed", "0", "--tokenizer", f"{home}/tokenizer.json",
               "--log", log, "--save", lora, "--save-every", "5", limit=seconds + 240, soft=seconds)
        except Stop as e:
            cut = e  # What it measured until then is written first.
    steps = []
    if os.path.exists(log):
        with open(log) as f:
            steps = [s for s in map(json.loads, f) if s["loss"] is not None]
    loss = [s["loss"] for s in steps]
    took = [b["seconds"] - a["seconds"] for a, b in zip(steps[1:], steps[2:])]
    result(f"trained {len(loss)} steps of {CONTEXT} tokens, {(time.time() - START) / 60:.0f} minutes after the start")
    result(f"MARK peak of the GPU {peak.most:.2f} GiB, at most {GPU_PEAK}: {'held' if loss and 0 < peak.most <= GPU_PEAK else 'MISSED'}")
    if took:
        middle = statistics.median(took)
        result(f"MARK a step takes {middle:.2f} s, at most {SLOWEST}: {'held' if middle <= SLOWEST else 'MISSED'}. The slowest took {max(took):.2f} s")
    if len(loss) >= 30:
        first, then = statistics.mean(loss[:10]), statistics.mean(loss[20:30])
        result(f"MARK mean loss {first:.4f} in steps 1 to 10 and {then:.4f} in steps 21 to 30: {'held' if then < first else 'MISSED'}. The last ten have {statistics.mean(loss[-10:]):.4f}")
    else:
        result(f"MARK the loss over 30 steps: MISSED, only {len(loss)} steps ran")
    if cut:
        raise cut
    return lora


def write(model, path, context):
    """The program for `model`, an id or a config.json."""
    sh("frugl", "new", model, "--chat", "--lora", "16", "--weights", "q4", "--batch", "1", "--context", str(context), "-o", path, limit=60)
    with open(path) as f:
        text = f.read()
    # The held-out rows get a score and no loss.
    text, n = re.subn(r"lr = 1e-3", "lr = 2e-4", re.sub(r"\n  eval +every[^\n]*", "", text))
    if n != 1:
        raise Stop(f"{path} has no single learning rate")
    with open(path, "w") as f:
        f.write(text)
    return path


def job():
    machine()
    install()
    # All that can fail without the model comes before its download.
    from tokenizers import Tokenizer
    held = data(fetch(ROWS), Tokenizer.from_str(json.dumps(fetch(f"https://huggingface.co/{MODEL}/resolve/main/tokenizer.json"))))
    plan = sh("frugl", "plan", write(MODEL, f"{PLACE}/plan.frugl", CONTEXT), *TRAIN_ON, limit=300)
    result("plan: " + "; ".join(line.strip() for line in plan.split("\n") if "CUDA GPU" in line or "in host memory" in line))
    start = time.time()
    home = sh("frugl", "download", MODEL, "--weights", "q4", limit=45 * 60).strip().split("\n")[-1]
    result(f"downloaded and rounded in {(time.time() - start) / 60:.1f} minutes to {sum(e.stat().st_size for e in os.scandir(home) if e.is_file()) / 1e9:.1f} GB")
    for name in ("train.jsonl", "val.jsonl"):
        shutil.copy(f"{PLACE}/{name}", home)
    write(f"{home}/config.json", f"{home}/tune.frugl", CONTEXT)
    longer = write(f"{home}/config.json", f"{home}/answer.frugl", CONTEXT + ROOM)
    try_steps(home)
    before = ask_all([home, "--context", str(CONTEXT + ROOM)], held, {"untrained": "", "untrained with the format in its prompt": FORMAT}, ASKING)
    lora = train(home)
    after = ask_all([longer, "--load", lora, "--tokenizer", f"{home}/tokenizer.json"], held, {"trained": ""}, AFTER)
    n = min(map(len, [*before.values(), after["trained"]]))
    if n < ENOUGH:
        raise Stop(f"only {n} rows have an answer from before and after the training, which is too few to compare")
    points = {name: 100 * sum(m[:n]) / n for name, m in {**before, **after}.items()}
    ahead = points["trained"] - points["untrained"]
    result(f"on the {n} rows that all answered: " + ", ".join(f"{name} {p:.1f}%" for name, p in points.items()))
    result(f"MARK the trained model is {ahead:.1f} points ahead, at least {AHEAD}: {'held' if ahead >= AHEAD else 'MISSED'}")


def main():
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(PLACE, exist_ok=True)
    # An earlier run keeps its files, in a directory of their own.
    old = [f"{OUT}/{f}" for f in os.listdir(OUT) if f in WRITTEN]
    if old:
        os.makedirs(f"{OUT}/before-{START:.0f}")
        for f in old:
            shutil.move(f, f"{OUT}/before-{START:.0f}")
    os.environ.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES="0", XDG_CACHE_HOME=f"{PLACE}/cache")

    def stop(*_):
        signal.alarm(0)
        raise Stop("the time is over")

    # A script started with `&` ignores Ctrl-C, and so would the training that has to stop and save in time.
    signal.signal(signal.SIGINT, signal.default_int_handler)
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGALRM, stop)
    signal.alarm(LIMIT - SAVING)
    code = 1
    try:
        job()
        code = 0
        result("done")
    except (Exception, KeyboardInterrupt) as e:
        result(f"STOPPED: {e if isinstance(e, Stop) else repr(e)}")
    finally:
        signal.alarm(0)
        for run in list(children):
            end(run, SAVING - 60)
        result(f"the script took {(time.time() - START) / 60:.1f} minutes, at most {LIMIT // 60}")
    sys.exit(code)


if __name__ == "__main__":
    main()
