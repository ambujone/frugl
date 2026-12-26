"""Teaches Qwen4-35B-A3B a job on a free Kaggle machine with two T4s.

In a Kaggle notebook with the accelerator GPU T4 x2 and the internet on:

    !git clone -q --depth 1 https://github.com/ambujone/frugl
    !python3 -u frugl/examples/qwen4/two_t4.py

It runs these parts in order. Each one stops the script if it misses its mark
in MARKS.md or takes longer than its limit:

    machine     two T4s, 119 GB of disk, 26 GiB of memory      2 minutes
    plan        both programs fit both GPUs                    8 minutes
    download    114 GB                                        60 minutes
    check       loads the weights, compares, trains 20 steps  30 minutes
    job         asks, trains, asks again and scores            4 hours

With --one-gpu it runs on ONE T4. It builds frugl from this folder, needs 66 GB
of disk, downloads 60 GB and first loads the model for five steps of 512 tokens:

    !python3 -u frugl/examples/qwen4/two_t4.py --one-gpu

The model, the answers and the scores go to /kaggle/working/qwen4.
"""
import json, math, os, re, shutil, signal, subprocess, sys, threading, time, urllib.request, zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
JOBS = os.path.join(os.path.dirname(HERE), "jobs")
sys.path[:0] = [JOBS, os.path.join(JOBS, "assistant")]
import prepare
from lib import download, rows, shuffled
from run import messages

if sys.argv[1:] not in ([], ["--one-gpu"]):
    sys.exit(__doc__)
ONE = len(sys.argv) == 2
MODEL = "Qwen/Qwen4-35B-A3B-FP8" if ONE else "Qwen/Qwen4-35B-A3B"
VERSION = "0.5.14"
NAME = f"frugl-v{VERSION}-x86_64-unknown-linux-gnu"
SHA256 = "5f5255c8ce7dc0a47b0eb484dd815f23b8acb3ddf297065e40d5290929348acd"
WIKITEXT = "https://huggingface.co/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip"
OUT = "/kaggle/working/qwen4"
GPUS = ["--backend", "cuda", *([] if ONE else ["--devices", "2"]), "--budget", "13GiB"]
PORT = 8099

# The marks. MARKS.md gives the reason for each.
DISK, MEMORY, FREE = 66 if ONE else 119, 26, 1024  # GB, GiB and MiB
PLANNED = 13.56  # GiB on each GPU
KNOWN, NEAR = math.log(8.5368), 0.25  # Unsloth's perplexity of the model on WikiText-2
FACTS = [
    ("What is the capital of France?", "paris"),
    ("Which planet is known as the Red Planet?", "mars"),
    ("What is the chemical symbol for gold?", "au"),
    ("Who wrote Romeo and Juliet?", "shakespeare"),
    ("What is 17 plus 25?", "42"),
    ("What is the largest ocean on Earth?", "pacific"),
]
FACTS_RIGHT = 5
CHECK, JOB = 30 * 60, 4 * 60 * 60  # seconds
LOAD, ALL = 15 * 60, 345 * 60  # seconds for the first five steps and for everything, on one GPU
END = time.time() + (ALL if ONE else 24 * 60 * 60)
GPU_PEAK, HOST_PEAK, STEP, SLOWEST = 14.5, 26, 10, 20  # GiB and seconds, on one GPU
ASKING, TRAINING = 40 * 60, 80 * 60  # seconds for one way to ask and for the training
STEPS, FEWEST = 900, 300
USED, TEST, EXAMPLES = 400, 150, 4  # test rows of earlier jobs, new ones and examples in the prompt
LONGEST = 130  # letters of a request and its answer, which fit in 128 tokens with the prompt
WEAK = 50  # percent


def stop(why):
    sys.exit(f"STOPPED: {why}")


def left(until):
    return max(until - time.time(), 1)


def memory(what="MemAvailable"):
    with open("/proc/meminfo") as f:
        return int(re.search(what + r":\s+(\d+)", f.read())[1]) / 2**20


def gpus(what):
    out = subprocess.run(["nvidia-smi", f"--query-gpu={what}", "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True, timeout=30)
    return out.stdout.strip().split("\n")[: 1 if ONE else None]


def sh(*command, limit, end=None, least=None):
    """Runs a command for at most `limit` seconds and returns what it prints. After `end` seconds it gets a Ctrl-C.
    `least` gets the least free memory of the computer in GiB and of each GPU in MiB."""
    print("$", *command, flush=True)
    run = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True)
    why, start = [], time.time()

    def watch():
        told, lost = False, 0
        while run.poll() is None:
            took = time.time() - start
            if least is not None:
                try:
                    now, lost = [memory(), *map(int, gpus("memory.free"))], 0
                    least[:] = [min(a, b) for a, b in zip(least or now, now)]
                except (subprocess.SubprocessError, ValueError):
                    lost += 1
            if took > limit or lost > 5 or (least and least[0] < 0.7):
                why.append(f"took over {limit / 60:.0f} minutes" if took > limit else "ran while nvidia-smi gave no answer, so its memory is not known"
                           if lost > 5 else "left less than 0.7 GiB of memory")
                os.killpg(run.pid, signal.SIGKILL)
                return
            if end and took > end and not told:
                told = True
                run.send_signal(signal.SIGINT)
            time.sleep(1)

    threading.Thread(target=watch, daemon=True).start()
    out = []
    try:
        for text in run.stdout:
            out.append(text)
            print(text, end="", flush=True)
    except BaseException:  # The time for everything is over.
        os.killpg(run.pid, signal.SIGKILL)
        raise
    code = run.wait()
    if code or why:
        stop(f"`{' '.join(command)[:120]}` {why[0] if why else f'ended with exit code {code}'}")
    return "".join(out)


def machine():
    """Stops on a machine that is too small and returns the folder for the model."""
    if not shutil.which("nvidia-smi") or not ONE and len(gpus("name")) != 2:
        stop("this needs two GPUs. Pick the accelerator GPU T4 x2")
    if ONE and "T4" not in gpus("name")[0]:
        stop(f"the marks are for a T4 and this is a {gpus('name')[0]}. Pick the accelerator GPU T4 x2, of which the run takes one")
    for line in gpus("name,memory.total,memory.free"):
        print("GPU", line)
    places = [p for p in ("/kaggle/temp", "/tmp", "/root") if os.path.isdir(p) or not os.makedirs(p, exist_ok=True)]
    place = max(places, key=lambda p: shutil.disk_usage(p).free)
    free = shutil.disk_usage(place).free / 1e9
    print(f"{free:.0f} GB of disk are free in {place} and {memory():.1f} GiB of memory", flush=True)
    if free < DISK:
        stop(f"the model needs {DISK} GB of disk. Start a new session to get another machine")
    if memory() < MEMORY:
        stop(f"the run needs {MEMORY} GiB of free memory")
    return place


def install(place):
    os.environ["XDG_CACHE_HOME"] = f"{place}/cache"
    os.environ["PATH"] = f"{place}/{NAME}:/usr/local/cuda/bin:" + os.environ["PATH"]
    if ONE:  # The released 0.5.14 does not read the FP8 files of this model.
        os.environ["CARGO_TARGET_DIR"] = f"{place}/target"
        os.environ["PATH"] = f"{place}/target/release:{os.path.expanduser('~/.cargo/bin')}:" + os.environ["PATH"]
        os.environ["RUSTUP_INIT_SKIP_PATH_CHECK"] = "yes"  # The Rust of the machine can be too old.
        script = f"""cd {HERE}
curl -sSf --retry 3 https://sh.rustup.rs | sh -s -- -y -q --profile minimal
command -v nvcc || python3 -m pip install -q nvidia-cublas-cu12
ldconfig -p | grep -q libopenblas || (apt-get -qq update && apt-get -qq install -y libopenblas-dev) >/dev/null 2>&1
cargo build -q --release -p frugl-cli
frugl --version
frugl train ../tiny/tiny.frugl --backend cuda --steps 2 --sample 0 --save {place}/tiny.safetensors"""
        return sh("bash", "-ec", script, limit=900)
    file = f"{place}/{NAME}.tar.gz"
    download(f"https://github.com/ambujone/frugl/releases/download/v{VERSION}/{NAME}.tar.gz", file)
    script = f"""echo "{SHA256}  {file}" | sha256sum -c && tar -xzf {file} -C {place}
ldconfig -p | grep -q libopenblas || (apt-get -qq update && apt-get -qq install -y libopenblas-dev) >/dev/null 2>&1
frugl --version"""
    sh("bash", "-ec", script, limit=300)


def edit(path, changes):
    with open(path) as f:
        text = f.read()
    for old, new in changes:
        if text.count(old) != 1:
            stop(f"{path} has no single `{old}`")
        text = text.replace(old, new)
    with open(path, "w") as f:
        f.write(text)


def programs(place):
    """Writes text.frugl for the check and job.frugl for the job. Stops if one does not fit."""
    made = []
    first = [("five", ["--batch", "1", "--context", "512"], "every 5 on val batches 1")] if ONE else []
    for name, extra, every in (*first, ("text", ["--batch", "1", "--context", "1024"], "every 20 on val batches 32"),
                               ("job", ["--batch", "4", "--context", "128", "--chat"], "every 300 on val batches 10")):
        path = f"{place}/{name}.frugl"
        sh("frugl", "new", MODEL, "--lora", "16", "--weights", "q4", *extra, "-o", path, limit=60)
        edit(path, [("lr = 1e-3", "lr = 2e-4"), ("every 50 on val batches 10", every)])
        plan = sh("frugl", "plan", path, *GPUS, limit=180)
        needs = [float(x) for x in re.findall(r"^on a CUDA GPU ([\d.]+) GiB in all" if ONE else r"^GPU \d, layers.*on a CUDA GPU ([\d.]+) GiB in all", plan, re.M)]
        print(f"RESULT plan of {name}: {needs} GiB, the mark is {PLANNED}", flush=True)
        if len(needs) != (1 if ONE else 2) or max(needs) > PLANNED:
            stop(f"{name}.frugl does not fit {'the GPU' if ONE else 'both GPUs'} with 1 GiB to spare")
        made.append(path)
    return made


def data(home):
    """Writes the rows to learn from next to the model and returns the new test rows and the prompts."""
    prepare.main()
    kept = {}
    for r in rows("source/en-US.jsonl"):
        if r["partition"] == "test" and not re.search(r"[;=]", r["annot_utt"]):
            kept[r["id"]] = {"id": f"test-{r['id']}", "input": r["utt"].strip(), "right": prepare.line(r)}
    seen, test = set(), []
    for c in shuffled(kept.values()):
        text = " ".join(c["input"].lower().split())
        if text not in seen:
            seen.add(text)
            test.append(c)
    if test[:USED] != rows("data/test.jsonl"):
        stop("the first test rows are not those of the earlier jobs")
    test = test[USED : USED + TEST]
    words = lambda text: set(re.findall(r"\w+", text.lower()))
    asked = [words(c["input"]) for c in test]
    near = lambda a, b: len(a & b) >= 0.8 * len(a | b)
    size = lambda r: sum(len(m["content"]) for m in r["messages"][1:])
    known = [r for r in rows("data/train.jsonl") if not any(near(words(r["messages"][1]["content"]), a) for a in asked)]
    learn = [r for r in known if size(r) <= LONGEST]
    print(f"{len(learn)} rows to learn from and {len(test)} new test rows", flush=True)
    with open("data/prompts.json") as f:
        prompts = json.load(f)
    prompts["examples"] = [e for e in prompts["examples"] if not any(near(words(e["input"]), a) for a in asked)][:EXAMPLES]
    for path, lines in ((f"{home}/train.jsonl", learn), (f"{OUT}/train.jsonl", known), (f"{OUT}/test.jsonl", test)):
        with open(path, "w") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in lines)
    shutil.copy("data/val.jsonl", f"{home}/val.jsonl")
    return test, prompts


class Serve:
    """Answers on the CPU, where the whole model fits. `Serve(...)(messages)` gives the text."""

    def __init__(self, *model, until):
        command = ["frugl", "serve", *model, "--weights", "q4", "--port", str(PORT)]
        print("$", *command, flush=True)
        self.log = open(f"{OUT}/serve.log", "a")
        self.run = subprocess.Popen(command, stdout=self.log, stderr=subprocess.STDOUT)
        try:
            while True:
                try:
                    urllib.request.urlopen(f"http://127.0.0.1:{PORT}/v1/models", timeout=5).read()
                    break
                except OSError:
                    if self.run.poll() is not None or time.time() > until:
                        stop(f"frugl serve did not start. The reason is in {OUT}/serve.log")
                    time.sleep(1)
        except BaseException:
            self.run.kill()
            raise

    def __call__(self, chat, tokens=60):
        body = json.dumps({"messages": chat, "temperature": 0, "max_tokens": tokens}).encode()
        ask = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", body, {"Content-Type": "application/json"})
        with urllib.request.urlopen(ask, timeout=900) as reply:
            return json.load(reply)["choices"][0]["message"]["content"] or ""

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.run.terminate()
        self.run.wait()
        self.log.close()


def losses(path):
    """The losses in a --log file, and those on the rows kept back. frugl writes null for a loss that is not a number."""
    log = rows(path)
    if any(r["loss"] is None for r in log[1:]) or log[0]["val"] is None:
        stop(f"a loss in {path} is not a number")
    return [r["loss"] for r in log if r["loss"] is not None], [r["val"] for r in log if r["val"] is not None], log


def peaks(least):
    """Stops if a run on one GPU took more memory than its marks allow."""
    if ONE:
        gpu, host = int(gpus("memory.total")[0]) / 1024 - least[1] / 1024, memory("MemTotal") - least[0]
        print(f"RESULT peak in use: {gpu:.2f} GiB of the GPU and {host:.1f} GiB of memory. The marks are {GPU_PEAK} and {HOST_PEAK}", flush=True)
        if gpu > GPU_PEAK or host > HOST_PEAK:
            stop("the run took more memory than its mark")


def five_steps(home, program):
    """Loads the model and trains five steps, the cheapest part that can end the run on one GPU."""
    start, least = time.time(), []
    sh("frugl", "train", program, *GPUS, "--sample", "0", "--steps", "5", "--seed", "0", "--tokenizer", f"{home}/tokenizer.json",
       "--log", f"{OUT}/five.log", "--save", f"{OUT}/five.safetensors", limit=LOAD, least=least)
    loss, _, log = losses(f"{OUT}/five.log")
    step = sorted(b["seconds"] - a["seconds"] for a, b in zip(log[1:-1], log[2:-1]))[1]
    print(f"RESULT loaded and trained {len(loss)} steps in {(time.time() - start) / 60:.1f} minutes, losses {loss}")
    print(f"RESULT one step of 512 tokens: {step:.2f} s, the mark of {STEP} s is {'held' if step <= STEP else 'MISSED'}", flush=True)
    peaks(least)
    if step > SLOWEST:
        stop(f"a step takes more than {SLOWEST} s")


def check(place, home, program, first):
    until = time.time() + CHECK
    download(WIKITEXT, f"{place}/wikitext.zip")
    with zipfile.ZipFile(f"{place}/wikitext.zip") as z:
        for name, part in (("train", "train"), ("val", "test")):
            with open(f"{place}/{name}.txt", "wb") as f:
                f.write(z.read(f"wikitext-2-raw/wiki.{part}.raw"))
            sh("frugl", "encode", f"{place}/{name}.txt", "--tokenizer", f"{home}/tokenizer.json", "-o", f"{home}/{name}.bin", limit=120)
    if ONE:
        five_steps(home, first)
        until = time.time() + CHECK
    least = []
    sh("frugl", "train", program, *GPUS, "--sample", "0", "--steps", "20", "--seed", "0", "--tokenizer", f"{home}/tokenizer.json",
       "--log", f"{OUT}/check.log", "--save", f"{OUT}/check.safetensors", limit=left(until), least=least)
    loss, val, log = losses(f"{OUT}/check.log")
    took = sorted(b["seconds"] - a["seconds"] for a, b in zip(log[2:-1], log[3:-1]))
    print(f"RESULT least free: {least[0]:.1f} GiB of memory, {', '.join(f'{m} MiB on GPU {i}' for i, m in enumerate(least[1:]))}. The marks are 1 GiB each")
    peaks(least)
    print(f"RESULT loss on WikiText-2: {val[0]:.4f} before and {val[-1]:.4f} after 20 steps. The known one is {KNOWN:.4f}")
    print(f"RESULT one step of 1,024 tokens: {took[len(took) // 2]:.2f} s", flush=True)
    with Serve(home, "--context", "2048", until=until) as ask:
        right = 0
        for question, want in FACTS:
            text = ask([{"role": "user", "content": question + " Answer in a few words."}], 30)
            right += want in re.findall(r"\w+", text.lower())
            print(f"{question} {text!r}", flush=True)
    print(f"RESULT known answers: {right} of {len(FACTS)}, the mark is {FACTS_RIGHT}")
    print(f"RESULT the check took {(time.time() - until + CHECK) / 60:.0f} minutes", flush=True)
    if len(loss) != 20 or len(val) != 2:
        stop("a loss is missing")
    if abs(val[0] - KNOWN) > NEAR:
        stop(f"the loss of the loaded model is more than {NEAR} from the known one")
    if val[-1] > val[0] + 0.05:
        stop("the loss went up in 20 steps")
    if least[0] < 1 or min(least[1:]) < FREE:
        stop("less than 1 GiB stayed free")
    if right < FACTS_RIGHT:
        stop("the loaded model does not know what it should know")
    if time.time() > until:
        stop("the check took over 30 minutes")


def job(home, program, longer):
    """`longer` is a program with the same LoRA and room for 1,024 tokens, which answers after the training."""
    start = time.time()
    test, prompts = data(home)
    answers = {}

    def ask_all(ask, arm, style):
        """Asks in the order of the file until the time is over. score.py takes the rows that all have."""
        # The last ten minutes are for an answer that has begun and for the score.
        end, answers[arm] = min(time.time() + ASKING, start + JOB - 600, END - 600), []
        for c in test:
            if time.time() > end:
                break
            answers[arm].append(ask(messages(c, prompts, style)))
            with open(f"{OUT}/answers.json", "w") as f:
                json.dump(answers, f, indent=1, ensure_ascii=False)
        print(f"{arm}: {len(answers[arm])} of {len(test)} rows", flush=True)

    with Serve(home, "--context", "2048", until=start + 1200) as ask:
        ask_all(ask, "untrained", "instructions")
        ask_all(ask, "4 examples", "examples")
    score = [sys.executable, f"{HERE}/score.py", OUT]
    best = max(int(n) for n in re.findall(r"^(?:untrained|4 examples) .*\((\d+)%\)", sh(*score, limit=600), re.M))
    if best > WEAK:
        stop(f"the untrained model gets {best}% right, so it is not weak at this job")
    lora, least = f"{OUT}/lora.safetensors", []
    sh("frugl", "train", program, *GPUS, "--sample", "0", "--steps", str(STEPS), "--seed", "0", "--tokenizer", f"{home}/tokenizer.json",
       "--log", f"{OUT}/job.log", "--save", lora, limit=TRAINING + 600, end=TRAINING, least=least)
    peaks(least)
    loss, val, _ = losses(f"{OUT}/job.log")
    print(f"RESULT {len(loss)} steps, loss on the rows kept back {val}", flush=True)
    if len(loss) < FEWEST:
        stop(f"fewer than {FEWEST} steps")
    with Serve(longer, "--load", lora, "--tokenizer", f"{home}/tokenizer.json", until=start + JOB) as ask:
        ask_all(ask, "trained", "taught")
    if time.time() > start + JOB:
        stop("the job took over 4 hours")
    sh(*score, limit=600)
    print(f"RESULT the job took {(time.time() - start) / 60:.0f} minutes, the mark is {JOB // 60}")


def main():
    # A script started with `&` ignores Ctrl-C, and so would the training that has to stop and save in time.
    signal.signal(signal.SIGINT, signal.default_int_handler)
    if ONE:  # The second GPU of the machine stays unused.
        os.environ.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES="0")
        signal.signal(signal.SIGALRM, lambda *_: stop(f"{ALL // 60} minutes are over"))
        signal.alarm(ALL)
    os.makedirs(OUT, exist_ok=True)
    os.chdir(os.path.join(JOBS, "assistant"))
    place = machine()
    install(place)
    made = programs(place)
    home = sh("frugl", "download", MODEL, limit=3600).strip().split("\n")[-1]
    *first, text, chats = (shutil.copy(path, home) for path in made)  # A program reads its files from its own folder.
    check(place, home, text, *first or [None])
    job(home, chats, text)


if __name__ == "__main__":
    main()
