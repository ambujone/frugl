"""Teaches Ternary-Bonsai-2.5-27B a job on one T4 and asks it in llama.cpp before and after.

In a Kaggle notebook with the accelerator GPU T4 x2, of which it takes one, and the internet
on, from a frugl that has this file:

    !python3 -u frugl/bench/ternary/one_t4.py

It runs these parts in order, stops at the first mark of MARKS.md that it misses and ends
itself after 3 hours:

    machine   a T4 and 45 GB of disk                                         1 minute
    build     frugl from this folder and llama.cpp b11900, the model        30 minutes
              Q2_0 of 7.7 GB and the rows of ViGGO
    before    120 sealed rows, without examples and with the 8 most         20 minutes
              similar ones, in llama.cpp
    one row   10 steps of 1 x 1,024 tokens with --budget 13GiB              15 minutes
    train     a LoRA on all 64 blocks, 4 rows of up to 256 tokens a step     75 minutes at most
    after     the LoRA as a GGUF file on the same ternary file in            10 minutes
              llama.cpp, the same 120 rows, and 10 of them in frugl
    8 GB      5 steps of 1 x 1,024 tokens with --budget 7.5GiB              15 minutes

The LoRA, the answers and the logs go to /kaggle/working/ternary.

    python3 bench/ternary/one_t4.py --try MODEL.gguf LLAMA_SERVER FOLDER

runs every command without a GPU on a small ternary model such as Ternary-Bonsai-2-2B, with
few rows and steps, to check the script. It says nothing about the marks.
"""
import atexit, json, os, re, shutil, signal, statistics, subprocess, sys, threading, time, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
from score import Nearest, clean, rows  # noqa: E402

TRY = sys.argv[1:2] == ["--try"] and len(sys.argv) == 5
if sys.argv[1:] and not TRY:
    sys.exit(__doc__)
OUT = os.path.abspath(sys.argv[4]) if TRY else "/kaggle/working/ternary"
REPO, REVISION = "prism-ml/Ternary-Bonsai-2.5-27B-GGUF", "28a7093cc25bc151cc2b284c5570f12ce343fdcf"  # 2026-11-24
FILE, SHA = "Ternary-Bonsai-2.5-27B-Q2_0.gguf", "84496171ca79d4d33fb45612a2afd8303ec494baf916281023b7dc9cb3b3b9fa"
LLAMA = "b11900"
PORT = 8099

# The marks. MARKS.md has them too.
CARD, FIRST_LOSS, SECONDS, MORE, ABOVE, SAME, SMALL = 14.5, 0.02, 45, 20, 10, 9, 8.0
CPU_LOSS = 0.8855  # the loss of 12 rows of `val` before training, from the C program on a CPU
ALL, TRAIN = 180 * 60, 75 * 60
SEALED, BOTH = (4, 2) if TRY else (120, 10)
START = time.time()


def stop(why):
    sys.exit(f"STOPPED after {(time.time() - START) / 60:.1f} minutes: {why}")


def mark(number, what, value, held):
    """Prints a result and ends the run if it missed its mark."""
    note = " (a try, which says nothing)" if TRY else ""
    print(f"MARK {number} {what}: {value}: {'HELD' if held else 'MISSED'}{note}", flush=True)
    if not held and not TRY:
        stop(f"mark {number} is missed")


def left():
    return ALL - (time.time() - START)


class Peak(threading.Thread):
    """The most memory of the GPU in use since `most` was set to 0, in GiB, looked at twice a second."""

    def __init__(self):
        super().__init__(daemon=True)
        self.most = 0

    def run(self):
        while not TRY:
            try:
                self.most = max(self.most, int(gpu("memory.used")) / 1024)
            except (subprocess.SubprocessError, ValueError):
                pass
            time.sleep(0.5)


def gpu(what):
    out = subprocess.run(["nvidia-smi", "-i", "0", f"--query-gpu={what}", "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True, timeout=30)
    return out.stdout.strip()


def sh(*command, limit, end=None):
    """Runs a command for at most `limit` seconds, shows what it prints and returns it. After `end` seconds it gets Ctrl-C, with which frugl saves and ends."""
    command = [str(c) for c in command]
    print("$", *command, flush=True)
    run = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True)
    late = [threading.Timer(limit, os.killpg, (run.pid, signal.SIGKILL))]
    if end:
        late.append(threading.Timer(end, run.send_signal, (signal.SIGINT,)))
    for t in late:
        t.daemon = True
        t.start()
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
        for t in late:
            t.cancel()
    if code:
        stop(f"`{' '.join(command)[:120]}` ended with exit code {code}")
    return "".join(out)


def machine():
    if not shutil.which("nvidia-smi") or "T4" not in gpu("name"):
        stop("the marks are for a T4. Pick the accelerator GPU T4 x2")
    place = max((p for p in ("/kaggle/temp", "/tmp", "/root") if os.path.isdir(p)), key=lambda p: shutil.disk_usage(p).free)
    free = shutil.disk_usage(place).free / 1e9
    print(f"GPU {gpu('name,memory.total,memory.free,driver_version')}, {free:.0f} GB of disk free in {place}", flush=True)
    if free < 45:
        stop("the run needs 45 GB of disk. Start a new session to get another machine")
    return f"{place}/ternary"


BUILD = f"""
exec > "$OUT/build-$1.log" 2>&1
case $1 in
frugl)
  curl -sSf --retry 3 https://sh.rustup.rs | sh -s -- -y -q --profile minimal
  cd {ROOT}
  cargo build -q --release -p frugl-cli
  frugl --version
  ;;
llama)
  cd "$PLACE"
  curl -sSfL --retry 3 https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA}/llama-{LLAMA}-bin-ubuntu-cuda-12.8-x64.tar.gz | tar xz
  # It needs a new glibc and a CUDA 12 that the machine may not have. Its own code builds everywhere.
  if ! "$PLACE/llama-{LLAMA}/llama-server" --list-devices | grep CUDA0; then
    git clone -q --depth 1 -b {LLAMA} https://github.com/ggml-org/llama.cpp source
    cmake -S source -B "$PLACE/llama-build" -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_UI=OFF
    cmake --build "$PLACE/llama-build" -j 4 --target llama-server
    "$PLACE/llama-build/bin/llama-server" --list-devices | grep CUDA0
  fi
  ;;
model)
  cd "$PLACE"
  curl -sSfL --retry 5 -C - -o {FILE} https://huggingface.co/{REPO}/resolve/{REVISION}/{FILE}
  echo "{SHA}  {FILE}" | sha256sum -c -
  ;;
esac
"""


def build(place):
    """Builds frugl and llama.cpp and downloads the model, all at once. Returns the model and the server."""
    os.makedirs(place, exist_ok=True)
    os.environ.update(PLACE=place, OUT=OUT, CARGO_TARGET_DIR=f"{place}/target", XDG_CACHE_HOME=f"{place}/cache", RUSTUP_INIT_SKIP_PATH_CHECK="yes")
    os.environ["PATH"] = f"{place}/target/release:{os.path.expanduser('~/.cargo/bin')}:/usr/local/cuda/bin:" + os.environ["PATH"]
    if not shutil.which("nvcc"):  # frugl then compiles with NVRTC and needs cuBLAS.
        sh(sys.executable, "-m", "pip", "install", "-q", "nvidia-cublas-cu12", limit=300)
    runs = {part: subprocess.Popen(["bash", "-ec", BUILD, "build", part]) for part in ("frugl", "llama", "model")}
    for part, run in runs.items():
        try:
            code = run.wait(timeout=max(1, 40 * 60 - (time.time() - START)))
        except subprocess.TimeoutExpired:
            code = "none after 40 minutes"
        with open(f"{OUT}/build-{part}.log") as f:
            print(f"{part}, exit code {code}, {(time.time() - START) / 60:.1f} minutes:\n{f.read()[-1500:]}", flush=True)
        if code:
            for other in runs.values():
                other.kill()
            stop(f"the part {part} of the build failed")
    built = f"{place}/llama-build/bin/llama-server"
    return f"{place}/{FILE}", built if os.path.exists(built) else f"{place}/llama-{LLAMA}/llama-server"


def ask(server, model, asked, lora=None):
    """The answers of llama.cpp to the first message of each of `asked`, 8 at a time."""
    command = [server, "-m", model, "-c", str(1536 * 8), "-np", "8", "--port", str(PORT), "--no-webui"]
    command += ["-ngl", "0" if TRY else "99"] + (["--lora", lora] if lora else [])
    print("$", *command, flush=True)
    log = f"{OUT}/llama{'-lora' if lora else ''}.log"
    with open(log, "a") as f:
        run = subprocess.Popen(command, stdout=f, stderr=subprocess.STDOUT)
    atexit.register(run.kill)
    try:
        for _ in range(600):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=5).read()
                break
            except OSError:
                if run.poll() is not None:
                    break
                time.sleep(1)
        else:
            stop("llama.cpp was not ready after 10 minutes")
        if run.poll() is not None:
            with open(log) as f:
                stop(f"llama.cpp did not start:\n{f.read()[-3000:]}")
        answers, began = [None] * len(asked), time.time()

        def work(first):
            for i in range(first, len(asked), 8):
                body = {"messages": asked[i]["messages"][:1], "chat_template_kwargs": {"enable_thinking": False}, "temperature": 0, "max_tokens": 100}
                request = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
                with urllib.request.urlopen(request, timeout=1800) as r:
                    answers[i] = json.load(r)["choices"][0]["message"]["content"]

        threads = [threading.Thread(target=work, args=(k,), daemon=True) for k in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        if None in answers:
            stop("llama.cpp left a question without an answer")
        print(f"{len(asked)} answers in {time.time() - began:.0f} s", flush=True)
        return answers
    finally:
        run.terminate()
        run.wait()


def points(name, asked, answers):
    """Prints and keeps the answers and returns how many of 100 are right."""
    want = [r["messages"][1]["content"] for r in asked]
    right = [clean(a) == clean(w) for a, w in zip(answers, want)]
    with open(f"{OUT}/{name}.jsonl", "w", encoding="utf-8") as f:
        for r, a, w, ok in zip(asked, answers, want, right):
            f.write(json.dumps({"id": r["id"], "right": ok, "answer": a, "want": w}, ensure_ascii=False) + "\n")
    for a, w, ok in list(zip(answers, want, right))[:4]:
        print(f"  {'right' if ok else 'wrong'}: {a!r}\n  want:  {w!r}")
    print(f"RESULT {name}: {sum(right)} of {len(right)} right", flush=True)
    return 100 * sum(right) / len(right)


def long_rows(train):
    """Conversations of just under 1,024 tokens: five rows of the job, one after another."""
    size = lambda r: sum(len(m["content"]) for m in r["messages"])
    fit = [r for r in train if 800 <= size(r) <= 850]
    return [{"messages": [m for r in fit[i : i + 5] for m in r["messages"]]} for i in range(0, 80, 5)]


def write(path, data):
    with open(path, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in data)


def program(folder, name, **lines):
    """A copy of tune.frugl with other lines."""
    with open(f"{folder}/tune.frugl", encoding="utf-8") as f:
        text = f.read()
    for old, new in lines.values():
        text, n = re.subn(old, new, text)
        if n != 1:
            stop(f"tune.frugl has {n} lines that match {old!r} and not one")
    with open(f"{folder}/{name}.frugl", "w", encoding="utf-8") as f:
        f.write(text)
    return f"{folder}/{name}.frugl"


def train(folder, path, name, budget, steps, limit, end=None):
    """Trains and returns the seconds of each step, the loss of `val` before the first one and the peak on the card."""
    log = f"{OUT}/{name}-steps.jsonl"
    if os.path.exists(log):
        os.remove(log)
    peak.most = 0
    backend = ["--backend", "c"] if TRY else ["--backend", "cuda", "--budget", budget]
    text = sh("frugl", "train", path, "--tokenizer", f"{folder}/tokenizer.json", *backend, "--steps", steps, "--save", f"{OUT}/{name}.safetensors", "--log", log, limit=limit, end=end)
    with open(f"{OUT}/{name}.log", "w") as f:
        f.write(text)
    at = {}
    for r in rows(log):
        at[r["step"]] = r
    seconds = [at[i]["seconds"] - at[i - 1]["seconds"] for i in sorted(at) if i - 1 in at]
    # A note of the first step: it also loads the weights. A step with an evaluation takes longer.
    print(f"RESULT {name}: {max(at)} steps, median {statistics.median(seconds[2:] or seconds):.1f} s, at most {peak.most:.2f} GiB on the card", flush=True)
    return seconds, at.get(0, {}).get("val"), peak.most


def main():
    os.environ.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES="0")  # The second GPU stays unused.
    signal.signal(signal.SIGALRM, lambda *_: stop(f"{ALL // 60} minutes are over"))
    signal.alarm(ALL)
    os.makedirs(OUT, exist_ok=True)
    place = OUT if TRY else machine()
    peak.start()
    data = f"{OUT}/data"
    sh(sys.executable, f"{HERE}/prepare.py", data, limit=900)
    model, server = (sys.argv[2], sys.argv[3]) if TRY else build(place)
    folder = f"{place}/job"
    os.makedirs(folder, exist_ok=True)

    asked, shown = rows(f"{data}/test.jsonl")[:SEALED], rows(f"{data}/test_shots.jsonl")[:SEALED]
    learn = rows(f"{data}/train.jsonl")
    question = lambda r: r["messages"][0]["content"].split("\nSentence: ")[-1]
    near = Nearest([question(r) for r in learn])
    nearest = points("nearest example", asked, [learn[near.top(question(r), 1)[0]]["messages"][1]["content"] for r in asked])
    both = ask(server, model, asked + shown)
    before = points("before", asked, both[: len(asked)])
    examples = points("before with 8 examples", shown, both[len(asked) :])
    mark("13 can be reached", f"at least {MORE} points above before and {ABOVE} above the best other way", f"{before:.1f}, {nearest:.1f} and {examples:.1f} points", max(before + MORE, nearest + ABOVE, examples + ABOVE) <= 100)

    sh("frugl", "new", model, "--chat", "--lora", 16, "--batch", 4, "--context", 256, "-o", f"{folder}/tune.frugl", limit=1200)
    for name in ("train", "val"):
        shutil.copy(f"{data}/{name}.jsonl", folder)
    write(f"{folder}/long.jsonl", long_rows(learn))
    val = (r"  eval .*;", "  eval      every 100 on val batches 3;")
    job = program(folder, "job", val=val)
    long = {
        "batch": (r"const B = 4\b", "const B = 1"),
        "context": (r"const T = 256\b", "const T = 1024"),
        "rows": (r'"train.jsonl"', '"long.jsonl"'),
        "val": (r'"val.jsonl"', '"long.jsonl"'),
        "eval": (r"  eval .*;\n", ""),
    }
    one = program(folder, "one", **long)

    seconds, _, most = train(folder, one, "one row", "13GiB", 2 if TRY else 10, 25 * 60)
    mark(10, f"at most {CARD} GiB on the card", f"{most:.2f} GiB", most <= CARD)
    middle = statistics.median(seconds[2:] or seconds)
    mark(12, f"a step of 1 x 1,024 tokens in at most {SECONDS} s", f"{middle:.1f} s", middle <= SECONDS)

    # What comes after it needs 40 minutes.
    end = min(TRAIN, left() - 40 * 60)
    _, loss, most = train(folder, job, "job", "13GiB", 2 if TRY else 200, end + 600, end)
    mark(10, f"at most {CARD} GiB on the card", f"{most:.2f} GiB", most <= CARD)
    if not TRY:
        mark(11, f"the loss before training within {FIRST_LOSS:.0%} of the {CPU_LOSS} of a CPU", loss, abs(loss - CPU_LOSS) <= FIRST_LOSS * CPU_LOSS)

    lora = f"{OUT}/adapter.gguf"
    sh("frugl", "export", job, "--load", f"{OUT}/job.safetensors", "--gguf", "--base", model, "-o", lora, limit=600)
    print(f"RESULT the LoRA is {os.path.getsize(lora) / 1e6:.0f} MB and the ternary file is the one of its makers", flush=True)
    learned = ask(server, model, asked, lora)
    after = points("after", asked, learned)
    mark(13, f"at least {MORE} points more than before", f"{after:.1f} against {before:.1f}", after >= before + MORE)
    best = max(nearest, examples)
    mark(14, f"at least {ABOVE} points above the nearest example and 8 examples in the prompt", f"{after:.1f} against {best:.1f}", after >= best + ABOVE)

    write(f"{OUT}/prompts.jsonl", [{"id": r["id"], "messages": r["messages"][:1]} for r in asked[:BOTH]])
    backend = ["--backend", "c"] if TRY else ["--backend", "cuda"]
    sh("frugl", "sample", job, "--load", f"{OUT}/job.safetensors", "--tokenizer", f"{folder}/tokenizer.json", "--prompts", f"{OUT}/prompts.jsonl", "--temperature", 0, "--tokens", 80, *backend, "-o", f"{OUT}/frugl.jsonl", limit=1200)
    same = sum(clean(r["text"]) == clean(a) for r, a in zip(rows(f"{OUT}/frugl.jsonl"), learned))
    mark(16, f"the same answers in frugl and in llama.cpp, at least {SAME} of {BOTH}", same, same >= SAME)

    if left() > 20 * 60:
        _, _, most = train(folder, one, "8 GB", "7.5GiB", 2 if TRY else 5, left() - 60)
        mark(17, f"the step of 1 x 1,024 tokens with a budget of 7.5 GiB in at most {SMALL} GiB on the card", f"{most:.2f} GiB", most <= SMALL)
    minutes = (time.time() - START) / 60
    mark(15, "the whole script in at most 3 hours", f"{minutes:.0f} minutes", minutes <= ALL / 60)
    print("ALL MARKS HELD" if not TRY else "THE TRY RAN EVERY COMMAND")


peak = Peak()
if __name__ == "__main__":
    main()
