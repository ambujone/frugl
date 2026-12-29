"""Teaches Qwen4-35B-A3B a job on the CPU of a free Kaggle machine, without a graphics card.

In a Kaggle notebook without an accelerator and with the internet on, started with Save Version and Save & Run All,
so that it runs without your browser and keeps what it writes:

    !git clone -q --depth 1 https://github.com/ambujone/frugl /tmp/frugl
    !python3 -u /tmp/frugl/examples/qwen4/one_cpu.py

The job is to write a question as a program of the query language KoPL, learned from 500 rows, as in ../queries. The
script runs these parts in order and stops at the first mark in MARKS.md that it misses:

    machine     26 GiB of free memory and room for the model on the disk
    build       frugl from this folder
    plan        24 GiB for the whole model
    download    60 GB, or 47 GB on a smaller disk
    five steps  with 2 and with 4 threads. The faster one trains, if it can end in time
    weak        asks 40 practice rows before the training
    train       500 steps in at most 10 hours
    trained     asks the 200 sealed rows
    untrained   asks the model without the training the same rows, with 8 finished examples each
    score       against the marks

Kaggle ends a session after 12 hours, so the script ends itself after 11.5 and keeps its state in
/kaggle/working/qwen4. To go on add the output of that version as an input of the notebook and run it the same way
again. The training goes on at its step as if it had never stopped.
"""
import glob, json, os, random, re, shutil, signal, sys, threading, time

if sys.argv[1:]:
    sys.exit(__doc__)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(os.path.dirname(HERE), "queries")]
import queries
from one_t4 import OUT, Serve, edit, left, memory, sh, stop

# The model, and the same one in fewer bits for a disk without room for the first. GB of disk with 5 to spare.
MODELS = [("Qwen/Qwen4-35B-A3B-FP8", 66), ("nvidia/Qwen4-35B-A3B-NVFP4", 52)]
# The marks. MARKS.md gives the reason for each.
MEMORY, BUDGET = 26, 24  # GiB
STEPS, ROWS, CONTEXT, TRAINING = 500, 2, 168, 10 * 60 * 60  # steps, rows a step, tokens a row and seconds
WEAK, PRACTICE, EXAMPLES = 60, 40, 8  # percent, rows and examples in the prompt
SESSION = 11.5 * 60 * 60  # seconds
END = time.time() + SESSION
AGAIN = "To go on add the output of this version as an input of the notebook and run it again with Save & Run All."
TOKENS = 220  # the longest answer, in tokens
STATE = f"{OUT}/training.ck"
MODEL, THREADS = f"{OUT}/model", f"{OUT}/threads"  # what the first session chose


def hours(seconds):
    return f"{seconds / 3600:.1f} hours"


def room():
    """GiB of memory that are free, also under the limit of a container."""
    try:
        with open("/sys/fs/cgroup/memory.max") as most, open("/sys/fs/cgroup/memory.stat") as f:
            used = dict(line.split() for line in f)
            return min(memory(), (int(most.read()) - int(used["anon"])) / 2**30)
    except (OSError, ValueError, KeyError):  # no container or one without a limit
        return memory()


def cores():
    """The cores of the machine. Each can run two threads."""
    with open("/proc/cpuinfo") as f:
        info = f.read()
    return len(set(zip(re.findall(r"physical id\s*: (\d+)", info), re.findall(r"core id\s*: (\d+)", info))))


def machine():
    """Prints the processor, stops on a machine that is too small and returns the folder and the name of the model."""
    with open("/proc/cpuinfo") as f:
        info = f.read()
    print("CPU", re.search(r"model name\s*:\s*(.*)", info)[1], "with", len(os.sched_getaffinity(0)), "threads on", cores(), "cores")
    print("flags", re.search(r"flags\s*:\s*(.*)", info)[1])
    # /kaggle/working holds 20 GB, so the model goes to the largest other place.
    places = [p for p in ("/kaggle/temp", "/tmp", "/root") if os.path.isdir(p) or not os.makedirs(p, exist_ok=True)]
    place = max(places, key=lambda p: shutil.disk_usage(p).free)
    free = shutil.disk_usage(place).free / 1e9
    print(f"{free:.0f} GB of disk are free in {place} and {room():.1f} GiB of memory", flush=True)
    if room() < MEMORY:
        stop(f"the run needs {MEMORY} GiB of free memory")
    models = MODELS
    if os.path.exists(MODEL):
        with open(MODEL) as f:
            chosen = f.read()
        models = [m for m in MODELS if m[0] == chosen]
    for model, needs in models:
        if free >= needs or glob.glob(f"{place}/cache/frugl/hf/{model}/*.safetensors"):
            print("the model is", model, flush=True)
            with open(MODEL, "w") as f:
                f.write(model)
            return place, model
    stop(f"the model needs {models[-1][1]} GB of disk. Start a new session to get another machine")


def install(place):
    os.environ.update(XDG_CACHE_HOME=f"{place}/cache", CARGO_TARGET_DIR=f"{place}/target", RUSTUP_INIT_SKIP_PATH_CHECK="yes")
    os.environ["PATH"] = f"{place}/target/release:{os.path.expanduser('~/.cargo/bin')}:" + os.environ["PATH"]
    sh("bash", "-ec", f"""cd {HERE}
curl -sSf --retry 3 https://sh.rustup.rs | sh -s -- -y -q --profile minimal
ldconfig -p | grep -q libopenblas || (apt-get -qq update && apt-get -qq install -y libopenblas-dev) >/dev/null 2>&1
cargo build -q --release -p frugl-cli
frugl --version""", limit=1800)


def programs(place, model):
    """Writes the program that trains and one with the same LoRA and room for a longer answer."""
    path, longer = f"{place}/queries.frugl", f"{place}/answer.frugl"
    new = ["frugl", "new", model, "--lora", "16", "--weights", "q4", "--chat", "--batch"]
    sh(*new, str(ROWS), "--context", str(CONTEXT), "-o", path, limit=60)
    sh(*new, "1", "--context", "1024", "-o", longer, limit=60)
    edit(path, [("lr = 1e-3", "lr = 2e-4"), ("every 50 on val batches 10", "every 250 on val batches 16")])
    plan = sh("frugl", "plan", path, "--budget", f"{BUDGET}GiB", limit=180)
    needs = float(re.search(r"^total planned\s+([\d.]+) GiB", plan, re.M)[1])
    print(f"RESULT the plan for the whole model: {needs} GiB, the mark is {BUDGET}", flush=True)
    if needs > BUDGET:
        stop("the training does not fit")
    return path, longer


def chat(case, examples=None):
    """What the model reads: a few words after the training, before it the whole language and the nearest examples."""
    system = queries.TAUGHT
    if examples is not None:
        system = queries.SYSTEM + "\n\nHere are finished examples.\n\n" + "\n\n".join(f"{e['input']}\n{e['right']}" for e in examples)
    return [{"role": "system", "content": system}, {"role": "user", "content": case["input"]}]


def trained_steps(state=STATE):
    """The step of the saved training."""
    if not os.path.exists(state):
        return 0
    with open(state, "rb") as f:
        return int(re.match(rb"frugl checkpoint \d+\nstep (\d+)\n", f.read(100))[1])


def trained_seconds():
    """What the training took in all sessions."""
    took = 0
    for log in glob.glob(f"{STATE}.*.log"):
        with open(log) as f:
            took += max((json.loads(line)["seconds"] for line in f), default=0)
    return took


def earlier():
    """Takes over what an earlier session wrote, from the input that is furthest."""
    folders = [p for p in glob.glob("/kaggle/input/**/qwen4", recursive=True) if "/examples/" not in p]
    size = lambda path: os.path.getsize(path) if os.path.exists(path) else 0
    best = max(folders, default=None, key=lambda p: (trained_steps(f"{p}/training.ck"), size(f"{p}/answers.json")))
    for old in glob.glob(f"{best}/*") if best else ():
        if os.path.isfile(old) and not os.path.exists(f"{OUT}/{os.path.basename(old)}"):
            shutil.copy(old, OUT)


def train(home, path, steps, save, limit):
    """Trains on from `save` if it is there, for at most `limit` seconds, and returns the seconds of a step."""
    least, done, log = [room()], threading.Event(), f"{save}.{trained_steps() if save == STATE else 0}.log"

    def watch():
        while not done.wait(1):
            least[0] = min(least[0], room())

    threading.Thread(target=watch, daemon=True).start()
    more = ["--load", save] if os.path.exists(save) else []
    sh("frugl", "train", path, "--budget", f"{BUDGET}GiB", "--sample", "0", "--steps", str(steps), "--seed", "0", "--tokenizer",
       f"{home}/tokenizer.json", "--log", log, "--save", save, "--save-every", "20", *more, limit=limit + 900, end=limit)
    done.set()
    with open(log) as f:
        rows = [json.loads(line) for line in f]
    took = sorted(b["seconds"] - a["seconds"] for a, b in zip(rows, rows[1:]) if b["val"] is None) or [0]
    print("RESULT losses", " ".join(f"{r['loss']:.2f}" for r in rows if r["loss"] is not None))
    print(f"RESULT {took[len(took) // 2]:.1f} s for the middle step, loss on practice rows {[r['val'] for r in rows if r['val'] is not None]}, "
          f"least free memory {least[0]:.1f} GiB", flush=True)
    return took[len(took) // 2]


def five_steps(home, path, place):
    """The seconds of a step. The first session times it with all threads and with one for each core and the faster one
    trains in every session, since the last bits of a loss can change with the number of threads."""
    took, kept = {}, os.environ.get("FRUGL_THREADS")
    for threads in [int(kept)] if kept else sorted({len(os.sched_getaffinity(0)), cores() or 1}):
        os.environ["FRUGL_THREADS"] = str(threads)
        took[threads] = train(home, path, 5, f"{place}/five-{os.getpid()}-{threads}.ck", 3600)
        print(f"RESULT one step takes {took[threads]:.1f} s with {threads} threads", flush=True)
    best = min(took, key=took.get)
    os.environ["FRUGL_THREADS"] = str(best)
    with open(THREADS, "w") as f:
        f.write(str(best))
    return took[best]


def ask(answers, arm, cases, reply):
    """Asks the rows that have no answer yet. Each answer is kept at once, so the next session goes on after it."""
    got, start = answers.setdefault(arm, []), time.time()
    first = len(got)
    for case in cases[first:]:
        if left(END) < 300:
            stop(f"this session is over after {len(got)} of {len(cases)} rows of `{arm}`. {AGAIN}")
        got.append(reply(case))
        with open(f"{OUT}/answers.json.part", "w") as f:
            json.dump(answers, f, indent=1, ensure_ascii=False)
        os.replace(f"{OUT}/answers.json.part", f"{OUT}/answers.json")
        if len(got) == first + 3:
            rest = (time.time() - start) / 3 * (len(cases) - len(got))
            print(f"{arm}: the other rows take {hours(rest)} and {hours(left(END))} of this session are left", flush=True)
    good = sum(queries.right(a, c) for a, c in zip(got, cases))
    print(f"RESULT {arm}: {good} of {len(cases)} right", flush=True)
    return good


def score(answers, test, learn):
    """Prints the marks. Ahead means more right answers, also in 95% of new draws of the rows."""
    fill = queries.filler(learn)
    arms = {"trained": answers["trained"], f"untrained with the {EXAMPLES} nearest examples": answers["untrained"],
            "no AI": [fill(c["input"]) for c in test]}
    marks = {arm: [queries.right(a, c) for a, c in zip(got, test)] for arm, got in arms.items()}
    passed = True
    for arm, got in marks.items():
        print(f"RESULT {sum(got):3} of {len(test)} right: {arm}")
        if arm != "trained":
            lead = [a - b for a, b in zip(marks["trained"], got)]
            draws = sorted(sum(random.Random(i).choices(lead, k=len(lead))) for i in range(2000))
            passed &= draws[50] > 0
            print(f"       the trained model is {sum(lead)} ahead, {draws[50]} to {draws[1949]} in 95% of new draws")
    print("RESULT the job", "passed" if passed else "did not pass")


def main():
    signal.signal(signal.SIGINT, signal.default_int_handler)
    os.makedirs(OUT, exist_ok=True)
    earlier()
    if os.path.exists(THREADS):
        with open(THREADS) as f:
            os.environ["FRUGL_THREADS"] = f.read()
    place, model = machine()
    install(place)
    made = programs(place, model)
    learn, practice, test = queries.load(f"{place}/queries")
    home = sh("frugl", "download", model, limit=5400).strip().split("\n")[-1]
    path, longer = (shutil.copy(p, home) for p in made)  # A program reads its files from its own folder.
    for name, cases in (("train", learn), ("val", practice)):
        with open(f"{home}/{name}.jsonl", "w") as f:
            f.writelines(json.dumps({"messages": chat(c) + [{"role": "assistant", "content": c["right"]}]}, ensure_ascii=False) + "\n" for c in cases)
    answers = {}
    if os.path.exists(f"{OUT}/answers.json"):
        with open(f"{OUT}/answers.json") as f:
            answers = json.load(f)
    find = queries.nearest(learn)
    untrained = lambda arm, cases: ask(answers, arm, cases, lambda c: serve(chat(c, find(c["input"], EXAMPLES)[::-1]), TOKENS))
    if trained_steps() < STEPS:
        step = five_steps(home, path, place)
        rest = step * (STEPS - trained_steps())
        print(f"RESULT one step takes {step:.1f} s, so {STEPS} steps take {hours(step * STEPS)}. The mark is {hours(TRAINING)}. "
              f"{hours(left(END))} of this session are left", flush=True)
        if not trained_steps() and step * STEPS > TRAINING:
            stop("the training cannot end in time on this processor")
        if len(answers.get("practice", [])) < PRACTICE:
            with Serve(home, "--context", "2048", until=time.time() + 2400) as serve:
                good = untrained("practice", practice[:PRACTICE])
            if 100 * good > WEAK * PRACTICE:
                stop("the untrained model is not weak at this job")
        if left(END) < 3600:
            stop(f"too little of this session is left to train. {AGAIN}")
        # Half an hour is for the start of the training and its last save.
        if rest > left(END) - 1800:
            print(f"The training needs {hours(rest)} more and goes on in the next session.", flush=True)
        train(home, path, STEPS - trained_steps(), STATE, int(left(END) - 1800))
        if trained_steps() < STEPS:
            stop(f"this session is over after step {trained_steps()} of {STEPS}. {AGAIN}")
        took = trained_seconds()
        print(f"RESULT the training took {hours(took)}, the mark of {hours(TRAINING)} is {'held' if took <= TRAINING else 'MISSED'}", flush=True)
    if len(answers.get("trained", [])) < len(test):
        with Serve(longer, "--load", STATE, "--tokenizer", f"{home}/tokenizer.json", until=time.time() + 2400) as serve:
            ask(answers, "trained", test, lambda c: serve(chat(c), TOKENS))
    if len(answers.get("untrained", [])) < len(test):
        with Serve(home, "--context", "2048", until=time.time() + 2400) as serve:
            untrained("untrained", test)
    score(answers, test, learn)


if __name__ == "__main__":
    main()
