"""Teaches a model the calendar job on one T4 that is held to 7.5 GiB.

In a Kaggle notebook with the accelerator GPU T4 x2, of which it takes one, and
the internet on:

    !git clone -q --depth 1 https://github.com/ambujone/frugl
    !python3 -u frugl/examples/calendar/one_t4.py 35b

That is Qwen4-35B-A3B. Write 4b in place of 35b for Sico-GUI-4B.

A second process takes the rest of the GPU before frugl starts, so no part of
the run can use more than 7.5 GiB. The parts run in order. Each one stops the
script if it misses its mark in MARKS.md or takes longer than its limit:

    machine      a T4, 66 GB of disk, 26 GiB of memory           2 minutes
                 (for 4b 20 GB and 12 GiB)
    build        frugl from this folder                         15 minutes
    plan         the training step takes under 7 GiB             3 minutes
    hold         7.5 GiB of the GPU stay free                    1 minute
    download     60 GB (for 4b 9 GB)                            60 minutes
    five steps   loads the model and trains                     15 minutes
    before       asks the model as it is                        80 minutes
    training     45 minutes, a check on 40 rows, 105 more      190 minutes
    after        asks the trained model and scores              45 minutes

It ends itself after 345 minutes. The second part of the training gets shorter
if the parts before it were slow, so that there is time for the answers. The
training saves every 5 minutes. The model, the answers and the scores go to /kaggle/working/calendar-35b.

    python3 examples/calendar/one_t4.py 35b --rehearse FOLDER

tries every command but the build and the holding on a small model with random
weights, without a GPU. `frugl` has to be on the PATH.
"""
import json, os, re, shutil, signal, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(os.path.dirname(HERE), "jobs"))
import t4
from lib import download, rows
from prepare import main as prepare
from score import Nearest, right
from t4 import Serve, edit, gpu, install, left, losses, machine, memory, sh, stop

# The model, the GB of disk and the GiB of memory that it needs.
MODELS = {"35b": ("Qwen/Qwen4-35B-A3B-FP8", 66, 26), "4b": ("microsoft/Sico-GUI-4B", 20, 12)}
REHEARSE = sys.argv[2:3] == ["--rehearse"] and len(sys.argv) == 4
if sys.argv[1:2] not in [[m] for m in MODELS] or (sys.argv[2:] and not REHEARSE):
    sys.exit(__doc__)
MODEL, DISK, MEMORY = MODELS[sys.argv[1]]
TINY = "https://huggingface.co/optimum-intel-internal-testing/tiny-random-qwen4-35b-a3b/resolve/main/"
OUT = os.path.join(os.path.abspath(sys.argv[3]), "out") if REHEARSE else f"/kaggle/working/calendar-{sys.argv[1]}"
BUDGET = "6.5GiB"
ON = ["--backend", "c"] if REHEARSE else ["--backend", "cuda", "--budget", BUDGET]
SHAPE = ["--batch", "4", "--context", "192"]

# The marks. MARKS.md gives the reason for each.
PLANNED, HELD = 7.0, 7.5  # GiB: the plan and what the GPU has free for frugl
LOAD, SLOWEST = 15 * 60, 20  # seconds for the first five steps and for one of them
CHECKING, ASKING, ROWS, FEWEST = 10 * 60, 25 * 60, 150, 100  # seconds for dev and for sealed rows, sealed rows and the least that every way answers
FIRST, SECOND, STEPS, LEAST = 45 * 60, 105 * 60, 1200, 400  # seconds of the two parts of the training and steps
CHECKED, STRONG, WEAK = 40, 45, 25  # dev rows, percent before that ends the run and percent at the check that ends it
ALL = 345 * 60
END = time.time() + ALL
TOKENS = 300
if REHEARSE:
    LOAD, SLOWEST, CHECKING, ASKING, ROWS, FEWEST, FIRST, SECOND, STEPS, LEAST, CHECKED, STRONG, WEAK, TOKENS = 300, 300, 60, 60, 3, 3, 60, 60, 6, 6, 2, 100, 0, 8

# Takes all of the GPU but the given GiB, says so and keeps it until its input ends.
HOLD = """
import ctypes, sys
cuda, keep = ctypes.CDLL("libcuda.so.1"), int(float(sys.argv[1]) * 2**30)
def ok(code):
    if code: sys.exit(f"CUDA error {code}")
device, context, at = ctypes.c_int(), ctypes.c_void_p(), ctypes.c_uint64()
free, all_ = ctypes.c_size_t(), ctypes.c_size_t()
ok(cuda.cuInit(0)); ok(cuda.cuDeviceGet(ctypes.byref(device), 0)); ok(cuda.cuCtxCreate_v2(ctypes.byref(context), 0, device))
ok(cuda.cuMemGetInfo_v2(ctypes.byref(free), ctypes.byref(all_)))
# Whole pieces of 2 MiB, the last one rounded up, so that not more than `keep` stays free.
ok(cuda.cuMemAlloc_v2(ctypes.byref(at), ctypes.c_size_t(-(-(free.value - keep) // 2**21) * 2**21)))
print("held", flush=True)
sys.stdin.read()
"""


def hold():
    """Leaves at most HELD GiB of the GPU to everything that starts later. The process that has the rest ends with this one."""
    process = subprocess.Popen([sys.executable, "-c", HOLD, str(HELD - 0.05)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    if process.stdout.readline().strip() != "held":
        stop("the GPU memory over 7.5 GiB could not be taken")
    free = int(gpu("memory.free")) / 1024
    print(f"RESULT the GPU has {free:.2f} GiB free for frugl, held to {HELD}", flush=True)
    if free > HELD:
        stop("more than 7.5 GiB are free")
    return process, free


def programs(place):
    """Writes calendar.frugl, which trains, and ask.frugl, the same model with room for longer texts, which answers. Stops if
    the training does not fit."""
    # Not job.frugl: with that file next to it the model would count as the folder of a job.
    job, ask = f"{place}/calendar.frugl", f"{place}/ask.frugl"
    new = lambda model, path, *shape: sh("frugl", "new", model, "--lora", "16", "--weights", "q4", "--chat", *shape, "-o", path, limit=60)
    new(MODEL, job, *SHAPE)
    plan = sh("frugl", "plan", job, "--backend", "cuda", "--budget", BUDGET, limit=180)
    needs = [float(x) for x in re.findall(r"^on a CUDA GPU ([\d.]+) GiB in all", plan, re.M)]
    print(f"RESULT the plan takes {needs} GiB of the GPU, the mark is under {PLANNED}", flush=True)
    if len(needs) != 1 or needs[0] >= PLANNED:
        stop("the plan does not keep its mark")
    model = f"{place}/model/config.json" if REHEARSE else MODEL
    new(model, job, *SHAPE)
    new(model, ask, "--batch", "1", "--context", "1024")
    edit(job, [("lr = 1e-3", "lr = 2e-4"), ("every 50 on val batches 10", "every 200 on val batches 10")])
    return job, ask


def tiny(place):
    """The small model of the rehearsal, with the length of attention that the real one has."""
    for name in ("config.json", "model.safetensors", "tokenizer-compat/tokenizer.json", "tokenizer-compat/chat_template.jinja"):
        download(TINY + name, f"{place}/model/{os.path.basename(name)}")
    with open(f"{place}/model/config.json") as f:
        text = re.sub(r'("indexer_budget": )\d+', r"\g<1>2048", f.read())
    with open(f"{place}/model/config.json", "w") as f:
        f.write(text)
    return f"{place}/model"


def chat(case, prompts, style, nearest):
    if style == "trained":
        return [{"role": "system", "content": prompts["short"]}, {"role": "user", "content": case["input"]}]
    text = prompts["task"]
    if style == "4 nearest examples":  # The nearest one is the last.
        shown = (f"Request: {e['input']}\nProgram: {e['right']}" for e in reversed(nearest(case["input"], 4)))
        text += "\n\nHere are finished examples.\n\n" + "\n\n".join(shown)
    return [{"role": "system", "content": text}, {"role": "user", "content": case["input"]}]


def main():
    # A script started with `&` ignores Ctrl-C, and so would the training that has to stop and save in time.
    signal.signal(signal.SIGINT, signal.default_int_handler)
    os.environ.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES="0")  # The second GPU of the machine stays unused.
    signal.signal(signal.SIGALRM, lambda *_: stop(f"{ALL // 60} minutes are over"))
    signal.alarm(ALL)
    os.makedirs(OUT, exist_ok=True)
    prepare()
    data = f"{HERE}/data"
    if REHEARSE:
        place = os.path.dirname(OUT)
        t4.gpu = lambda what: str(int(HELD * 1024))
        home, free = tiny(place), HELD
        made = programs(place)
    else:
        place = machine(DISK, MEMORY)
        install(place)
        made = programs(place)
        holder, free = hold()  # Keeps the process until the script ends.
        home = sh("frugl", "download", MODEL, limit=3600).strip().split("\n")[-1]
    # A program reads its files from its own folder.
    job, asking, *_ = (shutil.copy(file, home) for file in (*made, f"{data}/train.jsonl", f"{data}/val.jsonl"))
    saved = f"{OUT}/calendar.ck"
    with open(f"{data}/prompts.json", encoding="utf-8") as f:
        prompts = json.load(f)
    nearest = Nearest(rows(f"{data}/known.jsonl"))
    dev, test = rows(f"{data}/dev.jsonl")[:CHECKED], rows(f"{data}/test.jsonl")[:ROWS]
    answers = {}

    def train(name, steps, end, *more, save=saved):
        """Trains until `end` seconds are over and returns the losses and the seconds of a step."""
        least, log = [], f"{OUT}/{name}.log"
        sh("frugl", "train", job, *ON, "--sample", "0", "--steps", str(steps), "--seed", "0", "--tokenizer", f"{home}/tokenizer.json", "--log", log,
           "--save", save, "--save-every", "5", *more, limit=end + 600, end=end, least=least)
        used, host = free - least[1] / 1024, memory("MemTotal") - least[0]
        print(f"RESULT peak in use: {used:.2f} GiB of the GPU by frugl and {host:.1f} GiB of memory by everything", flush=True)
        loss, val, lines = losses(log)
        took = sorted(b["seconds"] - a["seconds"] for a, b in zip(lines, lines[1:]))
        print(f"RESULT {len(loss)} steps, {took[len(took) // 2]:.2f} s for one, loss {loss[0]:.3f} to {loss[-1]:.3f}, on rows kept back {val}", flush=True)
        return loss, took[len(took) // 2]

    def ask(server, cases, style, save=None):
        """Asks in the order of the file until the time is over and returns the answers."""
        end, got = min(time.time() + (ASKING if save else CHECKING), END - 300), []
        for c in cases:
            if time.time() > end:
                break
            messages = chat(c, prompts, style, nearest)
            try:
                got.append(server(messages, TOKENS))
            except OSError as e:
                print(f"no answer ({e}), asking once more", flush=True)
                try:
                    got.append(server(messages, TOKENS))
                except OSError as e:
                    print(f"no answer again ({e}), so the rows before this one count", flush=True)
                    break
            if save:
                answers[save] = got
                with open(f"{OUT}/answers.json", "w", encoding="utf-8") as f:
                    json.dump(answers, f, indent=1, ensure_ascii=False)
        good = sum(right(a, c["right"]) for a, c in zip(got, cases))
        print(f"RESULT {style}: {good} of {len(got)} right on {'sealed' if save else 'dev'} rows", flush=True)
        if save and len(got) < FEWEST:
            stop(f"fewer than {FEWEST} rows have an answer with {style}, so there is no result")
        return 100 * good / max(len(got), 1)

    def serve(*model):
        return Serve(*model, *ON, log=f"{OUT}/serve.log", until=min(time.time() + 1200, END))

    start = time.time()
    _, step = train("five", 5, LOAD, save=f"{OUT}/five.ck")
    print(f"RESULT loaded and trained five steps in {(time.time() - start) / 60:.1f} minutes", flush=True)
    if step > SLOWEST:
        stop(f"a step takes more than {SLOWEST} s, so the training would see too few rows")

    with serve(home, "--context", "2048") as server:
        if ask(server, dev, "4 nearest examples") > STRONG:
            stop("the untrained model is too good at this job with 4 nearest examples for a clear win")
        for style in ("task in words", "4 nearest examples"):
            ask(server, test, style, style)

    trained = lambda: serve(asking, "--load", saved, "--tokenizer", f"{home}/tokenizer.json")
    first, _ = train("first", STEPS // 2, FIRST)
    with trained() as server:
        if ask(server, dev, "trained") < WEAK:
            stop(f"under {WEAK}% right at the check after {len(first)} steps")
    second, _ = train("second", STEPS - len(first), min(SECOND, left(END - 45 * 60)), "--load", saved)
    if len(first) + len(second) < LEAST:
        stop(f"fewer than {LEAST} steps")
    with trained() as server:
        ask(server, test, "trained", "trained")
    sh(sys.executable, f"{HERE}/score.py", f"{OUT}/answers.json", limit=600)


if __name__ == "__main__":
    main()
