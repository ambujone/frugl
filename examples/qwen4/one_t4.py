"""Teaches Qwen4-35B-A3B a job on one T4 of a free Kaggle machine.

In a Kaggle notebook with the accelerator GPU T4 x2, of which it takes one, and
the internet on:

    !git clone -q --depth 1 https://github.com/ambujone/frugl
    !python3 -u frugl/examples/qwen4/one_t4.py

It runs these parts in order. Each one stops the script if it misses its mark
in MARKS.md or takes longer than its limit:

    machine     a T4, 66 GB of disk, 26 GiB of memory          2 minutes
    build       frugl from this folder                        15 minutes
    plan        the three programs fit the GPU                12 minutes
    download    60 GB                                         60 minutes
    five steps  loads the model and trains 512 tokens a step  15 minutes
    check       compares, trains 20 steps, asks 6 questions   30 minutes
    job         asks, trains, asks again and scores            4 hours

It ends itself after 345 minutes. The model, the answers and the scores go to
/kaggle/working/qwen4.
"""
import json, math, os, re, shutil, signal, sys, time, zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
JOBS = os.path.join(os.path.dirname(HERE), "jobs")
sys.path[:0] = [JOBS, os.path.join(JOBS, "assistant")]
import prepare
from lib import download, rows, shuffled
from run import messages
from t4 import Serve, edit, gpu, install, left, losses, machine, memory, sh, stop

if sys.argv[1:]:
    sys.exit(__doc__)
MODEL = "Qwen/Qwen4-35B-A3B-FP8"
WIKITEXT = "https://huggingface.co/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip"
OUT = "/kaggle/working/qwen4"
GPUS = ["--backend", "cuda", "--budget", "13GiB"]

# The marks. MARKS.md gives the reason for each.
DISK, MEMORY, FREE = 66, 26, 1024  # GB, GiB and MiB
PLANNED = 13.56  # GiB on the GPU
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
LOAD, ALL = 15 * 60, 345 * 60  # seconds for the first five steps and for everything
END = time.time() + ALL
GPU_PEAK, HOST_PEAK, STEP, SLOWEST = 14.5, 26, 10, 20  # GiB and seconds
ASKING, TRAINING = 40 * 60, 80 * 60  # seconds for one way to ask and for the training
STEPS, FEWEST = 900, 300
USED, TEST, EXAMPLES = 400, 150, 4  # test rows of earlier jobs, new ones and examples in the prompt
LONGEST = 130  # letters of a request and its answer, which fit in 128 tokens with the prompt
WEAK = 50  # percent


def programs(place):
    """Writes five.frugl for the first steps, text.frugl for the check and chats.frugl for the job. Stops if one does not fit."""
    # None is called job.frugl: with that file next to it the model would count as the folder of a job.
    made = []
    for name, extra, every in (("five", ["--batch", "1", "--context", "512"], "every 5 on val batches 1"),
                               ("text", ["--batch", "1", "--context", "1024"], "every 20 on val batches 32"),
                               ("chats", ["--batch", "4", "--context", "128", "--chat"], "every 300 on val batches 10")):
        path = f"{place}/{name}.frugl"
        sh("frugl", "new", MODEL, "--lora", "16", "--weights", "q4", *extra, "-o", path, limit=60)
        edit(path, [("lr = 1e-3", "lr = 2e-4"), ("every 50 on val batches 10", every)])
        plan = sh("frugl", "plan", path, *GPUS, limit=180)
        needs = [float(x) for x in re.findall(r"^on a CUDA GPU ([\d.]+) GiB in all", plan, re.M)]
        print(f"RESULT plan of {name}: {needs} GiB, the mark is {PLANNED}", flush=True)
        if len(needs) != 1 or needs[0] > PLANNED:
            stop(f"{name}.frugl does not fit the GPU with 1 GiB to spare")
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


def peaks(least):
    """Stops if a run took more memory than its marks allow."""
    used, host = int(gpu("memory.total")) / 1024 - least[1] / 1024, memory("MemTotal") - least[0]
    print(f"RESULT peak in use: {used:.2f} GiB of the GPU and {host:.1f} GiB of memory. The marks are {GPU_PEAK} and {HOST_PEAK}", flush=True)
    if used > GPU_PEAK or host > HOST_PEAK:
        stop("the run took more memory than its mark")


def five_steps(home, program):
    """Loads the model and trains five steps, the cheapest part that can end the run."""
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
    download(WIKITEXT, f"{place}/wikitext.zip")
    with zipfile.ZipFile(f"{place}/wikitext.zip") as z:
        for name, part in (("train", "train"), ("val", "test")):
            with open(f"{place}/{name}.txt", "wb") as f:
                f.write(z.read(f"wikitext-2-raw/wiki.{part}.raw"))
            sh("frugl", "encode", f"{place}/{name}.txt", "--tokenizer", f"{home}/tokenizer.json", "-o", f"{home}/{name}.bin", limit=120)
    five_steps(home, first)
    until = time.time() + CHECK
    least = []
    sh("frugl", "train", program, *GPUS, "--sample", "0", "--steps", "20", "--seed", "0", "--tokenizer", f"{home}/tokenizer.json",
       "--log", f"{OUT}/check.log", "--save", f"{OUT}/check.safetensors", limit=left(until), least=least)
    loss, val, log = losses(f"{OUT}/check.log")
    took = sorted(b["seconds"] - a["seconds"] for a, b in zip(log[2:-1], log[3:-1]))
    print(f"RESULT least free: {least[0]:.1f} GiB of memory, {least[1]} MiB on the GPU. The marks are 1 GiB each")
    peaks(least)
    print(f"RESULT loss on WikiText-2: {val[0]:.4f} before and {val[-1]:.4f} after 20 steps. The known one is {KNOWN:.4f}")
    print(f"RESULT one step of 1,024 tokens: {took[len(took) // 2]:.2f} s", flush=True)
    with Serve(home, "--context", "2048", log=f"{OUT}/serve.log", until=until) as ask:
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
    if least[0] < 1 or least[1] < FREE:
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

    with Serve(home, "--context", "2048", log=f"{OUT}/serve.log", until=start + 1200) as ask:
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
    with Serve(longer, "--load", lora, "--tokenizer", f"{home}/tokenizer.json", log=f"{OUT}/serve.log", until=start + JOB) as ask:
        ask_all(ask, "trained", "taught")
    if time.time() > start + JOB:
        stop("the job took over 4 hours")
    sh(*score, limit=600)
    print(f"RESULT the job took {(time.time() - start) / 60:.0f} minutes, the mark is {JOB // 60}")


def main():
    # A script started with `&` ignores Ctrl-C, and so would the training that has to stop and save in time.
    signal.signal(signal.SIGINT, signal.default_int_handler)
    os.environ.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES="0")  # The second GPU of the machine stays unused.
    signal.signal(signal.SIGALRM, lambda *_: stop(f"{ALL // 60} minutes are over"))
    signal.alarm(ALL)
    os.makedirs(OUT, exist_ok=True)
    os.chdir(os.path.join(JOBS, "assistant"))
    place = machine(DISK, MEMORY)
    install(place)
    made = programs(place)
    home = sh("frugl", "download", MODEL, limit=3600).strip().split("\n")[-1]
    five, text, chats = (shutil.copy(path, home) for path in made)  # A program reads its files from its own folder.
    check(place, home, text, five)
    job(home, chats, text)


if __name__ == "__main__":
    main()
