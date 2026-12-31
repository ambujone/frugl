"""Teaches Qwen3.5-35B-A3B, a model with 35 billion parameters, a job in 6 GiB of memory.

    git clone --depth 1 https://github.com/ambujone/frugl
    python3 frugl/examples/small-computer/teach.py

It was held to that on a server with 4 cores. It is for a Linux computer or a Mac
with 8 GB of memory or more, 45 GB of free disk, a C compiler, Rust and curl. It
needs no graphics card. First it looks at the memory and the disk and says what it downloads. Then
it teaches the model 1,920 requests to a home assistant, and result.json gets the
tokens an hour, the most memory and the loss on 128 requests that it did not
learn, before and after.

To stop it press Ctrl-C. The same command goes on where the last save was.

    --model 122B    teaches Qwen3.5-122B-A10B, with 122 billion parameters, in 12 GiB of
                    memory. It takes a computer with 16 GB, 72 GB of free disk and
                    downloads 250 GB, a file at a time
    --folder F      where it works, by default small-computer in this folder
    --frugl FILE    a frugl that is there, in place of building this one
    --steps N       64 requests each, 30 by default
    --memory SIZE   what frugl plans for, such as 5GiB. If not given, 35B takes what frugl
                    picks and 122B takes 11.4GiB
    --disk SIZE     for 122B on a smaller disk: the most that its weights take there,
                    such as 58GiB. The rest of them stays in memory
"""
import argparse, io, json, os, platform, random, re, shlex, shutil, subprocess, sys, tarfile, threading, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
# The model, the GB of its files, the most GB of the disk that a run takes, those
# that stay there after it and the least GiB of memory of the computer. Of 8 GB
# the firmware keeps some.
MODELS = {"35B": ("Qwen/Qwen3.5-35B-A3B", 72, 45, 20, 7), "122B": ("Qwen/Qwen3.5-122B-A10B", 250, 72, 0, 14)}
# Amazon's MASSIVE 1.0, CC BY 4.0: https://github.com/alexa/massive
ROWS = "https://amazon-massive-nlu-dataset.s3.amazonaws.com/amazon-massive-dataset-1.0.tar.gz"
TRAIN, TEST = 1920, 128
TOKENS = 55235  # of all of train.jsonl with the chat template, without padding
BATCH = 64


def stop(why):
    sys.exit(f"stopped: {why}")


def out(*cmd):
    return subprocess.run(cmd, stdout=subprocess.PIPE, text=True).stdout


def memory():
    """The memory of this computer in bytes."""
    if sys.platform == "darwin":
        return int(out("sysctl", "-n", "hw.memsize"))
    with open("/proc/meminfo") as f:
        return int(f.readline().split()[1]) * 1024


def processor():
    if sys.platform == "darwin":
        return out("sysctl", "-n", "machdep.cpu.brand_string").strip()
    with open("/proc/cpuinfo") as f:
        names = re.findall(r"model name\s*: (.*)", f.read())
    return names[0] if names else platform.machine()


def disk_speed(folder):
    """MB a second that the disk takes. It gives at least as many."""
    path, part = os.path.join(folder, "speed"), os.urandom(1 << 20)
    start = time.time()
    with open(path, "wb") as f:
        for _ in range(512):
            f.write(part)
        os.fsync(f.fileno())
    took = time.time() - start
    os.remove(path)
    return 512 * 1.048576 / took


def requests(folder):
    """Writes train.jsonl and val.jsonl: a request goes in, the action and its details
    come out. No request is in both."""
    if all(os.path.exists(os.path.join(folder, f)) for f in ("train.jsonl", "val.jsonl")):
        return
    packed = os.path.join(folder, "massive.tar.gz")
    if not os.path.exists(packed):
        if subprocess.run(["curl", "-fL", "--retry", "3", "-o", packed + ".part", ROWS]).returncode:
            stop("the requests did not download. Run the same command again")
        os.rename(packed + ".part", packed)
    rows = []
    with tarfile.open(packed) as t:
        for m in t:
            if m.name.endswith("en-US.jsonl"):
                rows = [json.loads(l) for l in io.TextIOWrapper(t.extractfile(m), encoding="utf-8")]
                break

    def action(r):
        found = re.findall(r"\[\s*([a-z_]+)\s*:\s*([^\]]+?)\s*\]", r["annot_utt"])
        return r["intent"] + (": " + "; ".join(f"{k} = {v}" for k, v in found) if found else "")

    rows = [r for r in rows if not re.search(r"[;=]", r["annot_utt"]) and len(r["utt"]) + len(action(r)) <= 130]
    random.Random(0).shuffle(rows)
    seen = set()
    for part, name, n in (("test", "val", TEST), ("train", "train", TRAIN)):
        lines = []
        for r in rows:
            key = " ".join(r["utt"].lower().split())
            if r["partition"] == part and key not in seen:
                seen.add(key)
                said = [("user", r["utt"].strip()), ("assistant", action(r))]
                lines.append(json.dumps({"messages": [{"role": a, "content": b} for a, b in said]}))
        with open(os.path.join(folder, name + ".jsonl"), "w") as f:
            f.write("\n".join(lines[:n]) + "\n")


def saved(path):
    """The step after which a run saved the file `path`."""
    try:
        with open(path, "rb") as f:
            return int(f.read(64).split(b"\n")[1].split()[1])
    except (OSError, IndexError, ValueError):
        return 0


def most_memory(p, peak):
    """Keeps the most memory that the process `p` has had in `peak[0]`, in bytes."""
    while p.poll() is None:
        kib = out("ps", "-o", "rss=", "-p", str(p.pid)).strip()
        peak[0] = max(peak[0], int(kib or 0) * 1024)
        time.sleep(1)


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--model", choices=MODELS, default="35B")
    a.add_argument("--folder")
    a.add_argument("--frugl")
    a.add_argument("--steps", type=int, default=30)
    a.add_argument("--memory")
    a.add_argument("--disk")
    a = a.parse_args()
    model, download, disk, stays, least = MODELS[a.model]
    large = a.model == "122B"
    a.folder = a.folder or os.path.join(HERE, "small-computer" + ("-122B" if large else ""))
    if large:
        a.memory = a.memory or "11.4GiB"
    if a.disk:
        size = re.fullmatch(r"(\d+)GiB", a.disk)
        if not large or not size:
            stop("--disk needs --model 122B and a size such as 58GiB")
        # A piece of a file of the model and the saves come on top.
        disk = min(disk, int(size[1]) * 1.073741824 + 2)
    if sys.platform not in ("linux", "darwin"):
        stop("this script is for Linux and macOS")
    os.makedirs(a.folder, exist_ok=True)
    os.chdir(a.folder)
    os.environ.setdefault("XDG_CACHE_HOME", os.path.abspath("cache"))
    os.makedirs(os.environ["XDG_CACHE_HOME"], exist_ok=True)
    cache = os.path.join(os.environ["XDG_CACHE_HOME"], "frugl")
    files = os.path.join(cache, "hf" if large else "q4", *model.split("/"))
    here = not large and os.path.exists(os.path.join(files, "tokenizer.json"))
    here = here and not any(f.endswith(".part") for f in os.listdir(files))
    # What a run before left: the files or the weights that the next one goes on with.
    left = files if not large else cache
    left = [os.path.join(left, f) for f in (os.listdir(left) if os.path.isdir(left) else [])]
    have = sum(os.path.getsize(f) for f in left if not large or f.endswith(".weights"))

    all_, free = memory(), shutil.disk_usage(os.environ["XDG_CACHE_HOME"]).free
    speed = disk_speed(".")
    print(f"{processor()}, {os.cpu_count()} threads, {all_ / 2**30:.1f} GiB of memory")
    print(f"{free / 1e9:.0f} GB of the disk are free. It writes {speed:.0f} MB a second")
    if all_ < least * 2**30:
        stop(f"the computer has less than the {least} GiB that this takes")
    # A run writes the weights once more.
    needs = 2 * stays if here else disk
    if free + have < needs * 1e9:
        less = " or write --disk SIZE, such as --disk 58GiB" if large else ""
        stop(f"the disk needs {needs:.0f} GB free. Name a folder on another disk with --folder{less}")
    for tool in ["cc", "curl"] + ([] if a.frugl else ["cargo"]):
        if not shutil.which(tool):
            where = "https://rustup.rs" if tool == "cargo" else "the packages of your system"
            stop(f"there is no {tool}. Get it from {where}")
    if not here:
        print(f"This downloads {download} GB, a file at a time, and keeps {stays} GB of them. Ctrl-C stops it")
        time.sleep(10)

    frugl = os.path.abspath(a.frugl) if a.frugl else os.path.join(ROOT, "target", "release", "frugl")
    if not a.frugl and subprocess.run(["cargo", "build", "--release", "--bin", "frugl"], cwd=ROOT).returncode:
        stop("frugl does not build")
    requests(".")
    # The weights of the large model come when it trains and go after the last step.
    if subprocess.run([frugl, "download", model, *(["--no-weights"] if large else ["--weights", "q4"])]).returncode:
        stop("the model did not download. Run the same command again to go on")
    if not os.path.exists("home.frugl"):
        new = ["new", model, "--lora", "16", "--chat", "--weights", "q4", "--batch", str(BATCH)]
        new += ["--rows", "16"] if large else []
        if subprocess.run([frugl, *new, "--context", "64", "-o", "home.frugl"]).returncode:
            stop("frugl wrote no program")
        with open("home.frugl") as f:
            src = f.read()
        # The program reads the model where it is.
        weights = "model.safetensors.index.json"
        src = src.replace(f'from "{weights}"', f'from "{os.path.join(files, weights)}"')
        # The held-out loss on all of val.jsonl, before the first step and after the last.
        src = src.replace("eval      every 50 on val batches 10;", f"eval      every {a.steps} on val batches {TEST // BATCH};")
        with open("home.frugl", "w") as f:
            f.write(src)
    with open("home.frugl") as f:
        if files not in f.read():
            stop("this folder teaches another model or has moved. Name another one with --folder")

    done = saved("home.ck")
    if done >= a.steps:
        stop(f"home.ck has all {done} steps. result.json says how it went")
    log = f"log-{done}.jsonl"
    train = [frugl, "train", "home.frugl", "--tokenizer", os.path.join(files, "tokenizer.json"), "--backend", "c"]
    train += ["--no-check", "--sample", "0", "--steps", str(a.steps - done), "--save", "home.ck", "--save-every", "10", "--log", log]
    train += ["--load", "home.ck"] if done else []
    train += ["--host-memory", a.memory] if a.memory else []
    train += ["--disk", a.disk] if a.disk else []
    peak = [0]
    p = subprocess.Popen(train)
    watch = threading.Thread(target=most_memory, args=(p, peak))
    watch.start()
    try:
        code = p.wait()
    except KeyboardInterrupt:
        code = p.wait()
    watch.join()

    # Each line of a log has the step, its loss, the held-out loss if it was
    # computed and the seconds since the run began. The first has the load too and
    # one with a held-out loss the time for that, so their steps are not timed.
    rows, hours = {}, 0
    for f in sorted((f for f in os.listdir(".") if re.fullmatch(r"log-\d+\.jsonl", f)), key=lambda f: int(f[4:-6])):
        last = None
        with open(f) as lines:
            for l in map(json.loads, lines):
                rows[l["step"]] = dict(l, took=last and l["val"] is None and l["seconds"] - last)
                last = l["seconds"]
        hours += (last or 0) / 3600
    steps = [r["took"] for r in rows.values() if r["took"]]
    val = [r["val"] for _, r in sorted(rows.items()) if r["val"] is not None]
    old = {}
    if os.path.exists("result.json"):
        with open("result.json") as f:
            old = json.load(f)
    result = {
        "model": model,
        "processor": processor(),
        "system": platform.platform(),
        "threads": os.cpu_count(),
        "memory GiB": round(all_ / 2**30, 2),
        "disk writes MB a second": round(speed),
        "steps": max(rows, default=0),
        "seconds a step": [round(s, 1) for s in steps],
        "most memory of frugl GiB": round(max(peak[0] / 2**30, old.get("most memory of frugl GiB", 0)), 2),
        "held-out loss before and after": [val[0], val[-1]] if len(val) > 1 else val,
        "hours with loading and tests": round(hours, 2),
    }
    if steps:
        an_hour = len(steps) * BATCH / sum(steps) * 3600
        result["requests an hour"] = round(an_hour)
        result["tokens an hour"] = round(an_hour * TOKENS / TRAIN)
    with open("result.json", "w") as f:
        json.dump(result, f, indent=1)
    print(json.dumps(result, indent=1))
    if code:
        stop("the run ended early. The same command goes on from its last save")
    if large:
        return  # Its files left the disk one after another.
    ask = [f"XDG_CACHE_HOME={shlex.quote(os.environ['XDG_CACHE_HOME'])}", shlex.quote(frugl)]
    ask += ["chat home.frugl --load home.ck --tokenizer", shlex.quote(os.path.join(files, "tokenizer.json"))]
    print(f"Ask it with: cd {shlex.quote(os.getcwd())} && {' '.join(ask)}")


if __name__ == "__main__":
    main()
