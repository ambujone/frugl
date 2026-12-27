"""What the scripts for one T4 of a free Kaggle machine share: the checks of the machine, the install, commands
with a limit and `frugl serve`."""
import json, os, re, shutil, signal, subprocess, sys, threading, time, urllib.request

from lib import rows

EXAMPLES = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PORT = 8099


def stop(why):
    sys.exit(f"STOPPED: {why}")


def left(until):
    return max(until - time.time(), 1)


def memory(what="MemAvailable"):
    with open("/proc/meminfo") as f:
        return int(re.search(what + r":\s+(\d+)", f.read())[1]) / 2**20


def gpu(what):
    """What nvidia-smi says of the first GPU, the only one that the run takes."""
    out = subprocess.run(["nvidia-smi", f"--query-gpu={what}", "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True, timeout=30)
    return out.stdout.strip().split("\n")[0]


def sh(*command, limit, end=None, least=None):
    """Runs a command for at most `limit` seconds and returns what it prints. After `end` seconds it gets a Ctrl-C.
    `least` gets the least free memory of the computer in GiB and of the GPU in MiB."""
    print("$", *command, flush=True)
    run = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True)
    why, start = [], time.time()

    def watch():
        told, lost = False, 0
        while run.poll() is None:
            took = time.time() - start
            if least is not None:
                try:
                    now, lost = [memory(), int(gpu("memory.free"))], 0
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


def machine(disk, least):
    """Stops on a machine with less than `disk` GB and `least` GiB of memory and returns the folder for the model."""
    if not shutil.which("nvidia-smi"):
        stop("this needs a GPU. Pick the accelerator GPU T4 x2")
    if "T4" not in gpu("name"):
        stop(f"the marks are for a T4 and this is a {gpu('name')}. Pick the accelerator GPU T4 x2, of which the run takes one")
    print("GPU", gpu("name,memory.total,memory.free"))
    places = [p for p in ("/kaggle/temp", "/tmp", "/root") if os.path.isdir(p) or not os.makedirs(p, exist_ok=True)]
    place = max(places, key=lambda p: shutil.disk_usage(p).free)
    free = shutil.disk_usage(place).free / 1e9
    print(f"{free:.0f} GB of disk are free in {place} and {memory():.1f} GiB of memory", flush=True)
    if free < disk:
        stop(f"the model needs {disk} GB of disk. Start a new session to get another machine")
    if memory() < least:
        stop(f"the run needs {least} GiB of free memory")
    return place


def install(place):
    os.environ["XDG_CACHE_HOME"] = f"{place}/cache"
    os.environ["CARGO_TARGET_DIR"] = f"{place}/target"
    os.environ["PATH"] = f"{place}/target/release:{os.path.expanduser('~/.cargo/bin')}:/usr/local/cuda/bin:" + os.environ["PATH"]
    os.environ["RUSTUP_INIT_SKIP_PATH_CHECK"] = "yes"  # The Rust of the machine can be too old.
    script = f"""cd {EXAMPLES}/tiny
curl -sSf --retry 3 https://sh.rustup.rs | sh -s -- -y -q --profile minimal
command -v nvcc || python3 -m pip install -q nvidia-cublas-cu12
ldconfig -p | grep -q libopenblas || (apt-get -qq update && apt-get -qq install -y libopenblas-dev) >/dev/null 2>&1
cargo build -q --release -p frugl-cli
frugl --version
frugl train tiny.frugl --backend cuda --steps 2 --sample 0 --save {place}/tiny.safetensors"""
    sh("bash", "-ec", script, limit=900)


def edit(path, changes):
    with open(path) as f:
        text = f.read()
    for old, new in changes:
        if text.count(old) != 1:
            stop(f"{path} has no single `{old}`")
        text = text.replace(old, new)
    with open(path, "w") as f:
        f.write(text)


class Serve:
    """Runs `frugl serve` until the block ends. `Serve(...)(messages)` gives the text of an answer."""

    def __init__(self, *model, log, until):
        command = ["frugl", "serve", *model, "--weights", "q4", "--port", str(PORT)]
        print("$", *command, flush=True)
        self.log = open(log, "a")
        self.run = subprocess.Popen(command, stdout=self.log, stderr=subprocess.STDOUT)
        try:
            while True:
                try:
                    urllib.request.urlopen(f"http://127.0.0.1:{PORT}/v1/models", timeout=5).read()
                    break
                except OSError:
                    if self.run.poll() is not None or time.time() > until:
                        stop(f"frugl serve did not start. The reason is in {log}")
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
    """The losses in a --log file, and those on the rows kept back. frugl writes null for a loss that is not a number.
    Step 0 has only the rows kept back, and a run that goes on from a save has no step 0."""
    log = rows(path)
    if any(r["loss" if r["step"] else "val"] is None for r in log):
        stop(f"a loss in {path} is not a number")
    return [r["loss"] for r in log if r["loss"] is not None], [r["val"] for r in log if r["val"] is not None], log
