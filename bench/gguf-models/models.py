#!/usr/bin/env python3
"""Which of the most downloaded models can frugl teach from their GGUF file? One line for each, with yes or no.

    python3 bench/gguf-models/models.py target/release/frugl OUT

It reads the header of each file in list.json over the network and no weights. OUT gets a file of the same size that
is empty after the header, so it takes next to no space. `frugl new` has to write a LoRA program for it and
`frugl plan` has to plan it. The line ends with "header only".

    --loss LOSS --up-to GB   also downloads each file up to GB gigabytes that got a yes, and compares the loss before
                             the first step with that of llama.cpp on the same tokens. The line ends with both
                             numbers, and more than 0.01 between them is a no. LOSS is loss.cpp next to this file:
                             g++ -O2 loss.cpp -I LLAMA/include -I LLAMA/ggml/include -L LLAMA/build/bin -lllama -lggml -lggml-base
    --only WORD              only the models with WORD in the id
    --new-list               first makes list.json again: the 60 text models with the most downloads that are at most
                             92 days old and the 60 of this month
"""
import concurrent.futures, datetime, json, os, re, shutil, struct, subprocess, sys, time, urllib.error, urllib.parse, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
HUB = "https://huggingface.co/"
# A text for the losses.
TEXT = f"{HERE}/../../docs/how-it-works.md"
# The size of a number of each kind in the header.
SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def ask(url, first=None, last=None):
    """The answer to a request, for the bytes `first` to `last` if they are given."""
    head = {"User-Agent": "gguf-models"} | ({} if first is None else {"Range": f"bytes={first}-{last}"})
    for wait in (5, 15, 45, 0):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers=head), timeout=90)
        except urllib.error.HTTPError as e:
            if e.code in (401, 403, 404) or not wait: raise
        except OSError:
            if not wait: raise
        time.sleep(wait)


def new_list():
    now = datetime.datetime.now(datetime.timezone.utc)
    def top(since):
        q = {"pipeline_tag": "text-generation", "sort": "downloads", "direction": -1, "limit": 1000}
        url, out = f"{HUB}api/models?{urllib.parse.urlencode(q)}&expand[]=createdAt&expand[]=downloads", []
        while url and len(out) < 60:
            r = ask(url)
            out += [m for m in json.load(r) if m["createdAt"] >= since]
            url = (re.search(r'<([^>]+)>; rel="next"', r.headers.get("Link") or "") or [None, None])[1]
        return out[:60]
    both = top((now - datetime.timedelta(days=92)).date().isoformat()) + top(now.strftime("%Y-%m-01"))
    models = [{"id": m["id"], "downloads": m["downloads"]} for m in {m["id"]: m for m in both}.values()]
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        list(pool.map(choose, models))
    return {"date": now.date().isoformat(), "models": models}


def choose(m):
    """Puts the file of the model into `m`: Q4_K_M, or else the first of 4 bits, or else the smallest."""
    try:
        tree = json.load(ask(f"{HUB}api/models/{m['id']}/tree/main?recursive=true&limit=1000"))
    except urllib.error.HTTPError as e:
        m["why"] = f"HTTP {e.code}"
        return
    other = r"mmproj|imatrix|draft|(^|[/_-])mtp[-_.]|dflash|vision|audio|lora|adapter"
    files = [f for f in tree if f["path"].lower().endswith(".gguf")
             and not re.search(other, f["path"].lower().split("/")[-1])
             and not (re.search(r"-of-\d+\.gguf$", f["path"]) and "-00001-of-" not in f["path"])]
    for name in (r"q4_k_m", r"(^|[^a-z0-9])(i?q4|4bit)", r""):
        fits = [f for f in files if re.search(name, f["path"].lower())]
        if fits:
            key = (lambda f: (len(f["path"]), f["path"])) if name else (lambda f: f["size"])
            m["file"] = min(fits, key=key)["path"]
            return
    m["why"] = "no GGUF file of a model"


class Header:
    """Reads a header and keeps its bytes."""
    def __init__(self, url):
        self.url, self.bytes, self.at = url, b"", 0
    def take(self, n):
        while len(self.bytes) < self.at + n:
            more = max(1 << 20, len(self.bytes))
            r = ask(self.url, len(self.bytes), len(self.bytes) + more - 1)
            self.size = int(r.headers["Content-Range"].split("/")[1])
            new = r.read()
            if not new: raise ValueError("the file ends in its header")
            self.bytes += new
        self.at += n
        return self.bytes[self.at - n:self.at]
    def number(self, kind="Q"):
        return struct.unpack("<" + kind, self.take(struct.calcsize(kind)))[0]
    def text(self):
        return self.take(self.number())
    def value(self, kind):
        if kind == 8: self.text()
        elif kind == 9:
            kind, n = self.number("I"), self.number()
            if kind == 8:
                for _ in range(n): self.text()
            else: self.take(n * SIZES[kind])
        else: self.take(SIZES[kind])
    def read(self):
        if self.take(4) != b"GGUF": raise ValueError("this is no GGUF file")
        self.number("I")
        tensors, keys, align, small, arch = self.number(), self.number(), 32, [], b""
        for _ in range(keys):
            key, kind = self.text(), self.number("I")
            if key == b"general.alignment": align = self.number("I")
            elif key == b"general.architecture": arch = self.text()
            else: self.value(kind)
        for _ in range(tensors):
            name = self.text()
            count = 1
            for _ in range(self.number("I")): count *= self.number()
            self.take(4)
            at = self.number()
            # A few numbers that belong to the config: the factors of RoPE and a scale of Muse Glimmer.
            scale = arch == b"muse-glimmer" and name.endswith((b"attn_q_norm.weight", b"attn_k_norm.weight"))
            if scale or name.startswith(b"rope_"): small.append((at, 4 * count))
        start = -(-self.at // align) * align
        parts = [(0, self.bytes[:self.at])]
        parts += [(start + at, ask(self.url, start + at, start + at + n - 1).read()) for at, n in small]
        return parts, self.size


def urls(m):
    """The files of the model: the parts, if it has several."""
    parts = re.search(r"-00001-of-(\d+)\.gguf$", m["file"])
    names = [re.sub("-00001-of-", f"-{i + 1:05}-of-", m["file"]) for i in range(int(parts[1]))] if parts else [m["file"]]
    return [(os.path.basename(n), f"{HUB}{m['id']}/resolve/main/{urllib.parse.quote(n)}") for n in names]


def headers(m, out):
    """The first file of the model in `out`, empty after the header."""
    os.makedirs(out, exist_ok=True)
    for name, url in urls(m):
        to = f"{out}/{name}"
        if not os.path.exists(to):
            parts, size = Header(url).read()
            with open(to + ".part", "wb") as f:
                for at, data in parts:
                    f.seek(at)
                    f.write(data)
                f.truncate(size)
            os.rename(to + ".part", to)
    return f"{out}/{os.path.basename(m['file'])}"


def run(*command):
    r = subprocess.run(command, capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError((r.stderr.strip() or r.stdout.strip()).splitlines()[-1])
    return r.stdout + r.stderr


def losses(frugl, ref, file, out, rows=10, t=256):
    """The loss of llama.cpp and of frugl before the first step, on the same rows of a text.
    None if the memory of this machine is too small."""
    import array
    program, tokenizer = f"{out}/lora.frugl", f"{out}/tokenizer.json"
    run(frugl, "new", file, "--lora", "16", "--batch", "2", "--context", str(t), "-o", program)
    for name in ("train", "val"):
        run(frugl, "encode", TEXT, "--tokenizer", tokenizer, "-o", f"{out}/{name}.bin")
    plan = re.search(r"total planned.*\((\d+) bytes\)", run(frugl, "plan", program))[1]
    if int(plan) > 0.9 * os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"):
        return None
    src = open(program).read()
    with open(program, "w") as f:
        f.write(src.replace("val batches 10", f"val batches {rows // 2}"))
    data = open(f"{out}/val.bin", "rb").read()
    # After 1024 bytes the tokens follow, in 2 bytes each or in 4 in version 7.
    # The first says that a text starts.
    ids = array.array("I" if struct.unpack("<i", data[4:8])[0] == 7 else "H", data[1024:])
    if [int(i) for i in run(ref, file, TEXT, "0").split()] != list(ids)[1:]:
        raise RuntimeError("the tokens are not those of llama.cpp")
    # The rows that frugl validates on are spread over the file.
    with open(f"{out}/rows.bin", "wb") as f:
        for r in range(rows):
            at = r * (len(ids) - t - 1) // rows
            f.write(array.array("i", ids[at:at + t + 1]).tobytes())
    want = float(re.search(r"loss ([\d.]+)", run(ref, file, f"{out}/rows.bin", str(t)))[1])
    log = run(frugl, "train", program, "--steps", "1", "--no-check")
    return want, float(re.search(r"val(?:idation)?(?: loss)?[ =:]+([\d.]+)", log)[1])


def check(m, frugl, out, ref, up_to):
    """Whether frugl teaches the model, and what was checked."""
    out = f"{out}/{m['id'].replace('/', '__')}"
    try:
        if "file" not in m: raise RuntimeError(m["why"])
        file = headers(m, f"{out}/header")
        run(frugl, "new", file, "--lora", "16", "-o", f"{out}/lora/lora.frugl")
        plan = re.search(r"total planned +([\d.]+ \w+)", run(frugl, "plan", f"{out}/lora/lora.frugl"))[1]
        said = f"yes, {plan} planned"
        if not ref or os.path.getsize(file) > up_to * 1e9 or len(urls(m)) > 1:
            return said + ", header only"
        os.makedirs(f"{out}/whole", exist_ok=True)
        whole = f"{out}/whole/{os.path.basename(file)}"
        if not os.path.exists(whole):
            with ask(urls(m)[0][1]) as r, open(whole + ".part", "wb") as f:
                shutil.copyfileobj(r, f, 1 << 24)
            os.rename(whole + ".part", whole)
        both = losses(frugl, ref, whole, f"{out}/loss")
        if not both:
            return said + ", header only: the loss needs more memory than this machine has"
        want, got = both
        if abs(want - got) > 0.01:
            return f"no, the first loss is {got:.4f} and that of llama.cpp {want:.4f}"
        return f"{said}, first loss {got:.4f} and that of llama.cpp {want:.4f}"
    except (RuntimeError, ValueError, OSError) as e:
        return f"no, {str(e).split('gguf: ', 1)[-1]}"


def main():
    args = sys.argv[1:]
    def option(name, value=True):
        if name not in args: return None
        i = args.index(name)
        args.pop(i)
        return args.pop(i) if value else True
    ref, up_to, only = option("--loss"), float(option("--up-to") or 0), option("--only") or ""
    if option("--new-list", False):
        made = new_list()
        with open(f"{HERE}/list.json", "w") as f:
            json.dump(made, f, indent=1)
    if len(args) != 2: sys.exit(__doc__)
    asked = json.load(open(f"{HERE}/list.json"))
    models = [m for m in asked["models"] if only in m["id"]]
    yes = loss = 0
    for m in models:
        said = check(m, args[0], args[1], ref, up_to)
        yes += said.startswith("yes")
        loss += "first loss" in said and said.startswith("yes")
        print(f"{m['id']}: {said}", flush=True)
    print(f"\n{yes} of {len(models)} models of {asked['date']}: yes. The first loss of {loss} was checked, of the "
          f"other {yes - loss} only the header.")


if __name__ == "__main__":
    main()
