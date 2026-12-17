"""What the prepare.py of each job shares: the downloads, the random order and the files in data/."""
import hashlib, json, os, random, re, shutil, socket, tarfile, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
QWEN = "https://huggingface.co/Qwen/Qwen3-0.6B/resolve/c1899de289a04d12100db370d81485cdf75e47ca"
SEED = 20261216
socket.setdefaulttimeout(60)  # Else a download that gets stuck waits forever.


def download(url, path):
    if os.path.exists(path):
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    for last in (False, False, True):
        print("downloading", url, flush=True)
        try:
            urllib.request.urlretrieve(url, path + ".part")
            break
        except OSError as e:  # A failed or a stuck download.
            if last:
                raise
            print(f"that failed ({e}), trying again", flush=True)
    os.replace(path + ".part", path)


def unpack(url, names):
    """Downloads a tar file and keeps only the files with these names. They go to source/."""
    if all(os.path.exists(f"source/{n}") for n in names):
        return
    download(url, "source/archive")
    with tarfile.open("source/archive") as tar:
        for member in tar:
            name = os.path.basename(member.name)
            if name in names:
                with tar.extractfile(member) as src, open(f"source/{name}", "wb") as out:
                    shutil.copyfileobj(src, out)
    os.remove("source/archive")


def rows(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def counter():
    """Counts the tokens of a text as Qwen3 reads it."""
    from tokenizers import Tokenizer
    path = os.path.join(HERE, "base", "tokenizer.json")
    download(f"{QWEN}/tokenizer.json", path)
    tokenizer = Tokenizer.from_file(path)
    return lambda text: len(tokenizer.encode(text).ids)


def shuffled(cases):
    cases = list(cases)
    random.Random(SEED).shuffle(cases)
    return cases


def write(job, system, train, val, dev, test, examples, notes, taught_system=None):
    """Writes data/. Each case is {"id", "input", "right"} and maybe "check", which only check.py reads.

    train, val: what the model learns from and the cases that show the loss. test: the cases that count.
    dev: the cases that picked the prompt. examples: shown in the long prompts."""
    from check import right
    taught_system = taught_system or system
    norm = lambda c: " ".join(re.findall(r"\w+", c["input"].lower()))
    seen = {norm(c) for c in train + val + dev + examples}
    assert not [c["id"] for c in test if norm(c) in seen], "a test case is also in the other sets"
    assert all(right(c["right"], c) for c in dev + test), "a case fails its own check"

    def chats(cases):
        return [{"messages": [{"role": "system", "content": taught_system}, {"role": "user", "content": c["input"]},
                              {"role": "assistant", "content": c["right"]}]} for c in cases]

    os.makedirs("data", exist_ok=True)
    for name, cases in (("train", chats(train)), ("val", chats(val)), ("dev", dev), ("test", test)):
        with open(f"data/{name}.jsonl", "w", encoding="utf-8") as f:
            f.writelines(json.dumps(c, ensure_ascii=False) + "\n" for c in cases)
    with open("data/prompts.json", "w", encoding="utf-8") as f:
        json.dump({"system": system, "taught_system": taught_system, "notes": notes,
                   "examples": [{"input": c["input"], "right": c["right"]} for c in examples]}, f, indent=1, ensure_ascii=False)
    print(f"wrote {len(train)} training cases, {len(val)} validation cases, {len(dev)} dev cases and {len(test)} test cases")
    with open(os.path.join(HERE, "jobs.json")) as f:
        tested = json.load(f)[job]["sha256"]
    for name, want in tested.items():
        with open(f"data/{name}", "rb") as f:
            if hashlib.sha256(f.read()).hexdigest() != want:
                print(f"note: {name} differs from the tested file, so your numbers will differ too")
