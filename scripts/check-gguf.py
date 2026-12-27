#!/usr/bin/env python3
"""Checks the GGUF files that `frugl export` writes and prints the numbers that the guide gives.

    python3 scripts/check-gguf.py replies DIR...       # frugl and llama.cpp, with 51 prompts
    python3 scripts/check-gguf.py ollama DIR...        # frugl and Ollama, with 48 prompts
    python3 scripts/check-gguf.py faults DIR           # five faults that --check has to find
    python3 scripts/check-gguf.py same DIR OTHER.gguf  # the tensors and tokens of another file

DIR has the config.json, model.safetensors, tokenizer.json, tokenizer_config.json and, if the model
has one, the chat_template.jinja of a Hugging Face model. `replies` and `faults` need llama.cpp's
`llama-server` on the PATH and `ollama` needs `ollama` there and `ollama serve` running. FRUGL names
the frugl to run if it is not the one on the PATH. `faults` is made for SmolLM2-135M-Instruct.
"""
import atexit, json, math, mmap, os, pathlib, shlex, shutil, struct, subprocess, sys, tempfile
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parent.parent
FRUGL = os.environ.get("FRUGL", "frugl")
CONTEXT = 1024
TOKENS = 40  # as in `frugl export --check`
TIE = 0.05  # as there: the log of how much likelier one token may be than the other
F32, STR = 6, 8  # types of GGUF values
BF16 = 32  # the `general.file_type` of a file in bf16
SIZES = {0: 4, 1: 2, 30: 2}  # the bytes of a value of ggml's f32, f16 and bf16


def run(*args, **more):
    """What a command prints, on both outputs, and its exit code."""
    p = subprocess.run([str(a) for a in args], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                       text=True, **more)
    return p.stdout, p.returncode


def must(*args, **more):
    out, code = run(*args, **more)
    if code:
        sys.exit(f"{' '.join(map(str, args))} failed:\n{out}")
    return out


def program(folder, tmp):
    """Writes a program for the model in `folder` and gives the start of its export."""
    prog = folder / "check-gguf.frugl"  # next to the model that it names, until the end
    atexit.register(prog.unlink, missing_ok=True)
    must(FRUGL, "new", folder / "config.json", "--chat", "--batch", 1, "--context", CONTEXT,
         "-o", prog)
    return prog, [FRUGL, "export", prog, "--load", folder / "model.safetensors",
                  "-o", tmp / "check-gguf.gguf", "--gguf"]


def chats():
    """The 47 prompts of the pirate chats that --check also asks, and one with a system message."""
    for line in (ROOT / "examples/chat/val.jsonl").read_text().splitlines():
        messages = json.loads(line)["messages"]
        for i, m in enumerate(messages):
            if m["role"] == "assistant":
                yield messages[:i]
    yield [{"role": "system", "content": "You are a terse tutor."},
           {"role": "user", "content": "Übersetze: «naïve café» 東京 🚀, don't, 12345678"}]


def write_prompts(path, prompts):
    path.write_text("".join(json.dumps({"messages": m}) + "\n" for m in prompts))
    return path


def replies(folder, tmp):
    out, code = run(*program(folder, tmp)[1], "--check")
    print(f"{folder.name}: " + out[out.find("error: ") if code else out.rfind("\n", 0, out.find(
        " replies match")) + 1:].strip(), flush=True)
    return code == 0


def ask_ollama(model, messages):
    host = os.environ.get("OLLAMA_HOST", "127.0.0.1:11434")
    body = {"model": model, "messages": messages, "stream": False, "logprobs": True,
            "top_logprobs": 10, "options": {"temperature": 0, "num_predict": TOKENS}}
    request = urllib.request.Request(f"http://{host}/api/chat", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
    direct = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with direct.open(request, timeout=900) as answer:
        return json.load(answer)


def tie(ours, answer):
    """Whether Ollama gives the token of `ours`, where the replies part, about the same chance."""
    said = ""
    for token in answer.get("logprobs", []):
        if not ours.startswith(said + token["token"]):
            rest = ours[len(said):]
            chances = [t["logprob"] for t in token["top_logprobs"]
                       if t["token"] and rest.startswith(t["token"])]
            return bool(chances) and token["logprob"] - max(chances) < TIE
        said += token["token"]
    return False


def ollama(folder, tmp):
    prog, export = program(folder, tmp)
    prompts = list(chats())
    must(FRUGL, "sample", prog, "--load", folder / "model.safetensors", "--tokenizer",
         folder / "tokenizer.json", "--prompts", write_prompts(tmp / "prompts.jsonl", prompts),
         "--weights", "f32", "--temperature", 0, "--tokens", TOKENS, "-o", tmp / "replies.jsonl")
    ours = [json.loads(line)["text"] for line in (tmp / "replies.jsonl").open(encoding="utf-8")]
    # In f16, whose replies are those of the weights in the folder.
    model = "check-gguf"
    must(*export, "--modelfile", tmp / "Modelfile")
    must("ollama", "create", model, "-f", tmp / "Modelfile")
    same = ties = 0
    for number, (messages, text) in enumerate(zip(prompts, ours, strict=True), 1):
        answer = ask_ollama(model, messages)
        theirs = answer["message"]["content"]
        # Ollama may leave out the space around a reply and a letter that the last token cuts.
        if text.rstrip("\ufffd").strip() == theirs.rstrip("\ufffd").strip():
            same += 1
        elif tie(text, answer):
            ties += 1
        else:
            print(f"  prompt {number}: frugl {text!r}\n  Ollama {theirs!r}")
    must("ollama", "rm", model)
    rest = f", rounding decides {ties} more" if ties else ""
    print(f"{folder.name}: {same} of {len(prompts)} replies match in Ollama{rest}", flush=True)
    return same + ties == len(prompts)


class Gguf:
    """A GGUF file: its metadata as {key: (type, value)} and its tensors as [name, axes, type,
    data]. An array is (type of its values, values)."""

    KINDS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q",
             12: "d"}

    def __init__(self, path):
        with open(path, "rb") as f:
            self.bytes = memoryview(mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ))
        self.at = 8
        if self.bytes[:4] != b"GGUF":
            sys.exit(f"{path} is no GGUF file")
        tensors, entries = self.read("Q"), self.read("Q")
        self.meta = {}
        for _ in range(entries):
            key, kind = self.string().decode(), self.read("I")
            self.meta[key] = (kind, self.value(kind))
        infos = [(self.string().decode(), [self.read("Q") for _ in range(self.read("I"))],
                  self.read("I"), self.read("Q")) for _ in range(tensors)]
        start = -(-self.at // 32) * 32
        self.tensors = []
        for name, axes, kind, offset in infos:
            if kind not in SIZES:
                sys.exit(f"{path}: {name} is not f32, f16 or bf16")
            size = math.prod(axes) * SIZES[kind]
            self.tensors.append([name, axes, kind, self.bytes[start + offset:][:size]])

    def read(self, kind):
        value, = struct.unpack_from("<" + kind, self.bytes, self.at)
        self.at += struct.calcsize("<" + kind)
        return value

    def string(self):
        n = self.read("Q")
        self.at += n
        return bytes(self.bytes[self.at - n:self.at])

    def value(self, kind):
        if kind == STR:
            return self.string()
        if kind == 9:
            of, n = self.read("I"), self.read("Q")
            return of, [self.value(of) for _ in range(n)]
        return self.read(self.KINDS[kind])

    def write(self, path):
        def string(s):
            return struct.pack("<Q", len(s)) + s

        def value(kind, v):
            if kind == STR:
                return string(v)
            if kind == 9:
                return struct.pack("<IQ", v[0], len(v[1])) + b"".join(value(v[0], x) for x in v[1])
            return struct.pack("<" + self.KINDS[kind], v)

        head = [b"GGUF", struct.pack("<IQQ", 3, len(self.tensors), len(self.meta))]
        for key, (kind, v) in self.meta.items():
            head += [string(key.encode()), struct.pack("<I", kind), value(kind, v)]
        offset = 0
        for name, axes, kind, data in self.tensors:
            head += [string(name.encode()), struct.pack(f"<I{len(axes)}Q", len(axes), *axes),
                     struct.pack("<IQ", kind, offset)]
            offset += -(-len(data) // 32) * 32
        head = b"".join(head)
        with open(path, "wb") as f:
            f.write(head + bytes(-len(head) % 32))
            for *_, data in self.tensors:
                f.write(data)
                f.write(bytes(-len(data) % 32))


def start_token(g):
    g.meta["tokenizer.ggml.bos_token_id"] = (4, 0)
    g.meta["tokenizer.ggml.add_bos_token"] = (7, True)


def penalty(g):
    g.meta["general.sampling.penalty_repeat"] = (F32, 1.1)


def template(g):
    g.meta["tokenizer.chat_template"] = (STR, (
        "{% for m in messages %}{{ '<|im_start|>' + m['role'] + '\n' + m['content'] + "
        "'<|im_end|>\n' }}{% endfor %}{{ '<|im_start|>assistant\n' }}").encode())


def rope(g):
    g.meta["llama.rope.scaling.type"] = (STR, b"linear")
    g.meta["llama.rope.scaling.factor"] = (F32, 4.0)


def merges(g):
    m = g.meta["tokenizer.ggml.merges"][1][1]
    m[0], m[1000] = m[1000], m[0]


FAULTS = {
    "an extra start token": start_token,
    "a repetition penalty of 1.1": penalty,
    "a chat template without the system message": template,
    "linear RoPE scaling by 4": rope,
    "two swapped merges": merges,
}


def faults(folder, tmp):
    server = shutil.which("llama-server") or sys.exit("llama-server is not on the PATH")
    # A `llama-server` that changes the file before the real one reads it.
    script = tmp / "llama-server"
    script.write_text("#!/bin/sh\nexec " + shlex.join([sys.executable, __file__, "serve", server])
                      + ' "$@"\n')
    script.chmod(0o755)
    export = program(folder, tmp)[1]
    export += ["--check", write_prompts(tmp / "prompts.jsonl", list(chats())[:8])]
    out, code = run(*export)
    if code:
        sys.exit(f"the export without a fault does not pass:\n{out}")
    print("no fault:", out.strip().splitlines()[-1], flush=True)
    found = 0
    for name in FAULTS:
        env = {**os.environ, "PATH": f"{tmp}{os.pathsep}{os.environ['PATH']}", "FAULT": name}
        out, code = run(*export, env=env)
        if code and " replies match" in out:
            found += 1
            match = out.split("error: ")[1].splitlines()[0]
            cause = out.split("likely cause: ")[1].strip()
            print(f"{name}: found, {match}. {cause}", flush=True)
        else:
            print(f"{name}: not found\n{out}", flush=True)
    print(f"found {found} of {len(FAULTS)} faults")
    return found == len(FAULTS)


def serve(server, args):
    """Runs llama.cpp's `server` with the fault of the environment in the model of `args`."""
    if "-m" in args:
        at = args.index("-m") + 1
        g = Gguf(args[at])
        FAULTS[os.environ["FAULT"]](g)
        args[at] += ".fault"
        g.write(args[at])
    os.execv(server, [server, *args])


def same(folder, other, tmp):
    """Compares the export with a file that llama.cpp's convert_hf_to_gguf.py wrote."""
    b = Gguf(other)
    weights = "bf16" if b.meta["general.file_type"][1] == BF16 else "f16"
    must(*program(folder, tmp)[1], "--weights", weights)
    a = Gguf(tmp / "check-gguf.gguf")
    good = True
    theirs = {t[0]: t[1:] for t in b.tensors}
    differ = [t[0] for t in a.tensors if t[1:] != theirs.get(t[0])]
    equal = len(a.tensors) - len(differ)
    print(f"{folder.name}: {equal} of {max(len(a.tensors), len(theirs))} tensors are the same"
          + (f", not {', '.join(differ)}" if differ else ""))
    good &= equal == len(a.tensors) == len(theirs)
    for name in "tokens", "token_type", "merges":
        key = f"tokenizer.ggml.{name}"
        if key in a.meta or key in b.meta:
            x, y = (g.meta.get(key, (9, (0, [])))[1][1] for g in (a, b))
            equal = sum(p == q for p, q in zip(x, y))
            print(f"{folder.name}: {equal} of {max(len(x), len(y))} of the {name} are the same")
            good &= x == y
    return good


def main():
    command, args = (sys.argv[1], sys.argv[2:]) if len(sys.argv) > 2 else ("", [])
    if command == "serve":
        serve(args[0], args[1:])
        return
    with tempfile.TemporaryDirectory(prefix="check-gguf-") as tmp:
        tmp = pathlib.Path(tmp)
        if command == "same" and len(args) == 2:
            good = same(pathlib.Path(args[0]), args[1], tmp)
        elif command == "faults" and len(args) == 1:
            good = faults(pathlib.Path(args[0]), tmp)
        elif command in ("replies", "ollama"):
            check = {"replies": replies, "ollama": ollama}[command]
            good = all([check(pathlib.Path(d), tmp) for d in args])
        else:
            sys.exit(__doc__)
    sys.exit(not good)


if __name__ == "__main__":
    main()
