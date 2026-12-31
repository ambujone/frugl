#!/usr/bin/env python3
"""Run the commands and programs of README.md and docs/*.md before a release.

    python3 scripts/run-docs.py                       every page, with target/release/frugl
    python3 scripts/run-docs.py docs/chat.md          one page
    python3 scripts/run-docs.py --frugl "$(command -v frugl)"   the installed release

Each page runs from top to bottom in a new copy of the repo, as a reader does it who has the
examples and a file for each name that a page uses for the reader's own data. Three pages
run at once and next to them one of those that start a server, since they all use port 8080.

It prints one line for each command: `ok`, `WRONG` with what it said, or `not here` with the
reason. A block without one, such as an output, is `no command`. It ends with an error if a command is wrong. A block whose output shows an error has to
fail. Numbers in an output are not compared, as they depend on the computer.

A training stops after 3 steps, a score asks 40 rows and only the tiny examples run as written,
so a page takes minutes and not hours. `--full` trains as written.

With the installed release a wrong command is one that needs the next release. Its page has to say so.
"""
import argparse
import concurrent.futures
import json
import os
import pathlib
import re
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import zipfile
import zlib

ROOT = pathlib.Path(__file__).resolve().parent.parent

# What a line needs that this computer does not have, by a pattern in the line. The first that
# fits is the reason.
NEEDS = [
    (r"\bbrew install", "Homebrew"),
    (r"macos-arm64|\bshasum |--backend metal", "a Mac"),
    (r"^winget |^wsl |^curl\.exe|\$env:|windows-x86_64", "Windows"),
    (r"^sudo |^cd ~/frugl-offline", "root, and it changes the computer"),
    (r"^frugl (train|chat|serve|score|sample|predict|bench)\b.*--backend cuda", "an NVIDIA card"),
    (r"--backend vulkan|check-card\.sh", "a Vulkan driver"),
    (r"^npx |^promptjit ", "another program that asks questions"),
    (r"^codex |^aider ", "that coding agent"),
    (r"ANTHROPIC_AUTH_TOKEN=.*claude\b|OPENCODE_CONFIG|\bqwen --auth|MSWEA|\.pi/frugl|crush|\.continue"
     r"|continue\.yaml|fr\.yaml|frugl\.yaml", "that coding agent"),
    (r"open-webui|litellm|LITELLM", "another server, as large as frugl's models"),
    (r"^python3 scripts/check-gguf\.py", "llama.cpp"),
    (r"^frugl export .*--check$", "llama.cpp"),
    (r"llama-server|^vllm |OLLAMA_HOST=", "an NVIDIA card"),
    (r"rebuild-release\.sh|sha256sum \.\./frugl-linux", "Docker and an hour"),
    (r"FRUGL_LLMC_DIR|tiny_shakespeare_train\.bin", "the GPT-2 files of llm.c"),
    (r"stories/(gpt2_tokenizer|stories\.frugl).*(--save|--tokenizer stories)|^curl.*stories/stories\.frugl "
     r"https.*(?<!&&)$", "the token files of llm.c"),
    (r"TOKENS\.bin", "PyTorch and a file of tokens"),
    (r"frugl/weights-\*", "a model of 4 GB or more that ran before"),
    (r"^gh attestation", "a login to GitHub"),
    (r"^python3 -m http\.server|^frugl app SORTED", "a person in front of the page"),
    (r"frugl train .*(--host|--parts)", "a second computer"),
    (r"^frugl train my\.frugl.*--check-step", "a run whose loss broke"),
    (r"^hf download", "8 GB or more of disk for one model"),
    (r"(--load|--tokenizer) (dory|cascade|qwen3\.8|qwen4)/", "8 GB or more of disk for one model"),
    (r"--other today\.csv", "the answers of the way you do it today"),
    (r"^frugl (chat|serve) (dory|gemma-3-270m-it)\b", "a folder that you made before"),
    (r"^scripts/loop\.sh|^examples/requests/run|^frugl/examples/agent", "more than an hour"),
    (r"Qwen3-0\.6B-Q4_K_M\.gguf --chat|my-model\.gguf|smollm2-135m\.gguf", "a GGUF file from another tool"),
    (r"^python app\.py|python app\.py$", "your app"),
    (r"^frugl train model\.frugl --weights", "a change of the program that the text describes"),
    (r"model\.eval\(\)|model\.pt2|^frugl plan mine\.frugl", "a PyTorch model of your own"),
    (r"\bCHIP$", "a backend that you write"),
    (r"^save_file.*x\.copy\(\)", "numbers that you have in Python"),
    (r"^frugl (check|train|predict) (mine|digits|line)\.frugl|^frugl fmt .*model\.frugl", "a program that the page does not give"),
]

# The largest model that a run downloads, in bytes.
LARGEST = 3_000_000_000

# What a page writes in place of a name that the reader picks.
PICKED = {
    "OWNER/NAME": "HuggingFaceTB/SmolLM2-135M-Instruct",
    "-framework Accelerate": "-DFRUGL_GEMM_PORTABLE",  # As the page says for Linux.
    "tokenizer = AutoTokenizer": 'questions = answers = ["How old is the moon?"] * 8\ntokenizer = AutoTokenizer',
}

# Pages whose blocks each start in the first folder. On the others a `cd` lasts.
BACK = {"docs/commands.md", "docs/install.md"}

# Commands that a page expects to have run on an earlier page and work that it leaves to the reader,
# by the file or folder that they make.
EARLIER = {
    "small/small.frugl": "frugl new small/config.json --batch 2 --context 12 -o small/small.frugl",
    "tokenizer.json": 'cp -L "$(frugl download HuggingFaceTB/SmolLM2-135M-Instruct)"/* .',
    "my-ai": "frugl new chats.jsonl --job answers -o my-ai && frugl train my-ai",
    "examples/chat/tokenizer.json": 'curl -fL --retry 5 -o "examples/chat/#1" "https://huggingface.co/HuggingFaceTB/'
    'SmolLM2-360M-Instruct/resolve/main/{model.safetensors,tokenizer.json,tokenizer_config.json}" && '
    "frugl train examples/chat/chat.frugl --tokenizer examples/chat/tokenizer.json --save pirate.ck",
    "my.frugl": "cp examples/tiny/tiny.frugl my.frugl && cp examples/tiny/rhymes*.txt .",
    "job.frugl": "frugl new tickets.csv --job labels -o before && frugl train before && cp before/* .",
    "~/frugl-runs/run-1": "frugl new mail.xlsx --job labels -o ~/frugl-runs/run-1 && frugl train ~/frugl-runs/run-1",
    "tables": "frugl new orders.csv --job fields -o tables && frugl train tables",
    "mail": "frugl new mail.csv --job labels -o mail && frugl train mail",
    "smol": 'frugl download HuggingFaceTB/SmolLM2-135M-Instruct && cp -RL '
    '"$XDG_CACHE_HOME/frugl/hf/HuggingFaceTB/SmolLM2-135M-Instruct" smol && '
    "frugl new smol/config.json --lora 16 --chat -o smol/pirate.frugl && "
    "cp examples/chat/train.jsonl examples/chat/val.jsonl smol/ && "
    "frugl train smol/pirate.frugl --tokenizer smol/tokenizer.json --save pirate.ck",
    "smollm2": 'cp -RL "$(frugl download HuggingFaceTB/SmolLM2-135M)" smollm2',
    # The text of memory-planning.md says how these two programs differ from the one in the repo.
    "gpt2_bf16.frugl": r"sed 's/^  steps /  allow     store bf16 for activations;\n&/' examples/gpt2-124m/gpt2_16x256.frugl"
    " > gpt2_bf16.frugl",
    "gpt2_rand.frugl": """sed '/^train/,$ { s/GPT2 from "gpt2_124M.bin"/GPT2/; s/"TinyStories_train.bin", B, T),/"TOKENS.bin", B, T);/
/val   =/d; /eval/d }' examples/gpt2-124m/gpt2_16x256.frugl > gpt2_rand.frugl && python3 -c '
import array, random, sys
tokens = array.array("H", (random.randrange(50257) for _ in range(2**20)))
header = array.array("i", [20240520, 1, 2**20] + [0] * 253)
sys.stdout.buffer.write(header.tobytes() + tokens.tobytes())' > TOKENS.bin""",
}
# Folders that hold a model of many gigabytes. A plan needs the config alone.
EARLIER |= {
    folder: f"mkdir {folder} && curl -fL --retry-all-errors -o {folder}/config.json https://huggingface.co/{model}/resolve/main/config.json"
    for folder, model in {
        "cascade": "nvidia/Nemotron-Labs-Cascade-3-30B-A3B",
        "dory": "nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16",
        "inkling2": "thinkingmachines/Inkling-2-Mini",
        "qwen3-8b": "Qwen/Qwen3-8B",
        "qwen3.8": "Qwen/Qwen3.8-27B",
        "qwen4": "Qwen/Qwen4-35B-A3B",
    }.items()
}

# What has to run right before a command, by a pattern in it.
BEFORE = {
    r"frugl download": "unset HF_HUB_OFFLINE",  # This step is on the computer with internet.
    r"langchain.* agent\.py": 'test -f "$RUN_DOCS_HOME/server.pid" || frugl serve Qwen/Qwen3.5-0.8B',  # The model of the page is too large.
    r" new\.txt": 'test -f new.txt || cp "$RUN_DOCS_HOME/new.txt" .',
    r"ollama:qwen3:0\.6b": "ollama pull qwen3:0.6b",
    r"^frugl train my-qwen/chat\.frugl": "cp train.jsonl val.jsonl my-qwen/",
    r"^frugl train llama/write\.frugl": "sed -i 's|^\\( *\\)// *allow|\\1allow|' llama/write.frugl && for part in train val; do "
    "frugl encode README.md --tokenizer llama/tokenizer.json -o llama/$part.bin; done",
    r"^frugl new config\.json --chat --images": 'cp -L "$(frugl download Qwen/Qwen3.5-0.8B)/config.json" .',
    r"^frugl new openai-community/gpt2 --lora": 'curl -fL --retry-all-errors -o "#1" '
    '"https://huggingface.co/openai-community/gpt2/resolve/main/{model.safetensors,tokenizer.json}"',
}

# The lines that a page tells the reader to put into a program: how the block starts, the program,
# the line that they replace and, if that line stays below them, the line again.
EDITS = [
    ("fn focal(z: f32[B, T, Vp]", "examples/tiny/focal.frugl", r"^train tiny \{", "train tiny {"),
    ("  loss      focal(forward(model, batch.idx), batch.tgt);", "examples/tiny/focal.frugl", r"^  loss .*$", ""),
    ("fn focal(z: f32[B, T, V],", "my-loss/job.frugl", r"^train finetune \{", "train finetune {"),
    ("  loss      focal(forward(model, batch.idx), batch.tgt, batch.mask);", "my-loss/job.frugl", r"^  loss .*$", ""),
    ('  model     GPT2 from "tiny.ck";', "examples/tiny/tune.frugl", r"^  model .*$", ""),
]

# Programs that a shell line can start with, besides those in the folder.
PROGRAMS = set(
    "aider awk brew cargo cat cc cd chmod codex cp curl curl.exe echo export for frugl gh git grep hf jq "
    "litellm-env/bin/litellm litellm-env/bin/pip llama-server ls mkdir node npx ollama paste pip "
    "python "
    "printf promptjit python3 rm sed sha256sum shasum sudo tar tr trace trace() uv vllm wget winget wsl {".split()
)


def pick(text):
    for picked, real in PICKED.items():
        text = text.replace(picked, real)
    return text


def is_command(line):
    words = line.removeprefix("$ ").split(" ")
    word = words[0]
    if re.match(r"[A-Z_]+=", word) or word.startswith("$env:"):
        return True
    if len(words) < 2 or word == "frugl" and not re.match(r"(?!for )[a-z]+", " ".join(words[1:])):
        return re.match(r"(\./|scripts/|examples/|frugl/)[\w./-]+$", word) is not None
    return word in PROGRAMS or bool(re.match(r"(\./|~/|scripts/|examples/|frugl/)[\w./-]+$", word))


class Block:
    def __init__(self, line, tag, text, before):
        self.line, self.tag, self.text, self.before = line, tag, text, before


def blocks(page):
    """The blocks of code of a page, each with the prose since the block before."""
    found, start, prose = [], None, []
    for number, line in enumerate(page.split("\n"), 1):
        inner = line.lstrip()
        if inner.startswith("```"):
            if start is None:
                start = (number + 1, inner[3:].strip(), len(line) - len(inner), [])
            else:
                found.append(Block(start[0], start[1], "\n".join(start[3]) + "\n", " ".join(prose)))
                start, prose = None, []
        elif start is not None:
            start[3].append(line[start[2]:])
        else:
            prose.append(line)
    return found


def commands(text):
    """The commands of a block. What it shows as output is left out."""
    found, open_line, until = [], "", None
    for line in text.split("\n"):
        if open_line:
            open_line += "\n" + line
        elif is_command(line):
            open_line = line.removeprefix("$ ")
        else:
            continue
        if until is None and re.match(r"for .*; do$", open_line):
            until = "done"
        if until:
            if line.startswith(until):
                found.append(open_line)
                open_line, until = "", None
        elif not re.search(r"(\\|&&|\|)$", line):
            found.append(open_line)
            open_line = ""
    return found


SIZES, SIZES_LOCK = {}, threading.Lock()


def size(name):
    """The bytes of the weights of a model on Hugging Face."""
    for wait in [5, 30, 60, 0]:
        try:
            with urllib.request.urlopen(f"https://huggingface.co/api/models/{name}/tree/main", timeout=30) as answer:
                return sum(f["size"] for f in json.load(answer) if f["path"].endswith(".safetensors"))
        except urllib.error.HTTPError as e:
            if e.code != 429:
                return 0  # It is no model, or one that needs a login.
        except OSError:
            pass
        time.sleep(wait)
    return LARGEST + 1  # Hugging Face does not answer, so this run does not download it.


def too_large(command):
    """Why the model that a command downloads is too much for a run."""
    if re.match(r"(.*\n)*frugl (plan|fit)\b", command) or "check " in command:
        return None
    if re.search(r"\bfrugl new\b", command) and "--job" not in command:
        return None  # It reads the config alone.
    names = re.findall(r"(?<![\w./~-])([A-Za-z][\w-]*/[\w.-]+)(?![\w./])", command)
    for name in names + re.findall(r"huggingface\.co/([\w-]+/[\w.-]+)/resolve/", command):
        if (ROOT / name).exists() or re.search(r"\.(frugl|ck|json|jsonl|safetensors|bin|txt|py)$", name):
            continue
        with SIZES_LOCK:
            if name not in SIZES:
                SIZES[name] = size(name)
        if SIZES[name] > LARGEST:
            return f"a download of {SIZES[name] / 1e9:.0f} GB"
    return None


def reason(command):
    for pattern, needs in NEEDS:
        if re.search(pattern, command, re.M):
            return needs
    if re.search(r"^ollama |--ollama|ollama:", command, re.M) and not ollama():
        return "Ollama"
    return too_large(command)


def ollama():
    try:
        urllib.request.urlopen("http://127.0.0.1:11434", timeout=2).close()
        return True
    except OSError:
        return False


def png(width, height, shade=255):
    rows = b"".join(b"\0" + bytes([shade] * 3) * width for _ in range(height))

    def part(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    head = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + part(b"IHDR", head) + part(b"IDAT", zlib.compress(rows)) + part(b"IEND", b"")


def adapter(folder):
    """A LoRA adapter as PEFT writes it, of rank 4 on SmolLM2-135M-Instruct, all zeros."""
    folder.mkdir()
    (folder / "adapter_config.json").write_text(json.dumps({
        "base_model_name_or_path": "HuggingFaceTB/SmolLM2-135M-Instruct", "peft_type": "LORA", "task_type": "CAUSAL_LM",
        "r": 4, "lora_alpha": 8, "lora_dropout": 0.0, "bias": "none", "target_modules": ["q_proj", "v_proj"]}))
    tensors, end = {}, 0
    for layer in range(30):
        for name, out in [("q_proj", 576), ("v_proj", 192)]:
            for part, shape in [("lora_A", [4, 576]), ("lora_B", [out, 4])]:
                size = 4 * shape[0] * shape[1]
                tensors[f"base_model.model.model.layers.{layer}.self_attn.{name}.{part}.weight"] = {
                    "dtype": "F32", "shape": shape, "data_offsets": [end, end + size]}
                end += size
    head = json.dumps(tensors).encode()
    (folder / "adapter_model.safetensors").write_bytes(struct.pack("<Q", len(head)) + head + bytes(end))


def bring(home, page):
    """Write a file for each name that the pages use for the reader's own data."""
    (home / "config.json").write_bytes((ROOT / "docs/models/Llama-3.2-1B.json").read_bytes())
    kinds = {"billing": "My invoice {} is wrong", "delivery": "My parcel {} is late", "account": "I cannot log in as {}"}
    texts = [(text.format(100 + 7 * i), kind) for i in range(40) for kind, text in kinds.items()]

    def table(name, columns, rows):
        (home / name).write_text("\n".join([columns, *(",".join(r) for r in rows)]) + "\n")

    table("tickets.csv", "text,label", texts)
    table("sorted.csv", "text,label", texts)
    table("mail.csv", "message,label", texts)
    table("new-mail.csv", "message", [(t,) for t, _ in texts[:20]])
    table("faq.csv", "question,answer", texts)
    table("questions.csv", "question,answer", texts)
    table("orders.csv", "text,customer,item", [(f"Ann{i} wants {i} lamps", f"Ann{i}", "lamps") for i in range(60)])
    table("receipts.csv", "text,company,total", [(f"SHOP {i} TOTAL {i}.00", f"SHOP {i}", f"{i}.00") for i in range(60)])
    customers = [(f"C{i}", ["basic", "pro", "team"][i % 3], ["North", "South", "East", "West"][i % 4], str(i % 60), str(i % 5), "9.5", ["yes", "no"][i % 5 > 0])
                 for i in range(600)]
    table("customers.csv", "customer_id,plan,region,months,tickets,monthly_fee,churned", customers)
    table("new.csv", "customer_id,plan,region,months,tickets,monthly_fee", [c[:6] for c in customers[:9]])
    (home / "new.txt").write_text("My parcel is late\nMy invoice is wrong\n")
    chats = [json.dumps({"messages": [{"role": "user", "content": t}, {"role": "assistant", "content": k}]})
             for t, k in texts]
    for name in ["chats.jsonl", "training.jsonl", "train.jsonl"]:
        (home / name).write_text("\n".join(chats) + "\n")
    (home / "val.jsonl").write_text("\n".join(chats[:12]) + "\n")
    (home / "arc_easy.jsonl").write_text('{"question": "Is ice cold?\\nAnswer:", "choices": ["yes", "no"], "answer": 0}\n' * 4)
    (home / "prompts.jsonl").write_text('{"messages": [{"role": "user", "content": "Where is the sea?"}]}\n')
    text = (ROOT / "examples/tiny/rhymes.txt").read_text()
    for name in ["book.txt", "my_text.txt", "my_other_text.txt", "a.txt", "b.txt", "c.txt", "d.txt"]:
        (home / name).write_text(text * 3)
    (home / "notes").mkdir()
    (home / "notes/hours.txt").write_text("We are open on Saturday from 9 to 13.\n")
    (home / "photo.jpg").write_bytes((ROOT / "docs/race.jpg").read_bytes())
    for name in ("new.png", "new.jpg"):  # As small as the pictures to learn from.
        (home / name).write_bytes(png(224, 224))
    if "my-adapter" in page:
        adapter(home / "my-adapter")
    if "frugl new receipts " in page:
        (home / "receipts").mkdir()
        for i in range(24):
            (home / f"receipts/{i}.png").write_bytes(png(224, 224, 10 * i))  # No picture may be there twice.
        table("receipts/table.csv", "picture,total", [(f"{i}.png", f"{i}.00") for i in range(24)])
    cells = "".join(
        f"<row>{''.join(f'<c t="inlineStr"><is><t>{v}</t></is></c>' for v in row)}</row>"
        for row in [("message", "label"), *texts])
    main = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    office = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    package = "http://schemas.openxmlformats.org/package/2006"
    with zipfile.ZipFile(home / "mail.xlsx", "w") as book:
        book.writestr("[Content_Types].xml", f'<Types xmlns="{package}/content-types"/>')
        book.writestr("xl/workbook.xml", f'<workbook xmlns="{main}" xmlns:r="{office}"><sheets>'
                      '<sheet name="A" sheetId="1" r:id="r1"/></sheets></workbook>')
        book.writestr("xl/_rels/workbook.xml.rels", f'<Relationships xmlns="{package}/relationships">'
                      f'<Relationship Id="r1" Type="{office}/worksheet" Target="worksheets/sheet1.xml"/></Relationships>')
        book.writestr("xl/worksheets/sheet1.xml", f'<worksheet xmlns="{main}"><sheetData>{cells}</sheetData></worksheet>')


# The `frugl` that the commands find. It cuts a training short and starts a server in the
# background, where a reader opens a second terminal.
SHIM = r'''#!/usr/bin/env python3
import os, re, socket, subprocess, sys, time
real, args = os.environ["RUN_DOCS_FRUGL"], sys.argv[1:]
job = " ".join(args)
if args[:1] == ["train"] and not re.search(r"--sealed|--check-step|/nan\.frugl|-h\b", job):
    most = int(os.environ["RUN_DOCS_STEPS"])
    if re.search(r"examples/(tiny|research)/|questions\.frugl|churn\.frugl|machine\.frugl", job) and "--detach" not in args:
        most = most and 2000
    asked = args.index("--steps") + 1 if "--steps" in args else None
    if most and "--warmup" in args:
        most = max(most, int(args[args.index("--warmup") + 1]) + 2)
    if most and asked:
        args[asked] = str(min(most, int(args[asked])))
    elif most == 2000:
        pass
    elif most:
        args += ["--steps", str(most)]
if args[:1] == ["score"] and "--test" in args and os.environ["RUN_DOCS_STEPS"] != "0":
    asked = args.index("--test") + 1
    with open(args[asked]) as rows, open("some-rows.csv", "w") as some:
        some.writelines(rows.readlines()[:40])
    args[asked] = "some-rows.csv"
if args[:1] in (["serve"], ["app"]) and "-h" not in args:
    port = 8090 if args[0] == "app" else 8080
    if "--port" in args:
        port = int(args[args.index("--port") + 1])
    subprocess.run(["sh", "-c", "test ! -f server.pid || kill $(cat server.pid)"], cwd=os.environ["RUN_DOCS_HOME"])
    for _ in range(100):  # The server before may need a moment to end.
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", port)):
                break
        time.sleep(0.1)
    log = open(os.environ["RUN_DOCS_HOME"] + "/server.log", "w+")
    env = dict(os.environ, BROWSER="true")
    run = subprocess.Popen([real, *args], stdout=log, stderr=log, stdin=subprocess.DEVNULL, start_new_session=True, env=env)
    open(os.environ["RUN_DOCS_HOME"] + "/server.pid", "w").write(str(run.pid))
    for _ in range(6000):
        if run.poll() is not None:
            log.seek(0)
            sys.exit(log.read() + f"\nthe server ended with {run.returncode}")
        log.seek(0)
        if re.search(r"http://127\.0\.0\.1:%d" % port, log.read()):
            try:
                socket.create_connection(("127.0.0.1", port), 1).close()
                about = "/proc/self/status"
                if os.path.exists(about) and "TracerPid:\t0\n" not in open(about).read():
                    run.terminate()  # strace ends when the server does.
                sys.exit(0)
            except OSError:
                pass
        time.sleep(0.1)
    sys.exit("the server did not start in ten minutes")
os.execv(real, [real, *args])
'''


class Page:
    def __init__(self, name, args, work):
        self.name, self.args, self.lines = name, args, []
        self.home = work / re.sub(r"\W+", "-", name)
        self.home.mkdir()
        self.work, self.edits, self.missing, self.program = work, [], {}, ""

    def say(self, kind, line, command, more=""):
        first = command.strip().split("\n")[0]
        self.lines.append((kind, more))
        shown = f"\n{more}" if kind == "WRONG" else f"  needs {more}" if kind == "not here" else more
        print(f"{kind:10} {self.name}:{line}  {first[:110]}{shown}", flush=True)

    def shell(self, script, limit=900):
        """Run a script. The next one starts with its variables and functions."""
        state = self.home / ".state"
        whole = (f"test ! -f {state} || . {state}\nexport PATH={self.work}/bin:$PATH\nset -eo pipefail\n{script}\n"
                 f"code=$?; set +e; (export -p; declare -f; echo cd $(printf %q \"$PWD\")) > {state}; exit $code")
        env = {k: v for k, v in os.environ.items() if k not in ("HF_HUB_OFFLINE", "VIRTUAL_ENV")}
        env |= {
            "PATH": f"{self.work}/bin:{self.args.python}:{os.environ['PATH']}",
            "HOME": str(self.home / "home"),
            "OLLAMA_MODELS": os.environ.get("OLLAMA_MODELS", str(pathlib.Path.home() / ".ollama/models")),
            "XDG_CACHE_HOME": str(self.args.cache),
            "CARGO_HOME": os.environ.get("CARGO_HOME", str(pathlib.Path.home() / ".cargo")),
            "RUSTUP_HOME": os.environ.get("RUSTUP_HOME", str(pathlib.Path.home() / ".rustup")),
            "CARGO_INSTALL_ROOT": str(self.home / "home"),
            "CARGO_TARGET_DIR": os.environ.get("CARGO_TARGET_DIR", str(ROOT / "target")),
            "RUN_DOCS_FRUGL": str(self.args.frugl),
            "RUN_DOCS_STEPS": "0" if self.args.full else "3",
            "RUN_DOCS_HOME": str(self.home),
        }
        with tempfile.TemporaryFile("w+") as out:
            run = subprocess.Popen(["bash", "-c", whole], cwd=self.home, env=env, stdout=out, stderr=out,
                                   stdin=subprocess.DEVNULL, start_new_session=True, text=True)
            try:
                code = run.wait(limit)
            except subprocess.TimeoutExpired:
                os.killpg(run.pid, signal.SIGKILL)
                run.wait()
                code = "no end after 15 minutes"
            out.seek(0)
            return code, out.read()

    def run(self):
        tree = subprocess.run(["git", "archive", "HEAD"], cwd=ROOT, stdout=subprocess.PIPE, check=True).stdout
        subprocess.run(["tar", "-x"], cwd=self.home, input=tree, check=True)
        (self.home / "home/.cache").mkdir(parents=True)
        (self.home / "home/.cache/frugl").symlink_to(self.args.cache / "frugl")
        (self.home / "home/.curlrc").write_text("retry = 8\n")  # Hugging Face may ask to wait.
        text = (ROOT / self.name).read_text()
        bring(self.home, text)
        page = blocks(text)
        try:
            for i, block in enumerate(page):
                shown = block.text
                if i + 1 < len(page) and not commands(page[i + 1].text) and not page[i + 1].tag:
                    shown += page[i + 1].text
                self.block(block, shown, page[i + 1:])
        finally:
            pid = self.home / "server.pid"
            if pid.exists():
                try:
                    os.kill(int(pid.read_text()), signal.SIGTERM)
                except ProcessLookupError:
                    pass
        if all(kind != "WRONG" for kind, _ in self.lines):
            shutil.rmtree(self.home)  # A model takes gigabytes. The folder of a page with a wrong line stays.
        return self

    def block(self, block, shown, later):
        name = re.findall(r"[Ss]av(?:e|ed) (?:it |this |that |the program )?(?:as|in|to) `([^`]+)`", block.before)
        if not name:
            name = re.findall(r"`([\w./-]+\.(?:py|mjs|frugl|yaml))`[^`]{0,80}$", block.before)
        if block.tag in ("python", "js", "yaml", "frugl", "rust"):
            for edit in EDITS:
                if block.text.startswith(edit[0]):
                    self.edits.append((block, *edit[1:]))
                    return
            whole = block.tag != "frugl" and block.tag != "rust" or all(
                re.search(rf"^{word} ", block.text, re.M) for word in ("model", "fn", "train"))
            if not whole or (block.tag == "js" and not name):
                self.say("not here", block.line, block.text, "the rest of its program")
                return
            file = name[-1] if name else {"python": "block.py", "frugl": "block.frugl"}[block.tag]
            (self.home / file).parent.mkdir(parents=True, exist_ok=True)
            if block.tag == "python" and "client = " in block.text:
                self.program = block.text
            elif re.search(r"\bclient\.", block.text):
                block.text = self.program + block.text  # It goes on with the program above.
            (self.home / file).write_text(pick(block.text))
            if any(pathlib.Path(file).name in b.text for b in later):
                self.say("ok", block.line, block.text, f"saved as {file} for the next commands")
                return
            if block.tag == "yaml" and not reason(block.text):
                self.say("WRONG", block.line, block.text, "no command on the page reads it")
                return
            command = f"python3 {file}" if block.tag == "python" else f"frugl check {file}"
            if folder := re.search(r"[Ii]n the folder `([\w-]+)`:\s*$", block.before):
                command = f"(cd {folder[1]} && PYTHONPATH=. python3 ../{file})"
            if needs := reason(block.text):
                self.say("not here", block.line, block.text, needs)
                return
            self.check(block, command, shown, block.text)
            return
        if block.tag not in ("", "sh", "bash", "console"):
            self.say("no command", block.line, block.text)
            return
        if self.name in BACK:
            self.shell(f"cd {self.home}")
        if name and block.before.rstrip().endswith(f"`{name[-1]}`:") and not commands(block.text):
            (self.home / name[-1]).write_text(block.text)
            self.say("ok", block.line, block.text, f"  saved as {name[-1]} for the next commands")
            return
        if not commands(block.text):
            self.say("no command", block.line, block.text)
        for command in commands(block.text):
            written, command = command, pick(command)
            needs = reason(command) or next((why for made, why in self.missing.items() if made in command.split()), None)
            if needs:
                self.say("not here", block.line, command, needs)
                if made := re.search(r" (?:-o|--save) (\S+)", command):
                    self.missing[made[1]] = needs
                continue
            for folder, make in EARLIER.items():
                uses = re.search(rf"(?<![\w./-]){re.escape(folder)}(/|\b(?![.\w-]))", command)
                if uses and not re.search(rf"(-o|^cp .*) {re.escape(folder)}$", command) and not (self.home / folder.replace("~", "home")).exists():
                    if folder == "smol" and "{config.json" in command:
                        continue
                    code, said = self.shell(make)
                    if code:
                        self.say("WRONG", block.line, make, said[-1500:])
            self.check(block, command, shown, command, written)

    def edit(self):
        """Put the lines into the programs that are there by now."""
        for edit in self.edits[:]:
            block, name, old, below = edit
            program = self.home / name
            if name.endswith("tune.frugl") and not program.exists():
                program.write_text((self.home / "examples/tiny/tiny.frugl").read_text())
            if program.exists():
                self.edits.remove(edit)
                text, count = re.subn(old, lambda _: block.text + below, program.read_text(), count=1, flags=re.M)
                program.write_text(text)
                self.say("ok" if count else "WRONG", block.line, block.text, f"  put into {name}")

    def check(self, block, command, shown, first, written=None):
        self.edit()
        if block.tag == "python" and "127.0.0.1:8080" in block.text and not (self.home / "server.pid").exists():
            self.shell("frugl serve HuggingFaceTB/SmolLM2-135M-Instruct")  # The model of the page is too large.
        for pattern, before in BEFORE.items():
            if re.search(pattern, command):
                command = f"{before}\n{command}"
        if line := re.search(r"Change its `model` line to `([^`]+)`", block.before):
            program = self.home / re.search(r"[\w./-]+\.frugl", command)[0]
            program.write_text(re.sub(r"(?m)^  model .*$", "  " + line[1], program.read_text(), count=1))
        code, said = self.shell(command)
        # The command right above a shown error has to fail.
        above = re.split(r"^(?:\S+:\d+:\d+: )?error: ", shown, maxsplit=1, flags=re.M)
        fails = len(above) == 2 and written in [None, *commands(above[0])[-1:]]
        if re.match(r"(.*\n)*frugl score", command) and code == 1 and "right" in said:
            code = 0  # A model of 3 steps is worse than a plain method.
        if command.startswith("grep -c") and said == "0\n":
            code = 0
        if bool(code) != fails:
            self.say("WRONG", block.line, first, f"exit {code}\n{said[-1500:]}")
        else:
            self.say("ok", block.line, first)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("pages", nargs="*", help="pages of the repo, all without one")
    parser.add_argument("--frugl", default=ROOT / "target/release/frugl", type=pathlib.Path)
    parser.add_argument("--python", default="", help="the bin folder of a Python that has the packages of the pages")
    parser.add_argument("--cache", default=ROOT / "target/run-docs", type=pathlib.Path, help="where models stay")
    parser.add_argument("--full", action="store_true", help="train as written")
    args = parser.parse_args()
    args.frugl, args.cache = args.frugl.resolve(), args.cache.resolve()
    if not args.frugl.exists():
        sys.exit(f"{args.frugl} is missing. Run `cargo build --release` or name a frugl with --frugl")
    args.cache.mkdir(parents=True, exist_ok=True)
    names = args.pages or ["README.md", *sorted(f"docs/{p.name}" for p in (ROOT / "docs").glob("*.md"))]
    work = pathlib.Path(tempfile.mkdtemp(prefix="run-docs-"))
    (work / "bin").mkdir()
    (work / "bin/frugl").write_text(SHIM)
    # The examples of Homebrew are those of the repo.
    (work / "bin/brew").write_text(f"#!/bin/sh\necho {work}/brew\n")
    for name in ["frugl", "brew"]:
        (work / "bin" / name).chmod(0o755)
    (work / "brew/share/frugl").mkdir(parents=True)
    shutil.copytree(ROOT / "examples", work / "brew/share/frugl/examples")
    print(f"{subprocess.run([args.frugl, '--version'], stdout=subprocess.PIPE, text=True).stdout.strip()}, "
          f"{len(names)} pages in {work}", flush=True)
    counts, reasons = {"ok": 0, "WRONG": 0, "not here": 0, "no command": 0}, {}
    serves = [n for n in names if re.search(r"(?m)^(frugl|trace) (serve|app)", (ROOT / n).read_text())]
    with concurrent.futures.ThreadPoolExecutor(3) as pool, concurrent.futures.ThreadPoolExecutor(1) as servers:
        runs = [(servers if n in serves else pool).submit(Page(n, args, work).run) for n in names]
        for page in concurrent.futures.as_completed(runs):
            for kind, needs in page.result().lines:
                counts[kind] += 1
                if kind == "not here":
                    reasons[needs] = reasons.get(needs, 0) + 1
    print(f"\n{counts['ok']} ran, {counts['WRONG']} wrong, {counts['not here']} cannot run here:")
    for needs, count in sorted(reasons.items(), key=lambda r: -r[1]):
        print(f"{count:4}  {needs}")
    if counts["WRONG"]:
        sys.exit(1)
    shutil.rmtree(work)


if __name__ == "__main__":
    main()
