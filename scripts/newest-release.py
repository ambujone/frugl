#!/usr/bin/env python3
"""Checks that a page says so if a command on it needs newer code than the newest release has.

    python3 scripts/newest-release.py           # what CI runs, on Linux
    python3 scripts/newest-release.py FOLDER    # with a release that you unpacked

The guides are written from main and a reader has the newest release. The script downloads that one, asks its
`frugl help` for each option in README.md, docs/*.md and the README of each example and looks for each file of
the repo that a command names. NEWER below has what help and files do not show. A page that needs newer code has
a LINE above the first command that needs it. A page that uses files of the repo names a clone above them.

After a release the script names each LINE that can go. Delete those notes and what NEWER has for them.
"""
import pathlib, platform, re, subprocess, sys, tarfile, tempfile, time, urllib.request

ROOT = pathlib.Path(__file__).resolve().parent.parent
ARCHIVE = "https://github.com/ambujone/frugl/releases/latest/download/frugl-linux-{}.tar.gz"
LINE = re.compile(r"needs the newest code|install\.md#the-newest-code")
HELP = (ROOT / "crates/frugl-cli/src/help.rs").read_text(encoding="utf-8")
CLONE = "git clone --depth 1 https://github.com/ambujone/frugl && cd frugl"

# Commands whose options and files the release has and that still need newer code: the page, words of the command
# and why.
NEWER = [
    ("docs/chat.md", "frugl sample tickets", "the system message of the folder for each prompt"),
    ("docs/did-it-learn.md", "frugl new DATA --last FOLDER", "the line that says Better, Not better or Cannot tell yet"),
    ("docs/export.md", "frugl export FOLDER", "the system message in the chat template"),
    ("docs/fine-tune-on-your-chats.md", "frugl score my-tool-ai", "a score for tool calls"),
    ("docs/keep-your-ai-up-to-date.md", "frugl score mail2 --last mail", "the line that says Better, Not better or Cannot tell yet"),
    ("docs/language.md", "scale(x, add = 3.0)", "named arguments and defaults"),
    ("docs/language.md", "x @ row", "vectors in @"),
    ("docs/language.md", "x[:, cols]", "a tensor index on any axis"),
    ("docs/language.md", "sum(x, 0, 1)", "several axes in sum and mean"),
    ("docs/language.md", "stack(x, y, axis = 0)", "stack"),
    ("docs/language.md", "groups = 16", "groups in conv2d"),
    ("docs/language.md", "max_pool2d(x, 2)", "pools"),
    ("docs/language.md", "x > 0.0 and x < 1.0", "and, or and not on tensors"),
    ("docs/language.md", "state     teacher = model", "state, update, let, log and step in a train block"),
    ("docs/openai-fine-tuning-file.md", "frugl score my-tool-ai", "a score for tool calls"),
    ("docs/pytorch.md", "python train.py", "import frugl"),
    ("docs/teach-your-data.md", "frugl new calls.jsonl", "live call logs"),
    ("docs/train-in-a-web-page.md", "python3 examples/tab/start.py", "weights on the disk of the visitor"),
    ("docs/train-on-your-spreadsheet.md", "Better on the whole test", "the line that says Better, Not better or Cannot tell yet"),
    ("docs/use-your-llm-in-your-app.md", "frugl serve FOLDER", "the system message of the folder for each chat"),
    ("examples/newer-model/README.md", "frugl score papers2 --last papers", "the line that says Better, Not better or Cannot tell yet"),
]


def commands(text):
    """Each command of a page with the number of its line, from the blocks and from `frugl …` in a sentence."""
    block = start = None
    for number, line in enumerate(text.split("\n"), 1):
        line = line.strip()
        if line.startswith("```"):
            block, start = None if block is not None else "", None
        elif block is not None:
            start = start or number
            block += line.removesuffix("\\")
            if not line.endswith("\\"):
                yield start, block.removeprefix("$ ").removeprefix("!")
                block, start = "", None
        else:
            yield from ((number, command) for command in re.findall(r"`(frugl [^`]+)`", line))


def missing(command, frugl, folder, seen):
    """The options and the files of a command that the release does not have."""
    plain = re.sub(r"\"[^\"]*\"|'[^']*'", "", command)  # What stands in quotes is for the model or the shell.
    options = []
    for name, rest in re.findall(r"(?:^|[|&;(] *)(?:\w+=\S* +)*(?:\./)?frugl ([a-z]+)\b([^|&;)]*)", plain):
        if name not in seen:
            help = subprocess.run([frugl, "help", name], capture_output=True, text=True).stdout
            seen[name] = set(re.split(r"[^\w-]+", help)) if f"frugl {name}" in help else None
        if seen[name] is None:  # A command that only main has, or no command but a line that one prints.
            options += [f"frugl {name}"] * (f"  frugl {name}" in HELP)
            continue
        options += [f"{name} {option}" for option in re.findall(r"(?<!\S)--[a-z][\w-]*", rest) if option not in seen[name]]
    files = re.findall(r"(?<![\w./-])(?:bench|crates|docs|examples|proofs|scripts)/[\w./-]+", plain)
    files += re.findall(r"cargo (?:build|run|test) .*", plain)
    return options, [f for f in files if f.startswith("cargo") or (ROOT / f).exists() and not (folder / f).exists()]


def main():
    folder = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else tempfile.mkdtemp())
    if len(sys.argv) < 2:
        kind = {"aarch64": "arm64"}.get(platform.machine(), platform.machine())
        for left in (2, 1, 0):  # GitHub can fail for a moment.
            try:
                with urllib.request.urlopen(ARCHIVE.format(kind), timeout=60) as file, tarfile.open(fileobj=file, mode="r|gz") as all:
                    all.extractall(folder, filter="data")
                break
            except OSError:
                if not left:
                    raise
                time.sleep(10)
        folder /= f"frugl-linux-{kind}"
    frugl, seen, bad, done = folder / "frugl", {}, [], []
    version = subprocess.run([frugl, "--version"], capture_output=True, text=True, check=True).stdout.strip()
    for page in [ROOT / "README.md", *sorted(ROOT.glob("docs/*.md")), *sorted(ROOT.glob("examples/**/README.md"))]:
        name, text = page.relative_to(ROOT).as_posix(), page.read_text(encoding="utf-8")
        lines, needs, cloned = text.split("\n"), [], False
        said = [i for i, line in enumerate(lines, 1) if LINE.search(line)]
        for number, command in commands(text):
            options, files = missing(command, frugl, folder, seen)
            needs += [(number, w) for w in options + [w for p, part, w in NEWER if p == name and part in command]]
            cloned = cloned or "git clone " in "\n".join(lines[:number])
            if files and not cloned:
                cloned = True  # Once for a page is enough.
                bad.append(f"{name}:{number}: {version} comes without {files[0]}. Write above it: {CLONE}")
        if needs and (not said or said[0] > needs[0][0]):
            bad.append(f"{name}:{needs[0][0]}: {version} does not have {needs[0][1]}. Write above it: This [needs the newest code](install.md#the-newest-code).")
        elif said and not needs:
            done += [f"{name}:{i}: {version} has all of this page. This note can go" for i in said]
    print("\n".join(done))
    if bad:
        sys.exit("\n".join(bad))
    print(f"each page says what {version} does not have")


main()
