#!/usr/bin/env python3
"""Writes the web pages of the guides that readers and search engines find.

    python3 scripts/answer-pages.py           # after a change of one of the guides below
    python3 scripts/answer-pages.py --check   # what CI runs

GitHub Pages serves docs/NAME.md as text/markdown: a browser shows its source and a search engine
finds no title in it. So each guide below also gets docs/NAME.html with a title, a description and
the same text. Write in the .md file only. A link to a guide without a web page leads to GitHub.
A new page needs its line in PAGES, its short name in GROUPS and its address in docs/sitemap.xml.
The look is in docs/guides.css and the search, the copy buttons and the marked heading are in
docs/guides.js. The script also writes docs/guides.json, which the search loads when it opens, and the days
in docs/sitemap.xml. A page has the day of the last commit of its guide, so commit the guide and then run the script.

The script knows the Markdown that these guides use and stops at what it does not know.
"""
import datetime, html, json, pathlib, posixpath, re, subprocess, sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
SITE = "https://ambujone.github.io/frugl/"
REPO = "https://github.com/ambujone/frugl/"

# The name of the guide and the words that a search engine shows below its title.
PAGES = {
    "run-your-model-in-ollama": "Fine-tune the model that you already run in Ollama with two commands and a table of questions and answers. It learns on your computer. Free and open source.",
    "fine-tune-on-a-mac": "Fine-tune an LLM on a Mac with Apple silicon with two commands and no Python code. See the steps, a real run and which model fits 8, 16, 24, 32 or 64 GB.",
    "own-your-ai": "Train an AI on your own examples without a GPU. From 60 examples a small model sorted 467 of 500 new reviews right. Copy the commands. Free and open source.",
    "keep-your-ai-up-to-date": "See if a new version is better, not better or if the test cannot tell yet. Teach it the same examples and ask both the same test.",
    "train-on-your-spreadsheet": "Fine-tune an LLM on an Excel or CSV file on your own computer. Pick the job, copy two commands or click through it and see the score on rows it never saw.",
    "fine-tune-on-your-chats": "Fine-tune an LLM on your old chats and get an AI that answers like your team on your own computer. See the file format and four commands to copy.",
    "openai-fine-tuning-file": "OpenAI ended self-serve fine-tuning. Use the same JSONL file to train a small model that you own and call it as you call OpenAI. Free and open source.",
    "pytorch": "Train a PyTorch model in the memory that you give it. Two new lines and a small GPT takes 1.6 GiB in place of 3.6 with the same losses. Free and open source.",
    "will-it-fit": "One command says if a model fits your GPU for LoRA, full training or chat, before you download it. With a budget for cards of 8, 12, 16 and 24 GB.",
    "sort-into-labels": "Teach a small AI to sort mail, tickets or reviews into your own labels. It learned from 60 reviews and got 467 of 500 new ones right. Runs on your computer.",
    "newest-models": "Run and fine-tune the newest open LLMs on your own computer. The memory, the download and the command for each, with 35 billion parameters on a 16 GB GPU.",
    "use-your-llm-in-your-app": "Call your own LLM from your app as you call OpenAI. Start it with one command and change one address. It runs on your computer and sends no bill for a call.",
    "train-from-scratch": "Train a small language model from scratch on your own text with three commands. Then see a GPT learn Shakespeare in under 2 minutes on one core of a laptop.",
    "install": "Install frugl on a Mac, Linux or Windows with one command. With Homebrew, with pip or as a download, also on a computer without internet.",
    "guide": "Every guide of frugl in one list. Install it, fine-tune an LLM on your own data, see if a model fits your memory, run it and call it from your app.",
    "quick-start": "Fine-tune your first LLM step by step. Teach a small model to talk like a pirate in 48 seconds on a MacBook Air, then train a tiny one from nothing.",
    "frugl-app": "Drop in a spreadsheet, click a column and get a model that fills it in. You fine-tune an LLM without code and everything runs on your computer.",
    "teach-your-data": "Turn a CSV or JSONL file, chats, scanned pages or a handbook into a model that learned from them. With the commands and file formats to copy.",
    "see-what-it-learns": "Check the training mask before you fine-tune. See every word of a chat that TRL, Unsloth, mlx-lm or frugl trains on and every word they skip.",
    "did-it-learn": "Test your fine-tuned LLM on questions that it never saw. One command counts the right answers, compares with the model before training and lists the mistakes.",
    "check-a-training": "Check that a model was trained on the data they say. Train parts of it again on your own computer and compare every bit. Each part matches or is named.",
    "train-on-numbers": "Train a model on columns of numbers that guesses a number or a class. Go from a CSV table to a model on your own computer, with a wine example to copy.",
    "lora": "Fine-tune an LLM with LoRA or QLoRA in less than half of the memory. Copy the commands, save only what trained and come over from Unsloth, TRL or PEFT.",
    "reward": "Train an LLM with GRPO on your own computer. Your model writes replies, your test scores them and the model learns. The example takes minutes on a MacBook Air.",
    "preferences": "Fine-tune an LLM with DPO on pairs of a better and a worse reply. Use the preference files of OpenAI or TRL and start from an example with 100 pairs.",
    "write-your-own-loss": "Write a custom loss function for an LLM in 4 lines and get every gradient worked out for you. Train a tiny GPT with it, then fine-tune an LLM.",
    "stop-and-go-on": "Go on with a training that stopped from the step that it saved last. When the loss turns NaN find the line of your program that broke it.",
    "check-the-memory": "See how much memory it takes to fine-tune an LLM before you download it. One command reads your computer and names the biggest model that it can teach.",
    "memory-planning": "See how much memory a training step takes before it runs and give it a budget. A fine-tune of Qwen3.5-4B on texts of 80 pages fits in 13 GiB of a 16 GB GPU.",
    "more-than-your-card-holds": "Run a model of 18.37 GiB on 13 GiB of a graphics card. Weights, experts and optimizer states wait in the memory of your computer until the card needs them.",
    "memory-measured": "Train GPT-2 124M in 3.13 GiB where PyTorch tuned by hand takes 3.82 GiB. See the plans next to the real runs and the commands to repeat them.",
    "how-the-planner-works": "GPT-2 at batch 16x256 goes from 6.28 GiB down to 1.21 GiB. See how buffers share memory, which values are computed twice and which are stored in fewer bits.",
    "chat": "Download an LLM from Hugging Face with one line and chat with it in your terminal. Ask about a picture or use your own adapter. It all stays on your computer.",
    "chat-templates": "See what the chat templates of Qwen, Llama 3, Gemma, Mistral, Nemotron and Granite do with your system message, with thinking and with tools.",
    "serve": "Serve an LLM on your own computer and call it from your apps as you call OpenAI. With JSON of your schema, tool calls, pictures and long texts.",
    "serve-in-detail": "What a request to your own LLM server can set, which JSON schema rules work, how memory is counted and why the next question on a long prompt starts faster.",
    "connect-your-tools": "Copy the lines that connect Open WebUI, LangChain or LiteLLM to an LLM on your own computer. You get a chat page, an agent or a proxy that asks your model.",
    "export": "Turn your fine-tuned model into a GGUF file for Ollama and llama.cpp or take it to PyTorch. See which models work and how to train a GGUF file further.",
    "run-in-4-bits": "Run Llama 3.2 1B in 1.82 GiB of memory in place of 5.77 with one option. See what 16, 8 and 4 bits change in memory, speed and quality.",
    "use-a-model-from-hugging-face": "Turn a model from Hugging Face or PyTorch into a program of about 110 lines that you can read, run, fine-tune and change. See which models work.",
    "run-qwen": "Run and fine-tune Qwen2.5, Qwen3, Qwen 3.5, Qwen3.8 and Qwen4 on your own computer. Get the command and the memory for each, also for mixtures of experts.",
    "run-gemma-llama-and-more": "Run and fine-tune Llama 3.2, Gemma 3, Gemma 4, Nemotron, Granite, SmolLM3 and OLMo 2 on your own computer. Get the command and the memory for each.",
    "use-your-graphics-card": "Train an LLM on an NVIDIA card after three lines of setup, on the GPU of a Mac or through Vulkan on Linux. A GPT-2 step went from 1,839 ms to 82.5 ms.",
    "nvidia-in-detail": "A LoRA step takes 217 ms in place of 475 with frozen weights in 16 bits. See which option saves memory or time on your NVIDIA card.",
    "use-your-processor": "Train a small GPT without a graphics card. One with 3.2 million params takes 31 ms a step on a MacBook Air. Set the threads and pick the matrix library.",
    "train-on-two-gpus": "Fine-tune an LLM on two NVIDIA GPUs with one option. A model with 30 billion parameters fits on two 16 GB cards and you see the plan of each card first.",
    "train-on-two-computers": "Train one LLM on two computers in the same network with one option on each. A run was 1.78 times as fast with the second one and both end with the same model.",
    "train-here-finish-there": "Stop a training on one computer and go on on another, from Windows to Linux or from x86 to ARM. You get the same model as a run that never stopped.",
    "train-in-a-web-page": "Put a model into your web page that learns from its user in the browser. Nothing leaves the computer. Start from an example of less than 100 lines.",
    "your-ai-on-a-chip": "Train a tiny model on your laptop and get one C file for a Raspberry Pi Pico 2, an ESP32-S3 or another microcontroller. The smallest needs 324 bytes of RAM.",
    "add-a-model": "Did a new LLM come out today? Write its design as one text file of about 100 lines, compare it with the PyTorch code and train it on your computer.",
    "add-a-backend": "Give your coding agent the manual of a chip. 39 kernel tests show what its backend gets wrong and then a tiny GPT trains on the chip in its simulator.",
    "commands": "Find the frugl command for your job and copy its line, from fit, new and train to score, chat, serve and export. See what each one prints.",
}

# The guides in the order of the list at the side, each with its short name there.
GROUPS = {
    "Start here": {
        "install": "Install frugl",
        "quick-start": "Your first fine-tune",
        "own-your-ai": "Build an AI that you own",
        "frugl-app": "Train without code",
        "commands": "All commands",
    },
    "Teach it your data": {
        "train-on-your-spreadsheet": "Excel and CSV files",
        "sort-into-labels": "Sort texts into labels",
        "fine-tune-on-your-chats": "Your chats",
        "run-your-model-in-ollama": "A model in Ollama",
        "openai-fine-tuning-file": "Your OpenAI file",
        "fine-tune-on-a-mac": "On a Mac",
        "teach-your-data": "Files, facts and scans",
        "train-on-numbers": "Tables of numbers",
        "see-what-it-learns": "See what it will learn",
        "did-it-learn": "Test what it learned",
        "check-a-training": "Check a training",
        "keep-your-ai-up-to-date": "Is a newer model better?",
    },
    "Ways to train": {
        "lora": "LoRA and QLoRA",
        "reward": "Rewards (GRPO)",
        "preferences": "Preferences (DPO)",
        "write-your-own-loss": "Your own loss",
        "train-from-scratch": "From scratch",
        "stop-and-go-on": "Resume and fix NaN",
    },
    "Fit your memory": {
        "pytorch": "Your PyTorch model",
        "will-it-fit": "Will it fit your GPU?",
        "check-the-memory": "Memory to fine-tune",
        "memory-planning": "Plan the memory",
        "more-than-your-card-holds": "Larger than your GPU",
        "run-in-4-bits": "8 and 4 bits",
        "memory-measured": "Planned and measured",
        "how-the-planner-works": "How the planner works",
    },
    "Pick a model": {
        "newest-models": "The newest LLMs",
        "run-qwen": "Qwen",
        "run-gemma-llama-and-more": "Gemma, Llama and more",
        "use-a-model-from-hugging-face": "Any model of Hugging Face",
        "add-a-model": "Add a new model",
    },
    "Use your model": {
        "chat": "Chat in the terminal",
        "chat-templates": "Chat templates",
        "use-your-llm-in-your-app": "Call it from your app",
        "serve": "Serve it as an API",
        "serve-in-detail": "Server settings",
        "connect-your-tools": "Open WebUI and LangChain",
        "export": "GGUF, Ollama and PyTorch",
    },
    "Pick where it runs": {
        "use-your-graphics-card": "Your graphics card",
        "nvidia-in-detail": "NVIDIA in detail",
        "use-your-processor": "Your processor",
        "train-on-two-gpus": "Two GPUs",
        "train-on-two-computers": "Two computers",
        "train-here-finish-there": "Move a run",
        "train-in-a-web-page": "In a web page",
        "your-ai-on-a-chip": "On a microcontroller",
        "add-a-backend": "Add a new chip",
    },
}
# Runs before the first paint, so that a page never shows the other look first. guides.js calls it for the button.
LOOK = """function look(is) {
  if (is !== "light" && is !== "dark") return;
  const page = document.documentElement;
  page.dataset.look = page.style.colorScheme = is;
  for (const bar of document.querySelectorAll("[name=theme-color]")) bar.content = is === "light" ? "#ffffff" : "#0f0f11";
}
try { look(localStorage.getItem("guides-look")); } catch {}"""
ORDER = [name for group in GROUPS.values() for name in group]

# The logo as the home page has it.
LOGO = '<svg viewBox="0 0 32 32" aria-hidden="true"><rect x="2.5" y="9" width="7.5" height="14" rx="1.6" fill="#3f8fe8"/><rect x="11" y="9" width="9" height="14" rx="1.6" fill="#f47230"/><rect x="21" y="9" width="4.5" height="14" rx="1.6" fill="#00b894"/><rect x="27.3" y="5" width="2.2" height="22" rx="1.1" fill="#ffffff"/></svg>'


def stop(name, why):
    sys.exit(f"docs/{name}.md: {why}. Teach scripts/answer-pages.py to read it or write it another way.")


def slug(heading):
    """The name that GitHub gives a heading, as crates/frugl-cli/tests/pages.rs has it."""
    text = re.sub(r"\]\([^)]*\)", "", heading).strip()
    return "".join("-" if c == " " else c for c in text if c.isalnum() or c in " -_").lower()


def address(name, to):
    """Where a link of a guide leads from its web page."""
    if ":" in to or to.startswith("#"):
        if to.startswith(SITE) and (m := re.fullmatch(r"([\w-]+)\.md(#.*)?", to[len(SITE):])) and m[1] in PAGES:
            return f"{m[1]}.html{m[2] or ''}"
        return to
    path, _, part = to.partition("#")
    part = part and "#" + part
    file = posixpath.normpath(posixpath.join("docs", path))
    if not (ROOT / file).exists():
        stop(name, f"the link {to} leads nowhere")
    if file.startswith("docs/") and file.endswith(".md") and file[5:-3] in PAGES:
        return file[5:-3] + ".html" + part
    if file.startswith("docs/") and not file.endswith(".md") and (ROOT / file).is_file():
        return file[5:] + part
    return f"{REPO}{'tree' if (ROOT / file).is_dir() else 'blob'}/main/{file}{part}"


def media(src):
    """Where a picture of a guide is for its web page."""
    if ":" in src:
        return src
    file = posixpath.normpath(posixpath.join("docs", src))
    return file[5:] if file.startswith("docs/") else f"https://raw.githubusercontent.com/ambujone/frugl/main/{file}"


def sized(name, tag):
    """A picture or a source of one with its address on the page and its width and height, so that the text does not jump."""
    src = re.search(r'\b(?:src|srcset)="([^"]+)"', tag)[1]
    tag = tag.replace(src, media(src), 1)
    file = ROOT / posixpath.normpath(posixpath.join("docs", src))
    if ":" in src or not file.exists():
        stop(name, f"the picture {src} is not in the repo")
    data = file.read_bytes()
    if data[:4] == b"\x89PNG":
        wide, high = int.from_bytes(data[16:20], "big"), int.from_bytes(data[20:24], "big")
    elif m := re.search(rb'<svg[^>]*?viewBox="[\d.-]+ [\d.-]+ ([\d.]+) ([\d.]+)"', data):
        wide, high = float(m[1]), float(m[2])
    else:
        stop(name, f"the picture {src} does not say its size")
    if not re.search('alt="[^"]', tag) and tag.startswith("<img"):
        stop(name, f"the picture {src} has no words for who cannot see it")
    return re.sub(r' (width|height)="\d+"', "", tag)[:-1] + f' width="{wide:.0f}" height="{high:.0f}">'


def inline(name, text):
    """The words of a line with code, links, bold words and the few tags that the guides use."""
    kept = []

    def keep(piece):
        kept.append(piece)
        return f"\0{len(kept) - 1}\0"

    text = re.sub(r"(`+)(.+?)\1", lambda m: keep(f"<code{' class=long' if len(m[2]) > 28 else ''}>{html.escape(m[2].strip(), False)}</code>"), text, flags=re.S)
    text = re.sub(r'<img src="([^"]+)"[^>]*>', lambda m: keep(sized(name, m[0])), text)
    text = re.sub(r'<a id="[\w.-]+"></a>|</?sub>', lambda m: keep(m[0]), text)
    if "![" in text or re.search(r"<[a-z/!]", text):
        stop(name, f"a tag or a picture in: {text.strip()[:60]}")
    text = html.escape(text, False)
    text = re.sub(r"\]\(([^()\s]+)\)", lambda m: "]" + keep(html.escape(address(name, html.unescape(m[1])))), text)
    text = re.sub(r"\[([^][]+)\]\0(\d+)\0", lambda m: f'<a href="{kept[int(m[2])]}">{m[1]}</a>', text)
    if m := re.search(r"\]\(|\]\[|\]\0\d", text):
        stop(name, f"a link that is not [words](address) in: {text[max(0, m.start() - 40):m.start() + 1]}")
    text = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", text, flags=re.S)
    text = re.sub(r"(?<![*\w])\*([^*\s][^*]*)\*(?![*\w])", r"<em>\1</em>", text)
    while "\0" in text:
        text = re.sub(r"\0(\d+)\0", lambda m: kept[int(m[1])], text)
    return text


# The programs that start a line for a terminal. What else stands in such a block is what they print.
PROGRAMS = set("""./mlp arduino-cli brew cargo cat cc cd cp curl curl.exe echo examples/shakespeare/fetch.sh export for
    frugl frugl/examples/agent/run.sh git hf litellm-env/bin/litellm litellm-env/bin/pip llama-server ls mkdir node ollama
    pip printf python python3 scripts/check-card.sh sed sha256sum shasum sudo tar uv wasm-ld winget wsl""".split())
# What the bar above a block says. Some guides call a program of frugl rust, so that GitHub gives it colours.
KINDS = {"frugl": "Program", "rust": "Program", "js": "JavaScript", "json": "JSON", "yaml": "YAML", "python": "Python", "c": "C", "text": "Text"}
WORDS = r"\b(?:allow|as|async|await|batch|class|const|def|else|false|fn|for|from|freeze|if|import|in|let|loss|model|new|None|null|param|return|state|steps|store|train|true|True|False|update|var|with)\b"
TOKENS = {
    "terminal": r"""(?P<s>"[^"]*"|'[^']*')|(?P<c>(?<=\s)\#.*)|(?P<o>(?<=\s)--?[a-zA-Z][\w-]*)|(?P<k>^!?[\w./-]+)""",
    "hash": rf"""(?P<c>\#.*)|(?P<s>"[^"\n]*"|'[^'\n]*')|(?P<k>{WORDS})|(?P<o>\b\d[\w.]*)""",
    "slash": rf"""(?P<c>//.*|/\*.*?\*/)|(?P<s>"[^"\n]*"|'[^'\n]*'|`[^`]*`)|(?P<k>{WORDS})|(?P<o>\b\d[\w.]*)""",
}


def colour(text, kind):
    """The HTML of some code. A comment, a string, a word of the language and a number or option have a class each."""
    out, at = [], 0
    for m in re.finditer(TOKENS[kind], text, re.S if kind == "slash" and "/*" in text else 0):
        out += [html.escape(text[at:m.start()], False), f'<i class="{m.lastgroup}">{html.escape(m[0], False)}</i>']
        at = m.end()
    return "".join(out) + html.escape(text[at:], False)


def runs(line):
    first = line.split(" ")[0]
    return first in PROGRAMS or line.startswith("!") or bool(re.match(r"[A-Z_]+=", first))


def code(name, kind, lines):
    """A block of code with a bar that says what it is. The button copies the commands and not what they print."""
    if kind in ("", "sh"):
        out, count, i = [], 0, 0
        while i < len(lines):
            line = lines[i].removeprefix("$ ")
            i += 1
            if runs(line):
                # A command goes on after \ and as long as a quote is open.
                while i < len(lines) and (line.endswith(("\\", "&&")) or line.count("'") % 2 or line.count('"') % 2):
                    line += "\n" + lines[i]
                    i += 1
                count += 1
                out.append(f'<b>{colour(line, "terminal")}\n</b>')
            else:
                out.append(html.escape(line, False) + "\n")
        body = "".join(out)
        data = re.match(r'\{"|\w+(,\w+)+$', lines[0])
        label = "Notebook" if lines[0].startswith("!") else "Terminal" if count else "File" if data else "Output"
        button = "Copy command" if count == 1 else f"Copy {count} commands" if count else "Copy" if data else ""
    elif kind in KINDS:
        text = "\n".join(lines)
        body = html.escape(text, False) if kind == "text" else colour(text, "hash" if kind in ("python", "yaml") else "slash")
        label, button = KINDS[kind], "Copy"
    else:
        stop(name, f"a block of code is {kind}")
    button = button and f'<button type="button" class="copy">{button}</button>'
    return (f'<div class="code"><div class="bar"><span>{label}</span>{button}</div>'
            f'<pre tabindex="0" class="{label.lower()}"><code>{body}</code></pre></div>')


def cells(line):
    return [c.strip().replace("\\|", "|") for c in re.split(r"(?<!\\)\|", line.strip().strip("|"))]


ITEM = re.compile(r"([-*]|\d+\.) +")


def blocks(name, lines, seen):
    """The HTML of some lines of Markdown."""
    out, i = [], 0
    while i < len(lines):
        line = lines[i]
        if not line.strip():
            i += 1
        elif re.fullmatch(r'(<a id="[\w.-]+"></a>)+', line):
            out.append(line)
            i += 1
        elif line.startswith("```"):
            end = next((j for j in range(i + 1, len(lines)) if lines[j].startswith("```")), None)
            if end is None:
                stop(name, "a block of code has no end")
            out.append(code(name, line[3:].strip(), lines[i + 1:end]))
            i = end + 1
        elif m := re.match(r"(#{1,3}) (.*)", line):
            n = slug(m[2])
            seen[n] = seen.get(n, -1) + 1
            n += f"-{seen[n]}" if seen[n] else ""
            words = inline(name, m[2])
            link = f' <a class="at" href="#{n}" aria-label="Link to this part"></a>' if len(m[1]) > 1 else ""
            out.append(f'<h{len(m[1])} id="{n}">{words}{link}</h{len(m[1])}>')
            i += 1
        elif line.startswith("|"):
            end = next((j for j in range(i, len(lines)) if not lines[j].startswith("|")), len(lines))
            head, body = cells(lines[i]), [cells(l) for l in lines[i + 2:end]]
            if any(len(row) != len(head) for row in body):
                stop(name, f"a row of the table {lines[i][:50]} has another number of cells")
            row = lambda tag, all: "<tr>" + "".join(f"<{tag}>{inline(name, c)}</{tag[:2]}>" for c in all) + "</tr>"
            out.append('<div class="table" tabindex="0" role="region" aria-label="Table"><table>\n<thead>' + row("th", head) + "</thead>\n<tbody>\n" + "\n".join(row("td", r) for r in body) + "\n</tbody></table></div>")
            i = end
        elif m := ITEM.match(line):
            kind, items = "ol" if m[1][0].isdigit() else "ul", []
            while i < len(lines) and (m := ITEM.match(lines[i])) and (m[1][0].isdigit()) == (kind == "ol"):
                item, wide, i = [lines[i][m.end():]], m.end(), i + 1
                # Lines without a space at the start go on with the words of the item. After an empty line they do not.
                while i < len(lines) and (lines[i].startswith(" ") or not lines[i].strip() or (lines[i - 1].strip() and not ITEM.match(lines[i]))):
                    item.append(lines[i][min(wide, len(lines[i]) - len(lines[i].lstrip())):])
                    i += 1
                inner = blocks(name, item, seen)
                items.append("<li>" + (inner[0][3:-4] if inner[0].startswith("<p>") else inner[0]) + "".join("\n" + b for b in inner[1:]) + "</li>")
            out.append(f"<{kind}>\n" + "\n".join(items) + f"\n</{kind}>")
        elif line.startswith("> "):
            end = next((j for j in range(i, len(lines)) if not lines[j].startswith(">")), len(lines))
            out.append("<blockquote>\n" + "\n".join(blocks(name, [l[1:].removeprefix(" ") for l in lines[i:end]], seen)) + "\n</blockquote>")
            i = end
        elif line == "<picture>":
            end = next((j for j in range(i, len(lines)) if lines[j] == "</picture>"), None)
            if end is None:
                stop(name, "a picture has no end")
            text = re.sub(r"<(?:img|source) [^>]*>", lambda m: sized(name, m[0]), "\n".join(lines[i:end + 1]))
            # The button for the look does not reach a <source>, so guides.css shows one of two pictures.
            if m := re.search(r'<source media="\(prefers-color-scheme: dark\)" srcset="([^"]+)"[^>]*>\n *(<img src=")([^"]+)("[^>]*>)', text):
                text = f'<p>{m[2]}{m[1]}{m[4][:-1]} class="for-dark">{m[2]}{m[3]}{m[4][:-1]} class="for-light"></p>'
            out.append(text)
            i = end + 1
        elif line.startswith((">", "    ", "####", "---", "<details", "<picture")):
            stop(name, f"a line starts with {line[:12]!r}")
        else:
            # A line of a text can start with a number such as 32. and is no list then.
            end = i + 1
            while end < len(lines) and lines[end].strip() and not re.match(r"```|#{1,6} |\|", lines[end]) and not re.match(r"([-*]|1\.) +", lines[end]):
                end += 1
            out.append("<p>" + inline(name, "\n".join(lines[i:end])) + "</p>")
            i = end
    return out


def git(*args):
    return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True, check=True).stdout.split()


def dates(name):
    """The day that a guide came out and the day of its last change, from git or from its page if only that is checked."""
    file, old = f"docs/{name}.md", ROOT / f"docs/{name}.html"
    if sys.argv[1:] == ["--check"]:
        text = old.read_text(encoding="utf-8") if old.exists() else ""
        return [m[1] if (m := re.search(rf'"{key}": "([^"]+)"', text)) else "" for key in ("datePublished", "dateModified")]
    if git("rev-parse", "--is-shallow-repository") == ["true"]:
        sys.exit("The dates of the pages come from git and this clone has no history. Run git fetch --unshallow")
    all = git("log", "--format=%aI", "--", file)
    now = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
    if not all or git("status", "--porcelain", "--", file):
        all.insert(0, now)
    return all[-1], all[0]


def plain(text):
    return html.unescape(re.sub(r"<[^>]+>", "", text)).strip()


def guides(name):
    """The list of all guides in groups. The group of this page is open."""
    out = []
    for group, names in GROUPS.items():
        links = "".join(f'<li><a href="{n}.html"{" aria-current=page" if n == name else ""}>{html.escape(short)}</a></li>' for n, short in names.items())
        out.append(f'<details{" open" if name in names or name == "guide" else ""}><summary>{group}</summary><ul>{links}</ul></details>')
    return "\n".join(out)


def page(name):
    """The web page of a guide and its parts for the search: name of the heading, heading, words."""
    text = (ROOT / f"docs/{name}.md").read_text(encoding="utf-8")
    seen = {}
    body = blocks(name, text.split("\n"), seen)
    # A name that a heading has too stands only there.
    body = [re.sub(r'<a id="([^"]+)"></a>', lambda m: "" if m[1] in seen else m[0], b) for b in body]
    if not body[0].startswith("<h1") or sum(b.startswith("<h1") for b in body) != 1:
        stop(name, "it does not start with its one title")
    heading = plain(body[0])
    about, url = PAGES[name], f"{SITE}{name}.html"
    if len(about) > 160:
        stop(name, f"its description has {len(about)} characters and a search engine shows 160")
    parts, contents = [["", "", ""]], []
    for b in body[1:]:
        if m := re.match(r'<h([23]) id="([^"]+)">(.*?) <a class="at"', b):
            contents.append(f'<li{" class=sub" if m[1] == "3" else ""}><a href="#{m[2]}">{re.sub("</?(a|em|strong)[^>]*>", "", m[3])}</a></li>')
            parts.append([m[2], plain(m[3]), ""])
        else:
            words = re.sub(r'<div class="bar">.*?</div>', "", b)
            parts[-1][2] += " " + re.sub(r"\s+", " ", plain(re.sub(r"</(td|th|li|p)>", " ", words)))
    first, last = dates(name)
    place = [("frugl", SITE), ("Guides", f"{SITE}guide.html")] + ([(heading, url)] if name != "guide" else [])
    data = {"@context": "https://schema.org", "@graph": [
        {"@type": "Article", "headline": heading, "description": about, "url": url, "mainEntityOfPage": url, "image": f"{SITE}og.png",
         "datePublished": first, "dateModified": last, "inLanguage": "en",
         "author": {"@type": "Person", "name": "Ambuj A.", "url": "https://github.com/ambujone"},
         "about": {"@id": f"{SITE}#app"}, "isAccessibleForFree": True},
        {"@type": "BreadcrumbList", "itemListElement": [
            {"@type": "ListItem", "position": i + 1, "name": n, "item": u} for i, (n, u) in enumerate(place)]}]}
    data = json.dumps(data, ensure_ascii=False).replace("<", "\\u003c")
    e = html.escape
    day = last and f"{int(last[8:10])} {datetime.date.fromisoformat(last[:10]):%B %Y}"
    at = ORDER.index(name) if name in ORDER else -1
    names = {n: short for group in GROUPS.values() for n, short in group.items()}
    ends = [("Next guide", ORDER[(at + 1) % len(ORDER)])] + ([("Guide before", ORDER[at - 1])] if at > 0 else [])
    ends = "\n".join(f'<a href="{n}.html"><span>{what}</span><strong>{e(names[n])}</strong></a>' for what, n in ends)
    contents = f"""<nav id="contents" popover aria-labelledby="contents-title">
<p id="contents-title">On this page</p>
<ul>
<li><a href="#text">Top of the page</a></li>
{chr(10).join(contents)}
</ul>
</nav>
""" if contents else ""
    return f"""<!doctype html>
<!-- Written by scripts/answer-pages.py from {name}.md. Change that file and run the script. -->
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{e(heading)} | frugl</title>
<link rel="canonical" href="{url}">
<link rel="alternate" type="text/markdown" href="{SITE}{name}.md">
<meta name="description" content="{e(about)}">
<meta property="og:type" content="article">
<meta property="og:site_name" content="frugl">
<meta property="og:url" content="{url}">
<meta property="og:title" content="{e(heading)}">
<meta property="og:description" content="{e(about)}">
<meta property="og:image" content="{SITE}og.png">
<meta property="og:image:width" content="1200">
<meta property="og:image:height" content="630">
<meta name="twitter:card" content="summary_large_image">
<meta name="color-scheme" content="light dark">
<meta name="theme-color" content="#ffffff" media="(prefers-color-scheme: light)">
<meta name="theme-color" content="#0f0f11" media="(prefers-color-scheme: dark)">
<script>{LOOK}</script>
<link rel="icon" href="favicon.svg" type="image/svg+xml">
<link rel="stylesheet" href="guides.css">
<script src="guides.js" defer></script>
<script type="application/ld+json">{data}</script>
</head>
<body>
<a class="skip" href="#text">Go to the text</a>
<header>
<div class="top">
<a class="brand" href="{SITE}" aria-label="frugl, the front page">{LOGO}<span>frugl</span></a>
<button type="button" popovertarget="guides">Guides</button>
{'<button type="button" popovertarget="contents">On this page</button>' if contents else ""}
<button type="button" id="find" aria-label="Search the guides"><svg viewBox="0 0 20 20" aria-hidden="true"><circle cx="8.5" cy="8.5" r="5.5"/><path d="m13 13 4.5 4.5"/></svg><span>Search the guides</span><kbd>/</kbd></button>
<button type="button" id="look" aria-label="Light look"><svg viewBox="0 0 20 20" aria-hidden="true"><circle cx="10" cy="10" r="7.5"/><path d="M10 2.5a7.5 7.5 0 0 1 0 15z" fill="currentColor"/></svg></button>
<nav aria-label="Site"><a href="guide.html">Guides</a><a href="install.html">Install</a><a href="https://github.com/ambujone/frugl">GitHub</a></nav>
</div>
</header>
<div class="page">
<nav id="guides" popover aria-label="Guides">
<a class="all" href="guide.html"{" aria-current=page" if name == "guide" else ""}>All guides in one list</a>
{guides(name)}
<p class="site"><a href="install.html">Install</a><a href="https://github.com/ambujone/frugl">GitHub</a></p>
</nav>
{contents}<main id="text">
<nav class="crumbs" aria-label="Where you are"><ol>{"".join(f'<li><a href="{u.removeprefix(SITE) or SITE}">{n}</a></li>' for n, u in place[:-1])}</ol></nav>
{body[0]}
{chr(10).join(body[1:])}
<nav class="ends" aria-label="Other guides">
{ends}
</nav>
<footer>
<p>Last change on <time datetime="{last}">{day}</time>. <a href="{name}.md">Read it as plain text</a> or <a href="{REPO}edit/main/docs/{name}.md">correct it on GitHub</a>.</p>
<p><a href="{SITE}">frugl</a> is a free and open source tool and language to build and fine-tune your own LLM on your own computer. <a href="https://github.com/ambujone/frugl">Star frugl on GitHub</a></p>
</footer>
</main>
</div>
</body>
</html>
""", [name, heading, [[a, h, w.strip()] for a, h, w in parts]]


def anchors(file):
    """The names that GitHub gives the headings of a file and those that the file sets itself."""
    text = re.sub(r"^```.*?^```", "", file.read_text(encoding="utf-8"), flags=re.M | re.S)
    heads = [slug(h) for h in re.findall(r"^#{1,6} +(.+)$", text, re.M)]
    return {*re.findall(r'<a id="([^"]+)"', text), *(h + (f"-{n}" if (n := heads[:i].count(h)) else "") for i, h in enumerate(heads))}


def lost(name, new):
    """The addresses of a page that the last commit has and the new page does not. People have links to them."""
    old = subprocess.run(["git", "-C", str(ROOT), "show", f"HEAD:docs/{name}"], capture_output=True, encoding="utf-8").stdout
    return [f'{name} loses #{n}. Put <a id="{n}"></a> on a line above the heading that has its text now' for n in re.findall(r'\bid="([^"]+)"', old) if f'id="{n}"' not in new]


def wrong(pages):
    """What a reader or a search engine would miss: a title, a description, the one h1, or a link or an address that leads nowhere."""
    docs, all, ids, once = ROOT / "docs", [], {}, {}
    for name in PAGES:
        text = pages[f"{name}.html"]
        names = re.findall(r'\bid="([^"]+)"', text)
        ids[f"{name}.html"] = set(names)
        all += [f"{name}.html has the name {n} twice" for n in ids[f"{name}.html"] if names.count(n) > 1]
        for what, how in {"title": r"<title>(.+?) \| frugl</title>", "description": r'<meta name="description" content="(.+?)">', "h1": r"<h1[^>]*>(.+?)</h1>"}.items():
            found = re.findall(how, text)
            if len(found) != 1:
                all.append(f"{name}.html has {len(found)} of {what} and needs one")
            elif (other := once.setdefault((what, found[0]), name)) != name:
                all.append(f"{name}.html has the {what} of {other}.html")
    for file in [*docs.glob("*.html"), *docs.glob("*/*.html")]:
        text = pages.get(file.name) if file.parent == docs else None
        text = text or file.read_text(encoding="utf-8")
        for to, part in re.findall(rf'<a [^>]*?href="{REPO}(?:blob|tree)/main/([^"#?]*)(?:#([^"]*))?"', text):
            if not (ROOT / to).exists() or part and to.endswith(".md") and part not in anchors(ROOT / to):
                all.append(f"{file.name} links to {to}{part and '#' + part}")
        for site, to, part in re.findall(rf'<a [^>]*?href="({SITE})?([\w./-]*)(?:#([^"]*))?"', text):
            to = ((docs if site else file.parent) / to).resolve() if to or site else file
            page = to.relative_to(docs).as_posix() if to.is_relative_to(docs) else ""
            if not to.exists() or part and part not in ids.get(page, {part}):
                all.append(f"{file.name} links to {page or to}{part and '#' + part}")
    listed = re.findall(f"<loc>{SITE}(.*)</loc>", pages["sitemap.xml"])
    all += [f"sitemap.xml has {to}" for to in listed if not (docs / to).exists() or to.endswith(".md")]
    return all + [f"sitemap.xml does not have {name}.html" for name in PAGES if f"{name}.html" not in listed]


def sitemap(days):
    """The addresses of docs/sitemap.xml, each with the day of its last change."""
    text = (ROOT / "docs/sitemap.xml").read_text(encoding="utf-8")

    def entry(m):
        file = m[1] + "index.html" if m[1].endswith("/") or not m[1] else m[1]
        if file in days:
            day = days[file]
        elif sys.argv[1:] == ["--check"]:
            return m[0]
        else:
            day = (git("log", "-1", "--format=%aI", "--", f"docs/{file}") or [""])[0]
        return f"<loc>{SITE}{m[1]}</loc>" + (f"\n    <lastmod>{day}</lastmod>" if day else "")

    return re.sub(rf"<loc>{re.escape(SITE)}(.*?)</loc>(\n    <lastmod>[^<]*</lastmod>)?", entry, text)


def main():
    check, old, index = sys.argv[1:] == ["--check"], [], []
    if sorted(PAGES) != sorted([*ORDER, "guide"]):
        sys.exit("PAGES and GROUPS do not have the same guides: " + ", ".join(set(PAGES) ^ {*ORDER, "guide"}))
    files, days = {}, {}
    for name in [*ORDER, "guide"]:
        files[f"{name}.html"], words = page(name)
        index.append(words)
        days[f"{name}.html"] = re.search('"dateModified": "([^"]*)"', files[f"{name}.html"])[1]
    files["sitemap.xml"] = sitemap(days)
    files["guides.json"] = json.dumps(index, ensure_ascii=False, separators=(",", ":")) + "\n"
    for name, new in files.items():
        file = ROOT / "docs" / name
        if not file.exists() or file.read_text(encoding="utf-8") != new:
            old.append(name)
            if not check:
                file.write_bytes(new.encode())
    bad = wrong(files) + [n for name in PAGES for n in lost(f"{name}.html", files[f"{name}.html"])]
    if bad:
        sys.exit("These pages miss something or a link leads nowhere:\n" + "\n".join(bad))
    if check and old:
        sys.exit("Run python3 scripts/answer-pages.py. These files are not as their guides: " + ", ".join(old))
    print(f"all {len(PAGES)} pages are as their guides" if check else f"{len(PAGES)} pages, {len(old)} files written")


main()
