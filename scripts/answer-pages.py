#!/usr/bin/env python3
"""Writes the web pages of the guides that readers and search engines find.

    python3 scripts/answer-pages.py           # after a change of one of the guides below
    python3 scripts/answer-pages.py --check   # what CI runs

GitHub Pages serves docs/NAME.md as text/markdown: a browser shows its source and a search engine
finds no title in it. So each guide below also gets docs/NAME.html with a title, a description and
the same text. Write in the .md file only. A link to a guide without a web page leads to GitHub.
A new page needs its line in PAGES and its address in docs/sitemap.xml.

The script knows the Markdown that these guides use and stops at what it does not know.
"""
import html, json, pathlib, posixpath, re, sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
SITE = "https://ambujone.github.io/frugl/"
REPO = "https://github.com/ambujone/frugl/"

# The name of the guide and the words that a search engine shows below its title.
PAGES = {
    "run-your-model-in-ollama": "Fine-tune the model that you already run in Ollama with two commands and a table of questions and answers. It learns on your computer. Free and open source.",
    "fine-tune-on-a-mac": "Fine-tune an LLM on a Mac with Apple silicon with two commands and no Python code. See the steps, a real run and which model fits 8, 16, 24, 32 or 64 GB.",
    "own-your-ai": "Train an AI on your own examples without a GPU. From 60 examples a small model sorted 467 of 500 new reviews right. Copy the commands. Free and open source.",
    "train-on-your-spreadsheet": "Fine-tune an LLM on an Excel or CSV file on your own computer. Pick the job, copy two commands or click through it and see the score on rows it never saw.",
    "fine-tune-on-your-chats": "Fine-tune an LLM on your old chats and get an AI that answers like your team on your own computer. See the file format and four commands to copy.",
    "openai-fine-tuning-file": "OpenAI ended self-serve fine-tuning. Use the same JSONL file to train a small model that you own and call it as you call OpenAI. Free and open source.",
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

# The title in a search result, where the heading of the guide has other words than people search for.
TITLES = {
    "guide": "All guides to fine-tune, run and serve your own LLM",
    "quick-start": "Fine-tune your first LLM, step by step",
    "frugl-app": "Fine-tune an LLM in your browser without code",
    "teach-your-data": "Fine-tune an LLM on your own data",
    "see-what-it-learns": "See which tokens your LLM trains on before you fine-tune",
    "did-it-learn": "Test your fine-tuned LLM on questions it never saw",
    "train-on-numbers": "Train a model on a CSV table of numbers",
    "reward": "Train an LLM with a reward (GRPO)",
    "preferences": "Train an LLM on preferences (DPO)",
    "stop-and-go-on": "Resume a training and fix a loss that is NaN",
    "check-the-memory": "How much memory does it take to fine-tune an LLM?",
    "memory-planning": "Plan the GPU memory before you train an LLM",
    "more-than-your-card-holds": "Run and train an LLM larger than your GPU memory",
    "memory-measured": "Memory to train GPT-2 124M, planned and measured",
    "how-the-planner-works": "How to train an LLM in less memory",
    "chat": "Chat with an LLM in your terminal",
    "chat-templates": "Chat templates of Qwen, Llama, Gemma, Mistral and more",
    "serve": "Serve an LLM on your computer with OpenAI's API",
    "serve-in-detail": "LLM server settings, JSON schema rules and memory",
    "connect-your-tools": "Connect Open WebUI, LangChain or LiteLLM to your LLM",
    "export": "Export a fine-tuned LLM to GGUF, Ollama or PyTorch",
    "run-in-4-bits": "Run an LLM in 8 or 4 bits",
    "run-qwen": "Run and fine-tune Qwen3, Qwen 3.5 and Qwen4",
    "use-your-graphics-card": "Train an LLM on your GPU with CUDA, Metal or Vulkan",
    "nvidia-in-detail": "Train an LLM faster on your NVIDIA card",
    "use-your-processor": "Train a small LLM on a CPU",
    "train-in-a-web-page": "Train a model in the browser on your web page",
    "your-ai-on-a-chip": "Run your own AI on a microcontroller in 324 bytes of RAM",
    "add-a-model": "Add a new LLM architecture in about 100 lines",
    "add-a-backend": "Write an AI compiler backend for a new chip",
    "commands": "All frugl commands to train, chat and serve",
}

STYLE = """
  :root { --fg: #f4f4f5; --muted: #a9a9b0; --bg: #0f0f11; --card: #19191d; --line: #2e2e34; --axis: #5c5c64; --link: #8fc1f7;
    --mono: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; color-scheme: dark; }
  *, ::before, ::after { box-sizing: border-box; }
  html { -webkit-text-size-adjust: 100%; text-size-adjust: 100%; scroll-padding-top: 84px; }
  body { margin: 0; background: var(--bg); color: var(--fg); font: 17px/1.6 system-ui, -apple-system, "Segoe UI", Helvetica, Arial, sans-serif; }
  .wrap { max-width: 820px; margin: 0 auto; padding: 0 16px; }
  a { color: var(--link); text-underline-offset: 2px; }
  h1, h2, h3 { font-weight: 800; letter-spacing: -0.03em; line-height: 1.12; text-wrap: balance; }
  h1 { font-size: clamp(32px, 5.4vw, 50px); margin: 24px 0 20px; }
  h2 { font-size: clamp(25px, 3.6vw, 32px); margin: 48px 0 12px; }
  h3 { font-size: 21px; margin: 32px 0 8px; }
  p, ul, ol { margin: 12px 0; }
  li { margin: 6px 0; }
  code { font-family: var(--mono); font-size: 0.9em; background: var(--card); border-radius: 5px; padding: 1px 5px; overflow-wrap: anywhere; }
  pre { margin: 14px 0; padding: 14px 16px; background: #0b0b0d; border: 1px solid var(--line); border-radius: 12px; overflow-x: auto; line-height: 1.5; }
  pre code { background: none; padding: 0; font-size: 13px; overflow-wrap: normal; }
  .table { overflow-x: auto; margin: 16px 0; }
  table { border-collapse: collapse; font-size: 16px; }
  th, td { text-align: left; vertical-align: top; padding: 8px 16px 8px 0; border-bottom: 1px solid var(--line); min-width: 90px; }
  blockquote { margin: 14px 0; padding: 2px 16px; border-left: 3px solid var(--axis); }
  img { max-width: 100%; height: auto; }
  sub { vertical-align: baseline; font-size: 14px; line-height: 1.45; color: var(--muted); }
  :focus-visible { outline: 3px solid #3f8fe8; outline-offset: 2px; }
  header { position: sticky; top: 0; z-index: 1; background: var(--bg); }
  header::after { content: ""; display: block; height: 3px; background: linear-gradient(90deg, #3f8fe8 0 40%, #f47230 40% 80%, #00b894 80%); }
  nav { display: flex; flex-wrap: wrap; align-items: center; gap: 0 clamp(12px, 3vw, 24px); font-size: 16px; }
  nav.wrap { padding-top: 8px; padding-bottom: 8px; }
  nav a { color: var(--fg); text-decoration: none; display: inline-flex; align-items: center; min-height: 44px; }
  nav a:hover { text-decoration: underline; }
  nav .brand { font-size: 24px; font-weight: 800; letter-spacing: -0.02em; gap: 8px; margin-right: auto; }
  .brand svg { width: 34px; height: 34px; }
  @media print { header { position: static; } }
  footer { margin: 64px 0 0; padding: 20px 0 40px; border-top: 1px solid var(--line); font-size: 15px; color: var(--muted); }
"""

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


def inline(name, text):
    """The words of a line with code, links, bold words and the few tags that the guides use."""
    kept = []

    def keep(piece):
        kept.append(piece)
        return f"\0{len(kept) - 1}\0"

    text = re.sub(r"(`+)(.+?)\1", lambda m: keep(f"<code>{html.escape(m[2].strip(), False)}</code>"), text, flags=re.S)
    text = re.sub(r'<img src="([^"]+)"[^>]*>', lambda m: keep(m[0].replace(m[1], media(m[1]), 1)), text)
    text = re.sub(r'<a id="[\w.-]+"></a>|</?sub>', lambda m: keep(m[0]), text)
    if "![" in text or re.search(r"<[a-z/]", text):
        stop(name, f"a tag or a picture in: {text.strip()[:60]}")
    text = html.escape(text, False)
    text = re.sub(r"\]\(([^()\s]+)\)", lambda m: "]" + keep(html.escape(address(name, html.unescape(m[1])))), text)
    text = re.sub(r"\[([^][]+)\]\0(\d+)\0", lambda m: f'<a href="{kept[int(m[2])]}">{m[1]}</a>', text)
    text = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", text, flags=re.S)
    text = re.sub(r"(?<![*\w])\*([^*\s][^*]*)\*(?![*\w])", r"<em>\1</em>", text)
    while "\0" in text:
        text = re.sub(r"\0(\d+)\0", lambda m: kept[int(m[1])], text)
    return text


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
        elif line.startswith("```"):
            end = next((j for j in range(i + 1, len(lines)) if lines[j].startswith("```")), None)
            if end is None:
                stop(name, "a block of code has no end")
            out.append("<pre tabindex=\"0\"><code>" + html.escape("\n".join(lines[i + 1:end]), False) + "</code></pre>")
            i = end + 1
        elif m := re.match(r"(#{1,3}) (.*)", line):
            n = slug(m[2])
            seen[n] = seen.get(n, -1) + 1
            n += f"-{seen[n]}" if seen[n] else ""
            out.append(f'<h{len(m[1])} id="{n}">{inline(name, m[2])}</h{len(m[1])}>')
            i += 1
        elif line.startswith("|"):
            end = next((j for j in range(i, len(lines)) if not lines[j].startswith("|")), len(lines))
            head, body = cells(lines[i]), [cells(l) for l in lines[i + 2:end]]
            if any(len(row) != len(head) for row in body):
                stop(name, f"a row of the table {lines[i][:50]} has another number of cells")
            row = lambda tag, all: "<tr>" + "".join(f"<{tag}>{inline(name, c)}</{tag[:2]}>" for c in all) + "</tr>"
            out.append('<div class="table"><table>\n<thead>' + row("th", head) + "</thead>\n<tbody>\n" + "\n".join(row("td", r) for r in body) + "\n</tbody></table></div>")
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
            # The page is dark for every reader.
            text = "\n".join(lines[i:end + 1]).replace("(prefers-color-scheme: dark)", "all")
            out.append(re.sub(r'\b(src|srcset)="([^"]+)"', lambda m: f'{m[1]}="{media(m[2])}"', text))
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


def page(name):
    text = (ROOT / f"docs/{name}.md").read_text(encoding="utf-8")
    seen = {}
    body = blocks(name, text.split("\n"), seen)
    # A name that a heading has too stands only there.
    body = [re.sub(r'<a id="([^"]+)"></a>', lambda m: "" if m[1] in seen else m[0], b) for b in body]
    heading = html.unescape(re.sub(r"<[^>]+>", "", body[0]))
    title = TITLES.get(name, heading)
    about, url = PAGES[name], f"{SITE}{name}.html"
    if not body[0].startswith("<h1") or sum(b.startswith("<h1") for b in body) != 1:
        stop(name, "it does not start with its one title")
    if len(about) > 160:
        stop(name, f"its description has {len(about)} characters and a search engine shows 160")
    data = {"@context": "https://schema.org", "@type": "TechArticle", "headline": heading, "description": about, "url": url,
            "inLanguage": "en", "author": {"@type": "Person", "name": "Ambuj A.", "url": "https://github.com/ambujone"},
            "about": {"@id": f"{SITE}#app"}, "isAccessibleForFree": True}
    data = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    e = html.escape
    return f"""<!doctype html>
<!-- Written by scripts/answer-pages.py from {name}.md. Change that file and run the script. -->
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{e(title)} | frugl</title>
<link rel="canonical" href="{url}">
<link rel="alternate" type="text/markdown" href="{SITE}{name}.md">
<meta name="description" content="{e(about)}">
<meta property="og:type" content="article">
<meta property="og:site_name" content="frugl">
<meta property="og:url" content="{url}">
<meta property="og:title" content="{e(title)}">
<meta property="og:description" content="{e(about)}">
<meta property="og:image" content="{SITE}og.png">
<meta property="og:image:width" content="1200">
<meta property="og:image:height" content="630">
<meta name="twitter:card" content="summary_large_image">
<meta name="theme-color" content="#0f0f11">
<link rel="icon" href="favicon.svg" type="image/svg+xml">
<script type="application/ld+json">{data}</script>
<style>{STYLE}</style>
</head>
<body>
<header>
<nav class="wrap" aria-label="Page">
  <a class="brand" href="{SITE}">{LOGO}frugl</a>
  <a href="{SITE}#guides">Guides</a>
  <a href="install.html">Install</a>
  <a href="https://github.com/ambujone/frugl">GitHub</a>
</nav>
</header>
<div class="wrap">
<main>
{chr(10).join(body)}
</main>
<footer>
<p><a href="{SITE}">frugl</a> is a free and open source tool and language to build and fine-tune your own LLM on your own computer.</p>
<p><a href="{SITE}#guides">More guides</a> &middot; <a href="guide.html">The whole guide</a> &middot; <a href="https://github.com/ambujone/frugl">Star frugl on GitHub</a></p>
</footer>
</div>
</body>
</html>
"""


def wrong():
    """The links between the pages of docs and the addresses of the sitemap that lead nowhere."""
    docs, all = ROOT / "docs", []
    ids = {f"{name}.html": set(re.findall(r'\bid="([^"]+)"', (docs / f"{name}.html").read_text(encoding="utf-8"))) for name in PAGES}
    for file in [*docs.glob("*.html"), *docs.glob("*/*.html")]:
        for to, part in re.findall(r'<a [^>]*?href="([\w./-]*)(?:#([^"]*))?"', file.read_text(encoding="utf-8")):
            to = (file.parent / to).resolve() if to else file
            page = to.relative_to(docs).as_posix() if to.is_relative_to(docs) else ""
            if not to.exists() or part and part not in ids.get(page, {part}):
                all.append(f"{file.name} links to {page or to}{part and '#' + part}")
    listed = re.findall(f"<loc>{SITE}(.*)</loc>", (docs / "sitemap.xml").read_text(encoding="utf-8"))
    all += [f"sitemap.xml has {to}" for to in listed if not (docs / to).exists() or to.endswith(".md")]
    return all + [f"sitemap.xml does not have {name}.html" for name in PAGES if f"{name}.html" not in listed]


def main():
    old = []
    for name in PAGES:
        file, new = ROOT / f"docs/{name}.html", page(name)
        if not file.exists() or file.read_text(encoding="utf-8") != new:
            old.append(name)
            if sys.argv[1:] != ["--check"]:
                file.write_bytes(new.encode())
    if sys.argv[1:] == ["--check"] and old:
        sys.exit("Run python3 scripts/answer-pages.py. These pages are not as their guides: " + ", ".join(old))
    if bad := wrong():
        sys.exit("These addresses lead nowhere or to no web page:\n" + "\n".join(bad))
    print(f"{len(PAGES)} pages, {len(old)} written" if sys.argv[1:] != ["--check"] else f"all {len(PAGES)} pages are as their guides")


main()
