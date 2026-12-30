#!/usr/bin/env python3
"""Writes the web pages of the guides that answer what people search for.

    python3 scripts/answer-pages.py           # after a change of one of the guides below
    python3 scripts/answer-pages.py --check   # what CI runs

GitHub Pages serves docs/NAME.md as text/markdown: a browser shows its source and a search engine
finds no title in it. So each guide below also gets docs/NAME.html with a title, a description and
the same text. Write in the .md file only. A link to a guide without a web page leads to GitHub.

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
}

STYLE = """
  :root { --fg: #f4f4f5; --muted: #a9a9b0; --bg: #0f0f11; --card: #19191d; --line: #2e2e34; --axis: #5c5c64; --link: #8fc1f7;
    --mono: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; color-scheme: dark; }
  *, ::before, ::after { box-sizing: border-box; }
  html { -webkit-text-size-adjust: 100%; text-size-adjust: 100%; }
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
  pre code { background: none; padding: 0; font-size: 14px; overflow-wrap: normal; }
  .table { overflow-x: auto; margin: 16px 0; }
  table { border-collapse: collapse; font-size: 16px; }
  th, td { text-align: left; vertical-align: top; padding: 8px 16px 8px 0; border-bottom: 1px solid var(--line); min-width: 90px; }
  blockquote { margin: 14px 0; padding: 2px 16px; border-left: 3px solid var(--axis); }
  img { max-width: 100%; height: auto; }
  sub { vertical-align: baseline; font-size: 14px; line-height: 1.45; color: var(--muted); }
  :focus-visible { outline: 3px solid #3f8fe8; outline-offset: 2px; }
  nav { display: flex; flex-wrap: wrap; align-items: center; gap: 0 24px; font-size: 16px; padding: 8px 0; }
  nav a { color: var(--fg); text-decoration: none; display: inline-flex; align-items: center; min-height: 44px; }
  nav a:hover { text-decoration: underline; }
  nav .brand { font-size: 24px; font-weight: 800; letter-spacing: -0.02em; margin-right: auto; }
  footer { margin: 64px 0 0; padding: 20px 0 40px; border-top: 1px solid var(--line); font-size: 15px; color: var(--muted); }
"""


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


def inline(name, text):
    """The words of a line with code, links, bold words and the few tags that the guides use."""
    kept = []

    def keep(piece):
        kept.append(piece)
        return f"\0{len(kept) - 1}\0"

    def picture(m):
        src = m[1]
        if ":" not in src:
            file = posixpath.normpath(posixpath.join("docs", src))
            src = file[5:] if file.startswith("docs/") else f"https://raw.githubusercontent.com/ambujone/frugl/main/{file}"
        return keep(m[0].replace(f'src="{m[1]}"', f'src="{src}"'))

    text = re.sub(r"(`+)(.+?)\1", lambda m: keep(f"<code>{html.escape(m[2].strip(), False)}</code>"), text, flags=re.S)
    text = re.sub(r'<img src="([^"]+)"[^>]*>', picture, text)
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
        elif line.startswith((">", "    ", "####", "---", "<details", "<picture")):
            stop(name, f"a line starts with {line[:12]!r}")
        else:
            end = i + 1
            while end < len(lines) and lines[end].strip() and not re.match(r"```|#{1,6} |\|", lines[end]) and not ITEM.match(lines[end]):
                end += 1
            out.append("<p>" + inline(name, "\n".join(lines[i:end])) + "</p>")
            i = end
    return out


def page(name):
    text = (ROOT / f"docs/{name}.md").read_text(encoding="utf-8")
    body = blocks(name, text.split("\n"), {})
    title = html.unescape(re.sub(r"<[^>]+>", "", body[0]))
    about, url = PAGES[name], f"{SITE}{name}.html"
    if not body[0].startswith("<h1") or sum(b.startswith("<h1") for b in body) != 1:
        stop(name, "it does not start with its one title")
    if len(about) > 160:
        stop(name, f"its description has {len(about)} characters and a search engine shows 160")
    data = {"@context": "https://schema.org", "@type": "TechArticle", "headline": title, "description": about, "url": url,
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
<div class="wrap">
<header>
<nav aria-label="Page">
  <a class="brand" href="{SITE}">frugl</a>
  <a href="{SITE}#guides">Guides</a>
  <a href="install.html">Install</a>
  <a href="https://github.com/ambujone/frugl">GitHub</a>
</nav>
</header>
<main>
{chr(10).join(body)}
</main>
<footer>
<p><a href="{SITE}">frugl</a> is a free and open source tool and language to build and fine-tune your own LLM on your own computer.</p>
<p><a href="{SITE}#guides">More guides</a> &middot; <a href="{REPO}blob/main/docs/guide.md">The whole guide</a> &middot; <a href="https://github.com/ambujone/frugl">Star frugl on GitHub</a></p>
</footer>
</div>
</body>
</html>
"""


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
    print(f"{len(PAGES)} pages, {len(old)} written" if sys.argv[1:] != ["--check"] else f"all {len(PAGES)} pages are as their guides")


main()
