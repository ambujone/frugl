#!/usr/bin/env python3
"""Writes docs/memory.html as a static Hugging Face Space to build/space-memory.

    python3 scripts/space-memory.py

It publishes nothing. The Space shows the page in an iframe, so each link to another page opens a
new tab: GitHub does not load inside a frame.
"""
import pathlib, re, shutil

ROOT = pathlib.Path(__file__).resolve().parent.parent
DOCS, OUT = ROOT / "docs", ROOT / "build/space-memory"
SITE = "https://ambujone.github.io/frugl/"
FILES = ["favicon.svg", "code.css", "code.js", "teach/names.frugl", "teach/names.wasm", "teach/names-fast.wasm"]
FILES += sorted(str(f.relative_to(DOCS)) for f in (DOCS / "memory").iterdir())

README = f"""---
title: Erase an AI's brain
colorFrom: blue
colorTo: yellow
sdk: static
app_file: index.html
pinned: false
license: mit
short_description: Rub out a real AI until it forgets that Earth is round
---

Rub over the brain of a real AI until it forgets that Earth is round. It learns and answers in your
browser. No login.

The AI is one short [frugl](https://github.com/ambujone/frugl) program: [names.frugl](teach/names.frugl).
This is a copy of [the page of frugl]({SITE}memory.html). `scripts/space-memory.py` in the repo writes it.
"""


def link(m):
    href = m[1]
    if href.startswith("#"):
        return m[0]
    if not href.startswith("https://") and href not in FILES:
        href = SITE + href
    return f'<a href="{href}" target="_blank" rel="noopener">'


shutil.rmtree(OUT, ignore_errors=True)
for f in FILES:
    (OUT / f).parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(DOCS / f, OUT / f)
shutil.copyfile(ROOT / "LICENSE", OUT / "LICENSE")
page = (DOCS / "memory.html").read_text()
(OUT / "index.html").write_text(re.sub(r'<a href="([^"]*)">', link, page))
(OUT / "README.md").write_text(README)
missing = [f for f in re.findall(r'(?:src|href)="([^"#:]+)"', (OUT / "index.html").read_text()) if not (OUT / f).is_file()]
if missing:
    raise SystemExit("The page needs files that are not in the Space: " + ", ".join(missing))
size = sum(f.stat().st_size for f in OUT.rglob("*") if f.is_file())
print(f"{OUT.relative_to(ROOT)}: {len(FILES) + 3} files, {size:,} bytes")
