#!/usr/bin/env python3
"""Writes docs/app.html and docs/app from the page of `frugl app`.

    python3 scripts/app-page.py           # after a change in crates/frugl-cli/src/app/page
    python3 scripts/app-page.py --check   # what CI runs

The web page is the same page with recordings in place of the server: docs/app/playback.js
answers what app.js asks. The lists below hold all that differs, which is mostly the text that
is true only on the user's own computer. Each text must be there exactly once, so a change of
the page that needs a new text here stops this script.
"""
import json, pathlib, sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
PAGE = ROOT / "crates/frugl-cli/src/app/page"
SITE = "https://ambujone.github.io/frugl/"
GITHUB = "https://github.com/ambujone/frugl"
COLAB = "https://colab.research.google.com/github/ambujone/frugl/blob/main/notebooks/support.ipynb"

# The result at the top comes from the recording.
RUN = json.loads((ROOT / "docs/app/requests.json").read_text())
TESTS, BEFORE, AFTER = (RUN["run"]["compare"]["score"][n] for n in ("of", "before", "after"))
TIME = f"{int(RUN['seconds']) // 60} min {round(RUN['seconds'] % 60)} s"

HEAD = f"""<title>Teach an AI model with your own examples | frugl</title>
<link rel="canonical" href="{SITE}app.html">
<meta name="description" content="A small AI model sorted {BEFORE} of {TESTS} new requests right before it was taught and {AFTER} after. Watch a recording of the real run and do it with your own examples.">
<meta property="og:type" content="website">
<meta property="og:site_name" content="frugl">
<meta property="og:url" content="{SITE}app.html">
<meta property="og:title" content="Teach an AI model with your own examples">
<meta property="og:description" content="{BEFORE} of {TESTS} right before and {AFTER} after. Press one button and watch a recording of the real run.">
<meta property="og:image" content="{SITE}app.png">
<meta property="og:image:width" content="1200">
<meta property="og:image:height" content="630">
<meta property="og:image:alt" content="A small AI model sorted {BEFORE} of {TESTS} requests right before it was taught and {AFTER} of {TESTS} after.">
<meta name="twitter:card" content="summary_large_image">
<meta name="theme-color" content="#0f0f11">
<link rel="icon" href="favicon.svg" type="image/svg+xml">
<link rel="stylesheet" href="app/style.css">
<link rel="stylesheet" href="app/site.css">
<script src="app/playback.js" defer></script>
<script src="app/app.js" defer></script>
<script src="hub.js" defer></script>
<script src="app/fit.js" defer></script>
<script src="app/check.js" defer></script>
"""

TOP = f"""<p class="lede">You show a small AI how you answer and it learns to do it your way. Then it runs on your computer and no bill comes for a call. This one learned to sort requests to a home assistant.</p>
  <div class="proof">
    <p><b>{BEFORE} of {TESTS}</b><span>right before</span></p>
    <p><b>{AFTER} of {TESTS}</b><span>right after</span></p>
  </div>
  <p class="actions"><button class="button primary" type="button" id="watch" disabled>Watch it train</button></p>
  <p class="how">You see a recording of a real run on {RUN["machine"]}. The download and the training took {TIME}.</p>"""

# The list of models to check. scripts/app-fits.mjs writes their answers.
MODELS = [
    ("Qwen3.5 4B", "Qwen/Qwen3.5-4B"),
    ("Qwen3.5 2B", "Qwen/Qwen3.5-2B"),
    ("Qwen3.5 0.8B", "Qwen/Qwen3.5-0.8B"),
    ("Qwen3 8B", "Qwen/Qwen3-8B"),
    ("Qwen3 4B", "Qwen/Qwen3-4B"),
    ("Qwen3 1.7B", "Qwen/Qwen3-1.7B"),
    ("Qwen3 0.6B", "Qwen/Qwen3-0.6B"),
    ("Gemma 3 4B", "google/gemma-3-4b-it"),
    ("Gemma 3 1B", "google/gemma-3-1b-it"),
    ("Llama 3.2 3B", "meta-llama/Llama-3.2-3B-Instruct"),
    ("Llama 3.2 1B", "meta-llama/Llama-3.2-1B-Instruct"),
    ("SmolLM2 1.7B", "HuggingFaceTB/SmolLM2-1.7B-Instruct"),
    ("SmolLM2 360M", "HuggingFaceTB/SmolLM2-360M-Instruct"),
    ("SmolLM2 135M", "HuggingFaceTB/SmolLM2-135M-Instruct"),
]
OPTIONS = "".join(f'\n        <option value="{id}">{name}</option>' for name, id in MODELS)

CHECK = f"""  </fieldset>
  <form class="check" id="check">
    <h3>Will your model train on your computer?</h3>
    <p class="muted">Pick a model and the memory of your computer. The answer comes from the planner of frugl. The model is not downloaded.</p>
    <p class="ask-model">
      <label>Model<select id="check-model" autocomplete="off">
        <option value="">Choose a model</option>{OPTIONS}
        <option value="other">Another model from Hugging Face</option>
      </select></label>
      <label>Memory<select id="check-memory" autocomplete="off"><option value="8">8 GB</option><option value="16" selected>16 GB</option><option value="24">24 GB</option><option value="32">32 GB</option><option value="64">64 GB</option></select></label>
    </p>
    <p class="ask-model" id="check-other" hidden>
      <label>Name on Hugging Face<input id="check-id" type="text" placeholder="Qwen/Qwen3-0.6B" required autocapitalize="off" autocomplete="off" autocorrect="off" spellcheck="false"></label>
      <button class="button" type="submit">Check</button>
    </p>
    <div role="status">
      <p id="check-title"></p>
      <p class="muted" id="check-more"></p>
    </div>
    <p class="muted">You can search for any of these models in frugl app. Some need a license that you accept on Hugging Face first.</p>
  </form>
"""

TAPE = """    <p class="tape"><b>Recording</b> <span id="tape"></span></p>
"""

NEXT = f"""      <p class="actions"><a class="button primary" href="#yours">Do this with your own examples</a></p>
      <p class="star"><a href="{GITHUB}">Star frugl on GitHub</a></p>
"""


def command(id, text):
    """Lines for a terminal with the copy button of the page."""
    return (f'<div class="command"><pre id="{id}">{text}</pre>'
            f'<button class="button" type="button" data-copy="{id}" aria-label="Copy the lines">Copy</button></div>')


OWN = f"""<section class="card" id="yours" aria-labelledby="yours-title">
  <h2 id="yours-title" tabindex="-1">Do this with your own examples</h2>
  <p class="sub">You can train on your own file in two ways. This web page plays recordings.</p>
  <h3>With nothing to install</h3>
  <p>This free notebook on Google Colab teaches a small model to answer support chats and has a place for your own. You need a Google account and your chats go to Google's computer.</p>
  <p class="actions"><a class="button primary" href="{COLAB}">Open it on Colab</a></p>
  <h3>On your own computer</h3>
  <p><b>frugl app</b> opens a page like this one and trains for real. Your file stays on your computer. On an M4 MacBook Air 100 steps with the model above and 207 of the pirate chats took 48 seconds.</p>
  <ol>
    <li><b>Get a C compiler for faster training.</b> Open a terminal and paste the line for your computer.
      <p>On a Mac with Apple silicon:</p>
      {command("mac", "xcode-select --install")}
      <p>On Ubuntu or Debian:</p>
      {command("linux", "sudo apt update &amp;&amp; sudo apt install build-essential libopenblas-dev")}</li>
    <li><b>Get frugl and start it.</b> This needs <a href="https://brew.sh">Homebrew</a>.
      {command("frugl", "brew install ambujone/tap/frugl" + chr(10) + "frugl app")}</li>
  </ol>
  <p class="muted">No Homebrew or on Windows? <a href="{SITE}#install">Download frugl</a>.</p>
  <p class="muted">Do you only want to play? <a href="teach.html">Teach a tiny AI in your browser</a>. There your own computer does the work.</p>
</section>

<footer>
  <p>Made by Ambuj A. with <a href="{SITE}">frugl</a>, an open-source language and compiler for training AI models. &middot; MIT license</p>
  <p>On your computer frugl app keeps its runs in <b id="dir"></b> and never deletes your files.</p>
  <p hidden><span id="running"></span><button type="button" id="quit"></button></p>
</footer>"""

INDEX = [
    ("""<meta name="token" content="{{token}}">
<meta name="user" content="{{user}}">
<title>frugl app</title>
<link rel="icon" href="data:,">
<link rel="stylesheet" href="style.css">
<script src="app.js" defer></script>
""", HEAD),
    ('<p class="brand">', f'<nav aria-label="Page">\n  <a class="brand" href="{SITE}">'),
    ("</svg>frugl</p>", f"""</svg>frugl</a>
  <a class="wide" href="teach.html">Teach a tiny AI here</a>
  <a class="wide" href="business.html">For teams</a>
  <a class="wide" href="{GITHUB}">Star on GitHub</a>
  <a href="#yours">Build your own AI</a>
  </nav>"""),
    ("<h1>Teach an AI to fill in your spreadsheet</h1>", "<h1>From 0 right to 26 of 31 in 8 minutes</h1>"),
    ('<p class="lede">It all happens on this computer. Your spreadsheet is not uploaded and you need no account.</p>', TOP),
    ("Your spreadsheet</h2>", "The examples</h2>"),
    ('<label class="button primary">Choose a spreadsheet<input class="hide" type="file" id="file" accept=".csv,.tsv,.xlsx,.txt,.jsonl,.json"></label>',
     '<button class="button" type="button" id="file">Choose a spreadsheet</button>'),
    ("Or drop the file here.", "Your own file works on your own computer or on Colab."),
    ("No spreadsheet at hand? Try one of ours:", "This page has a recording with each of ours:"),
    (">Teach the AI</button>", ">Watch it train</button>"),
    # The list of models is open here, as its check is for the visitor's own computer.
    ('<details id="pick">\n    <summary>Start from another AI</summary>', '<div id="pick">\n    <h3>The model</h3>'),
    ('    </details>\n  </div>\n  <div id="run"', '    </div>\n  </div>\n  <div id="run"'),
    ("Each of these can already read and write. Your rows teach it your column. A larger one makes fewer mistakes and takes longer. Are your rows not in English? Then take one whose name starts with Qwen.",
     "It can already read and write. The examples teach it how to answer. The recordings on this page are of this model. The list below checks others."),
    # The search needs the server of frugl app. It stays for app.js, which fills it.
    ('  </fieldset>\n  <form class="find"', CHECK + '  <div hidden>\n  <form class="find"'),
    ('Models you found</legend>\n  </fieldset>\n', 'Models you found</legend>\n  </fieldset>\n  </div>\n'),
    ('    <div class="progress"', TAPE + '    <div class="progress"'),
    ('id="all"></button></p>\n      </div>\n', 'id="all"></button></p>\n      </div>\n' + NEXT),
    # The form stays for app.js, which fills it.
    ('  <h3 id="talk-title">Talk to it here</h3>\n', "  <p>On your own computer you type a new row here or give it a whole spreadsheet to fill in. You can also save the model to a folder and use it in Ollama. This web page only plays recordings.</p>\n  <div hidden>\n"),
    ('  <p class="muted" id="remembers">frugl remembers this AI. Open frugl again and it is here.</p>\n', "  </div>\n"),
    ("<span>time left</span>", "<span>real time left</span>"),
    # app.js fills this too.
    ('  <details id="keep-it">\n', '  <details id="keep-it" hidden>\n'),
    ("Your examples, what the AI learned and all that frugl printed are in this folder:",
     "On your own computer your examples, what the model learned and all that frugl printed are in a folder like this one:"),
    ("How far its answers are from yours", "How far its answers are from the examples"),
    (">Teach it again or teach another one</button>", ">Play it again</button>"),
    ("""<footer>
  <p id="running"></p>
  <p class="actions"><button class="button" type="button" id="quit">Stop frugl</button></p>
  <p>Your AI stays on this computer when frugl stops.</p>
  <p>All it makes is in the folder <b id="dir"></b>. frugl never deletes your files. <a href="licenses.txt" target="_blank">Licenses</a></p>
</footer>""", OWN),
]

SCRIPT = [
    ('const token = document.querySelector("meta[name=token]").content;\n', ""),
    ("Asks the server. The token shows that the request comes from this page.",
     "Asks playback.js, which answers in place of the server of frugl app."),
    ('fetch(path, { ...options, headers: { "X-Frugl-Token": token } })', "playback(path, options.body)"),
    # Nobody fills in a table here.
    ('"X-Frugl-Token": token', ""),
    ("frugl has stopped. Open it again the way you opened it before. Then this page goes on by itself.", "The recording did not load. Check your connection and load this page again."),
    ('if (type === "drop") giveFile(e.dataTransfer.files[0]);', 'if (type === "drop") $("file").click();'),
    ('"Choose a spreadsheet or try one of ours first."', '"Choose one of the examples first."'),
    ('"An AI that can already read, " + m.name + ", learns your column from " + count(e.train, "row", "rows") + ". "',
     '"An AI that can already read, " + m.name + ", learns from " + count(e.train, "example", "examples") + ". "'),
    ("""m.downloaded ? "It is on this computer already."
      : "First frugl gets it from the internet, once. " + download(m.bytes)""",
     '"You see a recording of it. Nothing is downloaded to your computer."'),
    (' plan += " How long the learning takes shows after its first steps.";', ""),
    ("It stays on this computer, so this happens once.", "Nothing is downloaded to your computer."),
    ("""["It learns from your rows", "You can do something else meanwhile. " + (now.clicked ? "If you close this page open frugl again to come back. " : "")
        + "If the computer goes to sleep the learning goes on when it wakes up."]""",
     '["It learns from the examples", "Nothing is trained on your computer."]'),
    ("Stopped. This time it kept nothing.", "Stopped."),
    ("Your spreadsheet is still here.", "You can play the recording again."),
    ('r.phase === "done" ? "Teach it again or teach another one" : "Try again"', '"Play it again"'),
    ("""  if (now.run.phase !== "train" || !now.run.step || now.run.waits) return stop(false);
  asking = true;
  show();
  $("keep").focus();
""", "  stop(false);\n"),
    ("This says how far its answers are from yours.", "This says how far its answers are from the examples."),
    ("Right means the same answer as yours.", "Right means the same answer as in the examples."),
    ('"Your answer"', '"In the examples"'),
    # The recording plays faster than the run was, so the page looks more often.
    ("if (!now.models.some((m) => m.checking) && !running() && !saving()) wait = 4000;", "wait = running() ? 150 : 500;"),
]


def changed(name, changes):
    text = (PAGE / name).read_text()
    for old, new in changes:
        if text.count(old) != 1:
            sys.exit(f"{PAGE / name} has this text {text.count(old)} times and not once:\n{old}\n"
                     "Change it in scripts/app-page.py too.")
        text = text.replace(old, new)
    return text


def main():
    files = {
        "app.html": changed("index.html", INDEX),
        "app/app.js": changed("app.js", SCRIPT),
        "app/style.css": changed("style.css", []),
    }
    for name, text in files.items():
        path = ROOT / "docs" / name
        if "--check" not in sys.argv:
            path.write_text(text)
        elif path.read_text() != text:
            sys.exit(f"docs/{name} is old. Run python3 scripts/app-page.py")


if __name__ == "__main__":
    main()
