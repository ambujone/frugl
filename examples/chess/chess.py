#!/usr/bin/env python3
"""A chess AI that you can play, teach from nothing or teach your own games.

  chess.py play                  play the finished AI in your browser
  chess.py learn                 teach a small one from nothing and count its legal moves
  chess.py me games.pgn NAME     teach it your games, then play against yourself

Everything goes to the folder chess-ai. FRUGL names the frugl command (default:
frugl). Your games stay on this computer.
"""
import array, collections, functools, hashlib, http.server, itertools, json, math, os, pathlib, re, shutil, struct, subprocess, sys, urllib.request, webbrowser

HERE, OUT = pathlib.Path(__file__).resolve().parent, pathlib.Path("chess-ai")
FRUGL = os.environ.get("FRUGL", "frugl")
PAGE = "https://ambujone.github.io/frugl-chess/"
FILES = {  # the page, with the sha256 of the weights and of all that runs
    "index.html": None, "model.json": None,
    "app.js": "4f4ef29f7f406ae1aaf86f01bddf819f9f59b7156c69e203303ac264a2237528",
    "worker.js": "9a23bf45ea50b61948553d7ebc342d7bf530b802a3323ca571415dd7b4f04c09",
    "chess.js": "83438c309c87e2fe57ea71f8f2a5c3b15e78ea0e55a0e72dc9ff59a5d0d731a4",
    "vocab.txt": "71b80b1faddd8fc53cad6f066fdb7ba1c4eb1101655e2826e719224b5956ad9d",
    "fwd.wasm": "15f659fb630893d10cced695185c6867e5bbcec512bcce21297b763674cea8cd",
    "model.bin": "bd285c426cf1ab9d2fb274d776d7c32cd165f20b126c117609290b3f8bf51058",
}
SHAPES = {  # the weights in model.bin, in the order of the params in chess.frugl
    "wte": [4096, 384], "attn_norm": [8, 384], "qkv_w": [8, 1152, 384], "attn_w": [8, 384, 384],
    "mlp_norm": [8, 384], "up_w": [8, 2048, 384], "down_w": [8, 384, 1024], "norm_w": [384],
}
MONTH = "https://database.lichess.org/standard/lichess_db_standard_rated_2013-01.pgn.zst"
MONTH_SHA = "aa40b3671fa3cf1072eb182892cd90b0e1e003a4a5943492f64b77e7f3fd1635"
START, RATING, MOVE, WORDS = 0, 1, 32, 4096  # the first word of a game, of the ratings and of the moves
T = 256                                      # LOOK_BACK in chess.frugl
MOST = 2000                                  # it learns from your newest games up to this many
SMALL = dict(WIDTH=128, LAYERS=4, HEADS=4, INNER=384, BATCH=16, STEPS=2000, WARM=100, RATE="2e-3")  # 1.3 million weights
PARTS = 1, 200, 1000, 2000                   # the steps after which `learn` counts legal moves
ASK = """
// The place of the highest score among the moves, before each move of a game.
fn first(m: Chess, words: i32[BATCH, LOOK_BACK]) -> f32[BATCH, LOOK_BACK] {
  let score = forward(m, words)[:, :, 32:WORDS];
  return min(where(score < max(score, axis = 2, keep), 1e6, arange(WORDS - 32)), axis = 2) + 32.0;
}

train ask {
  model     Chess;
  data      train = columns("games.safetensors");
  batch     words: i32[BATCH, LOOK_BACK], next: f32[BATCH, LOOK_BACK];
  loss      mean((first(model, batch.words) - batch.next) ** 2);
  optimizer AdamW(lr = 1.0);
  steps     1;
}
"""


# ---- files ----

def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def get(url, path, sha=None):
    """Downloads a file once and checks what came."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"getting {url}", flush=True)
        part = path.with_name(path.name + ".part")
        with urllib.request.urlopen(url, timeout=60) as r, open(part, "wb") as f:
            shutil.copyfileobj(r, f)
        part.replace(path)
    if sha and sha256(path) != sha:
        sys.exit(f"{path} is not the file that this example knows. Delete it and run the command again")
    return path


def page():
    for name, sha in FILES.items():
        get(PAGE + name, OUT / "page" / name, sha)
    return OUT / "page"


def write(path, columns):
    """A safetensors file: a header and then the numbers of each column. A column is (type, shape, bytes)."""
    head, at = {}, 0
    for name, (kind, shape, data) in columns.items():
        head[name] = {"dtype": kind, "shape": shape, "data_offsets": [at, at + len(data)]}
        at += len(data)
    text = json.dumps(head).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(text)) + text)
        for _, _, data in columns.values():
            f.write(data)
    return path


def read(path):
    data = memoryview(path.read_bytes())
    start = 8 + struct.unpack("<Q", data[:8])[0]
    head = json.loads(bytes(data[8:start]))
    return {name: data[start + at["data_offsets"][0]:start + at["data_offsets"][1]] for name, at in head.items() if name != "__metadata__"}


def weights(model, path):
    """The model.bin of the page as a file that frugl reads. Both hold 16-bit floats."""
    data, at, out = model.read_bytes(), 0, {}
    for name, shape in SHAPES.items():
        size = 2 * math.prod(shape)
        out[name] = ("F16", shape, data[at:at + size])
        at += size
    return write(path, out)


# ---- games ----

COMMENT = re.compile(r"\{[^}]*\}|;[^\n]*|\$\d+|\d+\.+")
RESULTS = {"1-0", "0-1", "1/2-1/2", "*"}


def moves(text):
    text = COMMENT.sub(" ", text)
    while "(" in text and (less := re.sub(r"\([^()]*\)", " ", text)) != text:
        text = less                           # variations, from the inside out
    found = [w.rstrip("+#!?") for w in text.split() if w not in RESULTS]
    return [w.replace("0", "O") if w[0] == "0" else w for w in found if w]


def games(lines):
    """The games of a PGN file as (tags, moves). It needs no rules of chess."""
    tags, text = {}, []
    for line in itertools.chain(lines, ["[End \"\"]"]):
        if m := re.match(r'\s*\[(\w+)\s+"(.*)"\]\s*$', line):
            if text:
                ms = moves("".join(text))
                # A game from another position or with other rules has other moves.
                if len(ms) >= 10 and "FEN" not in tags and tags.get("Variant", "Standard") == "Standard":
                    yield tags, ms
                tags, text = {}, []
            tags[m[1]] = m[2]
        elif line.strip():
            text.append(line)


def numbers(vocab):
    """The number of each move word."""
    return {w: MOVE + i for i, w in enumerate(vocab.read_text().split())}


def rating(tags, side, least):
    text = tags.get(side + "Elo", "")
    return RATING + min(29, max(0, (max(least, int(text) if text.isdigit() else 1500) - 600) // 75))


def words(vocab, tags, ms, least):
    return [START, rating(tags, "White", least), rating(tags, "Black", least), *(vocab.get(w, MOVE) for w in ms)]


def rows(path, played):
    """Writes games after each other in rows of T words. `played` has the words of a game and which of them count."""
    text, counts = [], []
    for ws, cs in played:
        text += ws
        counts += cs
    n = (len(text) - 1) // T
    if not n:
        sys.exit("these games are too short to learn from")
    kept = [i for i in range(n) if any(counts[i * T + 1:i * T + T + 1])]
    cut = lambda kind, xs, shift: b"".join(array.array(kind, xs[i * T + shift:i * T + T + shift]).tobytes() for i in kept)
    write(path, {"words": ("I32", [len(kept), T], cut("i", text, 0)), "next": ("I32", [len(kept), T], cut("i", text, 1)),
                 "counts": ("F32", [len(kept), T], cut("f", counts, 1))})
    return len(kept)


# ---- frugl ----

def program(path, tail=None, start=None, **const):
    """Writes chess.frugl with other constants, with a file to start from or with another train block."""
    text = (HERE / "chess.frugl").read_text()
    for name, value in const.items():
        text, n = re.subn(rf"(?m)^const {name} = [^;]+;", f"const {name} = {value};", text)
        assert n == 1, name
    if start:
        text = text.replace("  model     Chess;", f'  model     Chess from "{start}";')
    if tail:
        text = text[:text.index("// `counts` is 1")] + tail.lstrip()
    path.write_text(text)
    return path


def frugl(*args, quiet=False):
    try:
        r = subprocess.run([FRUGL, *map(str, args)], stdout=subprocess.PIPE if quiet else None, stderr=subprocess.PIPE if quiet else None, text=True)
    except FileNotFoundError:
        sys.exit("frugl is not installed. See https://github.com/ambujone/frugl/blob/main/docs/install.md#install or set FRUGL to its path")
    if r.returncode:
        sys.exit((r.stderr or "") + "frugl stopped")


def choices(ask, load, vocab, played):
    """The AI's first choice before each move of each game. `played` has the words of a game."""
    text, spots = array.array("i"), []
    for ws in played:
        first = len(text) // T
        text.extend((ws + [0] * T)[:T])
        spot = [first * T + k for k in range(2, min(len(ws) - 1, T))]
        for k in range(T, len(ws) - 1):       # later in a long game it sees the last T words
            text.extend(ws[k + 1 - T:k + 1])
            spot.append(len(text) - 1)
        spots.append(spot)
    write(ask.with_name("ask.safetensors"), {"words": ("I32", [len(text) // T, T], text.tobytes())})
    frugl("predict", ask, "--load", load, ask.with_name("ask.safetensors"), "-o", ask.with_name("answers.safetensors"), quiet=True)
    best = read(ask.with_name("answers.safetensors"))["predicted"].cast("f")
    name = list(vocab) + ["?"] * WORDS
    return [[name[int(best[k]) - MOVE] for k in spot] for spot in spots]


# ---- commands ----

def play(folder):
    """Opens the page. Only this computer can reach it."""
    if not pathlib.Path(folder, "model.json").exists():
        sys.exit(f"{folder} has no AI. `chess.py me games.pgn NAME` makes one in chess-ai/me")
    quiet = type("Quiet", (http.server.SimpleHTTPRequestHandler,), {"log_message": lambda *a: None})
    with http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(quiet, directory=folder)) as server:
        url = f"http://127.0.0.1:{server.server_port}/"
        print(f"Play at {url} and press Ctrl-C to stop", flush=True)
        webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print()


def mine(file, name):
    """The games of one player as (tags, 0 for White or 1 for Black, moves), the oldest first."""
    found, count = [], collections.Counter()
    with open(file, encoding="utf-8-sig", errors="replace") as f:
        for tags, ms in games(f):
            names = [tags.get(c, "").casefold() for c in ("White", "Black")]
            count.update(names)
            if name.casefold() in names:
                found.append((tags, names.index(name.casefold()), ms))
    if len(found) < 50:
        most = ", ".join(n for n, _ in count.most_common(3)) or "none"
        sys.exit(f"{file} has {len(found)} games of {name} and it takes at least 50. The names with the most games in it: {most}")
    return sorted(found, key=lambda g: (g[0].get("UTCDate") or g[0].get("Date", ""), g[0].get("UTCTime", "")))


def me(file, name):
    found = mine(file, name)[-MOST:]
    public, out = page(), OUT / "me"
    out.mkdir(exist_ok=True)
    vocab = numbers(public / "vocab.txt")
    say = lambda g: words(vocab, g[0], g[2], 1800)  # the AI has only seen ratings of 1800 and more
    kept = min(100, len(found) // 5)
    old, test = found[:-kept], found[-kept:]
    n = rows(OUT / "games.safetensors", ((say(g), [0, 0, 0] + [int(i % 2 == g[1] and w in vocab) for i, w in enumerate(g[2])]) for g in old))
    print(f"It learns your moves in {len(old):,} games. Your newest {kept} games are kept for the test", flush=True)
    base = weights(public / "model.bin", OUT / "chess.safetensors")
    steps = max(1, round(n * (3 if len(old) >= 300 else 6) / 8))
    frugl("train", program(OUT / "me.frugl", start=base.name, STEPS=steps), "--save", OUT / "me.safetensors", "--sample", 0)

    # The page reads 16-bit floats. The test below reads the same ones.
    learned = read(OUT / "me.safetensors")
    with open(out / "model.bin", "wb") as f:
        for param in SHAPES:
            xs = learned[param].cast("f")
            for i in range(0, len(xs), 1 << 16):
                part = xs[i:i + (1 << 16)]
                f.write(struct.pack(f"<{len(part)}e", *part))
    ask, right = program(OUT / "ask.frugl", ASK), []
    for load in (base, weights(out / "model.bin", OUT / "mine.safetensors")):
        best = choices(ask, load, vocab, map(say, test))
        right.append(sum(b == m for bs, (_, side, ms) in zip(best, test) for b, m in zip(bs[side::2], ms[side::2])))
    total = sum(len(ms[side::2]) for _, side, ms in test)
    result = f"It guesses {right[1]:,} of your {total:,} moves ({right[1] / total:.1%}) in your newest {kept} games, which it did not learn from"
    print(f"\n{result}.\nBefore it learned from you it guessed {right[0]:,} ({right[0] / total:.1%}).")

    # The page takes other weights through its model.json.
    elo = found[-1][0].get(("WhiteElo", "BlackElo")[found[-1][1]], "")
    level = max(1800, int(elo) if elo.isdigit() else 0)
    for part in ("vocab.txt", "fwd.wasm", "worker.js", "chess.js"):
        shutil.copy(public / part, out / part)
    (out / "app.js").write_text((public / "app.js").read_text("utf-8").replace("1900", str(level)), "utf-8")
    title = "Can you beat yourself?"
    html = re.sub("<title>.*?</title>", f"<title>{title}</title>", (public / "index.html").read_text("utf-8"))
    html = re.sub("(?s)<h1>.*?</h1>", f'<h1>{title} This <span id="size">31 MB</span> AI learned from your games.</h1>', html)
    (out / "index.html").write_text(html, "utf-8")
    info = json.loads((public / "model.json").read_text())
    del info["result"]  # those games were played before it learned from you
    info |= {"version": 1, "of": 1, "games": info["games"] + len(old), "ratings": [level, level], "tag": sha256(out / "model.bin")[:12],
             "note": f"It learned from {len(old):,} of your games. {result}."}
    (out / "model.json").write_text(json.dumps(info))
    print(f"Open it again with: python3 {sys.argv[0]} play {out}")
    play(out)


def unpacked(path):
    """The lines of a .zst file."""
    try:
        from compression import zstd  # Python 3.14
    except ImportError:
        if not shutil.which("zstd"):
            sys.exit("install zstd first: `brew install zstd` on a Mac or `sudo apt install zstd` on Linux")
        with subprocess.Popen(["zstd", "-dc", path], stdout=subprocess.PIPE, text=True, encoding="utf-8") as p:
            yield from p.stdout
    else:
        with zstd.open(path, "rt", encoding="utf-8") as f:
            yield from f


def learn():
    if not shutil.which("node"):
        sys.exit("install Node.js first: `brew install node` on a Mac or `sudo apt install nodejs` on Linux. The rules of chess for the count are in JavaScript")
    vocab = numbers(get(PAGE + "vocab.txt", OUT / "page/vocab.txt", FILES["vocab.txt"]))
    rules = get(PAGE + "chess.js", OUT / "page/chess.js", FILES["chess.js"])
    found = list(games(unpacked(get(MONTH, OUT / "2013-01.pgn.zst", MONTH_SHA))))
    old, test = found[:-200], found[-200:]
    say = lambda g: words(vocab, *g, 600)
    n = rows(OUT / "games.safetensors", ((ws, [1] * len(ws)) for ws in map(say, old)))
    print(f"It reads {min(1, SMALL['STEPS'] * SMALL['BATCH'] / n):.0%} of {len(old):,} games. 200 other games are kept for the test", flush=True)
    small, ask, saved = program(OUT / "small.frugl", **SMALL), program(OUT / "ask-small.frugl", ASK, **SMALL), OUT / "small.ck"
    done, report = 0, []
    for until in PARTS:
        frugl("train", small, "--steps", until - done, "--save", saved, "--sample", 0, *(["--load", saved] if done else []))
        done = until
        best = choices(ask, saved, vocab, map(say, test))
        r = subprocess.run(["node", HERE / "legal.mjs", rules], input=json.dumps([[g[1], b] for g, b in zip(test, best)]), stdout=subprocess.PIPE, text=True, check=True)
        legal, total = map(int, r.stdout.split())
        report.append(f"after {done:>5,} {'step: ' if done == 1 else 'steps:'} {legal:>6,} of {total:,} first choices are legal moves ({legal / total:.1%})")
        print("\n" + "\n".join(report) + "\n", flush=True)


def main():
    args = sys.argv[1:]
    if args[:1] == ["play"] and len(args) < 3:
        play(args[1] if args[1:] else page())
    elif args == ["learn"]:
        learn()
    elif args[:1] == ["me"] and len(args) == 3:
        me(*args[1:])
    else:
        sys.exit(__doc__.strip())


if __name__ == "__main__":
    main()
