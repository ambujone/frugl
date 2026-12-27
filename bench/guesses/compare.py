"""Asks two builds of frugl the same questions, one that guesses tokens and one
that does not, and compares every word and the time.

    python3 bench/guesses/compare.py PLAIN GUESSING [--backend metal]

PLAIN and GUESSING are the two `frugl` programs. It asks in turns: --rounds
times the prompts of prompts.json at temperature 0, and then --words other
questions, half of them drawn with a seed, in `frugl serve` and `frugl chat`.
The marks are those of MARKS.md. It fails if a word differs or free text gets
slower. The marks of the claim are only printed. It ends within --minutes."""

import argparse
import collections
import concurrent.futures
import json
import pathlib
import re
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.request

START = time.time()
KINDS = {"edit": "edits", "json": "JSON", "form": "forms", "support": "support", "free": "free text"}
ASKS = ["", "Answer in one paragraph. ", "Be brief. ", "Use plain words. ", "Think of the reader. ", "Say it twice. "]
CHECK = 1.52  # What a pass that checks guesses costs, see MARKS.md.

a = argparse.ArgumentParser()
a.add_argument("plain")
a.add_argument("guessing")
a.add_argument("--model", default="Nanbeige/Nanbeige4.3-3B")  # Created 2026-12-08.
a.add_argument("--backend", default="c")
a.add_argument("--weights", default="q4")
a.add_argument("--rounds", type=int, default=5)
a.add_argument("--few", type=int, default=8)  # Prompts of a kind in a round.
a.add_argument("--words", type=int, default=200)
a.add_argument("--minutes", type=float, default=25)
a = a.parse_args()
END = START + 60 * a.minutes
prompts = json.loads((pathlib.Path(__file__).parent / "prompts.json").read_text())
logs = pathlib.Path(tempfile.mkdtemp())
options = ["--backend", a.backend, "--weights", a.weights, "--context", "1536"]
failed = []


def mark(name, ok, said, claim=False):
    print(f"RESULT {name}: {'ok' if ok else 'MISSED'}: {said}", flush=True)
    if not ok and not claim:
        failed.append(name)


class Server:
    """`frugl serve` of one build."""

    def __init__(self, exe):
        start = time.time()
        self.log = logs / f"{len(list(logs.iterdir()))}.log"
        with open(self.log, "w") as out:
            args = [exe, "serve", a.model, *options, "--port", "0"]
            self.run = subprocess.Popen(args, stdout=out, stderr=subprocess.STDOUT)
        while not (at := re.search(r"http://127\.0\.0\.1:\d+", self.log.read_text())):
            if self.run.poll() is not None or time.time() > END:
                sys.exit(f"{exe} serves nothing:\n{self.log.read_text()[-2000:]}")
            time.sleep(0.2)
        self.at = at[0]
        self.ready = time.time() - start

    def ask(self, messages, schema=None, **more):
        body = {"model": "m", "messages": messages, **more}
        if schema:
            shape = {"name": "r", "schema": schema, "strict": True}
            body["response_format"] = {"type": "json_schema", "json_schema": shape}
        head = {"Content-Type": "application/json"}
        r = urllib.request.Request(f"{self.at}/v1/chat/completions", json.dumps(body).encode(), head)
        start = time.time()
        with urllib.request.urlopen(r, timeout=max(1, END - start)) as got:
            r = json.load(got)
        c, u = r["choices"][0], r["usage"]
        guessed = u.get("completion_tokens_details", {})
        right, wrong = (guessed.get(f"{x}_prediction_tokens", 0) for x in ("accepted", "rejected"))
        n = u["completion_tokens"]
        return (c["message"]["content"], c["finish_reason"]), time.time() - start, n, right, wrong


def user(text):
    return {"role": "user", "content": text}


def speed(plain, guessing):
    """The prompts in turns, each round in the other order."""
    seconds = collections.defaultdict(list)
    count = collections.defaultdict(lambda: [0, 0, 0])
    differ, asked, rounds = 0, 0, 0
    seen = collections.Counter()
    some = [p for p in prompts if (seen.update([p["kind"]]), seen[p["kind"]])[1] <= a.few]
    for turn in range(a.rounds):
        took = collections.Counter()
        for i, p in enumerate(some):
            if time.time() > END - 30:
                break
            pair = [(0, plain), (1, guessing)]
            said = {}
            for k, server in pair[:: -1 if (turn + i) % 2 else 1]:
                r = server.ask([user(p["text"])], p["schema"], temperature=0, max_tokens=200)
                said[k] = r[0]
                took[p["kind"], k] += r[1]
                if k and turn == 0:
                    count[p["kind"]] = [x + y for x, y in zip(count[p["kind"]], r[2:])]
            asked += 1
            differ += said[0] != said[1]
        else:
            rounds += 1
            for kind in KINDS:
                seconds[kind].append(took[kind, 0] / took[kind, 1])
    mark("words of the rounds", differ == 0 and asked, f"{differ} of {asked} replies differ")
    for kind, name in KINDS.items():
        n, right, wrong = count[kind]
        if not n:
            continue
        fewer = n / (n - right)
        # Three guesses go into one pass.
        work = (n - right + (CHECK - 1) * (right + wrong) / 3) / n
        said = f"{n} tokens in {n - right} passes, {fewer:.2f} times fewer, {work:.3f} of the work"
        if kind == "free":
            mark(f"passes, {name}", work <= 1.02, said)
        elif kind in ("edit", "json"):
            mark(f"passes, {name}", fewer >= 1.5, said, claim=True)
        else:
            print(f"passes, {name}: {said}")
    if a.backend == "c":
        return
    for kind, name in KINDS.items():
        times = [round(x, 2) for x in seconds[kind]]
        said = f"{statistics.median(times or [0]):.2f} times as fast in {rounds} rounds {times}"
        if kind in ("edit", "json"):
            mark(f"speed, {name}", rounds == a.rounds and statistics.median(times) >= 2, said, claim=True)
        elif kind == "free":
            mark(f"speed, {name}", rounds == a.rounds and statistics.median(times) >= 0.98, said)
        else:
            print(f"speed, {name}: {said}")


def question(i):
    p = prompts[i % len(prompts)]
    return ASKS[i // len(prompts) % len(ASKS)] + p["text"], p["schema"]


def served(server):
    """Replies to the questions, one in five with a second turn."""
    out = []
    for i in range(a.words):
        text, schema = question(i)
        draw = {"temperature": 0.7 * (i % 2), "seed": i, "max_tokens": 160 if schema else 64}
        if i % 8 == 5:
            draw["top_p"] = 0.9
        r = server.ask([user(text)], schema, **draw)
        out.append(r)
        if i % 5 == 0:
            said = {"role": "assistant", "content": r[0][0]}
            again = user("Say that again, word for word.")
            out.append(server.ask([user(text), said, again], **draw))
    return out


def chatted(exe):
    """The replies of `frugl chat` to the questions."""
    out = ""
    for t in (0, 1):
        lines = []
        for i in range(t, a.words, 2):
            lines += ["/reset", " ".join(question(i)[0].split())]
        args = [exe, "chat", a.model, *options, "--tokens", "64", "--temperature", str(0.7 * t), "--seed", "7"]
        r = subprocess.run(args, input="\n".join(lines) + "\n", text=True, capture_output=True,
                           timeout=max(1, END - time.time()))
        if r.returncode:
            sys.exit(r.stderr[-2000:])
        out += r.stdout
    return out


def words(servers):
    with concurrent.futures.ThreadPoolExecutor(2) as both:
        one, two = both.map(served, servers)
        differ = [i for i, (x, y) in enumerate(zip(one, two)) if x[0] != y[0]]
        right = sum(r[3] for r in two)
        said = f"{len(differ)} of {len(two)} replies differ, {right} of {sum(r[2] for r in two)} tokens guessed"
        mark("words of frugl serve", not differ and right, said)
        for s in servers:
            s.run.terminate()
            s.run.wait()
        one, two = both.map(chatted, (a.plain, a.guessing))
        same = "the same" if one == two else "not the same"
        mark("words of frugl chat", one == two and one, f"{a.words} replies, {len(two)} characters, {same}")


servers = [Server(a.plain), Server(a.guessing)]
plain, guessing = (s.ready for s in servers)
print(f"ready after {plain:.1f} s without guesses and {guessing:.1f} s with them", flush=True)
try:
    if a.rounds:
        speed(*servers)
    if a.words:
        words(servers)
finally:
    for s in servers:
        s.run.kill()
print(f"[{time.time() - START:.0f} s]")
if failed:
    sys.exit(f"missed: {', '.join(failed)}")
