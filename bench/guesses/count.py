"""Replays the replies of a model that guesses nothing and counts what guesses
would save. Needs the package `tokenizers` and the model's tokenizer.json:

    python3 bench/guesses/count.py TOKENIZER.json
"""
import collections
import itertools
import json
import pathlib
import sys

from tokenizers import Tokenizer

LEAST, MOST = 3, 8  # The tokens that a match has to share.
COSTS = {4: 1.52, 8: 1.73}

HERE = pathlib.Path(__file__).parent
prompts = json.loads((HERE / "prompts.json").read_text())
# A token can end inside a character, so each byte is one character.
replies = [json.loads(line) for line in (HERE / "replies.jsonl").read_text().splitlines()]
for r in replies:
    r["i"], r["kind"] = r["prompt"], prompts[r["prompt"]]["kind"]
    r["toks"] = [t.encode("latin-1") for t in r["tokens"]]
tk = Tokenizer.from_file(sys.argv[1]).compile()


def piece(s):
    if len(s) == 6 and s.startswith("<0x"):
        return bytes([int(s[3:5], 16)])
    return s.replace("\u2581", " ").encode()


def cut(text):
    """The tokens of `text` as bytes."""
    return [piece(tk.id_to_token(i)) for i in tk.encode(text, add_special_tokens=False).ids]


def inside(text):
    """As `cut`, for text that goes on after other text."""
    # A SentencePiece tokenizer puts a space before the first word.
    got = cut("\n" + text)
    while got and got[0] != b"\n":
        got.pop(0)
    return got[1:]


def forced(schema, text):
    """For each byte of the JSON `text`, whether the schema gave no choice."""
    out, at = [], 0

    def take(n, sure):
        nonlocal at
        n = min(n, len(text) - at)
        out.extend([sure] * n)
        at += n

    def value(s):
        nonlocal at
        if at >= len(text):
            return
        if "enum" in s or s.get("type") == "boolean":
            ways = [json.dumps(e).encode() for e in s.get("enum", [True, False])]
            said = b""
            while at < len(text) and said not in ways:
                may = {w[len(said):len(said) + 1] for w in ways if w.startswith(said)}
                said += text[at:at + 1]
                take(1, len(may) == 1)
        elif s["type"] == "object":
            for i, (k, v) in enumerate(s["properties"].items()):
                lead = (b"{" if i == 0 else b", ") + json.dumps(k).encode() + b": "
                # The end of a number is a choice, and so is its comma.
                number = i > 0 and before["type"] in ("number", "integer") if i and "type" in before else False
                take(1, not number)
                take(len(lead) - 1, True)
                value(v)
                before = v
            take(1, before.get("type") not in ("number", "integer"))
        elif s["type"] == "array":
            take(1, True)
            if text[at:at + 1] == b"]":
                return take(1, False)
            take(1, False)
            at -= 1
            out.pop()
            while at < len(text):
                value(s["items"])
                more = text[at:at + 1] == b","
                take(1, False)
                if not more:
                    return
                take(1, True)
        elif s["type"] == "string":
            take(1, True)
            while at < len(text) and text[at] != 34:
                take(2 if text[at] == 92 else 1, False)
            take(1, False)
        else:
            while at < len(text) and text[at] in b"-0123456789.eE":
                take(1, False)

    value(schema)
    out.extend([False] * (len(text) - len(out)))
    return out


def lookup(ctx, room):
    """What followed the last place that ends like `ctx`."""
    n = len(ctx)
    best = (0, 0)
    for at in range(n - 1, LEAST - 1, -1):
        same = 0
        while same < min(MOST, at) and ctx[at - 1 - same] == ctx[n - 1 - same]:
            same += 1
        if same > best[0]:
            best = (same, at)
            if same == MOST:
                break
    return ctx[best[1]:best[1] + room] if best[0] >= LEAST else []


def table(kind):
    seen = collections.defaultdict(collections.Counter)
    for r in replies:
        if r["kind"] != kind:
            t = r["toks"]
            for a, b, c in zip(t, t[1:], t[2:]):
                seen[a, b][c] += 1
    top = {k: v.most_common(1)[0] for k, v in seen.items()}
    return {k: v[0] for k, v in top.items() if v[1] >= 3}


def run(r, mix, K, common):
    """Tokens, passes and cost of a reply with the guessers `mix`."""
    p = prompts[r["i"]]
    toks = r["toks"]
    ctx = cut(p["text"])
    sure = forced(p["schema"], b"".join(toks)) if p["schema"] else []
    done, at, passes, cost, asked, right = 0, 0, 0, 0.0, 0, 0
    by = collections.Counter()
    while done < len(toks):
        guess, who = [], ""
        if "schema" in mix and at < len(sure) and sure[at] and done:
            end = at
            while end < len(sure) and sure[end]:
                end += 1
            guess, who = inside(b"".join(toks)[at:end].decode())[:K - 1], "schema"
        if not guess and "lookup" in mix:
            guess, who = lookup(ctx, K - 1), "lookup"
        if not guess and "table" in mix:
            c = list(ctx[-2:])
            while len(guess) < K - 1 and tuple(c[-2:]) in common:
                c.append(common[tuple(c[-2:])])
                guess, who = c[2:], "table"
        # The first token comes from the prompt's pass.
        if not done:
            guess = []
        n = 0
        while n < len(guess) and done + n < len(toks) and toks[done + n] == guess[n]:
            n += 1
        asked, right = asked + len(guess), right + n
        by[who, "asked"] += len(guess)
        by[who, "right"] += n
        took = toks[done:done + n + 1]
        ctx = ctx + took
        done += len(took)
        at += sum(map(len, took))
        passes += 1
        cost += COSTS[K] if guess else 1.0
    return len(toks), passes, cost, asked, right, by


kinds = ["edit", "form", "support", "json"]
names = ["schema", "lookup", "table"]
for K in COSTS:
    print(f"\nK {K}, a pass with guesses costs {COSTS[K]}")
    print("| Guessers | " + " | ".join(kinds) + " |")
    for n in range(1, 4):
        for mix in itertools.combinations(names, n):
            row = []
            for kind in kinds:
                common = table(kind)
                got = [run(r, mix, K, common) for r in replies if r["kind"] == kind]
                if not got:
                    row.append("-")
                    continue
                t, p, c, a, g = (sum(x[i] for x in got) for i in range(5))
                row.append(f"{t / c:.2f}x, {t / p:.2f} a pass, {g}/{a} right")
            print(f"| {' + '.join(mix)} | " + " | ".join(row) + " |")
