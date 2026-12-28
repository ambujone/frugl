#!/usr/bin/env python3
"""Rows for one job: a sentence about a video game -> the house command of a dialogue system.

Data: ViGGO (Juraska, Bowden, Walker 2019), CC BY-SA 4.0, from huggingface.co/datasets/GEM/viggo.
The set was made for the other direction (command -> sentence); we turn it round.

    python3 prepare.py [OUT_DIR [RAW_DIR]]      # needs only the standard library

RAW_DIR may hold train.csv, validation.csv and test.csv from an earlier download.

Writes train.jsonl, val.jsonl (40), test.jsonl (120) and test_shots.jsonl (the same 120 test rows
with the 8 most similar training rows in the prompt, to give an untrained model its best chance).
"""
import csv, hashlib, io, json, os, random, re, sys, time, urllib.error, urllib.request

REV = "c851cd5ff2ee92f0137fcf24014e37427a2d30b7"
URL = "https://huggingface.co/datasets/GEM/viggo/resolve/" + REV + "/%s.csv"
SHA = {
    "train": "39d4bf7ef5b7b78c1c137d05d461e779884ad08cf53e0ee6cf63c3653c5f8aae",
    "validation": "c4d4b3b5075d84c1645cccd678e665e0d2a40226e3e9a383270a5c666006adbc",
    "test": "020f24199655b4c6f9246123263d2c6d3ea01189046150153dcc6cf8b914037a",
}
SEED, N_TRAIN, N_VAL, N_TEST, SHOTS = 20261228, 2400, 40, 120, 8

INSTRUCTION = (
    "Turn the sentence into one command: function(attribute[value], attribute[value, value]).\n"
    "Functions: inform, give_opinion, verify_attribute, request, recommend, request_explanation, "
    "confirm, suggest, request_attribute.\n"
    "Attributes, always in this order: name, release_year, exp_release_date, developer, esrb, rating, genres, "
    "player_perspective, has_multiplayer, platforms, available_on_steam, has_linux_release, "
    "has_mac_release, specifier.\n"
    "Answer with the command only.\n"
)
ORDER = re.findall(r"\w+", INSTRUCTION.split("order: ")[1].split(".")[0])


def download(url):
    for wait in (15, 30, 60, 120, 240, 0):
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                return r.read()
        except urllib.error.URLError as e:  # Hugging Face answers 429 when asked too often
            code = getattr(e, "code", None)
            if not wait or (code is not None and code != 429 and code < 500):
                raise
            print("download failed (%s), next try in %d s" % (e, wait), flush=True)
            time.sleep(wait)


def fetch(split, raw):
    if raw:
        with open(os.path.join(raw, split + ".csv"), "rb") as f:
            data = f.read()
    else:
        data = download(URL % split)
    if hashlib.sha256(data).hexdigest() != SHA[split]:
        raise SystemExit("%s.csv is not the file this job was made from" % split)
    text = data.decode("utf-8-sig")
    return [(" ".join(x["ref"].split()), " ".join(x["mr"].split())) for x in csv.DictReader(io.StringIO(text))]


def words(s):
    return frozenset(re.findall(r"\w+", s.lower()))


def near(a, b):
    return len(a & b) >= 0.8 * len(a | b)


def check_order(rows):
    """Every command must follow the attribute order that the instruction promises."""
    bad = 0
    for _, mr in rows:
        at = [ORDER.index(k) for k in re.findall(r"(\w+)\[", mr[mr.index("("):])]
        bad += at != sorted(at)
    return bad


def one_per_command(rows, rng, taken):
    """One sentence for each command, none whose command is in `taken`."""
    rows = rows[:]
    rng.shuffle(rows)
    out, seen = [], set(taken)
    for s, mr in rows:
        if mr not in seen:
            seen.add(mr)
            out.append((s, mr))
    return out


def chat(sentence, answer, shots=()):
    ex = "".join("Sentence: %s\nCommand: %s\n" % x for x in shots)
    content = INSTRUCTION + ex + "Sentence: " + sentence + ("\nCommand:" if shots else "")
    return [{"role": "user", "content": content}, {"role": "assistant", "content": answer}]


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "."
    os.makedirs(out, exist_ok=True)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from score import Nearest

    rng = random.Random(SEED)
    raw = {s: fetch(s, sys.argv[2] if len(sys.argv) > 2 else None) for s in ("train", "validation", "test")}
    print("rows that break the promised order:", sum(check_order(r) for r in raw.values()))

    test = one_per_command(raw["test"], rng, ())[:N_TEST]
    held = {mr for _, mr in test}
    val = one_per_command(raw["validation"], rng, held)[:N_VAL]
    held |= {mr for _, mr in val}
    sealed = [words(s) for s, _ in test + val]

    pool = [r for r in raw["train"] if r[1] not in held and not any(near(words(r[0]), t) for t in sealed)]
    print("training rows dropped (same command or near copy of a held-back row):", len(raw["train"]) - len(pool))
    # Each command once first, second sentences for the same command after that.
    first = one_per_command(pool, rng, ())
    used = set(first)
    rest = [r for r in dict.fromkeys(pool) if r not in used]
    rng.shuffle(rest)
    train = (first + rest)[:N_TRAIN]
    print("different commands in train:", len(first), "of", len(train), "rows")

    finder = Nearest([s for s, _ in train])
    files = {
        "train.jsonl": [{"messages": chat(*r)} for r in train],
        "val.jsonl": [{"id": "val-%d" % i, "messages": chat(*r)} for i, r in enumerate(val)],
        "test.jsonl": [{"id": "test-%d" % i, "messages": chat(*r)} for i, r in enumerate(test)],
        "test_shots.jsonl": [
            {"id": "test-%d" % i, "messages": chat(s, mr, [train[j] for j in finder.top(s, SHOTS)[::-1]])}
            for i, (s, mr) in enumerate(test)
        ],
    }
    for name, rows in files.items():
        data = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode()
        with open(os.path.join(out, name), "wb") as f:
            f.write(data)
        chars = [sum(len(m["content"]) for m in r["messages"]) for r in rows]
        print("%-17s %5d rows  ~%d tokens a row  sha256 %s"
              % (name, len(rows), sum(chars) / len(chars) / 4, hashlib.sha256(data).hexdigest()))


if __name__ == "__main__":
    main()
