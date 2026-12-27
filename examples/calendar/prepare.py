"""Writes the requests and programs of the calendar job into data/.

    python3 examples/calendar/prepare.py

It downloads 21 MB once, checks them and needs nothing but Python 3.9. The data
is SMCalFlow 2.0 by Semantic Machines, (c) Microsoft, under CC BY-SA 4.0:
https://github.com/microsoft/task_oriented_dialogue_as_dataflow_synthesis

A row is the first request of a dialogue with at least 8 words and a program
about events. Requests that the assistant cannot do, that say the same as an
earlier one or that are about health are left out. The rows of dev and test are
from the part that the authors kept back. No row to learn from shares 80% of
its different words with one of them.
"""
import collections, hashlib, io, json, os, random, re, sys, zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "jobs"))
from lib import download

BASE = "https://raw.githubusercontent.com/microsoft/task_oriented_dialogue_as_dataflow_synthesis/bbd16fe69687b1052a7b5937ee7d20b641f2e642/datasets/SMCalFlow-2.0/"
SOURCE = {"train": "2beb5fd51056999051081300aea33fdf228378fa214f915f6167cb4924e23d28",
          "valid": "934630242caadae80a0702e940f09ccec9f9f94422a842df06e2c5b46cfbd0d8"}
WRITTEN = {"known.jsonl": "289dec8aeb062d57360e4691b9188df224f3e3c315a5c051a01ee4842ad1f630",
           "train.jsonl": "e0044eaf8e60f55425d18f2335c3d2d3651c84079c2561a3d0490e2f58742372",
           "val.jsonl": "b86f17966344915a1c8df826c4a6aa6be54d0e2c1e8323c82106c67c91441ed5",
           "dev.jsonl": "5a84c8a003642e10ddcafaf09c6901abf183304eb84a516e8cc9aa27a911e574",
           "test.jsonl": "54ea3b47526afbd93c9f2eb6d2b9de8362ee62a24f9fac24eb93a2b953bc2849"}
WORDS, DEV, TEST, VAL = 8, 100, 300, 40
LONGEST = 520  # characters of a request and its program, which fit in 192 tokens with the prompt
HEALTH = re.compile(r"\b(doctor|dr|dentist|dental|hospital|clinic|medic\w*|surg\w*|therap\w*|vaccin\w*|health\w*|physical|checkup|vet|nurse|pills?|sick|ill)\b", re.I)
SHORT = "Turn the request into a calendar program."
TASK = """You turn a request to a calendar assistant into a program in Lispress, the language of the SMCalFlow data set. \
Answer with the program alone, on one line and without an explanation.
A program is (Yield ...) around nested calls such as CreateCommitEventWrapper, CreatePreflightEventWrapper, \
UpdateCommitEventWrapper, UpdatePreflightEventWrapper, DeleteCommitEventWrapper, DeletePreflightEventWrapper, \
FindEventWrapperWithDefaults, QueryEventResponse.results, singleton, Event.id, Event.start, Event.subject_?, \
Event.start_?, Event.end_?, Event.location_?, Event.attendees_?, DateTime.date_?, DateTime.time_?, EventOnDate, \
DateAtTimeWithDefaults, AttendeeListHasRecipient, RecipientWithNameLike, PersonName.apply, LocationKeyphrase.apply, \
NextDOW, Tomorrow, NumberAM and NumberPM. (?= x) means equal to x, (?~= x) means like x and (& a b) means both."""


def plain(text):
    return " ".join(re.findall(r"\w+", text.lower()))


def part(name):
    """The requests of one file of the source, each once, in the order of the file."""
    path = f"{HERE}/source/{name}.zip"
    download(f"{BASE}{name}.dataflow_dialogues.jsonl.zip", path)
    with open(path, "rb") as f:
        got = hashlib.sha256(f.read()).hexdigest()
    if got != SOURCE[name]:
        sys.exit(f"{path} is not the file that this job was made with. Delete it and run this again. Its sha256 is {got}")
    found = {}
    with zipfile.ZipFile(path) as z, z.open(f"{name}.dataflow_dialogues.jsonl") as f:
        for line in io.TextIOWrapper(f, encoding="utf-8"):
            turn = json.loads(line)["turns"][0]
            ask, program = (" ".join(t.split()) for t in (turn["user_utterance"]["original_text"], turn["lispress"]))
            if turn["skip"] or not program.startswith("(Yield") or "Event" not in program:
                continue
            if len(plain(ask).split()) >= WORDS and not HEALTH.search(ask):
                found.setdefault(plain(ask), {"input": ask, "right": program})
    return list(found.values())


def far(rows, kept):
    """The rows that share less than 80% of their different words with each kept one."""
    sets, holds = [set(plain(c["input"]).split()) for c in kept], collections.defaultdict(set)
    for i, words in enumerate(sets):
        for w in words:
            holds[w].add(i)
    out = []
    for r in rows:
        words = set(plain(r["input"]).split())
        both = collections.Counter(i for w in words for i in holds[w])
        if not any(n >= 0.8 * (len(words) + len(sets[i]) - n) for i, n in both.items()):
            out.append(r)
    return out


def chat(r):
    return {"messages": [{"role": "system", "content": SHORT}, {"role": "user", "content": r["input"]}, {"role": "assistant", "content": r["right"]}]}


def main():
    kept, learn = part("valid"), part("train")
    random.Random(0).shuffle(kept)
    random.Random(0).shuffle(learn)
    kept = [{"id": i, **r} for i, r in enumerate(kept[: DEV + TEST])]
    dev, test = kept[:DEV], kept[DEV:]
    learn = far(learn, kept)
    # One finished example of each of the four things that people ask for most.
    wanted = ("CreateCommit", "FindEvent", "UpdateCommit", "DeleteCommit")
    examples = [next(r for r in learn if r["right"].startswith(f"(Yield ({w}") and 150 < len(r["right"]) < 400) for w in wanted]
    fits = [r for r in learn if len(r["input"]) + len(r["right"]) <= LONGEST]
    files = {"known.jsonl": learn, "train.jsonl": [chat(r) for r in fits[VAL:]], "val.jsonl": [chat(r) for r in fits[:VAL]], "dev.jsonl": dev, "test.jsonl": test}
    os.makedirs(f"{HERE}/data", exist_ok=True)
    for name, rows in files.items():
        text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode()
        with open(f"{HERE}/data/{name}", "wb") as f:
            f.write(text)
        got = hashlib.sha256(text).hexdigest()
        print(f"{len(rows):6} rows in data/{name}")
        if WRITTEN.get(name) != got:
            sys.exit(f"data/{name} is not the file that the marks name. Its sha256 is {got}")
    with open(f"{HERE}/data/prompts.json", "w", encoding="utf-8") as f:
        json.dump({"short": SHORT, "task": TASK, "examples": examples}, f, indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
