"""Downloads three public data sets and writes the tables of the runs in README.md.

    python3 prepare.py           # 400 examples of each job and 500 other questions
    python3 prepare.py 600       # 600 examples

It writes data/bank.csv, data/papers.csv and data/tables.csv, and a second table of each with
the questions, such as data/bank_test.csv. No question has a near copy among the examples.
"""
import csv, json, pathlib, random, re, sys, time, urllib.parse, urllib.request

HERE = pathlib.Path(__file__).resolve().parent
GITHUB = "https://raw.githubusercontent.com/"
BANK = GITHUB + "PolyAI-LDN/task-specific-datasets/master/banking_data/"
SNIPS = GITHUB + "sonos/nlu-benchmark/master/2017-06-custom-intent-engines/BookRestaurant/"
ROWS = "https://datasets-server.huggingface.co/rows?"
# Ten of the 77 kinds of messages, which are easy to mix up.
KINDS = """pending_top_up top_up_failed top_up_reverted verify_top_up topping_up_by_card pending_transfer
failed_transfer declined_transfer transfer_not_received_by_recipient balance_not_updated_after_bank_transfer""".split()
FIELDS = {"restaurant_type": "kind", "party_size_number": "people", "city": "city", "cuisine": "cuisine", "timeRange": "time"}
TOPICS = "cs.CV cs.CL cs.RO cs.SE math.CO math.NT math.AP astro-ph.GA hep-th quant-ph gr-qc stat.ME".split()


def get(url):
    """The file at `url`, from source/ if it is there."""
    path = HERE / "source" / re.sub(r"\W+", "-", url.split("//")[1])
    path.parent.mkdir(exist_ok=True)
    for wait in (5, 20, 60, 0):
        if path.exists():
            break
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                path.write_bytes(r.read())
        except OSError as e:
            if not wait:
                sys.exit(f"cannot download {url}: {e}")
            time.sleep(wait)
    return path.read_bytes().decode("utf-8", "replace")


def bank():
    for name in ("train.csv", "test.csv"):
        for r in csv.DictReader(get(BANK + name).splitlines(True)):
            if r["category"] in KINDS:
                yield r["text"].strip().replace("\n", " "), r["category"]


def tables():
    for name in ("train_BookRestaurant_full.json", "validate_BookRestaurant.json"):
        for request in json.loads(get(SNIPS + name))["BookRestaurant"]:
            found = dict.fromkeys(FIELDS.values(), "")
            for part in request["data"]:
                field = FIELDS.get(part.get("entity"))
                if field and not found[field]:
                    found[field] = part["text"].strip()
            yield " ".join("".join(p["text"] for p in request["data"]).split()), *found.values()


def papers(pages):
    order = random.Random(1)
    for _ in range(pages):
        where = {"dataset": "librarian-bots/arxiv-metadata-snapshot", "config": "default", "split": "train"}
        where |= {"offset": order.randrange(2_600_000), "length": 100}
        for r in json.loads(get(ROWS + urllib.parse.urlencode(where)))["rows"]:
            topic = r["row"]["categories"]
            topic = topic.split()[0] if isinstance(topic, str) else topic[0]
            if topic in TOPICS:
                yield " ".join(r["row"]["title"].split()), topic


def split(name, head, rows, examples):
    """Writes the examples and up to 500 other rows that are not nearly the same as one of them."""
    words = lambda text: re.findall(r"\w+", text.lower())
    once = {}
    for r in rows:
        once.setdefault(" ".join(words(r[0])), r)
    once = [r for text, r in once.items() if text]
    random.Random(1).shuffle(once)
    examples = min(examples, len(once) - 100)
    known = [set(words(r[0])) for r in once[:examples]]
    near = lambda r: any(len(k & r) >= 0.7 * len(k | r) for k in known)
    test = [r for r in once[examples:] if not near(set(words(r[0])))][:500]
    (HERE / "data").mkdir(exist_ok=True)
    for part, some in ((name, once[:examples]), (name + "_test", test)):
        with open(HERE / "data" / f"{part}.csv", "w", newline="") as f:
            csv.writer(f).writerows([head, *some])
    print(f"{name}: {examples} examples and {len(test)} questions")


def main(examples):
    split("bank", ["text", "label"], bank(), examples)
    split("tables", ["text", *FIELDS.values()], tables(), examples)
    split("papers", ["text", "label"], papers(60 if examples <= 400 else 90), examples)


if __name__ == "__main__":
    main(int(sys.argv[1]) if sys.argv[1:] else 400)
