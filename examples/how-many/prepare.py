"""Downloads three public datasets and writes the tables to train and test on.

Run with: pip install pyarrow tokenizers==0.22.1 && python3 prepare.py
The downloads go to source/ and the tables to data/. A row of a test never has
a near copy in the rows to train on.
"""
import collections, csv, hashlib, json, os, random, re, sys, tarfile, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
SRC, OUT = os.path.join(HERE, "source"), os.path.join(HERE, "data")
HF = "https://huggingface.co"
QNLI = HF + "/datasets/SetFit/qnli/resolve/e08ed8239c319cf7f2d2ab393d1b90e276c39570"
SROIE = HF + "/datasets/jsdnrs/ICDAR2019-SROIE/resolve/bffe40c26759f3376ec2b3ae9031dbba54cd587c"
FILES = {
    "massive.tgz": "https://amazon-massive-nlu-dataset.s3.amazonaws.com/amazon-massive-dataset-1.1.tar.gz",
    "qnli_train.jsonl": QNLI + "/train.jsonl",
    "qnli_validation.jsonl": QNLI + "/validation.jsonl",
    "sroie_train.parquet": SROIE + "/data/train-00000-of-00001.parquet",
    "sroie_test.parquet": SROIE + "/data/test-00000-of-00001.parquet",
    "tokenizer.json": HF + "/HuggingFaceTB/SmolLM2-135M-Instruct/resolve/main/tokenizer.json",
}
# The SHA-256 over all tables that the README's numbers come from.
TESTED = "87706a78a2e7ebe75b02f2a65b5f661a0ebcb7b6e59a07dd61f45d5f9f4a15a2"
SIZES = {"messages": (50, 100, 300, 1000, 3000), "answers": (50, 100, 300, 1000, 3000), "receipts": (50, 100, 300)}
FIELDS = ("company", "date", "total")
SYSTEM = (
    "Read the text and give these fields: company, date, total. Answer with one JSON object only. "
    'A field that is not in the text is "".'
)
order = random.Random(20261223)
tables = hashlib.sha256()


def download():
    os.makedirs(SRC, exist_ok=True)
    for name, url in FILES.items():
        path = os.path.join(SRC, name)
        if not os.path.exists(path):
            print("downloading", name)
            try:
                urllib.request.urlretrieve(url, path + ".part")
            except OSError as e:
                sys.exit(f"could not download {url}: {e}. Run it again or save that file as {path}")
            os.replace(path + ".part", path)


def jsonl(name):
    with open(os.path.join(SRC, name), encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def words(text):
    return re.findall(r"\w+", text.lower())


def messages():
    """A message to a home assistant and one of 18 kinds."""
    with tarfile.open(os.path.join(SRC, "massive.tgz")) as t:
        rows = [json.loads(line) for line in t.extractfile("1.1/data/en-US.jsonl")]
    parts = []
    for part in ("train", "dev", "test"):
        one = {" ".join(words(r["utt"])): r for r in reversed(rows) if r["partition"] == part}
        kept = sorted((r for k, r in one.items() if k), key=rows.index)
        parts.append([{"text": r["utt"], "label": r["scenario"]} for r in kept])
    return parts


def answers():
    """A question and a sentence: does the sentence answer it?"""
    def part(name):
        rows, seen, out = jsonl(name), set(), []
        order.shuffle(rows)
        for r in rows:
            if r["text1"] not in seen:
                seen.add(r["text1"])
                text = f"Question: {r['text1'].strip()}\nSentence: {r['text2'].strip()}"
                label = "yes" if r["label_text"] == "entailment" else "no"
                out.append({"text": "Does the sentence answer the question?\n" + text, "label": label})
        return out
    train = part("qnli_train.jsonl")
    return train[1000:12000], train[:1000], part("qnli_validation.jsonl")


def receipts():
    """The words of a receipt and its company, date and total."""
    import pyarrow.parquet as pq
    def part(name):
        rows = pq.read_table(os.path.join(SRC, name), columns=["entities", "words"]).to_pylist()
        return [{"text": "\n".join(r["words"]), **{k: (r["entities"][k] or "").strip() for k in FIELDS}} for r in rows]
    train = part("sroie_train.parquet")
    order.shuffle(train)
    return train[70:], train[:70], part("sroie_test.parquet")


def without_copies(rows, others, share=0.8):
    """The rows that share less than `share` of all words of both texts with each of `others`."""
    others, having = [set(words(r["text"])) for r in others], collections.defaultdict(list)
    for i, o in enumerate(others):
        for w in o:
            having[w].append(i)
    kept = []
    for r in rows:
        mine = set(words(r["text"]))
        both = collections.Counter(i for w in mine for i in having[w])
        if all(n / len(mine | others[i]) < share for i, n in both.items()):
            kept.append(r)
    return kept


def that_fit(rows):
    """The receipts that take at most 768 tokens with their answer."""
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(os.path.join(SRC, "tokenizer.json"))
    def fits(r):
        fields = json.dumps({k: r[k] for k in FIELDS}, ensure_ascii=False, separators=(",", ":"))
        said = [("system", SYSTEM), ("user", r["text"]), ("assistant", fields)]
        text = "".join(f"<|im_start|>{who}\n{what}<|im_end|>\n" for who, what in said)
        return len(tokenizer.encode(text, add_special_tokens=False).ids) <= 768
    return [r for r in rows if fits(r)]


def write(name, rows):
    path = os.path.join(OUT, name)
    with open(path, "w", encoding="utf-8", newline="") as f:
        if name.endswith(".csv"):
            table = csv.DictWriter(f, rows[0].keys())
            table.writeheader()
            table.writerows(rows)
        else:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    with open(path, "rb") as f:
        tables.update(f.read())


def as_question(job, r, labels):
    """A row as a conversation with the instruction that `frugl new --job` writes."""
    if job == "receipts":
        system, answer = SYSTEM, json.dumps({k: r[k] for k in FIELDS}, ensure_ascii=False, separators=(",", ":"))
    else:
        system = f"Give the text one label. Answer with the label only. The labels: {', '.join(labels)}."
        answer = r["label"]
    said = [("system", system), ("user", r["text"]), ("assistant", answer)]
    return {"messages": [{"role": who, "content": what} for who, what in said]}


def main():
    download()
    os.makedirs(OUT, exist_ok=True)
    parts = [(job.__name__, job()) for job in (messages, answers, receipts)]
    for job, (train, dev, test) in parts:
        for rows in (train, dev, test):
            order.shuffle(rows)
        test = test[:500]
        dev = without_copies(dev, test)
        train = without_copies(train, test + dev[:300])
        if job == "receipts":
            train, test = that_fit(train), that_fit(test)
        for seed in (1, 2):
            rows = train[:]
            random.Random(seed).shuffle(rows)
            for n in SIZES[job]:
                labels = sorted({r["label"] for r in rows[:n]}) if job != "receipts" else []
                write(f"{job}-{n}-{seed}.csv", rows[:n])
                write(f"{job}-{n}-{seed}.test.jsonl", [as_question(job, r, labels) for r in test])
        print(f"{job}: {len(train)} rows to train on and {len(test)} to test")
    if tables.hexdigest() != TESTED:
        print("note: the tables are not the ones that the README's numbers come from")


if __name__ == "__main__":
    main()
