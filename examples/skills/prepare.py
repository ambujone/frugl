"""Builds the skill job: which words of a job advert name a skill the worker needs.

The rows come from SkillSpan (CC BY 4.0), 11,543 sentences of English job adverts
with the skill phrases marked by hand. Run with:

    pip install pyarrow && python3 prepare.py

It writes data/train.jsonl, data/practice.jsonl and data/sealed.jsonl, checks for
near copies between them and for personal data, and prints the sha256 of each
file. The sealed rows are scored once and never trained on.
"""

import hashlib, json, os, re, sys, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "data")
API = "https://huggingface.co/api/datasets/jjzha/skillspan/parquet"
SEED = 20261226
PRACTICE, SEALED = 300, 500
SYSTEM = (
    "A sentence from a job advert follows. Write out the parts of it that say what the worker "
    "has to be able to do, each on its own line and with the words of the sentence. "
    "Write none if the sentence names no such part."
)
PERSONAL = {
    "an email address": re.compile(r"[\w.+-]+@[\w-]+\.[a-z]{2,}", re.I),
    "a telephone number": re.compile(r"(?<![\w-])(?:\+\d{1,3}[ -]?)?\(?\d{3}\)?[ -]\d{3}[ -]?\d{2,4}(?![\w-])"),
    "a web address": re.compile(r"https?://\S|www\.\w", re.I),
}
REPLACED = re.compile(r"<(NAME|PERSON|ORGANIZATION|ADDRESS|LOCATION|EMAIL|PHONE|URL)>")


def download(url, path):
    if not os.path.exists(path):
        print("downloading", os.path.basename(path), flush=True)
        urllib.request.urlretrieve(url, path + ".part")
        os.replace(path + ".part", path)


def read():
    import pyarrow.parquet as pq

    os.makedirs(os.path.join(HERE, "source"), exist_ok=True)
    with urllib.request.urlopen(API, timeout=120) as response:
        files = json.load(response)["default"]
    out = {}
    for split, urls in sorted(files.items()):
        rows = []
        for i, url in enumerate(urls):
            path = os.path.join(HERE, "source", f"{split}-{i}.parquet")
            download(url, path)
            rows.extend(pq.read_table(path).to_pylist())
        out[split] = rows
        print(f"{split}: {len(rows)} sentences")
    return out


def phrases(tokens, tags):
    """The marked phrases of a row, in the words of the sentence."""
    out, current = [], []
    for token, tag in zip(tokens, [str(tag) for tag in tags]):
        if tag == "B" or (tag == "I" and not current):
            if current:
                out.append(" ".join(current))
            current = [token]
        elif tag == "I":
            current.append(token)
        elif current:
            out.append(" ".join(current))
            current = []
    if current:
        out.append(" ".join(current))
    return out


def example(row):
    tokens = [str(token) for token in row["tokens"]]
    found = phrases(tokens, row["tags_skill"])
    return {"question": " ".join(tokens), "answer": "\n".join(found) if found else "none"}


def fingerprint(text):
    """What a row looks like with its spelling and spacing taken out."""
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def shingles(text):
    words = fingerprint(text).split()
    return {" ".join(words[i : i + 5]) for i in range(max(len(words) - 4, 1))}


def near_copies(rows, trained):
    """Test rows that would be answered from memory: the same sentence, or almost the same.

    A short line that every advert has, such as "Job Description", repeats by its
    nature and names no skill. Such a row is left in and counted on its own, because
    it adds no span to the score either way.
    """
    same = {fingerprint(row["question"]) for row in trained}
    index = {shingle for row in trained for shingle in shingles(row["question"])}
    copies, boilerplate = [], []
    for row in rows:
        words = fingerprint(row["question"]).split()
        mine = shingles(row["question"])
        shared = sum(1 for shingle in mine if shingle in index) / max(len(mine), 1)
        if fingerprint(row["question"]) in same or (len(words) >= 8 and shared > 0.8):
            if len(words) < 8 and row["answer"] == "none":
                boilerplate.append(row)
            else:
                copies.append(row)
    return copies, boilerplate


def personal(rows):
    found = {}
    for row in rows:
        for what, pattern in PERSONAL.items():
            if pattern.search(row["question"]):
                found.setdefault(what, []).append(row["question"])
        if REPLACED.search(row["question"]):
            found.setdefault("a name the dataset already replaced, such as <ORGANIZATION>", []).append(row["question"])
    return found


def chat(row):
    """One row as the conversation that frugl trains and scores on."""
    return {"messages": [{"role": "user", "content": row["question"]}, {"role": "assistant", "content": row["answer"]}]}


def write(name, rows):
    path = os.path.join(OUT, name)
    with open(path, "w", encoding="utf-8") as out:
        for row in rows:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
    digest = hashlib.sha256(open(path, "rb").read()).hexdigest()
    print(f"{name}: {len(rows)} rows, sha256 {digest}")
    return digest


def main():
    import random

    splits = read()
    os.makedirs(OUT, exist_ok=True)
    order = random.Random(SEED)
    train = [example(row) for row in splits["train"]]
    practice = [example(row) for row in splits["validation"]]
    sealed = [example(row) for row in splits["test"]]
    order.shuffle(practice)
    order.shuffle(sealed)
    copies, boilerplate = near_copies(practice + sealed, train)
    print(f"near copies of a training row: {len(copies)} dropped, {len(boilerplate)} short lines with no skill kept")
    for row in copies[:5]:
        print("   dropped:", row["question"][:90])
    drop = {row["question"] for row in copies}
    practice = [row for row in practice if row["question"] not in drop][:PRACTICE]
    sealed = [row for row in sealed if row["question"] not in drop][:SEALED]

    found = personal(train + practice + sealed)
    print("personal data:", ", ".join(f"{what} in {len(rows)} rows" for what, rows in found.items()) or "none found")
    for what, rows in found.items():
        print(f"    {what}: {rows[0][:80]}")

    with open(os.path.join(OUT, "system.txt"), "w", encoding="utf-8") as out:
        out.write(SYSTEM + "\n")
    seen, unique = set(), []
    for row in train:  # The same sentence twice teaches nothing twice.
        if row["question"] not in seen:
            seen.add(row["question"])
            unique.append(row)
    order.shuffle(unique)
    learn, loss = unique[200:], unique[:200]
    with_skill = [row for row in learn if row["answer"] != "none"]
    without = [row for row in learn if row["answer"] == "none"][: len(with_skill)]
    small = with_skill + without
    order.shuffle(small)
    digests = [write("train.jsonl", train), write("practice.jsonl", practice), write("sealed.jsonl", sealed)]
    write("train-chat.jsonl", [chat(row) for row in learn])
    write("train-small.jsonl", [chat(row) for row in small])
    write("val-chat.jsonl", [chat(row) for row in loss])
    write("practice-chat.jsonl", [chat(row) for row in practice])
    write("sealed-chat.jsonl", [chat(row) for row in sealed])
    with open(os.path.join(OUT, "rules.txt"), "w", encoding="utf-8") as out:
        for name, digest in zip(("train", "practice", "sealed"), digests):
            out.write(f"{name} data/{name}.jsonl {digest}\n")
    answers = sum(1 for row in train if row["answer"] != "none")
    print(f"{answers} of {len(train)} training rows name at least one skill")


if __name__ == "__main__":
    main()
