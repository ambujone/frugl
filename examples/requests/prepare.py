"""Write requests.jsonl and new-requests.csv: requests to a home assistant and the kind of each.

requests.jsonl is made from the cases of the assistant job. The 300 requests of new-requests.csv come from the
part of MASSIVE that its makers keep for development, so none of them is in requests.jsonl.

Run with: python3 examples/requests/prepare.py
"""
import collections
import csv
import json
import os
import random
import tarfile
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
CASES = os.path.join(HERE, "../../docs/jobs/assistant.json")
MASSIVE = "https://amazon-massive-nlu-dataset.s3.amazonaws.com/amazon-massive-dataset-1.1.tar.gz"
# The first word of an action and the kind that is easier to read.
KINDS = {
    "calendar": "calendar",
    "cooking": "recipe",
    "email": "email",
    "iot": "home",
    "lists": "list",
    "news": "news",
    "play": "play",
    "qa": "question",
    "weather": "weather",
}
TASK = "Sort the request. Answer with one word: " + ", ".join(sorted(KINDS.values())[:-1]) + " or weather."
# The most requests of one kind, so that no kind is most of the file.
MOST = 40

with open(CASES, encoding="utf-8") as f:
    cases = json.load(f)["cases"]
count = collections.Counter()
with open(os.path.join(HERE, "requests.jsonl"), "w", encoding="utf-8") as out:
    for case in cases:
        kind = KINDS.get(case["right"].split("_")[0])
        if kind is None or count[kind] == MOST:
            continue
        count[kind] += 1
        roles = ("system", TASK), ("user", case["input"]), ("assistant", kind)
        messages = [{"role": role, "content": text} for role, text in roles]
        out.write(json.dumps({"messages": messages}, ensure_ascii=False) + "\n")
print(sum(count.values()), "requests:", dict(count))

learned = [set(c["input"].lower().split()) for c in cases]
with urllib.request.urlopen(MASSIVE) as f, tarfile.open(fileobj=f, mode="r|gz") as tar:
    for member in tar:
        if member.name.endswith("/data/en-US.jsonl"):
            massive = [json.loads(line) for line in tar.extractfile(member)]
            break
new = {}
for row in massive:
    text, kind = row["utt"].strip(), KINDS.get(row["intent"].split("_")[0])
    words = set(text.lower().split())
    # No request that shares two thirds of all words of both with one in the cases.
    if row["partition"] == "dev" and kind and all(len(words & w) * 3 < len(words | w) * 2 for w in learned):
        new[text] = kind
with open(os.path.join(HERE, "new-requests.csv"), "w", encoding="utf-8", newline="") as f:
    out = csv.writer(f, lineterminator="\n")
    out.writerow(["text", "label"])
    out.writerows(random.Random(1).sample(sorted(new.items()), 300))
print("300 new requests")
