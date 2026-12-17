"""Turn a spoken request into an action. The data is the US English part of MASSIVE 1.0 by Amazon under CC BY 4.0.

Run with: python3 assistant/prepare.py
"""
import collections
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from lib import rows, shuffled, unpack, write

MASSIVE = "https://amazon-massive-nlu-dataset.s3.amazonaws.com/amazon-massive-dataset-1.0.tar.gz"

TASK = """You turn a request to a home assistant into an action. Write one line with the action and its details, like this:
alarm_set: time = five am; date = this week
Copy the details from the request in the order they come. Write only the action if there are no details."""
NOTES = """Keep in mind:
- A detail is the shortest part of the request that names it: no "at", "on", "the" or "for" in front unless it belongs to the name.
- Write a detail exactly as in the request. Do not turn it into a date or a number.
- A request can name the same detail twice. Write it twice then.
- Questions about facts, people, numbers, words and money are qa_ actions. Small talk with no other action is general_quirky.
- Leave out words that only belong to the action, such as alarm, song or email."""
TRAIN_VAL, DEV, TEST = 60, 100, 400


def line(row):
    found = re.findall(r"\[\s*([a-z_]+)\s*:\s*([^\]]+?)\s*\]", row["annot_utt"])
    return row["intent"] + (": " + "; ".join(f"{k} = {v}" for k, v in found) if found else "")


def main():
    os.chdir(HERE)
    unpack(MASSIVE, ["en-US.jsonl"])
    parts = collections.defaultdict(list)
    for r in rows("source/en-US.jsonl"):
        if not re.search(r"[;=]", r["annot_utt"]):
            parts[r["partition"]].append({"id": f"{r['partition']}-{r['id']}", "input": r["utt"].strip(), "right": line(r)})
    norm = lambda c: " ".join(c["input"].lower().split())
    used, sets = set(), {}
    for name in ("test", "dev", "train"):  # A request that comes twice stays in the first of these sets.
        sets[name] = []
        for c in shuffled(parts[name]):
            if norm(c) not in used:
                used.add(norm(c))
                sets[name].append(c)
        print(name, len(sets[name]), "of", len(parts[name]), "requests left without repeats")
    actions = sorted({c["right"].split(":")[0] for c in sets["train"]})
    details = sorted({k for c in sets["train"] for k in re.findall(r"(?:: |; )([a-z_]+) = ", c["right"])})
    print(len(actions), "actions", len(details), "details")
    # Two examples of each action, with details where there are some.
    shown, count = [], collections.Counter()
    for c in sorted(sets["train"], key=lambda c: ":" not in c["right"]):
        a = c["right"].split(":")[0]
        if count[a] < 2:
            count[a] += 1
            shown.append(c)
    learn = [c for c in sets["train"] if c not in shown]
    system = TASK + "\nThe actions are: " + ", ".join(actions) + ".\nThe details are: " + ", ".join(details) + "."
    write("assistant", system, learn[TRAIN_VAL:] + shown, learn[:TRAIN_VAL], sets["dev"][:DEV], sets["test"][:TEST], shuffled(shown), NOTES, TASK)


if __name__ == "__main__":
    main()
