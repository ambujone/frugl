"""Write requests.jsonl: requests to a home assistant and the kind of each, from the cases of the assistant job.

Run with: python3 examples/requests/prepare.py
"""
import collections
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
CASES = os.path.join(HERE, "../../docs/jobs/assistant.json")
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
