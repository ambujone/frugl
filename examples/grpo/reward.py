# Scores replies to sums: 1 if the last number in a reply is the line's
# answer, else 0. frugl sends one JSON line for each group of replies,
# {"task": LINE, "replies": [...]}, where LINE is the prompt's line of
# train.jsonl or val.jsonl, and reads one line back with a reward for each.
import json
import re
import sys

for line in sys.stdin:
    request = json.loads(line)
    answer = request["task"]["answer"]
    rewards = []
    for reply in request["replies"]:
        numbers = re.findall(r"-?\d+", reply.replace(",", ""))
        rewards.append(1.0 if numbers and int(numbers[-1]) == answer else 0.0)
    print(json.dumps({"rewards": rewards}), flush=True)
