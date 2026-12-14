# Scores the replies of `frugl sample --prompts` with a reward script, as
# GRPO training would, and prints each prompt's rewards and the mean.
#
#   python3 score.py python-tests/reward.py python-tests/prompts.jsonl replies.jsonl
#
# Each line of the replies file needs "line", the prompt's line in the
# prompts file, and "text", so hand-written replies work too.
import json
import os
import subprocess
import sys

reward, prompts, replies = sys.argv[1:4]
with open(prompts) as f:
    tasks = f.read().splitlines()
groups = {}
with open(replies) as f:
    for line in f:
        if line.strip():
            reply = json.loads(line)
            groups.setdefault(reply["line"], []).append(reply["text"])

# frugl runs the reward command in the program's directory.
checker = subprocess.Popen(
    [sys.executable, os.path.basename(reward)],
    cwd=os.path.dirname(os.path.abspath(reward)),
    stdin=subprocess.PIPE,
    stdout=subprocess.PIPE,
    text=True,
)
total = []
for number, texts in sorted(groups.items()):
    task = json.loads(tasks[number - 1])
    checker.stdin.write(json.dumps({"task": task, "replies": texts}) + "\n")
    checker.stdin.flush()
    rewards = json.loads(checker.stdout.readline())["rewards"]
    total += rewards
    print("%-12s %s" % (task.get("id", number), " ".join("%.2f" % r for r in rewards)))
checker.stdin.close()
checker.wait()
print("mean reward %.3f over %d replies" % (sum(total) / len(total), len(total)))
