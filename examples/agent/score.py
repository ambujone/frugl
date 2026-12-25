"""Runs agent.py on every task of a file and counts the right answers:

    python3 score.py heldout.jsonl MODEL [OPTIONS for frugl serve]

MODEL is a model or a program that `frugl serve` takes. The agent runs as it
is. It only gets the address of the server in OPENAI_BASE_URL."""
import json
import os
import subprocess
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from reward import right

ROWS = 8
AGENT = Path(__file__).with_name("agent.py")


def run(task, url):
    env = {**os.environ, "OPENAI_BASE_URL": url}
    done = subprocess.run([sys.executable, AGENT], input=task["prompt"], capture_output=True, text=True, env=env)
    if done.returncode:
        sys.exit(f"agent.py failed on {task['prompt']!r}: {done.stderr}")
    return right(task, done.stdout)


tasks = [json.loads(line) for line in open(sys.argv[1])]
command = [os.environ.get("FRUGL", "frugl"), "serve", *sys.argv[2:], "--rows", str(ROWS), "--port", "0"]
server = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
try:
    log = []
    for line in server.stdout:
        log.append(line)
        if line.startswith("serving "):
            break
    else:
        sys.exit("".join(log))
    url = next(word for word in line.replace(",", " ").split() if word.startswith("http"))
    # The server writes a line for each request, which has to be read.
    with ThreadPoolExecutor(ROWS + 1) as pool:
        drain = pool.submit(lambda: sum(1 for _ in server.stdout))
        scores = list(pool.map(lambda task: run(task, url), tasks))
        server.terminate()
        drain.result()
finally:
    server.kill()
kinds = defaultdict(list)
for task, score in zip(tasks, scores):
    kinds[task["kind"]].append(score)
for kind, got in kinds.items():
    print(f"  {kind:16} {sum(got):3} of {len(got)}")
print(f"right: {sum(scores)} of {len(scores)}")
