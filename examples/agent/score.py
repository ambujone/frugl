"""Runs agent.py on every task of a file and counts the right answers:

    python3 score.py heldout.jsonl MODEL [OPTIONS for frugl serve]

MODEL is a model or a program that `frugl serve` takes. The agent runs as it
is. It only gets the address of the server in OPENAI_BASE_URL. A run that
fails or takes longer than ten minutes counts as wrong."""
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


def environment(url):
    """That of this process with the address of the server, which needs no proxy."""
    hosts = os.environ.get("no_proxy") or os.environ.get("NO_PROXY")
    if hosts != "*":
        hosts = f"{hosts},127.0.0.1" if hosts else "127.0.0.1"
    return {**os.environ, "OPENAI_BASE_URL": url, "NO_PROXY": hosts, "no_proxy": hosts}


def run(task, env):
    """Whether the agent is right and, if it failed, why."""
    try:
        done = subprocess.run(
            [sys.executable, AGENT], input=task["prompt"], capture_output=True, text=True, env=env, timeout=600)
    except subprocess.TimeoutExpired:
        return False, "it took longer than ten minutes"
    if done.returncode:
        return False, (done.stderr.strip().splitlines() or [f"exit code {done.returncode}"])[-1]
    return right(task, done.stdout), None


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
        pool.submit(lambda: sum(1 for _ in server.stdout))
        env = environment(url)
        try:
            results = list(pool.map(lambda task: run(task, env), tasks))
        finally:
            # The pool waits for the end of what the server writes.
            server.kill()
finally:
    server.kill()
    server.wait()
scores = [score for score, _ in results]
failed = [why for _, why in results if why]
kinds = defaultdict(list)
for task, score in zip(tasks, scores):
    kinds[task["kind"]].append(score)
for kind, got in kinds.items():
    print(f"  {kind:16} {sum(got):3} of {len(got)}")
if failed:
    print(f"failed and so wrong: {len(failed)} of {len(scores)}. One of them: {failed[0]}")
print(f"right: {sum(scores)} of {len(scores)}")
