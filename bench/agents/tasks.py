"""Gives a coding agent small jobs on a model that `frugl serve` runs.

    tasks.py CLIENTS OUT --port N [--runs N] [--only NAME,...]

N is the port of a `frugl serve` that runs. CLIENTS and the names are those of
run.py. Each job starts in a new folder and is judged by the files that the
agent leaves or by a number that it has to say. The replies are judged as in
run.py, except that a model may use up its tokens.
"""
import argparse
import itertools
import os
import re
import signal
import subprocess
import sys

import run

TILL = "TAX = 19\nNAME = 'till'\n\n\ndef total(rows):\n    return sum(rows)\n"
TEST = "from till import total\n\nassert total([1, 2, 3]) == 6\nassert total([]) == 0\nprint('ok')\n"
CSV = "date,shop,euro\n2026-12-01,bakery,12\n2026-12-02,books,30\n2026-12-03,bakery,8\n2026-12-04,paper,25\n"


def python(work, code):
    return subprocess.run(["python3", "-c", code], cwd=work, capture_output=True, text=True, timeout=20).stdout.strip()


def read(work, name):
    path = f"{work}/{name}"
    return open(path, errors="replace").read() if os.path.isfile(path) else ""


def says(number):
    return lambda work, said: re.search(rf"(?<![\d.]){number}(?![\d]|\.\d)", said)


# The name of a job, its files, what is asked and whether it is done.
TASKS = [
    ("say a value of a file", {"settings.ini": "[server]\nhost = localhost\nport = 7431\nworkers = 4\n"},
     "Which port does settings.ini set? Answer with the number.", says(7431)),
    ("count with a command", {"log.txt": "".join(f"line {i}\n" for i in range(137))},
     "Run a shell command that counts the lines of log.txt and tell me the number.", says(137)),
    ("find the file", {"a.py": "x = 1\n", "b.py": "def refund(order):\n    return -order\n", "c.py": "y = 2\n"},
     "Which file defines the function refund? Answer with the name of the file.",
     lambda work, said: "b.py" in said and "a.py" not in said and "c.py" not in said),
    ("write a file", {}, "Write a file hello.txt with the text: Good morning",
     lambda work, said: read(work, "hello.txt").strip() == "Good morning"),
    ("change a value", {"till.py": TILL}, "In till.py change TAX from 19 to 7.",
     lambda work, said: read(work, "till.py").strip() == TILL.replace("19", "7").strip()),
    ("rename a function", {"till.py": TILL, "test.py": TEST},
     "Rename the function total to add_up in till.py and test.py.",
     lambda work, said: python(work, "import test, till; print(till.add_up([4, 5]), hasattr(till, 'total'))") == "ok\n9 False"),
    ("fix a bug", {"till.py": TILL.replace("sum(rows)", "sum(rows[1:])"), "test.py": TEST},
     "python3 test.py fails. Fix the bug in till.py.",
     lambda work, said: read(work, "test.py") == TEST and python(work, "import test") == "ok"),
    ("write a function", {"till.py": TILL},
     "Add a function average(rows) to till.py that returns the mean of a list of numbers and 0 for an empty list.",
     lambda work, said: python(work, "import till; print(till.average([1, 2, 6]) == 3, till.average([]) == 0, till.total([1, 2]))") == "True True 3"),
    ("add up a column", {"receipts.csv": CSV}, "What is the sum of the column euro in receipts.csv? Answer with the number.",
     says(75)),
    ("commit", {"till.py": TILL}, "Commit all files to git with the message: Add the till",
     lambda work, said: subprocess.run("git log --format=%s -1 && git status --short", shell=True, cwd=work, capture_output=True, text=True).stdout == "Add the till\n"),
]


def do(client, task, out, args):
    _, files, ask, done = task
    out = os.path.abspath(out)
    work, env = f"{out}/work", run.clean(args.clients, os.path.abspath(f"{args.out}/{client}-home"))
    os.makedirs(work)
    for name, text in files.items():
        with open(f"{work}/{name}", "w") as f:
            f.write(text)
    subprocess.run("git init -q && git config user.name a && git config user.email a@b", shell=True, cwd=work, env=env, check=True)
    proxy = run.record(args.port + 1, args.port, f"{out}/requests")
    try:
        command = f'{run.line(client, args.port + 1)} {run.AGENTS[client][1]} "{ask}"'
        with open(f"{out}/said.txt", "w") as said, open(f"{out}/err.txt", "w") as err:
            agent = subprocess.Popen(["bash", "-c", command], stdout=said, stderr=err, stdin=subprocess.DEVNULL, env=env, cwd=work, start_new_session=True)
        try:
            agent.wait(timeout=args.limit)
        except subprocess.TimeoutExpired:
            pass
        ended = agent.poll() is not None
        try:
            os.killpg(agent.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    finally:
        proxy.shutdown()
        proxy.server_close()
    calls, faults = run.protocol(out)
    # A reply that is still written when the time is up is cut.
    faults = [f for f in faults if not f.startswith("it ends with ['length']") and (ended or ", cut True" not in f)]
    try:
        good = ended and bool(done(work, read(out, "said.txt")))
    except subprocess.TimeoutExpired:
        good = False
    return good, calls, faults, ended


def main():
    p = argparse.ArgumentParser()
    p.add_argument("clients")
    p.add_argument("out")
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--runs", type=int, default=5)
    p.add_argument("--only", default="pi,opencode")
    p.add_argument("--limit", type=int, default=600, help="the seconds that a job may take")
    args = p.parse_args()
    args.clients = os.path.abspath(args.clients)
    missed = 0
    for client, (k, task) in itertools.product(args.only.split(","), enumerate(TASKS)):
        results = [do(client, task, f"{args.out}/{client}-{k}-{i}", args) for i in range(args.runs)]
        faults = [f for r in results for f in r[2]]
        print(f"{client:9} {task[0]:22} {sum(r[0] for r in results)} of {args.runs}, {sum(r[1] for r in results)} calls, {sum(not r[3] for r in results)} out of time", *faults[:1], flush=True)
        missed += len(faults)
    sys.exit(missed > 0)


if __name__ == "__main__":
    main()
