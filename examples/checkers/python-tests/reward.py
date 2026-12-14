# Scores Python functions with unit tests: a reply's reward is the
# fraction of its line's tests that pass. frugl sends one JSON line for
# each group of replies, {"task": LINE, "replies": [...]}, and reads one
# line back, {"rewards": [...]}. LINE is the prompt's line of the JSONL
# file. Its "tests" are assert statements that the prompt does not show.
#
# This runs the model's code on your machine, each reply in its own
# python3 process with a time limit, but with no other sandbox.
import json
import os
import re
import secrets
import signal
import subprocess
import sys
import tempfile

TIMEOUT = 5  # seconds for each reply, with all of its tests

# Runs in the child. It reads a secret and the tests before the reply's
# code runs and writes the secret with the count to a file at the end. A
# reply that prints a fake result, exits early or replaces exec, open or
# BaseException in builtins cannot fake a pass.
RUNNER = r"""
import json, sys
def main(run=exec, compile=compile, open=open, dict=dict, error=BaseException):
    secret, tests = json.loads(sys.stdin.readline())
    with open(sys.argv[1]) as f:
        code = f.read()
    result = open(sys.argv[2], "w")
    passed = 0
    scope = {"__name__": "reply"}
    try:
        run(compile(code, "reply.py", "exec"), scope)
    except error:
        tests = []
    for test in tests:
        try:
            run(test, dict(scope))
            passed += 1
        except error:
            pass
    result.write("%s %d" % (secret, passed))
    result.close()
main()
"""


def code_of(reply):
    # The first fenced block, even if the reply stopped inside it, or else
    # the whole reply.
    block = re.search(r"```[\w+-]*[ \t]*\n(.*?)(?:```|\Z)", reply, re.S)
    return block.group(1) if block else reply


def score(reply, tests):
    code = code_of(reply)
    # A result whose __eq__ always says True would pass every == test.
    if not code.strip() or not tests or "__eq__" in code:
        return 0.0
    secret = secrets.token_hex(16)
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "reply.py")
        out = os.path.join(tmp, "result")
        with open(path, "w") as f:
            f.write(code)
        child = subprocess.Popen(
            [sys.executable, "-I", "-c", RUNNER, path, out],
            cwd=tmp,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        try:
            child.communicate(json.dumps([secret, tests]).encode() + b"\n", timeout=TIMEOUT)
        except subprocess.TimeoutExpired:
            pass
        try:
            os.killpg(child.pid, signal.SIGKILL)  # with anything it started
        except OSError:
            pass
        child.wait()
        try:
            with open(out) as f:
                mark, passed = f.read().split()
        except (OSError, ValueError):
            return 0.0
    return int(passed) / len(tests) if mark == secret else 0.0


for line in sys.stdin:
    request = json.loads(line)
    tests = request["task"]["tests"]
    rewards = [score(reply, tests) for reply in request["replies"]]
    print(json.dumps({"rewards": rewards}), flush=True)
