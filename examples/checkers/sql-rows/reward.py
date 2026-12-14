# Scores SQL queries: a reply scores 1 if its query returns the same rows
# as its line's "answer" query on the database that shop.sql builds, and 0
# otherwise. Rows are compared in order only if the answer has ORDER BY.
# frugl sends one JSON line for each group of replies,
# {"task": LINE, "replies": [...]}, and reads one line back,
# {"rewards": [...]}. LINE is the prompt's line of the JSONL file.
#
# Each query runs on a fresh copy of the database in memory. It may only
# read: a write, ATTACH or PRAGMA is refused. It must read a table, so a
# query of literal values such as SELECT 'Ann' scores 0.
import json
import os
import re
import sqlite3
import sys
import time

SETUP = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "shop.sql")).read()
TIMEOUT = 2  # seconds for each query
MAX_ROWS = 10000

ALLOWED = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION, sqlite3.SQLITE_RECURSIVE}


def run(sql):
    db = sqlite3.connect(":memory:")
    try:
        db.executescript(SETUP)
        tables = {name for (name,) in db.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        read = set()

        def authorize(action, arg1, arg2, database, trigger):
            if action not in ALLOWED:
                return sqlite3.SQLITE_DENY
            if action == sqlite3.SQLITE_READ and arg1 in tables:
                read.add(arg1)
            return sqlite3.SQLITE_OK

        db.set_authorizer(authorize)
        deadline = time.monotonic() + TIMEOUT
        db.set_progress_handler(lambda: time.monotonic() > deadline, 10000)
        rows = db.execute(sql).fetchmany(MAX_ROWS + 1)
        return rows if read and len(rows) <= MAX_ROWS else None
    finally:
        db.close()


def query_of(reply):
    # The first fenced block, even if the reply stopped inside it, or else
    # the whole reply.
    block = re.search(r"```[\w+-]*[ \t]*\n(.*?)(?:```|\Z)", reply, re.S)
    return (block.group(1) if block else reply).strip()


def score(reply, expected, ordered):
    try:
        rows = run(query_of(reply))
    except (sqlite3.Error, sqlite3.Warning, ValueError):
        return 0.0
    if rows is None:
        return 0.0
    if not ordered:
        rows, expected = sorted(rows, key=repr), sorted(expected, key=repr)
    return 1.0 if rows == expected else 0.0


for line in sys.stdin:
    request = json.loads(line)
    answer = request["task"]["answer"]
    expected = run(answer)
    if expected is None:
        sys.exit("the answer reads no table: " + answer)
    ordered = re.search(r"\border\s+by\b", answer, re.I) is not None
    rewards = [score(reply, expected, ordered) for reply in request["replies"]]
    print(json.dumps({"rewards": rewards}), flush=True)
