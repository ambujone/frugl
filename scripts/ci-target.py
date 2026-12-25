#!/usr/bin/env python3
"""Makes a `target` folder from another run useful in this one.

cargo builds a file again when it is newer than the last build, and a checkout
makes every file new. `save` writes down what each file held. `load` gives the
files that still hold the same an old time, so that cargo builds only what
changed. A push to main never loads: it builds everything from nothing.
"""
import os
import pathlib
import subprocess
import sys

LIST = pathlib.Path("target/ci-files")


def files():
    out = subprocess.run(["git", "ls-files", "-sz"], check=True, capture_output=True)
    return set(out.stdout.split(b"\0")) - {b""}


if sys.argv[1] == "save":
    LIST.write_bytes(b"\0".join(sorted(files())))
elif not LIST.exists():
    print("no target folder of another run")
else:
    now = files()
    same = now & set(LIST.read_bytes().split(b"\0"))
    for line in same:
        os.utime(os.fsdecode(line.split(b"\t", 1)[1]), (10**9, 10**9))
    print(f"{len(same)} of {len(now)} files are as in the run that built target")
