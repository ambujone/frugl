#!/usr/bin/env python3
"""Splits the tests into parts that take about the same time.

    cargo nextest list --message-format json | ci-split.py linux 6 DIR

writes DIR/1.toml to DIR/6.toml. Each is a config of nextest that runs the
tests of one part, the slowest first. Each test has an order of the parts that
follows from its name and goes to the first one with room, by the times in
.config/test-times.txt. So a new test or a new time moves few others and the
parts keep what ccache has for them.

    ... | ci-split.py windows 6 DIR 3

joins the 6 parts to 3, each with what ccache has for two of them. The list can
leave out tests: the others stay in their part.

A pull request leaves out the tests in .config/after-merge.txt, a line such as
`frugl-cli::cli name_of_the_test` each. They run on main after the merge, on
Windows and on Linux on arm64, so such a test cannot be one for x86 alone. A
release branch leaves out none.

    ci-split.py --quick linux FILE

writes a config that leaves out the slow tests.

    ci-split.py --times LOG...

prints a new .config/test-times.txt from the logs of runs on GitHub.

    ci-split.py --test

checks this script.
"""
import collections
import json
import os
import pathlib
import re
import sys
import zlib

TIMES = pathlib.Path(__file__).parent.parent / ".config/test-times.txt"
LATER = pathlib.Path(__file__).parent.parent / ".config/after-merge.txt"
SLOW = 4  # seconds


def after_merge():
    """The tests that this run leaves out."""
    release = os.environ.get("GITHUB_BASE_REF", "").startswith("release")
    if os.environ.get("GITHUB_EVENT_NAME") != "pull_request" or release or not LATER.exists():
        return set()
    lines = LATER.read_text(encoding="utf-8").splitlines()
    lines = [line.split() for line in lines if line.strip() and not line.startswith("#")]
    assert all(len(line) == 2 for line in lines), f"{LATER.name} takes a binary and a test in each line"
    return {tuple(line) for line in lines}


def read_times(system):
    column = ["linux", "windows"].index(system)
    times = {}
    for line in TIMES.read_text(encoding="utf-8").splitlines():
        if line and not line.startswith("#"):
            *seconds, binary, test = line.split()
            times[binary, test] = int(seconds[column])
    return times


def filter_of(chosen):
    by_binary = collections.defaultdict(list)
    for binary, test in chosen:
        by_binary[binary].append(f"test(={test})")
    return " + ".join(f"(binary_id(={b}) & ({' + '.join(t)}))" for b, t in by_binary.items())


def is_here(binary):
    """Whether this branch has the test program, as nextest names it."""
    crate, _, name = binary.partition("::")
    crate = TIMES.parent.parent / "crates" / crate
    if not name:
        return (crate / "src/lib.rs").exists()
    kind, _, own = name.rpartition("/")
    if kind == "bin":
        return (crate / "src/main.rs").exists() or (crate / f"src/bin/{own}.rs").exists()
    folder = crate / {"": "tests", "example": "examples"}.get(kind, "no such kind")
    return (folder / f"{own}.rs").exists() or (folder / own / "main.rs").exists()


def quick(system, out):
    slow = {t for t, seconds in read_times(system).items() if seconds >= SLOW} | after_merge()
    # nextest takes no filter with a program that it does not have. The times
    # can name one that another branch adds or that this one removes.
    slow = {t for t in slow if is_here(t[0])}
    out.write_text(f"[profile.ci]\ndefault-filter = 'not ({filter_of(sorted(slow))})'\n")


def place(times, tests, parts):
    """The part of each test. No part gets more than 3% above the mean, unless
    a test fits nowhere."""
    slow = [t for t in times if times[t] >= SLOW]
    most = 1.03 * sum(times[t] for t in slow) / parts
    load = [0] * parts
    part_of = {}
    for t in sorted(slow, key=lambda t: (-times[t], t)):
        order = sorted(range(parts), key=lambda part: zlib.crc32(f"{' '.join(t)} {part}".encode()))
        room = [part for part in order if load[part] + times[t] <= most]
        part_of[t] = room[0] if room else load.index(min(load))
        load[part_of[t]] += times[t]
    for t in tests:
        part_of.setdefault(t, zlib.crc32(" ".join(t).encode()) % parts)
    return part_of


def split(system, parts, out, joined):
    times = read_times(system)
    sys.stdin.reconfigure(encoding="utf-8")  # not so by itself on Windows
    text = sys.stdin.read()
    suites = json.loads(text[text.index("{"):])["rust-suites"]
    tests = [
        (binary, test)
        for binary, suite in suites.items()
        for test, about in suite["testcases"].items()
        if not about["ignored"]
    ]
    later = after_merge()
    for binary, test in sorted(later & set(tests)):
        print(f"runs after the merge: {binary} {test}")
    if system == "linux":
        for binary, test in sorted(later - set(tests)):
            print(f"::warning::.config/after-merge.txt names no test: {binary} {test}")
    tests = [t for t in tests if t not in later]
    part_of = {t: part % joined for t, part in place(times, tests, parts).items()}

    out.mkdir(parents=True, exist_ok=True)
    count = 0
    for part in range(joined):
        mine = [t for t in tests if part_of[t] == part]
        count += len(mine)
        config = f"[profile.ci]\ndefault-filter = '{filter_of(mine)}'\n"
        for least, most, priority in [(30, 10**9, 90), (15, 30, 60), (SLOW, 15, 30)]:
            chosen = [t for t in mine if least <= times.get(t, 0) < most]
            if chosen:
                config += f"\n[[profile.ci.overrides]]\nfilter = '{filter_of(chosen)}'\npriority = {priority}\n"
        (out / f"{part + 1}.toml").write_text(config, encoding="utf-8")
        print(f"part {part + 1}: {len(mine)} tests, the slow ones take {sum(times.get(t, 0) for t in mine)} s")
    assert count == len(tests)
    print(f"{count} tests in all")


def median(times):
    # Python's own module does not load next to scripts/numbers.py.
    return round(sorted(times)[len(times) // 2])


def measure(logs):
    seen = {"ubuntu": collections.defaultdict(list), "windows": collections.defaultdict(list)}
    for log in logs:
        system = "ubuntu" if "ubuntu" in log else "windows"
        for line in open(log, encoding="utf-8", errors="replace"):
            line = re.sub(r"\x1b\[[0-9;]*m", "", line)
            m = re.search(r" PASS \[ *([\d.]+)s\] +(?:\( *\d+/\d+\) +)?(\S+) (\S+)$", line.rstrip())
            if m:
                seen[system][m[2], m[3]].append(float(m[1]))
    print("# Seconds that the slow tests take on GitHub's Linux and Windows runners.")
    print("# scripts/ci-split.py balances the jobs with it and says how to write it anew.")
    rows = []
    for t in set(seen["ubuntu"]) | set(seen["windows"]):
        row = [median(seen[s].get(t, [0])) for s in seen]
        if max(row) >= SLOW:
            rows.append((t, row))
    for (binary, test), (linux, windows) in sorted(rows):
        print(f"{linux:3} {windows:3} {binary} {test}")


def test():
    # A new slow test and new times leave most tests in their part.
    times = {("a", f"t{i}"): 5 + i * i % 60 for i in range(300)}
    before = place(times, [], 8)
    load = [sum(times[t] for t in times if before[t] == part) for part in range(8)]
    assert max(load) <= 1.04 * sum(load) / 8, load
    moved = lambda now: sum(times[t] for t in times if place(now, [], 8)[t] != before[t])
    assert moved(times | {("a", "new"): 40}) < 0.1 * sum(load)
    assert moved({t: times[t] * (100 + i % 21) // 110 for i, t in enumerate(times)}) < 0.35 * sum(load)
    print("ci-split.py is right")


if sys.argv[1] == "--test":
    test()
elif sys.argv[1] == "--times":
    measure(sys.argv[2:])
elif sys.argv[1] == "--quick":
    quick(sys.argv[2], pathlib.Path(sys.argv[3]))
else:
    split(sys.argv[1], int(sys.argv[2]), pathlib.Path(sys.argv[3]), int((sys.argv[4:] or sys.argv[2:])[0]))
