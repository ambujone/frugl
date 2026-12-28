#!/usr/bin/env python3
"""Splits the tests into parts that take about the same time.

    cargo nextest list --message-format json | ci-split.py linux 6 DIR

writes DIR/1.toml to DIR/6.toml. Each is a config of nextest that runs the
tests of one part, the slowest first. Each test has an order of the parts that
follows from its name and goes to the first one with room, by the times in
.config/test-times.txt. So a new test or a new time moves few others and the
parts keep what ccache has for them.

The list can leave out tests: the others stay in their part. If the slow tests
left take less than half of all, two parts share a machine, which gets what
ccache has for both. DIR/parts.json names the parts of each machine for GitHub.

A pull request leaves out the tests in .config/after-merge.txt, a line such as
`frugl-cli::cli name_of_the_test` each. They run on main after the merge, on
Windows and on Linux on arm64, so such a test cannot be one for x86 alone. A
release branch leaves out none.

    ci-split.py --quick linux FILE

writes a config that leaves out the slow tests.

    ci-split.py --times LOG...

prints a new .config/test-times.txt from the logs of runs on GitHub. A test that
no log has keeps its times.

    ci-split.py --slow LOG

warns of each test in the log of a run on Linux that takes more than 10 s and
more than twice what .config/test-times.txt says, such as a new one. A comment
`// Slow: the reason` right above the test ends the warning. It also warns if
.config/test-times.txt lacks so many slow tests that the parts are uneven.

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
# Tests that run on all processors, so that the others next to them wait.
WIDE = re.compile(r"every_example_has_a_plan_that_verifies$|selfcheck::|random_programs$|^(graphs|kernels)::")
LIMIT = 10  # seconds that a new test may take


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


def costs(system):
    """What the split counts for each test: its seconds, and twice as much if it
    takes the processors of other tests too."""
    return {t: s * (2 if WIDE.search(t[1]) else 1) for t, s in read_times(system).items()}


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


def machines(times, tests, parts):
    """How many machines run the parts."""
    left = sum(times.get(t, 0) for t in tests)
    return parts // 2 if left < sum(times.values()) / 2 else parts


def split(system, parts, out):
    times = costs(system)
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
        for binary, test in sorted(t for t in later - set(tests) if t[0] in suites):
            print(f"::warning::.config/after-merge.txt names no test: {binary} {test}")
    tests = [t for t in tests if t not in later]
    joined = machines(times, tests, parts)
    part_of = {t: part % joined for t, part in place(times, tests, parts).items()}

    out.mkdir(parents=True, exist_ok=True)
    # nextest takes no filter without a test, so a part without one gets no machine.
    full = sorted(set(part_of[t] for t in tests))
    assert full, "no test is left to run"
    each = [{"part": n + 1} | ({"second": n + 1 + joined} if joined < parts else {}) for n in full]
    (out / "parts.json").write_text(json.dumps(each), encoding="utf-8")
    count = 0
    for part in full:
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


def passed(log):
    """The test and the seconds of each line of `log` about one that passed."""
    for line in log:
        line = re.sub(r"\x1b\[[0-9;]*m", "", line)
        m = re.search(r" PASS \[ *([\d.]+)s\] +(?:\( *\d+/\d+\) +)?(\S+) (\S+)$", line.rstrip())
        if m:
            yield (m[2], m[3]), float(m[1])


def source_of(binary, test):
    """The file and the line of the test and the lines right above it."""
    crate = TIMES.parent.parent / "crates" / binary.partition("::")[0]
    start = re.compile(rf"\s*fn {test.rpartition('::')[2]}\(")
    for path in sorted(crate.rglob("*.rs")):
        lines = path.read_text(encoding="utf-8").splitlines()
        for at, line in enumerate(lines):
            if start.match(line):
                above = at
                while above and re.match(r"\s*(//|#\[)", lines[above - 1]):
                    above -= 1
                return path.relative_to(crate.parent.parent).as_posix(), at + 1, lines[above:at]
    return None


def too_slow(log, times, find=source_of):
    for t, seconds in sorted(dict(passed(log)).items()):
        if seconds <= max(LIMIT, 2 * times.get(t, 0)):
            continue
        source = find(*t)
        if source and any(re.match(r"\s*// Slow: \S", line) for line in source[2]):
            continue
        where = f" file={source[0]},line={source[1]}" if source else ""
        yield (
            f"::warning{where}::{' '.join(t)} took {seconds:.0f} s. Make it faster"
            " or write `// Slow: the reason` right above it"
        )


def lacking(log, times):
    """The seconds of the slow tests in the log that `times` lacks, and of all."""
    slow = {t: seconds for t, seconds in passed(log) if seconds >= SLOW}
    return sum(s for t, s in slow.items() if t not in times), sum(slow.values())


def measure(logs):
    seen = {"ubuntu": collections.defaultdict(list), "windows": collections.defaultdict(list)}
    for log in logs:
        system = "ubuntu" if "ubuntu" in log else "windows"
        for t, seconds in passed(open(log, encoding="utf-8", errors="replace")):
            seen[system][t].append(seconds)
    print("# Seconds that the slow tests take on GitHub's Linux and Windows runners.")
    print("# scripts/ci-split.py balances the jobs with it and says how to write it anew.")
    old = [read_times("linux"), read_times("windows")]
    rows = []
    for t in set(seen["ubuntu"]) | set(seen["windows"]) | {t for t in old[0] if source_of(*t)}:
        row = [median(seen[s].get(t) or [known.get(t, 0)]) for s, known in zip(seen, old)]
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

    some = list(times)
    assert machines(times, some, 8) == 8 and machines(times, some[:100], 8) == 4

    log = [f"        PASS [ {s:7.3f}s] ({i}/9) a::b {t}" for i, (t, s) in enumerate(
        [("new", 11), ("quick", 9.9), ("known", 39), ("grown", 41), ("explained", 60)])]
    times = {("a::b", t): 20 for t in ["known", "grown"]}
    above = {"explained": ["/// What it checks.", "// Slow: it waits.", "#[test]"], "new": ["// Slow:", "#[test]"]}
    said = list(too_slow(log, times, lambda _, t: ("x.rs", 3, above.get(t, []))))
    assert [line.split()[2] for line in said] == ["grown", "new"], said
    assert lacking(log, times) == (11 + 9.9 + 60, 11 + 9.9 + 39 + 41 + 60)
    assert source_of("frugl-plan::fit", "every_example_has_a_plan_that_verifies")
    print("ci-split.py is right")


if sys.argv[1] == "--test":
    test()
elif sys.argv[1] == "--slow":
    log, times = open(sys.argv[2], encoding="utf-8", errors="replace").readlines(), read_times("linux")
    print(*too_slow(log, times), sep="\n")
    lack, every = lacking(log, times)
    if lack > every / 4:
        print(f"::warning::.config/test-times.txt lacks slow tests that take {lack:.0f} of {every:.0f} s here."
              " Write it anew with ci-split.py --times, or the parts take unlike times")
elif sys.argv[1] == "--times":
    measure(sys.argv[2:])
elif sys.argv[1] == "--quick":
    quick(sys.argv[2], pathlib.Path(sys.argv[3]))
else:
    split(sys.argv[1], int(sys.argv[2]), pathlib.Path(sys.argv[3]))
