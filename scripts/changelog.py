#!/usr/bin/env python3
"""Puts the files in changelog/ together, so that no two pull requests change
the same line.

    changelog.py

prints CHANGELOG.md with the lines of the next release under Unreleased, in the
order of the names of their files.

    changelog.py 0.5.17

writes them into CHANGELOG.md as that release, with today's date, and deletes
their files. Then sort them, the largest first, and write the sentence above them.
"""
import datetime
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
LOG = ROOT / "CHANGELOG.md"
# What CHANGELOG.md has under Unreleased.
HERE = "Each change has a file of its own in [changelog](changelog).\n"


def lines_of(path):
    """The lines of one file, with its links as CHANGELOG.md needs them."""
    name = f"changelog/{path.name}"
    if not path.is_file() or path.suffix != ".md":
        sys.exit(f"{name}: name it changelog/WHAT-CHANGED.md")
    lines = path.read_text(encoding="utf-8").splitlines()
    for n, line in enumerate(lines, 1):
        if not re.match(r"- \S", line):
            sys.exit(f'{name} line {n}: write each change as one line that starts with "- "')
    if not lines:
        sys.exit(f'{name} line 1: write what changed for the user after "- "')
    return [line.replace("](../", "](") for line in lines]


def main(version=None):
    log = LOG.read_text(encoding="utf-8")
    start = log.find("## Unreleased\n\n") + len("## Unreleased\n\n")
    if start < len("## Unreleased\n\n"):
        sys.exit(f'CHANGELOG.md line 5: write "## Unreleased", an empty line and: {HERE.strip()}')
    end = log.index("\n## ", start) + 1
    if log[start:end] != HERE + "\n":
        line = log[:start].count("\n") + 1
        sys.exit(f"CHANGELOG.md line {line}: move your line to a new file changelog/WHAT-CHANGED.md"
                 f" and leave only this under Unreleased: {HERE.strip()}")
    if "\n- " in (ROOT / "changelog/README.md").read_text(encoding="utf-8"):
        sys.exit("changelog/README.md: move your line to a new file changelog/WHAT-CHANGED.md")
    files = sorted(p for p in (ROOT / "changelog").iterdir() if p.name != "README.md" and p.name[0] != ".")
    text = "".join(f"{line}\n" for path in files for line in lines_of(path))
    if version is None:
        sys.stdout.reconfigure(encoding="utf-8", newline="\n")  # not so by itself on Windows
        print(log[:start] + text + "\n" * bool(text) + log[end:], end="")
        return
    if not re.fullmatch(r"\d+\.\d+\.\d+", version) or f"\n## {version} " in log:
        sys.exit(f"{version}: write the number of a new release, such as 0.5.17")
    if not text:
        sys.exit("changelog/ has no change to release")
    title = f"## {version} ({datetime.date.today()})\n\n"
    with open(LOG, "w", encoding="utf-8", newline="\n") as out:
        out.write(log[:end] + title + text + "\n" + log[end:])
    for path in files:
        path.unlink()


if len(sys.argv) > 2:
    sys.exit("changelog.py takes only the number of the release, such as 0.5.17")
main(*sys.argv[1:])
