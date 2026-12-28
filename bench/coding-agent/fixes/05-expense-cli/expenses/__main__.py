import argparse
import json
import re
import sys

from .report import by_category, read, table


def month(text):
    if not re.fullmatch(r"\d{4}-(0[1-9]|1[0-2])", text):
        raise argparse.ArgumentTypeError(f"{text!r} is no month such as 2026-05")
    return text


def main(args):
    p = argparse.ArgumentParser(prog="expenses")
    p.add_argument("file")
    p.add_argument("--json", action="store_true")
    p.add_argument("--month", type=month)
    a = p.parse_args(args)
    try:
        rows = read(a.file)
    except FileNotFoundError:
        sys.exit(f"{a.file} does not exist")
    if a.month:
        rows = [r for r in rows if r[0].startswith(a.month + "-")]
    sums = by_category(rows)
    if a.json:
        print(json.dumps({"total": sum(sums.values()), "categories": sums}))
    else:
        print(table(sums))


if __name__ == "__main__":
    main(sys.argv[1:])
