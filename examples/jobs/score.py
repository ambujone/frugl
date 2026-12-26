"""Scores the replies that run.py saved in JOB/replies.json and says if the job passed.

Run with: python3 score.py JOB
To score the published answers again: python3 score.py JOB --check
For sql and report run python3 JOB/prepare.py before it.
"""
import argparse, json, os, sys

from lib import HERE, rows


def main():
    with open(os.path.join(HERE, "jobs.json")) as f:
        jobs = json.load(f)
    args = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    args.add_argument("job", choices=jobs)
    args.add_argument("--check", metavar="FILE", nargs="?", const="", help="score the answers in the file again "
                      "(default: the published ones in docs/jobs)")
    args = args.parse_args()
    folder, set_ = os.path.join(HERE, args.job), jobs[args.job]
    sys.path.insert(0, folder)
    from check import right
    data = os.path.join(folder, "data", "test.jsonl")

    if args.check is not None:
        with open(args.check or os.path.join(HERE, f"../../docs/jobs/{args.job}.json"), encoding="utf-8") as f:
            board = json.load(f)
        # The right answers of these two jobs are in the file. The others need more, such as a table to run the SQL on.
        test = rows(data) if os.path.exists(data) or args.job not in ("receipt", "assistant") else board["cases"]
        assert [c["right"] for c in board["cases"]] == [c["right"] for c in test], "the file has other test cases"
        for i, name in enumerate(board["workers"]):
            marks = [(right(b["answers"][i]["text"], c), b["answers"][i]["ok"]) for b, c in zip(board["cases"], test)]
            print(f"{name}: {sum(new for new, _ in marks)} of {len(marks)} right, "
                  f"{sum(new != old for new, old in marks)} marks differ from the file")
        return

    test = rows(data)
    with open(os.path.join(folder, "replies.json"), encoding="utf-8") as f:
        replies = json.load(f)
    n, got = len(test), {}
    for style, texts in replies.items():
        assert len(texts) == n, f"{style}: only {len(texts)} of {n} cases were asked"
        got[style] = sum(right(t, c) for t, c in zip(texts, test))
        print(f"{style:12} {got[style]:3} of {n} right ({got[style] / n:.1%})")
    if "taught" not in got:
        return
    ahead = got["taught"] - max(v for k, v in got.items() if k != "taught")
    passed = 100 * got["taught"] >= set_["pass_right"] * n and 100 * ahead >= set_["pass_ahead"] * n
    print(f"The pass mark is {set_['pass_right']}% right and {set_['pass_ahead']} points ahead of the best prompt.")
    print(f"The taught model has {got['taught'] / n:.1%} and is {100 * ahead / n:.1f} points ahead. "
          f"The job {'passed' if passed else 'did not pass'}.")


if __name__ == "__main__":
    main()
