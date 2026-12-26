"""Prints the screening table of README.md from results.json, jobs.json and evidence.json.

    python3 table.py > table.md
"""

import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
METHODS = ("most frequent", "linear", "nearest row", "keyword rules", "known names")
LIMIT = 55.0


def load(name):
    return json.load(open(os.path.join(HERE, name), encoding="utf-8"))


def main():
    jobs = {job["name"]: job for job in load("jobs.json")}
    evidence = load("evidence.json")
    results = sorted(load("results.json"), key=lambda row: row.get("best", 999))
    print("| Job | What the work is | Rows | Answers | Simple methods | Best simple | Under 55% |")
    print("|---|---|---|---|---|---|---|")
    for row in results:
        job = jobs.get(row["name"], {})
        if "scores" not in row:
            print(f"| {row['name']} | {job.get('work', '')} | - | - | {row.get('note', '')} | - | - |")
            continue
        scores = ", ".join(f"{name} {row['scores'][name]:.1f}" for name in METHODS if name in row["scores"])
        mark = "**yes**" if row["best"] < LIMIT else "no"
        print(
            f"| {row['name']} | {job.get('work', '')} | {row['rows']:,} | {row['classes']} | {scores} "
            f"| **{row['best']:.1f}** | {mark} |"
        )
    print()
    print(
        "| Job | All four | S2: a trained model of at most 4B | S3: a large hosted model "
        "| S4: who pays |"
    )
    print("|---|---|---|---|---|")
    for row in results:
        if "scores" not in row or row["best"] >= LIMIT:
            continue
        what = evidence.get(row["name"])
        if not what:
            print(f"| {row['name']} | - | not looked up | not looked up | not looked up |")
            continue
        passes = what.get("passes", "no")
        verdict = f"**{passes}**" if passes == "yes" else passes
        cells = [f"{verdict}: {what.get('why', '')}"]
        for key in ("S2", "S3", "S4"):
            link = what.get(key + " link")
            cells.append(f"[{what[key]}]({link})" if link else what[key])
        print(f"| {row['name']} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
