"""Writes every test chat with its answers for the jobs page, or scores that file again.

Run after ask.py with: python3 board.py ../../docs/jobs/support.json
To score the published answers again: python3 board.py --check ../../docs/jobs/support.json

The chats are shortened to the steps already taken and the last lines. Mail
domains, phone numbers and card numbers are replaced, the same way in the chat
and in the answers. The customers are made up, but the people who played them
may have typed something real.
"""
import argparse, json, os, re

from score import score

HERE = os.path.dirname(os.path.abspath(__file__))
ROWS = ("before", "rulebook", "page", "page-and-chats", "after")
LINES, WIDTH = 6, 220
PHONE = re.compile(r"\(?\b\d{3}\)?[ .-]+\d{3}[ .-]+\d{4}\b")
CARD = re.compile(r"\b\d{16}\b")


def masked(texts):
    """The texts of one chat with the same replacement for the same number."""
    fake = {}
    for text in texts:
        for pattern, start in ((PHONE, "55501000"), (CARD, "0" * 14)):
            for found in pattern.findall(text):
                fake.setdefault(re.sub(r"\D", "", found), f"{start}{len(fake) + 1:02}")
    out = []
    for text in texts:
        for real, new in fake.items():
            def swap(m, new=new):
                digits = iter(new)
                return re.sub(r"\d", lambda _: next(digits), m[0])

            text = re.sub(r"[ ().-]*".join(real), swap, text)
        text = re.sub(r"@[\w-]+(\.[\w-]+)*", "@example.com", text)
        out.append(re.sub(r"\b(gmail|yahoo|hotmail|aol)\.com\b", "example.com", text, flags=re.I))
    return out


def short(item):
    steps = [m["content"] for m in item["messages"] if m["role"] == "assistant"]
    lines = item["messages"][-1]["content"].split("\n")
    cut = ["..."] if len(lines) > LINES or steps else []
    lines = [x if len(x) <= WIDTH else x[:WIDTH] + " ..." for x in lines[-LINES:]]
    return "\n".join([f"Step taken: {s}" for s in steps] + cut + lines)


def main():
    args = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    args.add_argument("file")
    args.add_argument("--check", action="store_true", help="score the answers in the file again")
    args = args.parse_args()
    if args.check:
        with open(args.file) as f:
            board = json.load(f)
        for i, row in enumerate(board["workers"]):
            marks = [(score(c["answers"][i]["text"], c["right"])[1], c["answers"][i]["ok"]) for c in board["cases"]]
            print(f"{row}: {sum(new for new, _ in marks)} of {len(marks)} right, "
                  f"{sum(new != old for new, old in marks)} marks differ from the file")
        return
    with open(os.path.join(HERE, "data", "test.jsonl")) as f:
        test = [json.loads(line) for line in f]
    with open(os.path.join(HERE, "replies.json")) as f:
        replies = json.load(f)
    rows = [r for r in ROWS if r in replies]
    cases = []
    for n, item in enumerate(test):
        answers = [replies[r][n] for r in rows]
        chat, right, *texts = masked([short(item), item["right"], *answers])
        marks = [score(a, item["right"])[1] for a in answers]
        assert marks == [score(a, right)[1] for a in texts], f"the replacements change a mark in chat {n + 1}"
        cases.append({"id": n + 1, "input": chat, "right": right,
                      "answers": [{"text": a, "ok": ok} for a, ok in zip(texts, marks)]})
    head = {"id": "support", "workers": rows,
            "credit": "Chats from ABCD, Copyright (c) 2021 ASAPP Research, MIT licence. Shortened. Mail domains, "
                      "phone numbers and card numbers are replaced.",
            "licence_url": "https://github.com/asappresearch/abcd/blob/master/LICENSE"}
    with open(args.file, "w") as f:
        f.write(json.dumps(head, ensure_ascii=False)[:-1] + ', "cases": [\n')
        f.write(",\n".join(json.dumps(c, ensure_ascii=False) for c in cases) + "\n]}\n")


if __name__ == "__main__":
    main()
