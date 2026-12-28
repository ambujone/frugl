"""Scores the answers of the AI to the made-up mails next to the plain ways.

python3 score.py answers.json                      the marks on the 300 test mails
python3 score.py answers.json --set dev --limits   the same on the dev mails for several limits

answers.json has a reply for each mail: its answers and how sure the AI is of each. `inbox.py ask` writes it.
"""
import argparse, collections, csv, json, os, re, tempfile

import inbox, mails

QUEUE_AND_FIELDS = ("queue", *inbox.FIELDS)

# ---- the simple rule for the fields, written with the learning mails only ----

# A number after a word for an order, or else each that can be one: four digits or more, maybe with other parts.
NUMBER = r"((?:[A-Z]{1,3}-?|\d{1,4}[-/])?\d{4,7}(?:[-/]\d{2,3})?)(?![\w-]|[.,]\d| ?(?:€|EUR|Euro)| 555)"
NAMED = re.compile(r"(?:order|bestellung|auftrag|number|nummer|no\.|nr\.)[\w ]{0,12}[:#( ]{1,3}" + NUMBER, re.I)
ANY = re.compile(r"(?<![\w€$£.,+/-])(?<!EUR )" + NUMBER)
NOT = re.compile(r"\b(invoice|rechnung|bill|customer|kunden|tracking|sendung|phone|tel|call|555)[\w. ]{0,18}[:#( ]{0,3}$", re.I)
NAME = r"[A-ZÄÖÜ][a-zäöüß]+"


def rule(m):
    head, _, body = m["text"].partition("\n\n")
    text = head.partition("Subject: ")[2] + "\n" + body
    dates = {n.start() for n in inbox.DATE.finditer(text)}
    numbers = [n[1] for form in (NAMED, ANY) for n in form.finditer(text)
               if n.start(1) not in dates and n[1] != m["sent"][:4] and not NOT.search(text[:n.start(1)][-34:])]
    lines = [n.strip(" ,.") for n in body.split("\n") if n.strip()]
    signed = [n for n in lines[1:] if re.fullmatch(f"{NAME} {NAME}", n)]
    short = [n for n in lines[-1:] if re.fullmatch(NAME, n)]
    sender = re.sub(r"\s*<.*", "", head.split("\n")[0][6:]).strip('" ')
    sender = "" if "@" in sender else re.sub(rf"^({NAME}), ({NAME})$", r"\2 \1", sender)
    money, date = inbox.MONEY.search(text), inbox.DATE.search(text)
    return {"customer": signed[-1] if signed else sender or "".join(short), "date": date[0] if date else "",
            "order": ", ".join(list(dict.fromkeys(numbers))[:2]), "amount": money[0] if money else ""}


# ---- the score ----

def right(row, want):
    """Which of the queue and the fields of a row of the table are right."""
    def same(a, b):
        return " ".join(a.casefold().split()) == " ".join(b.casefold().split())
    return {"queue": same(row["queue"], want["queue"]), "customer": same(row["customer"], want["customer"]),
            "order": {*inbox.orders(row["order"].replace("#", ""))} == {*inbox.orders(want["order"].replace("#", ""))},
            "amount": same(row["amount"], want["amount_is"]), "date": same(row["date"], want["date_is"])}


def load(name):
    with tempfile.TemporaryDirectory() as folder:
        mails.make(name, folder)
        path = os.path.join(folder, name)
        with open(path + ".csv", encoding="utf-8", newline="") as f:
            return inbox.read(path + ".mbox"), list(csv.DictReader(f))


def main():
    args = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    args.add_argument("answers")
    args.add_argument("--before", help="the answers of the AI before the training")
    args.add_argument("--set", default="test", choices=("dev", "test"))
    args.add_argument("--limits", action="store_true")
    args.add_argument("--table", metavar="CSV", help="write the table of the mails")
    args.add_argument("--wrong", action="store_true", help="show each mistake")
    args = args.parse_args()
    learn = load("learn")[1]
    got, want = load(args.set)
    n = len(want)
    second = inbox.counting([(r["text"], r["queue"]) for r in learn], [m["text"] for m in got])

    def table(path, limit=inbox.LIMIT):
        with open(path, encoding="utf-8") as f:
            replies = json.load(f)
        assert len(got) == len(replies) == len(second)
        return [inbox.check(m, *r, s, limit) for m, r, s in zip(got, replies, second)]

    print(f"{n} mails that the AI never saw\n{'right in':<32}" + "  ".join(f"{k:>8}" for k in QUEUE_AND_FIELDS) + "       all")
    common = collections.Counter(r["queue"] for r in learn).most_common(1)[0][0]
    blank = dict.fromkeys(QUEUE_AND_FIELDS, "")

    def plain(name, rows):
        marks = [right(dict(blank, **r), w) for r, w in zip(rows, want)]
        print(f"{name:<32}" + "  ".join(
            f"{100 * sum(m[k] for m in marks) / n:7.1f}%" if k in rows[0] else " " * 8 for k in QUEUE_AND_FIELDS)
            + (f"{sum(all(m.values()) for m in marks):6} of {n}" if len(rows[0]) == len(QUEUE_AND_FIELDS) else ""))
        return marks

    plain(f"always {common}", [{"queue": common}] * n)
    plain("counting words", [{"queue": q} for q in second])
    plain("words and a simple rule", [dict(r, queue=q, date=inbox.as_date(r["date"], m["sent"]) or r["date"],
                                           amount=inbox.as_amount(r["amount"]) or r["amount"])
                                      for m, r, q in ((m, rule(m), q) for m, q in zip(got, second))])
    plain("always empty", [dict.fromkeys(inbox.FIELDS, "")] * n)
    if args.before:
        plain("the AI before the training", [{k: r[k] for k in QUEUE_AND_FIELDS} for r in table(args.before)])
    marks = plain("your AI", [{k: r[k] for k in QUEUE_AND_FIELDS} for r in table(args.answers)])
    print()
    for limit in ([0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.9] if args.limits else [inbox.LIMIT]):
        rows = table(args.answers, limit)
        alone = [all(right(r, w).values()) for r, w in zip(rows, want) if r["goes to"] == "nobody"]
        print(f"limit {limit}: a person checks {n - len(alone)} of {n} ({100 * (n - len(alone)) / n:.1f}%). Of the other "
              f"{len(alone)} mails {alone.count(False)} have a mistake ({100 * alone.count(False) / max(1, len(alone)):.1f}%)")
    if args.table:
        inbox.write(args.table, table(args.answers))
    if args.wrong:
        for r, w, m in zip(table(args.answers), want, marks):
            if not all(m.values()):
                print(f"\ntemplate {w['template']}, goes to {r['goes to']}: {r['why']}")
                for k in m:
                    if not m[k]:
                        print(f"  {k}: got {r[k]!r}, right is {w.get(k + '_is', w[k])!r}")


if __name__ == "__main__":
    main()
