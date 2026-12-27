"""Makes the tables of three jobs from free data: tickets, orders and invoices.

    python3 prepare.py FOLDER

It reads what run.sh has downloaded to FOLDER and writes a table for each job
there. For the tickets and the orders it also writes the answers of another
tool, a few rules with words and patterns, to compare the model with.
"""
import csv
import json
import os
import re
import sys
from collections import Counter

QUEUES = 10  # the tickets of the largest queues
INVOICES = 1000

# What a team writes in an afternoon: the first rule with a word of the text
# picks the queue.
WORDS = [
    ("transaction_charged_twice", ["twice", "double", "two times", "duplicate", "2 times"]),
    ("direct_debit_payment_not_recognised", ["direct debit"]),
    ("balance_not_updated_after_cheque_or_cash_deposit", ["cheque", "check", "deposit"]),
    ("declined_cash_withdrawal", ["declined", "wouldn't", "not let me", "can't withdraw", "unable to withdraw"]),
    ("wrong_amount_of_cash_received", ["wrong amount", "less cash", "different amount", "only gave", "only got"]),
    ("transfer_not_received_by_recipient", ["not received", "recipient", "receive"]),
    ("cash_withdrawal_charge", ["withdraw", "atm"]),
    ("balance_not_updated_after_bank_transfer", ["balance", "not showing", "show up"]),
    ("transfer_fee_charged", ["transfer"]),
    ("card_payment_fee_charged", [""]),
]
# An order: a number, perhaps a unit and the item up to its plural or a comma.
ORDER = re.compile(r"\b(?P<q>\d+)(?:x| pieces of| units of| pcs of)? (?P<item>[A-Za-z][A-Za-z\- ]*?)(?=\(s\)|s?[,.]| at | for |$)")


def table(path, names, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(names)
        out.writerows(rows)


def rule_for_ticket(text):
    text = text.lower()
    return next(queue for queue, words in WORDS if any(w in text for w in words))


def rule_for_order(text):
    found, price, who = ORDER.search(text), re.search(r"\$\s?(\d+(?:\.\d+)?)", text), re.search(r"\bC\d+\b", text)
    return {
        "item": found["item"].strip() if found else "",
        "quantity": found["q"] if found else "",
        "unit_price": price[1] if price else "",
        "customer_id": who[0] if who else "",
    }


def main():
    at = lambda name: os.path.join(sys.argv[1], name)
    rows = [(" ".join(r["text"].split()), r["category"]) for r in csv.DictReader(open(at("bank-train.csv"), encoding="utf-8"))]
    largest = {queue for queue, _ in Counter(queue for _, queue in rows).most_common(QUEUES)}
    rows = [r for r in rows if r[1] in largest]
    table(at("tickets.csv"), ["text", "label"], rows)
    table(at("tickets-rules.csv"), ["question", "answer"], [(text, rule_for_ticket(text)) for text, _ in rows])

    names = ["item", "quantity", "unit_price", "customer_id"]
    rows = list(csv.DictReader(open(at("electronics.csv"), encoding="utf-8")))
    table(at("orders.csv"), ["text", *names], [[r["message"], *(r[n] for n in names)] for r in rows])
    table(at("orders-rules.csv"), ["question", "answer"], [(r["message"], json.dumps(rule_for_order(r["message"]))) for r in rows])

    names = ["vendor", "reference", "issued", "currency", "total"]
    rows = [json.loads(line) for line in open(at("invoices.jsonl"), encoding="utf-8")][:INVOICES]
    fields = [json.loads(r["messages"][-1]["content"]) for r in rows]
    table(at("invoices.csv"), ["text", *names], [[r["document"], *(f[n] or "" for n in names)] for r, f in zip(rows, fields)])


if __name__ == "__main__":
    main()
