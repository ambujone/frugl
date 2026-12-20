"""A receipt reader with rules only and no AI, to compare with the trained model.

python3 plain.py          how many of the 187 test receipts it gets right
python3 plain.py 12       what it writes for receipt 12

The rules were written on 79 practice receipts and the test ran once at the end.
"""
import json
import re
import sys
from pathlib import Path

import check

TESTS = Path(__file__).resolve().parents[3] / "docs/jobs/receipt.json"
MONEY = r"(?:rp\.?|idr|@)?\s*(-?\d{1,3}(?:[.,]\d{3})+(?:[.,]\d{1,2})?|-?\d+(?:[.,]\d{1,2})?)(?:/|,-)?(?![\d])"
# The items are over at a line that starts like this.
END = re.compile(
    r"^\W*(sub\W{0,2}t|sbt|subttl|total|t\.?\s?l\b|ttl|grand|jumlah|tax|pajak|ppn|pb\W?\s?1|service|serv|svc|cash|tunai"
    r"|change|kembali|kembalian|hold|bfwd|taxable|discount\b|disc product|saving|round|pembulatan|gopay|go-?pay|debit|card"
    r"|edc|bca|paid|bayar|pembayaran|items?\b|qty|due\b|amount due|food\b|beverage|net\b|harga|[\d.]+\s*x?\s*items)", re.I)
# These lines stand between the items and are not items.
SKIP = re.compile(r"^\W*(disc|amount\b|less|saving|promo|note|\(?-?\d+(\.\d+)?%|table|order|no\b)", re.I)
SUBTOTAL = r"sub\W{0,2}t"
# Where the total stands, the best place first.
TOTALS = [
    r"grand\s*total",
    r"^\W*total(?!\W*(item|qty|disc|tax|pc|hemat))",
    r"^\W*(tl|ttl|jumlah(?!\s*item)|total sales|amount due|due|net)\b",
    r"\btotal\s+" + MONEY + r"$",
    r"^\W*(hold|bfwd|paid|du)\b",
    SUBTOTAL,
]


def number(text):
    if re.search(r"[.,]\d{3}[.,]\d{1,2}$", text) or re.search(r"^\d+[.,]\d{1,2}$", text):
        text = re.sub(r"[.,]\d{1,2}$", "", text)
    return int(re.sub(r"\D", "", text) or 0)


def split_amount(line):
    """The line without the amount at its end, and the amount."""
    m = re.search(r"(?:^|\s|:|\[)" + MONEY + r"\]?\s*$", line, re.I)
    return (line[:m.start()].strip(), m[1]) if m else (line.strip(), None)


def find_total(lines):
    for pattern in TOTALS:
        best = None
        for i, line in enumerate(lines):
            if not re.search(pattern, line, re.I) or (pattern != SUBTOTAL and re.search(SUBTOTAL, line, re.I)):
                continue
            amount = split_amount(line)[1]
            if amount is None and i + 1 < len(lines):
                amount = split_amount(lines[i + 1])[1]
            if amount and number(amount) > 0:
                best = number(amount)
        if best:
            return best
    return None


def find_items(lines):
    items, name, ahead = [], None, 0
    for line in lines:
        if END.search(line):
            if items:
                break
            continue
        if SKIP.search(line):
            continue
        # "2 X 13,000" can stand over the name.
        if m := re.match(r"^(\d{1,2})\s*[xX]\s*@?\s*" + MONEY + r"$", line.strip(), re.I):
            if not name:
                ahead = int(m[1])
                continue
        rest, price = split_amount(line)
        if price and price.startswith("-"):
            continue
        if price is None:
            name = line.strip() if re.search("[a-z]", line, re.I) else name
            continue
        if not (number(price) >= 100 or price == "0" or re.search(r"[.,]\d{3}", price)):
            name = line.strip()
            continue
        rest = re.sub(r"\s*(rp\.?|idr)\s*$", "", rest, flags=re.I)
        # The numbers can stand under the name.
        m = (re.match(r"^(\d{1,3})(?!\d)\s*[xX]?\s*(?:@?\s*" + MONEY + r")?\s*[xX]?$", rest, re.I)
             or re.match(r"^()@?\s*" + MONEY + r"\s*[xX]\s*(\d+)$", rest))
        if rest == "" or m or re.fullmatch(r"[@xX\s\d.,]+", rest):
            count = int(m[1] or m[m.lastindex]) if m else 1
            if name:
                items.append((count, name, number(price)))
                name = None
            continue
        # The price for one piece can stand before the amount.
        before, unit = split_amount(rest)
        if unit and before and (re.search(r"[.,]\d{3}", unit) or "@" in rest):
            rest = before.rstrip("@ ").strip()
        count = 1
        if m := (re.match(r"^\*?\s*(\d{1,2})\s*(?:x\b|pcs?\b|\s)\s*(.+)$", rest, re.I) or re.match(r"^(\d{1,2})[xX]\s*(.+)$", rest)):
            count, rest = int(m[1]), m[2]
        elif m := re.match(r"^(.+?)\s+[xX]?\s?(\d{1,2})\s*[xX]?$", rest):
            rest, count = m[1], int(m[2])
        if ahead and count == 1:
            count = ahead
        ahead = 0
        rest = re.sub(r"^\d{4,}\W*", "", rest).strip()
        if rest:
            items.append((count, rest, number(price)))
            name = None
    return items


def read(text):
    lines = [line for line in text.splitlines() if line.strip()]
    return "\n".join([f"{count} | {name} | {price}" for count, name, price in find_items(lines)] + [f"total | {find_total(lines)}"])


if __name__ == "__main__":
    cases = json.loads(TESTS.read_text(encoding="utf-8"))["cases"]
    if len(sys.argv) > 1:
        case = next(c for c in cases if c["id"] == int(sys.argv[1]))
        print(case["input"], read(case["input"]), "right" if check.right(read(case["input"]), case) else "wrong", sep="\n\n")
    else:
        full = sum(check.right(read(c["input"]), c) for c in cases)
        totals = sum(check.read(read(c["input"]))[1] == check.read(c["right"])[1] for c in cases)
        print(f"everything right on {full} of {len(cases)}, the total right on {totals}")
