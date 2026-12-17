"""Read a receipt into a list of items. The data is CORD v2 by Clova AI under CC BY 4.0.

Run with: python3 receipt/prepare.py
It needs duckdb, which reads only the label column. So the photos are not downloaded.
"""
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from lib import rows, shuffled, write

CORD = "https://huggingface.co/datasets/naver-clova-ix/cord-v2/resolve/7f0115a4b758a71d6473b8d085751692da2fef98/data"
FILES = {"train": ["train-00000-of-00004-b4aaeceff1d90ecb", "train-00001-of-00004-7dbbe248962764c5",
                   "train-00002-of-00004-688fe1305a55e5cc", "train-00003-of-00004-2d0cd200555ed7fd"],
         "validation": ["validation-00000-of-00001-cc3c5779fe22e8ca"], "test": ["test-00000-of-00001-9c204eb3f4e11791"]}

SYSTEM = """Read the receipt and write down what was bought. Write one line for each item with the count, the name and the price, like this:
2 | Nasi Putih | 20000
Write the last line like this:
total | 250107
The price is the amount for the whole line and not for one piece. Write prices as plain numbers: 75,000 is 75000. If the receipt gives no count then write 1. Leave out add-ons and options that are printed under an item. Write only these lines."""
NOTES = """Keep in mind:
- Keep the order of the receipt and copy each name as it is printed, with its short forms and typos.
- When a line shows a price for one piece and an amount for the line then the amount for the line counts.
- A dot or a comma before the last three digits only groups the digits. 45,000.00 is 45000.
- The total is what the customer has to pay after tax, service and rounding. It is not the cash that was handed over and not the change.
- Subtotal, tax, service, discount and payment are not items. An item that costs 0 is an item."""



def download():
    if all(os.path.exists(f"source/{split}.jsonl") for split in FILES):
        return
    import duckdb
    os.makedirs("source", exist_ok=True)
    for split, names in FILES.items():
        print("downloading the labels of the", split, "split", flush=True)
        labels = [r[0] for n in names for r in duckdb.sql(f"select ground_truth from read_parquet('{CORD}/{n}.parquet')").fetchall()]
        with open(f"source/{split}.jsonl", "w", encoding="utf-8") as f:
            f.writelines(x.replace("\n", " ") + "\n" for x in labels)


def number(text):
    """'75,000' and '75.000' and 'Rp 75,000.00' are 75000. None if it is something else."""
    m = re.fullmatch(r"(?:rp\.?|idr)?\s*(-?)\s*(\d{1,3}(?:[.,\s]\d{3})+|\d+)(?:[.,]\d{0,2})?", text.strip().lower())
    return int(m[1] + re.sub(r"\D", "", m[2])) if m else None


def lines(receipt):
    """The printed lines from top to bottom, each from left to right. Uses only where the words are and not their labels."""
    found = {}
    for part in receipt["valid_line"]:
        for w in part["words"]:
            found.setdefault(w["row_id"], []).append(w)
    middle = lambda ws: sum(w["quad"]["y1"] + w["quad"]["y3"] for w in ws) / len(ws)
    return "\n".join(" ".join(w["text"] for w in sorted(ws, key=lambda w: w["quad"]["x1"]))
                     for ws in sorted(found.values(), key=middle))


def case(receipt, id):
    """The receipt as a case, or None if its labels leave out a name, a price or the total."""
    menu, total = receipt["gt_parse"].get("menu") or [], receipt["gt_parse"].get("total") or {}
    menu = menu if isinstance(menu, list) else [menu]
    out = []
    for item in menu:
        if not isinstance(item, dict) or not isinstance(item.get("nm"), str) or not isinstance(item.get("price"), str):
            return None
        count = re.search(r"\d+", item["cnt"]) if isinstance(item.get("cnt"), str) else None
        price = number(item["price"])
        if price is None or "|" in item["nm"]:
            return None
        out.append(f"{int(count[0]) if count else 1} | {' '.join(item['nm'].split())} | {price}")
    paid = number(total["total_price"]) if isinstance(total, dict) and isinstance(total.get("total_price"), str) else None
    if not out or paid is None:
        return None
    return {"id": id, "input": lines(receipt), "right": "\n".join(out + [f"total | {paid}"])}


def main():
    os.chdir(HERE)
    download()
    sets = {}
    for split in ("train", "validation", "test"):
        cases = [case(r, f"{split}-{i}") for i, r in enumerate(rows(f"source/{split}.jsonl"))]
        sets[split] = [c for c in cases if c]
        print(split, len(sets[split]), "of", len(cases), "receipts have all labels")
    test = sets["validation"] + sets["test"]
    # Shops print the same receipt again and again. A receipt that shares 80% of its words with a test receipt may not be
    # learned from, shown as an example or used to pick a prompt.
    words = lambda c: set(re.findall(r"\w+", c["input"].lower()))
    tested = [words(c) for c in test]
    near = lambda c: any(len(words(c) & t) >= 0.8 * len(words(c) | t) for t in tested)
    own = {c["input"].lower() for c in test}
    same = [c for c in sets["train"] if c["input"].lower() in own]
    order = shuffled(c for c in sets["train"] if c["input"].lower() not in own)
    parts = {"examples": order[:20], "dev": order[20:80], "val": order[80:100], "train": order[100:]}
    short = lambda c: len(c["input"]) < 500
    parts["examples"] = [c for c in parts["examples"] if short(c)][:8]
    clean = {k: [c for c in v if not near(c)] for k, v in parts.items()}
    print("training receipts with the same text as a test receipt, left out:", len(same))
    print("near copies of a test receipt, left out:", {k: len(parts[k]) - len(clean[k]) for k in parts})
    write("receipt", SYSTEM, clean["train"], clean["val"], clean["dev"], test, clean["examples"], NOTES)


if __name__ == "__main__":
    main()
