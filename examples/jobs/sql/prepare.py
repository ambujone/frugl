"""Turn a question into SQL for a given table. The data is WikiSQL by Salesforce Research under BSD 3-Clause.

Run with: python3 sql/prepare.py
It needs tokenizers 0.22 to leave out the cases that are too long.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from check import result
from lib import counter, rows, shuffled, unpack, write

WIKISQL = "https://raw.githubusercontent.com/salesforce/WikiSQL/cffb423077756d04c1bac5bcd45167c86903fbcb/data.tar.bz2"

SYSTEM = """Write one SQLite query that answers the question from the table t. Put column names in double quotes and text values in single quotes. Write only the query. For example:
SELECT COUNT("Player") FROM t WHERE "Country" = 'Spain' AND "Year" > 2004"""
NOTES = """Keep in mind:
- The answer is one column of the table or one MAX, MIN, COUNT, SUM or AVG of one column. Add no other column.
- Conditions use only =, > and < and are joined with AND. Use no JOIN, GROUP BY, ORDER BY, LIMIT or subquery.
- Take values from the question as they are written there. Upper and lower case do not matter.
- Use only the conditions that the question names."""
AGG, OP = ("", "MAX", "MIN", "COUNT", "SUM", "AVG"), ("=", ">", "<")
TRAIN, VAL, DEV, TEST, EXAMPLES = 12000, 60, 100, 400, 8
CONTEXT, MOST_ROWS = 384, 100


def literal(v):
    return str(v) if isinstance(v, (int, float)) else "'" + str(v).replace("'", "''") + "'"


def build(split, want, count):
    """want cases of a split, each from a question whose own query gives an answer."""
    tables = {t["id"]: t for t in rows(f"source/{split}.tables.jsonl")}
    out, used = [], set()
    for n, q in enumerate(shuffled(rows(f"source/{split}.jsonl"))):
        t, text = tables[q["table_id"]], " ".join(q["question"].split())
        head = [" ".join(h.split()) for h in t["header"]]
        if len({h.lower() for h in head}) < len(head) or not all(head) or '"' in "".join(head) or len(t["rows"]) > MOST_ROWS or text.lower() in used:
            continue
        col = f'"{head[q["sql"]["sel"]]}"'
        sql = f"SELECT {AGG[q['sql']['agg']]}({col}) FROM t" if q["sql"]["agg"] else f"SELECT {col} FROM t"
        conds = [f'"{head[c]}" {OP[o]} {literal(v)}' for c, o, v in q["sql"]["conds"]]
        sql += " WHERE " + " AND ".join(conds) if conds else ""
        table = {"header": head, "types": t["types"], "rows": t["rows"]}
        answer = result(sql, table)
        if not answer or all(v in (None, 0, "") for r in answer for v in r):
            continue
        cut = lambda v: str(v) if len(str(v)) <= 30 else str(v)[:30] + "..."
        shown = "\n".join(" | ".join(cut(v) for v in r) for r in t["rows"][:3])
        kinds = ", ".join(f'"{h}" ({"number" if k == "real" else "text"})' for h, k in zip(head, t["types"]))
        ask = f"Table t has the columns {kinds}.\nThe first rows:\n{shown}\nQuestion: {text}"
        if count(SYSTEM + ask + sql) + 25 > CONTEXT:
            continue
        used.add(text.lower())
        out.append({"id": f"{split}-{n}", "input": ask, "right": sql, "check": table, "table": q["table_id"]})
        if len(out) == want:
            return out
    raise SystemExit(f"only {len(out)} cases in {split}")


def main():
    os.chdir(HERE)
    unpack(WIKISQL, [f"{split}.{kind}" for split in ("train", "dev", "test") for kind in ("jsonl", "tables.jsonl")])
    count = counter()
    learn = build("train", TRAIN + VAL + EXAMPLES, count)
    dev, test = build("dev", DEV, count), build("test", TEST, count)
    tables = {c["table"] for c in learn} | {c["table"] for c in dev}
    print("test tables that are also in the other sets:", len({c["table"] for c in test} & tables))
    for c in learn:
        del c["check"]
    write("sql", SYSTEM, learn[EXAMPLES + VAL:], learn[EXAMPLES:EXAMPLES + VAL], dev, test, learn[:EXAMPLES], NOTES)


if __name__ == "__main__":
    main()
