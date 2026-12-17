"""Is the answer right? The query runs on the whole table and must give the same rows as the right query, in any order."""
import re
import sqlite3
from collections import Counter


def number(v):
    try:
        return float(str(v).replace(",", ""))
    except ValueError:
        return v


def result(sql, table):
    """The rows that a query gives, or None if it fails. It may only read and has a limit on its steps."""
    db = sqlite3.connect(":memory:")
    try:
        cols = ", ".join(f'"{h}" {"REAL" if k == "real" else "TEXT"} COLLATE NOCASE' for h, k in zip(table["header"], table["types"]))
        db.execute(f"CREATE TABLE t ({cols})")
        data = [[number(v) if k == "real" else None if v is None else str(v) for v, k in zip(r, table["types"])] for r in table["rows"]]
        db.executemany(f"INSERT INTO t VALUES ({', '.join('?' * len(table['header']))})", data)
        allowed = (sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION)
        db.set_authorizer(lambda what, *_: sqlite3.SQLITE_OK if what in allowed else sqlite3.SQLITE_DENY)
        db.set_progress_handler(lambda: 1, 5_000_000)
        return db.execute(sql).fetchall()
    except (sqlite3.Error, sqlite3.Warning, ValueError):
        return None
    finally:
        db.close()


def query(answer):
    """The query in an answer: from the first SELECT to the first semicolon, the end of its code block or the end."""
    found = re.search(r"\bselect\b.*", answer, re.S | re.I)
    return re.split(r";|```", found[0])[0].strip() if found else ""


def same(rows):
    return Counter(tuple(round(v, 4) if isinstance(v, (int, float)) else v if v is None else " ".join(v.lower().split()) for v in r) for r in rows)


def right(answer, case):
    got = result(query(answer), case["check"])
    return got is not None and same(got) == same(result(case["right"], case["check"]))
