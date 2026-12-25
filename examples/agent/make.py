"""Writes shop.db and the tasks: train.jsonl, val.jsonl with other questions of
the same kinds and heldout.jsonl with kinds of questions that are in neither.
The people, goods and numbers are made up for this example."""
import itertools
import json
import random
import sqlite3
from pathlib import Path

HERE = Path(__file__).parent
R = random.Random(7)
GOODS = {
    "fruit": "apples pears plums cherries grapes lemons mangoes figs",
    "tools": "hammers saws pliers wrenches drills chisels clamps files",
    "clothes": "shirts socks scarves gloves hats belts jackets boots",
    "toys": "kites puzzles marbles robots dolls yoyos drums blocks",
    "stationery": "pencils rulers notebooks erasers staplers markers envelopes folders",
}
PEOPLE = "Ada Ben Cleo Dan Eva Finn Gita Hugo Iris Jon Kira Leo Mona Nils Olga Paul".split()
CITIES = "Oslo Lima Cairo Kyoto Quito Turin Accra Perth".split()

# Each kind of question with the query that answers it.
TRAIN = {
    "price": (["What is the price of {P}?", "How much do {P} cost?"],
              "select price from products where name='{P}'"),
    "stock": (["How many {P} are in stock?", "What is the stock of {P}?"],
              "select stock from products where name='{P}'"),
    "category": (["Which category do {P} belong to?", "What category are {P} in?"],
                 "select category from products where name='{P}'"),
    "count_category": (["How many products are in the category {C}?"],
                       "select count(*) from products where category='{C}'"),
    "dearest": (["Which product in the category {C} has the highest price?"],
                "select name from products where category='{C}' order by price desc limit 1"),
    "count_city": (["How many orders went to {T}?"],
                   "select count(*) from orders where city='{T}'"),
    "sum_customer": (["What is the total quantity that {W} ordered?"],
                     "select sum(quantity) from orders where customer='{W}'"),
}
HELDOUT = {
    "least_stock": (["Which product in the category {C} has the lowest stock?"],
                    "select name from products where category='{C}' order by stock limit 1"),
    "count_customer": (["How many orders did {W} place?"],
                       "select count(*) from orders where customer='{W}'"),
    "sum_product": (["How many {P} were ordered in total?"],
                    "select sum(quantity) from orders where product='{P}'"),
    "largest_order": (["What is the largest quantity in a single order from {T}?"],
                      "select max(quantity) from orders where city='{T}'"),
    "avg_price": (["What is the average price of products in the category {C}?"],
                  "select avg(price) from products where category='{C}'"),
    "count_price": (["How many products cost more than {N}?"],
                    "select count(*) from products where price>{N}"),
    "two_filters": (["How many orders did {W} send to {T}?"],
                    "select count(*) from orders where customer='{W}' and city='{T}'"),
    "value": (["What is the value of all {P} in stock, price times stock?"],
              "select price*stock from products where name='{P}'"),
}


def shop():
    products = [
        (name, category, price, stock)
        for category, names in GOODS.items()
        for name, price, stock in zip(names.split(), R.sample(range(3, 98), 8), R.sample(range(5, 400), 8))
    ]
    orders = [(R.choice(PEOPLE), R.choice(products)[0], R.randint(1, 30), R.choice(CITIES)) for _ in range(240)]
    (HERE / "shop.db").unlink(missing_ok=True)
    db = sqlite3.connect(HERE / "shop.db")
    db.execute("create table products(name, category, price, stock)")
    db.execute("create table orders(customer, product, quantity, city)")
    db.executemany("insert into products values(?,?,?,?)", products)
    db.executemany("insert into orders values(?,?,?,?)", orders)
    db.commit()
    return db, [p[0] for p in products]


def tasks(db, kinds, values):
    """Every question of each kind in a random order, with its answer."""
    out = {}
    for kind, (texts, query) in kinds.items():
        rows = out[kind] = []
        for text in texts:
            keys = [k for k in values if "{" + k + "}" in text]
            for picked in itertools.product(*(values[k] for k in keys)):
                fill = dict(zip(keys, picked))
                answer = db.execute(query.format(**fill)).fetchone()[0]
                if answer is not None:
                    rows.append({"prompt": text.format(**fill), "answer": answer, "kind": kind})
    for rows in out.values():
        R.shuffle(rows)
    return out


def write(name, rows):
    R.shuffle(rows)
    (HERE / name).write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"{name}: {len(rows)} tasks of {len({r['kind'] for r in rows})} kinds")


db, names = shop()
values = {"P": names, "C": list(GOODS), "W": PEOPLE, "T": CITIES, "N": range(10, 90, 4)}
known, new = tasks(db, TRAIN, values), tasks(db, HELDOUT, values)
val = {kind: max(1, len(rows) // 4) for kind, rows in known.items()}
write("val.jsonl", [r for kind, rows in known.items() for r in rows[: val[kind]]])
write("train.jsonl", [r for kind, rows in known.items() for r in rows[val[kind] :][:24]])
write("heldout.jsonl", [r for rows in new.values() for r in [r for r in rows if r["answer"] != 0][:40]])
