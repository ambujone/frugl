"""Scores simple rules on the test of a table that prepare.py wrote.

Run with: pip install scikit-learn && python3 rules.py messages-300-1
With the file of `frugl score -o` after the name it scores that one too.
"""
import collections, csv, json, math, os, re, sys, warnings

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline, make_union
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import LinearSVC

# scikit-learn 1.10 renames C, which older versions need.
warnings.filterwarnings("ignore", message=".*'C' was deprecated", category=FutureWarning)

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
FIELDS = ("company", "date", "total")
COMMON = (
    "what is the a an of in did was were how many who which when where to does do and for by on that are it as "
    "with from at his her"
)
DATE = re.compile(
    r"\d{1,4}[-/. ]\d{1,2}[-/. ]\d{2,4}"
    r"|\d{1,2}[- ]?(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*[- ,]*\d{2,4}",
    re.I,
)
PRICE = re.compile(r"\d[\d,]*\.\d\d\b")


def jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def count_words(train, test):
    """A linear classifier on the words, the pairs of words and the letter groups of a text."""
    words = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
    letters = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True)
    learned = make_pipeline(make_union(words, letters), LinearSVC())
    learned.fit([r["text"] for r in train], [r["label"] for r in train])
    return learned.predict([r["text"] for r in test])


def stems(text):
    """The words of a text without common endings."""
    return [re.sub(r"(?<=\w{3})(ing|ed|es|s|ely|e|ly)$", "", w) for w in re.findall(r"\w+", text.lower())]


def shared_words(train, test):
    """Yes if the sentence has enough of the rare words of the question and fits its kind."""
    def halves(r):
        return re.search(r"Question: (.*)\nSentence: (.*)", r["text"], re.S).groups()
    having = collections.Counter(w for r in train for w in set(stems(" ".join(halves(r)))))
    common = set(stems(COMMON))
    def rare(some):
        return [math.log((len(train) + 1) / (having[w] + 0.5)) for w in sorted(some)]
    def numbers(r):
        question, sentence = halves(r)
        q, s = stems(question), stems(sentence)
        asked, pairs, given = set(q) - common, set(zip(q, q[1:])), set(s)
        both, asks = asked & given, question.lower()
        number = bool(re.search(r"\d", sentence))
        name = any(w.lower() not in asks for w in re.findall(r"\b[A-Z]\w+", sentence[1:]))
        when = bool(re.search(r"\bwhen\b|what year|how (many|much|long|old)|percent", asks))
        who = bool(re.search(r"\bwho\b|whose|where", asks))
        return [
            sum(rare(both)) / (sum(rare(asked)) or 1), len(both) / max(1, len(asked)), len(both),
            max(rare(asked - given), default=0), len(pairs & set(zip(s, s[1:]))) / max(1, len(pairs)),
            math.log(len(s) + 1), when and number, when and not number, who and name, who and not name,
        ]
    learned = make_pipeline(StandardScaler(), LogisticRegression())
    learned.fit([numbers(r) for r in train], [r["label"] for r in train])
    return learned.predict([numbers(r) for r in test])


def plain(text):
    """The letters and digits of a text."""
    return re.sub(r"\W", "", text.lower())


def best_lines(train, test):
    """Learns which line of a receipt has the company and which one the date."""
    def kind(r, line):
        words = plain(line)
        if len(words) > 3 and words in plain(r["company"]):
            return "company"
        return "date" if r["date"] and r["date"] in line and DATE.search(line) else "other"
    def lines_of(r):
        lines = r["text"].split("\n")
        return [
            {"line": "HERE " + re.sub(r"\d", "0", line), "before": " | ".join(lines[max(0, i - 2) : i]) or "START",
             "place": [i < k for k in (1, 2, 3, 4, 5, 6, 8, 10, 15)] + [i / len(lines), bool(DATE.search(line))]}
            for i, line in enumerate(lines)
        ]
    letters = TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 4), min_df=2, preprocessor=lambda x: x["line"].lower())
    words = TfidfVectorizer(min_df=2, preprocessor=lambda x: x["before"].lower())
    place = FunctionTransformer(lambda rows: csr_matrix(np.array([x["place"] for x in rows], float)))
    learned = make_pipeline(make_union(letters, words, place), LogisticRegression(C=10, max_iter=400))
    learned.fit([x for r in train for x in lines_of(r)], [kind(r, line) for r in train for line in r["text"].split("\n")])
    known = {plain(r["company"]): r["company"] for r in train}
    companies, dates = [], []
    for r in test:
        lines = r["text"].split("\n")
        sure = dict(zip(learned.classes_, learned.predict_proba(lines_of(r)).T))
        top = "".join(map(plain, lines[:8]))
        seen = max((c for c in known if len(c) > 5 and c in top), key=len, default=None)
        companies.append(known[seen] if seen else lines[int(sure["company"].argmax())])
        dated = [i for i, line in enumerate(lines) if DATE.search(line)]
        dates.append(DATE.search(lines[max(dated, key=lambda i: sure["date"][i])]).group() if dated else "")
    return companies, dates


def best_prices(train, test):
    """Learns which price of a receipt is the total: how often it is there, its size and the words near it."""
    def prices(r):
        lines = r["text"].upper().split("\n")
        found = [(i, p, float(p.replace(",", ""))) for i, line in enumerate(lines) for p in PRICE.findall(line)]
        count = collections.Counter(value for _, _, value in found)
        by_size = sorted(count, reverse=True)
        totals = [i for i, line in enumerate(lines) if "TOTAL" in line and "SUB" not in line]
        out = {}
        for i, price, value in found:
            near = " ".join(lines[max(0, i - 3) : i + 1])
            paid = any(z > 0 and y > value and abs(value + z - y) < 0.005 for y in count for z in count)
            numbers = [
                count[value], count[value] / len(found), value / (by_size[0] or 1), by_size.index(value),
                i / len(lines), value == 0, min((abs(i - t) for t in totals), default=50), paid,
            ] + [word in near for word in ("TOTAL", "ROUND", "CASH", "CHANGE", "GST", "TAX", "SUB")]
            out.setdefault(value, (price, []))[1].append(numbers)
        return [(price, [*np.max(rows, 0), *np.min(rows, 0)]) for price, rows in out.values()]
    learn = [(numbers, plain(price) == plain(r["total"])) for r in train for price, numbers in prices(r)]
    learned = RandomForestClassifier(300, min_samples_leaf=2, random_state=0).fit(*zip(*learn))
    totals = []
    for found in map(prices, test):
        sure = learned.predict_proba([numbers for _, numbers in found])[:, 1] if found else []
        totals.append(found[int(np.argmax(sure))][0] if found else "")
    return totals


def best_fields(train, test):
    rows = zip(*best_lines(train, test), best_prices(train, test))
    return [dict(zip(FIELDS, row)) for row in rows]


def show(name, given, test):
    if "label" in test[0]:
        right = sum(g == r["label"] for g, r in zip(given, test))
        print(f"{name}: {right} of {len(test)} right")
        return
    right = [[plain(str(g.get(k, ""))) == plain(r[k]) for k in FIELDS] for g, r in zip(given, test)]
    each = ", ".join(f"{k} {sum(column)}" for k, column in zip(FIELDS, zip(*right)))
    print(f"{name}: {sum(map(all, right))} of {len(test)} right in all fields ({each})")


def fields_of(answer):
    try:
        fields = json.loads(answer)
    except (TypeError, ValueError):
        return {}
    return fields if isinstance(fields, dict) else {}


def main():
    if len(sys.argv) not in (2, 3):
        sys.exit("name a table in data/, such as: python3 rules.py messages-300-1")
    name = sys.argv[1]
    if not os.path.exists(os.path.join(DATA, name + ".csv")):
        sys.exit(f"there is no table data/{name}.csv: run prepare.py first and name one without its ending, such as messages-300-1")
    with open(os.path.join(DATA, name + ".csv"), encoding="utf-8", newline="") as f:
        train = list(csv.DictReader(f))
    test = []
    for r in jsonl(os.path.join(DATA, name + ".test.jsonl")):
        _, asked, answer = [m["content"] for m in r["messages"]]
        test.append({"text": asked, **(json.loads(answer) if name.startswith("receipts") else {"label": answer})})
    if name.startswith("receipts"):
        common = {k: collections.Counter(r[k] for r in train).most_common(1)[0][0] for k in FIELDS}
        show("the most common answers", [common] * len(test), test)
        show("the best line for each field", best_fields(train, test), test)
    else:
        common = collections.Counter(r["label"] for r in train).most_common(1)[0][0]
        show("the most common answer", [common] * len(test), test)
        show("counting words", count_words(train, test), test)
        if name.startswith("answers"):
            show("words that both share", shared_words(train, test), test)
    if len(sys.argv) == 3:
        answers = jsonl(sys.argv[2])
        if [r.get("question") for r in answers] != [r["text"] for r in test]:
            sys.exit(f"{sys.argv[2]} answers another test: score with --test data/{name}.test.jsonl and -o")
        given = [r["given"] for r in answers]
        show("the model", [fields_of(g) for g in given] if name.startswith("receipts") else given, test)


if __name__ == "__main__":
    main()
