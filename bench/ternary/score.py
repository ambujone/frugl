#!/usr/bin/env python3
"""Count right answers.

    python3 score.py predictions.jsonl [--data DIR] [--rows N]

predictions.jsonl: one {"id": "test-0", "answer": "..."} a line. A missing row counts as wrong.
--rows N lets the nearest-example method see only the first N training rows.
"""
import argparse, json, math, os, re
from collections import Counter, defaultdict


class Nearest:
    """TF-IDF over words and word pairs, cosine."""

    def __init__(self, texts):
        c = [Counter(self.feats(t)) for t in texts]
        df = Counter(w for x in c for w in x)
        self.n = len(texts)
        self.idf = {w: math.log((self.n + 1) / (k + 1)) + 1 for w, k in df.items()}
        self.inv = defaultdict(list)
        for i, x in enumerate(c):
            z = math.sqrt(sum((n * self.idf[w]) ** 2 for w, n in x.items())) or 1.0
            for w, n in x.items():
                self.inv[w].append((i, n * self.idf[w] / z))

    @staticmethod
    def feats(s):
        t = re.findall(r"\w+|[^\w\s]", s.lower())
        return t + [a + " " + b for a, b in zip(t, t[1:])]

    def top(self, text, k):
        s = [0.0] * self.n
        for w, n in Counter(self.feats(text)).items():
            for i, x in self.inv.get(w, ()):
                s[i] += n * self.idf[w] * x
        return sorted(range(self.n), key=lambda i: (-round(s[i], 9), i))[:k]


def clean(a):
    a = a.split("</think>")[-1].replace("```", " ").replace("`", " ")
    a = re.sub(r"^\s*(command|output|answer)\s*:", "", a, flags=re.I)
    return re.sub(r"\s*([\[\](),])\s*", r"\1", " ".join(a.split())).strip()


def loose(a):
    """Same function, attributes and values, any order, any letter case."""
    a = clean(a).lower()
    f, _, body = a.partition("(")
    return f, tuple(sorted((k, tuple(sorted(v.split(",")))) for k, v in re.findall(r"(\w+)\[(.*?)\]", body)))


def rows(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def report(name, want, got):
    n = len(want)
    e = sum(clean(got.get(i, "")) == clean(w) for i, w in want.items())
    o = sum(loose(got.get(i, "")) == loose(w) for i, w in want.items())
    f = sum(loose(got.get(i, ""))[0] == loose(w)[0] for i, w in want.items())
    print("%-28s right %3d of %d (%.1f%%)   any order %3d   function right %3d" % (name, e, n, 100 * e / n, o, f))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("predictions", nargs="?")
    p.add_argument("--data", default=os.path.dirname(os.path.abspath(__file__)))
    p.add_argument("--rows", type=int)
    a = p.parse_args()
    test = rows(os.path.join(a.data, "test.jsonl"))
    train = rows(os.path.join(a.data, "train.jsonl"))[: a.rows]
    text = lambda r: r["messages"][0]["content"].split("\nSentence: ")[-1]
    ans = lambda r: r["messages"][1]["content"]
    want = {r["id"]: ans(r) for r in test}
    if a.predictions:
        report("predictions", want, {str(r["id"]): r["answer"] for r in rows(a.predictions)})
    near = Nearest([text(r) for r in train])
    report("nearest example (%d rows)" % len(train), want, {r["id"]: ans(train[near.top(text(r), 1)[0]]) for r in test})
    common = Counter(map(ans, train)).most_common(1)[0][0]
    report("most common answer", want, {i: common for i in want})


if __name__ == "__main__":
    main()
