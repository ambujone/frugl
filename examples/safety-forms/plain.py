"""The rival without an AI: a linear classifier for each field that counts words and pairs of words.

Run with: python3 plain.py SET        SET is dev or test. It writes data/SET-plain.replies.jsonl
It needs scikit-learn.
"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from check import FIELDS, read
from lib import rows


def codes(job):
    field, texts, answers, ask = job
    words = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    model = LinearSVC(C=0.5, random_state=0).fit(words.fit_transform(texts), [read(a)[field] for a in answers])
    return model.predict(words.transform(ask))


def main():
    os.chdir(HERE)
    train, cases = rows("data/train.jsonl"), rows(f"data/{sys.argv[1]}.jsonl")
    texts = [r["messages"][1]["content"] for r in train]
    answers = [r["messages"][2]["content"] for r in train]
    with ProcessPoolExecutor() as pool:
        found = list(pool.map(codes, [(f, texts, answers, [c["input"] for c in cases]) for f in FIELDS]))
    with open(f"data/{sys.argv[1]}-plain.replies.jsonl", "w", encoding="utf-8") as f:
        for i, c in enumerate(cases):
            text = "\n".join(f"{name} {found[k][i]}" for k, name in enumerate(FIELDS))
            f.write(json.dumps({"id": c["id"], "text": text}) + "\n")


if __name__ == "__main__":
    main()
