"""Scores the replies that ask.py saved in replies.json.

Run with: python3 score.py
With scikit-learn installed, --classifier also trains a plain text classifier
on the same chats and scores that.
"""
import collections, json, os, random, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
NAMES = list(json.load(open(os.path.join(HERE, "data", "rulebook.json")))["steps"].values())
PATTERNS = {n: re.compile(r"[\W_]*".join(re.findall(r"[a-z]+", n.lower()))) for n in NAMES}
NO_DETAILS = {"Ask the Oracle", "Log Out/In", "Send Link", "Try Again", "Subscription Status", "Promo Code",
              "Make Password", "Instructions"}


def read(reply):
    """The first step named anywhere in the reply and all the text after it."""
    low = reply.lower()
    hits = [(m.start(), -m.end(), n) for n, p in PATTERNS.items() if (m := p.search(low))]
    if not hits:
        return None, ""
    _, end, name = min(hits)
    return name, low[-end:]


def words(s):
    return {w.strip(".") for w in re.findall(r"[a-z0-9@.]+", s.lower())} - {""}


def score(reply, right):
    """Is the step right? Is the whole line right? Extra words in the details do not count against a reply."""
    name, details = read(reply)
    want, want_details = read(right)
    step = name == want
    return step, step and (want in NO_DETAILS or words(want_details) <= words(details))


def interval(a, b, draws=10000):
    """95% interval of the mean of a - b, drawing the chats again with replacement."""
    rng, n = random.Random(0), len(a)
    d = [x - y for x, y in zip(a, b)]
    means = sorted(sum(rng.choices(d, k=n)) / n for _ in range(draws))
    return means[int(0.025 * draws)], means[int(0.975 * draws)]


def counting(train, test):
    """No model: after step X, pick the step that most often came next in the training chats."""
    after = collections.defaultdict(collections.Counter)
    for r in train:
        steps = ["start"] + [read(m["content"])[0] for m in r["messages"] if m["role"] == "assistant"]
        for x, y in zip(steps, steps[1:]):
            after[x][y] += 1
    last = lambda t: read(t["messages"][-2]["content"])[0] if len(t["messages"]) > 2 else "start"
    return [after[last(t)].most_common(1)[0][0] for t in test]


def classifier(train, test):
    """A plain text classifier trained on the same chats. It names the step but cannot fill in details."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline

    def text(ms):
        return "\n".join(("Step " + re.sub(r"\W", "", read(m["content"])[0]) if m["role"] == "assistant" else m["content"])
                         for m in ms if m["role"] != "system")

    xs, ys = [], []
    for r in train:
        for i, m in enumerate(r["messages"]):
            if m["role"] == "assistant":
                xs.append(text(r["messages"][:i]))
                ys.append(read(m["content"])[0])
    model = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
                          LogisticRegression(max_iter=1000, C=10))
    return list(model.fit(xs, ys).predict([text(t["messages"]) for t in test]))


def main():
    def rows(name):
        with open(os.path.join(HERE, "data", name)) as f:
            return [json.loads(line) for line in f]

    test, train = rows("test.jsonl"), rows("train.jsonl")
    with open(os.path.join(HERE, "replies.json")) as f:
        replies = json.load(f)
    replies["counting rule"] = counting(train, test)
    if "--classifier" in sys.argv[1:]:
        replies["text classifier"] = classifier(train, test)
    got = {}
    for k, v in replies.items():
        if len(v) != len(test):
            print(f"{k}: only {len(v)} of {len(test)} chats were asked")
        got[k] = [score(r, t["right"]) for r, t in zip(v, test)]
    for k, v in got.items():
        steps, lines = sum(a for a, _ in v), sum(b for _, b in v)
        # The last two name a step but cannot fill in its details.
        whole = "" if k in ("counting rule", "text classifier") else f"   whole line {lines:3} ({lines / len(v):.1%})"
        print(f"{k:16} right step {steps:3} of {len(v)} ({steps / len(v):.1%}){whole}")
        if whole and k != "after" and len(v) == len(got.get("after", [])):
            lo, hi = interval([b for _, b in got["after"]], [b for _, b in v])
            gap = sum(b for _, b in got["after"]) - lines
            print(f"{'':16} after is ahead on the whole line by {gap / len(v):.1%} (95% interval {lo:.1%} to {hi:.1%})")


if __name__ == "__main__":
    main()
