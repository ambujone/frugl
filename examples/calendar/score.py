"""Scores the answers of the calendar job.

    python3 examples/calendar/score.py answers.json    # the answers of your model
    python3 examples/calendar/score.py --simple        # methods without an AI, on dev and test

answers.json is {"a name": ["the answer to the first row of data/test.jsonl", ...]}.
An answer is right if it is the same program as the right one. The spaces, a
code fence or the word "Program:" before it and the order in a list of
conditions do not count.
"""
import collections, difflib, json, math, os, random, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
PASS, AHEAD = 60, 15  # percent and points, the marks of the run on a T4


def rows(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def tree(program):
    """The program as nested tuples, with the conditions of `&` in one sorted list. None if it is not one whole program."""
    open_, whole = [[]], re.sub(r'"(?:[^"\\]|\\.)*"|[^\s()"]+|[()\s]', "", program) == ""
    for word in re.findall(r'"(?:[^"\\]|\\.)*"|[()]|[^\s()"]+', program):
        if word == "(":
            open_.append([])
        elif word == ")":
            if len(open_) == 1:
                return None
            done = open_.pop()
            if done and done[0] == "&":
                flat = [x for part in done[1:] for x in (part[1:] if isinstance(part, tuple) and part[:1] == ("&",) else [part])]
                done = ["&", *sorted(flat, key=repr)]
            open_[-1].append(tuple(done))
        else:
            open_[-1].append(word)
    return open_[0][0] if whole and len(open_) == 1 and len(open_[0]) == 1 else None


def right(answer, program):
    text = re.sub(r"^.*</think>", "", answer, flags=re.S)
    fence = re.search(r"```\w*\n(.*?)\n?```", text, re.S)
    got = tree(re.sub(r"^\s*Program:", "", fence[1] if fence else text))
    return got is not None and got == tree(program)


class Nearest:
    """Finds the requests that share the most rare pieces of 2 to 5 letters with a new one."""

    def __init__(self, known):
        self.known, count = known, collections.Counter()
        sets = [self.pieces(r["input"]) for r in known]
        for s in sets:
            count.update(s)
        self.rare = {p: math.log(len(known) / n) + 1 for p, n in count.items()}
        self.holds = collections.defaultdict(list)
        for i, s in enumerate(sets):
            size = math.sqrt(sum(self.rare[p] ** 2 for p in s))
            for p in s:
                self.holds[p].append((i, self.rare[p] / size))

    @staticmethod
    def pieces(text):
        return {w[i : i + n] for word in re.findall(r"\w+", text.lower()) for w in [f" {word} "] for n in (2, 3, 4, 5) for i in range(len(w) - n + 1)}

    def __call__(self, text, n=1):
        score = collections.Counter()
        for p in self.pieces(text):
            for i, w in self.holds.get(p, ()):
                score[i] += w * self.rare[p]
        return [self.known[i] for i, _ in sorted(score.items(), key=lambda s: (-s[1], s[0]))[:n]]


def fill(near, text):
    """The program of the nearest request with the names, days and numbers of the new one put in the same places."""
    old, new = (re.findall(r"\w+|[^\w\s]", t) for t in (near["input"], text))
    change = {}
    for kind, a, b, c, d in difflib.SequenceMatcher(None, [w.lower() for w in old], [w.lower() for w in new], False).get_opcodes():
        if kind == "replace":
            change.setdefault(" ".join(old[a:b]).lower(), " ".join(new[c:d]))
            if b - a == d - c:
                for x, y in zip(old[a:b], new[c:d]):
                    change.setdefault(x.lower(), y)
    if not change:
        return near["right"]

    def put(found):
        word = change[found[0].lower()]
        return word[:1].upper() + word[1:] if found[0][:1].isupper() else word

    names = "|".join(re.escape(w) for w in sorted(change, key=len, reverse=True))
    return re.sub(rf"(?<!\w)(?:{names})(?=\W|L\b|$)", put, near["right"], flags=re.I)


def simple(known, test):
    """The answers of the methods without an AI."""
    nearest, often = Nearest(known), collections.Counter(r["right"] for r in known).most_common(1)[0][0]
    near = [nearest(c["input"])[0] for c in test]
    return {"most frequent program": [often] * len(test), "nearest request": [n["right"] for n in near],
            "nearest request, filled": [fill(n, c["input"]) for n, c in zip(near, test)]}


def show(answers, test):
    marks = {}
    for arm, texts in answers.items():
        marks[arm] = got = [right(t, c["right"]) for t, c in zip(texts, test)]
        draws = sorted(100 * sum(random.Random(i).choices(got, k=len(got))) / len(got) for i in range(2000))
        print(f"{arm:24} {sum(got):3} of {len(got)} right ({100 * sum(got) / len(got):.1f}%), {draws[50]:.1f} to {draws[1949]:.1f} in 95% of new draws")
    return marks


def main():
    known, test = rows(f"{HERE}/data/known.jsonl"), rows(f"{HERE}/data/test.jsonl")
    if sys.argv[1:] == ["--simple"]:
        for name in ("dev", "test"):
            some = rows(f"{HERE}/data/{name}.jsonl")
            print(f"{name}, {len(known)} requests to look at")
            show(simple(known, some), some)
        return
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    with open(sys.argv[1], encoding="utf-8") as f:
        answers = json.load(f)
    test = test[: min(map(len, answers.values()))]  # The rows that every way answered.
    marks = show({**simple(known, test), **answers}, test)
    if not {"task in words", "4 nearest examples", "trained"} <= marks.keys():
        return
    share = {arm: 100 * sum(m) / len(m) for arm, m in marks.items()}
    best = max(s for arm, s in share.items() if arm != "trained")
    passed = share["trained"] >= PASS and share["trained"] - best >= AHEAD and not any(marks["task in words"])
    print(f"The marks: {PASS}% right, {AHEAD} points ahead of the best other way and none right before with the task in words.")
    print(f"The trained model has {share['trained']:.1f}% and is {share['trained'] - best:.1f} points ahead. The job {'passed' if passed else 'did not pass'}.")


if __name__ == "__main__":
    main()
