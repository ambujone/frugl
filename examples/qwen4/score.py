"""Scores the answers that two_t4.py saved and says if the job passed.

Run with: python3 score.py FOLDER
The folder holds test.jsonl, train.jsonl and answers.json. An answer is right
if the action and every detail are the same as the label (jobs/assistant/check.py).
"""
import collections, hashlib, json, math, os, random, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "jobs", "assistant"))
from check import right

SHA256 = "dedcec95803e6b5229cb8396829f3d6b988a7184b5902d3758ae1941f8dbccf1"  # of test.jsonl
FEWEST, PASS, AHEAD = 100, 60, 15  # rows, percent and points


def words(text):
    return re.findall(r"\w+", text.lower())


def rows(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def plain(train):
    """Answers without an AI: takes the action of the most similar training request, by counting words. The
    details are the longest texts that most training requests with this action and this text name as one."""
    count = collections.Counter(w for text, _ in train for w in set(words(text)))
    rare = lambda w: math.log((1 + len(train)) / (1 + count[w]))
    size = lambda ws: math.sqrt(sum(rare(w) ** 2 for w in ws)) or 1
    known = [(set(words(text)), *right.partition(": ")[::2]) for text, right in train]
    known = [(ws, size(ws), action, details) for ws, action, details in known]
    said_with = collections.defaultdict(list)
    for text, right in train:
        said_with[right.partition(": ")[0]].append(f" {' '.join(words(text))} ")
    names = collections.defaultdict(lambda: collections.defaultdict(collections.Counter))
    for _, _, action, details in known:
        for name, _, value in (d.partition(" = ") for d in details.split("; ") if d):
            names[action][tuple(words(value))][name] += 1

    def named(action, value):
        """Whether at least half of the requests that say it name it as a detail."""
        times = sum(names[action][value].values()) if value in names[action] else 0
        return times and 2 * times >= sum(f" {' '.join(value)} " in text for text in said_with[action])

    def answer(text):
        ws = set(words(text))
        action = max(known, key=lambda k: sum(rare(w) ** 2 for w in ws & k[0]) / k[1])[2]
        said, found, at = words(text), [], 0
        while at < len(said):
            end = next((e for e in range(len(said), at, -1) if named(action, tuple(said[at:e]))), None)
            if end:
                found.append(f"{names[action][tuple(said[at:end])].most_common(1)[0][0]} = {' '.join(said[at:end])}")
            at = end or at + 1
        return action + (": " + "; ".join(found) if found else "")

    return answer


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    folder = sys.argv[1]
    with open(f"{folder}/test.jsonl", "rb") as f:
        if hashlib.sha256(f.read()).hexdigest() != SHA256:
            sys.exit("test.jsonl is not the file that the marks name")
    test = rows(f"{folder}/test.jsonl")
    train = [(r["messages"][1]["content"], r["messages"][2]["content"]) for r in rows(f"{folder}/train.jsonl")]
    asked = {" ".join(words(c["input"])) for c in test}
    if any(" ".join(words(text)) in asked for text, _ in train):
        sys.exit("a test row is also in train.jsonl")
    with open(f"{folder}/answers.json", encoding="utf-8") as f:
        answers = json.load(f)
    if list(answers) not in (["untrained", "4 examples"], ["untrained", "4 examples", "trained"]):
        sys.exit("answers.json needs the answers of the model before training, with 4 examples and maybe after training")
    test = test[: min(map(len, answers.values()))]  # The rows that every way answered, in the order of the file.
    n = len(test)
    if n < FEWEST:
        sys.exit(f"only {n} rows have an answer from each. The marks need {FEWEST}")
    answer = plain(train)
    answers["no AI"] = [answer(c["input"]) for c in test]
    marks = {arm: [right(text, c) for text, c in zip(texts, test)] for arm, texts in answers.items()}
    for arm, got in marks.items():
        draws = sorted(sum(random.Random(i).choices(got, k=n)) for i in range(2000))
        print(f"{arm:11} {sum(got):3} of {n} right ({100 * sum(got) // n}%), 95% of new draws of the rows give {draws[50]} to {draws[1949]}")
    if "trained" not in marks:
        return
    got = sum(marks["trained"])
    best = max((m for arm, m in marks.items() if arm != "trained"), key=sum)
    ahead = got - sum(best)
    lead = [a - b for a, b in zip(marks["trained"], best)]
    draws = sorted(100 * sum(random.Random(i).choices(lead, k=n)) / n for i in range(2000))
    passed = 100 * got >= PASS * n and 100 * ahead >= AHEAD * n
    print(f"The marks are {PASS}% right and {AHEAD} points ahead of the best other way.")
    print(f"The trained model has {100 * got / n:.1f}% and is {100 * ahead / n:.1f} points ahead, "
          f"{draws[50]:.1f} to {draws[1949]:.1f} in 95% of new draws of the rows. The job {'passed' if passed else 'did not pass'}.")


if __name__ == "__main__":
    main()
