"""Scores the answers of a model on this job: micro F1 over the skill phrases.

`frugl score ... -o answers.jsonl` writes one line for each question with what
the model said. This reads that file and gives the F1 of the trained model and,
when the file has it, of the same model before training:

    python3 score.py answers.jsonl

A phrase counts only where it stands in the sentence word for word, the same
check that baseline.py gives the simple methods.
"""

import argparse, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "screen"))

import screen  # noqa: E402


def found(question, answer):
    """Where the phrases of an answer sit in the sentence.

    A phrase that is not in the sentence word for word still counts as one wrong
    answer, so a model that writes a paragraph pays for it, as a simple method
    would. It gets a place of its own that no right answer can have.
    """
    tokens = question.split()
    out, used = [], set()
    for number, phrase in enumerate((answer or "").split("\n")):
        phrase = phrase.strip(" -•\t")
        if not phrase or phrase.lower() == "none":
            continue
        words = phrase.split()
        where = None
        for start in range(len(tokens) - len(words) + 1):
            if tokens[start : start + len(words)] == words and not used & set(range(start, start + len(words))):
                where = (start, start + len(words), "skill")
                used |= set(range(start, start + len(words)))
                break
        out.append(where or (-1 - number, -1 - number, "made up"))
    return out


def score(path):
    rows = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
    golds = [found(row["question"], row["right"]) for row in rows]
    out = {"rows": len(rows), "phrases": sum(len(gold) for gold in golds)}
    for name, field in (("trained", "given"), ("untrained", "untrained")):
        if any(row.get(field) is not None for row in rows):
            said = [found(row["question"], row.get(field)) for row in rows]
            out[name] = round(100.0 * screen.spans(golds, said), 1)
            out[name + " said"] = sum(len(one) for one in said)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("answers", help="the file that frugl score wrote with -o")
    parser.add_argument("--out", help="write the numbers here as JSON")
    args = parser.parse_args()
    numbers = score(args.answers)
    print(f"{numbers['rows']} rows with {numbers['phrases']} skill phrases")
    for name in ("trained", "untrained"):
        if name in numbers:
            print(f"  {name:10} F1 {numbers[name]:5.1f}  ({numbers[name + ' said']} phrases given)")
    if args.out:
        with open(args.out, "w", encoding="utf-8") as out:
            json.dump(numbers, out, indent=1)


if __name__ == "__main__":
    main()
