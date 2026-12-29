"""Rows that turn a question into a program of a query language, and how an answer is scored.

    python3 queries.py

writes train.jsonl, val.jsonl and test.jsonl to the folder `data`: 500 rows to learn from, 100 to try things on and 200
sealed ones. The language is KoPL. A program is a row of calls that each work on what the calls before them left:

    How many communes are in the Kingdom of Italy?
    Find(Kingdom of Italy) | Relate(country; backward) | FilterConcept(comune of Italy) | Count()

The rows are from KQA Pro by Shulin Cao and others, https://arxiv.org/abs/2007.03875, under CC BY-SA 4.0,
https://creativecommons.org/licenses/by-sa/4.0/, in the copy https://huggingface.co/datasets/drt/kqa_pro.
"""
import json, os, random, re, subprocess

DATA = "https://huggingface.co/datasets/drt/kqa_pro/resolve/0b26da66cec9a4d1e42bde3560aeae9f89f6433b/"
LEARN, PRACTICE, TEST, SEED = 500, 100, 200, 20261229
LONGEST = 420  # letters of a question and its program, which fit in 168 tokens with the prompt

# What the model reads after the training, and before it, with the finished examples.
TAUGHT = "Write the question as a KoPL program."
SYSTEM = """Write the question as a KoPL program for a knowledge base with the names of Wikidata. Answer with the program alone, on one line, its calls separated by " | ". Each call works on what the calls before it left. A program that joins two sets writes the calls of both, one after the other, and then And, Or, SelectBetween or QueryRelation.

FindAll()  all entities
Find(name)  the entities with that name
FilterConcept(concept)  those of a kind
FilterStr(attribute; text)  FilterNum(attribute; number with its unit; op)  FilterYear(attribute; year; op)  FilterDate(attribute; yyyy-mm-dd; op)  those whose attribute compares so, op is =, !=, < or >
QFilterStr(qualifier; text)  QFilterNum(qualifier; number; op)  QFilterYear(qualifier; year; op)  QFilterDate(qualifier; date; op)  the same for a qualifier of the fact that the call before used
Relate(relation; forward or backward)  the entities that a relation leads to, forward from subject to object
And()  Or()  the entities in both sets or in one of them
What()  the names of the entities
Count()  how many there are
SelectBetween(attribute; less or greater)  which one of two entities has less or more
SelectAmong(attribute; smallest or largest)  which entity of a set has the least or the most
QueryAttr(attribute)  the value of an attribute
QueryAttrUnderCondition(attribute; qualifier; value)  its value where a qualifier has a value
QueryAttrQualifier(attribute; value; qualifier)  the qualifier of an attribute with a value
QueryRelation()  the relation from the first entity to the second
QueryRelationQualifier(relation; qualifier)  a qualifier of the relation between two entities
VerifyStr(text)  VerifyNum(number; op)  VerifyYear(year; op)  VerifyDate(date; op)  whether the value before compares so"""

PAIRS = ("And", "Or", "SelectBetween", "QueryRelation", "QueryRelationQualifier")


def tree(program):
    """A program as nested calls, or None if it is none. The two sides of And and Or have no order."""
    left = []
    # A model may write it in a code block, begin or end it with a separator or end it with a full stop.
    program = re.sub(r"^```\w*\s|```$", "", program.strip()).strip("`| \n").removesuffix(".")
    for call in program.split(" | "):
        found = re.fullmatch(r"\s*(\w+)\((.*)\)\s*", call, re.S)
        if not found:
            return None
        name, inputs = found[1], tuple(" ".join(x.split()).casefold() for x in found[2].split(";"))
        takes = 0 if name in ("Find", "FindAll") else 2 if name in PAIRS else 1
        if len(left) < takes:
            return None
        sides = left[len(left) - takes:]
        del left[len(left) - takes:]
        left.append((name, inputs, *(sorted(sides, key=repr) if name in ("And", "Or") else sides)))
    return left[0] if len(left) == 1 else None


def right(answer, row):
    """Whether an answer is the same program."""
    got = tree(answer)
    return got is not None and got == tree(row["right"])


def words(text):
    return re.findall(r"\w+", text.casefold())


def nearest(train):
    """A function that gives the n rows to learn from that share the most words with a question, the nearest first."""
    known = [(set(words(r["input"])), r) for r in train]

    def find(text, n):
        asked = set(words(text))
        return [r for _, r in sorted(known, key=lambda k: -len(k[0] & asked) / len(k[0] | asked))[:n]]

    return find


def masked(text):
    """A question without its names and numbers, and those in order."""
    pattern = r"\d[\d.,:/-]*\w*|(?<=\s)[A-Z][\w'.-]*(?:\s+(?:of|the|and|de)?\s*[A-Z\d][\w'.-]*)*"
    return re.sub(pattern, "_", text), [m.strip(" ?.,") for m in re.findall(pattern, text)]


def filler(train):
    """The method without an AI: the program of the nearest question with the names and numbers of this one."""
    find = nearest([{**r, "input": masked(r["input"])[0], "names": masked(r["input"])[1]} for r in train])

    def answer(text):
        plain, names = masked(text)
        row = find(plain, 1)[0]
        program = row["right"]
        for i, old in enumerate(row["names"]):
            program = program.replace(old, f"\0{i}\0")
        for i, old in enumerate(row["names"]):
            program = program.replace(f"\0{i}\0", names[i] if i < len(names) else old)
        return program

    return answer


def load(folder):
    """The rows to learn from, the ones to try things on and the sealed ones."""
    os.makedirs(folder, exist_ok=True)
    both = []
    for name in ("train.json", "val.json"):
        path = f"{folder}/{name}"
        if not os.path.exists(path):
            # curl tries again when Hugging Face says that there were too many requests.
            subprocess.run(["curl", "-fsSL", "--retry", "8", "-o", path + ".part", DATA + name], check=True)
            os.replace(path + ".part", path)
        with open(path, encoding="utf-8") as f:
            rows = [{"input": " ".join(r["question"].split()), "right": " | ".join(f"{p['function']}({'; '.join(p['inputs'])})" for p in r["program"])}
                    for r in json.load(f)]
        rows = [r for r in rows if len(r["input"]) + len(r["right"]) <= LONGEST and tree(r["right"])]
        random.Random(SEED).shuffle(rows)
        both.append(rows)
    learn, kept = both[0], both[1][: TEST + PRACTICE]
    # No row to learn from shares 80% of its words with a sealed one.
    asked = [set(words(r["input"])) for r in kept]
    near = lambda a: any(len(a & b) >= 0.8 * len(a | b) for b in asked)
    learn = [r for r in learn[: 2 * LEARN] if not near(set(words(r["input"])))][:LEARN]
    return learn, kept[TEST:], kept[:TEST]


def main():
    here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
    for name, rows in zip(("train", "val", "test"), load(here)):
        with open(f"{here}/{name}.jsonl", "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        print(f"{len(rows)} rows in data/{name}.jsonl")


if __name__ == "__main__":
    main()
