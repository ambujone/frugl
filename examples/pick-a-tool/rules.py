"""The simple way without AI: count shared words to pick the tool and use patterns to fill in the arguments.

Run with: python3 rules.py practice
The patterns and LEAST were chosen on the practice rows.
"""
import math, re, sys
from collections import Counter

from score import report, rows

LEAST = 4  # A tool with a lower score than this does not fit.
STOP = set("a an the to of for i me my is it in on at and or you can please want need would like with that some find get "
           "could help looking am be by from this do have name whether".split())
NUMBERS = dict(zip("one two three four five six".split(), "123456"))
PLACE = r"((?:[A-Z][\w.]*,?\s?)+)"
DATE = re.compile(r"(?:the )?(\d{1,2}(?:st|nd|rd|th)(?: of (?:this month|\w+))?|(?:January|February|March|April|May|June|July|"
                  r"August|September|October|November|December) \d+(?:st|nd|rd|th)?|today|tomorrow|day after tomorrow|"
                  r"(?:next |this )?(?:Mon|Tues|Wednes|Thurs|Fri|Satur|Sun)day(?: next week)?)", re.I)
TIME = re.compile(r"\b(\d{1,2}(?::\d\d)? ?[ap]m|(?:quarter|half) past \w+|noon|morning|evening|afternoon)\b", re.I)


def words(text):
    text = re.sub(r"([a-z])([A-Z])", r"\1 \2", text).replace("_", " ").lower()
    return [re.sub(r"(ing|es|s|e|ed)$", "", w) for w in re.findall(r"[a-z]+", text) if w not in STOP]


def about(tool):
    params = tool["parameters"].get("properties", {})
    return 2 * words(tool["name"] + " " + tool["description"]) + [
        w for n, p in params.items() for w in words(f"{n} {p.get('description', '')} {' '.join(map(str, p.get('enum', [])))}")]


def arguments(text, tool):
    found = {}
    digits = " ".join(NUMBERS.get(w, w) for w in text.lower().split())
    for name, p in tool["parameters"].get("properties", {}).items():
        what, match = f"{name} {p.get('description', '')}".lower(), None
        if set(p.get("enum", [])) == {"True", "False"}:
            long = [w for w in words(name) if len(w) > 3]
            if long and all(w in words(text) for w in long):
                found[name] = "True"
        elif "enum" in p:
            value = next((v for v in p["enum"] if re.search(rf"\b{re.escape(str(v).lower())}\b", digits)), None)
            if value is not None:
                found[name] = value
        elif "date" in what:
            match = DATE.search(text)
        elif "time" in what:
            match = TIME.search(text)
        elif re.search("destination|arrive|to_", what):
            match = re.search(r"\bto " + PLACE, text)
        elif re.search("origin|depart|from", what):
            match = re.search(r"\bfrom " + PLACE, text)
        elif re.search("city|location|area|where", what):
            match = re.search(r"\b(?:in|at|near|around) " + PLACE, text)
        if match:
            found[name] = match[1].strip(" ,.")
    return found


def pick(cases):
    seen = Counter(w for r in cases for t in r["tools"] for w in set(about(t)))
    total = sum(len(r["tools"]) for r in cases)
    for r in cases:
        text, scores = r["messages"][-1]["content"], []
        for t in r["tools"]:
            count = Counter(about(t))
            size = 1.2 * (0.4 + 0.6 * sum(count.values()) / 50)  # BM25
            scores.append(sum(math.log(total / seen[w]) * count[w] * 2.2 / (count[w] + size) for w in set(words(text)) if w in count))
        best = max(range(len(scores)), key=scores.__getitem__)
        tool = r["tools"][best]
        yield None if scores[best] < LEAST else {"name": tool["name"], "arguments": arguments(text, tool)}


if __name__ == "__main__":
    for name in sys.argv[1:] or ["test"]:
        cases = rows(f"data/{name}.jsonl")
        report(f"rules on {name}", list(zip(pick(cases), [r["right"] for r in cases])))
