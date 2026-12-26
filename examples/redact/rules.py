"""Simple rules that black out private items: patterns for numbers and the names in train.csv.

Run with: python3 rules.py
"""
import re

from lib import places, score, table

# Patterns that need no word in front.
SHAPES = [
    r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+",  # mail
    r"(?:[0-9A-Fa-f]{2}[:-]){5}[0-9A-Fa-f]{2}",  # MAC address
    r"(?:[0-9A-Fa-f]{1,4}:){4,7}:?[0-9A-Fa-f]{1,4}",  # IPv6
    r"\d{1,3}(?:\.\d{1,3}){3}",  # IPv4
    r"\d{3}-\d{2}-\d{4}",  # social security number
    r"\d{4} \d{6} \d{5}",  # card with 15 digits
    r"\d{6}-\d{4}",
    r"(?:[0-9A-Fa-f]{1,4}:+){3,7}[0-9A-Fa-f]{1,4}",  # IPv6 with a gap
    r"\d{4}(?:[ -]?\d{4}){2}[ -]?\d{1,7}",  # card
    r"\+\d[\d ()-]{6,}\d",  # phone with a country
    r"\(\d{2,5}\)[ -]?\d{3,4}[ -]?\d{3,4}",  # phone
    r"\d{2,4}[-. ]\d{3,4}[-. ]\d{3,4}(?:[-. ]\d{2,4})?",
    r"[A-Z]{2,5}[-_]?\d[\w-]{4,}",  # codes such as BIO-7459236812
    r"\d{7,}",
    r"(?=\w*\d)(?=\w*[A-Za-z])\w{9,}",  # letters and digits mixed
    r"\d+[A-Za-z]? (?:[NSEW]\.? )?(?:[A-Z][\w']+ ){1,3}(?:St|Street|Ave|Avenue|Rd|Road|Dr|Drive|Ln|Lane|Blvd|Ct|Court|Way|Pl|Place|Trl|Trail|Cir|Circle|Loop|Hwy|Pkwy|Ter|Terrace)\b(?:\.? (?:[NSEW]{1,2}|(?:Apt|Suite|Unit|No)\.? \w+|#[\w-]+))?",
]
DATE = r"\d{4}-\d{2}-\d{2}|\d{1,2}[/.-]\d{1,2}[/.-]\d{2,4}|[A-Z][a-z]+ \d{1,2}, \d{4}|\d{1,2} [A-Z][a-z]+ \d{4}"
# A word that says that the next one is private.
BEFORE = [
    (r"(?:born(?: on)?|birth|DOB)\W{1,8}(?:is |was |of |on )?", DATE),
    (r"(?:password|PIN|CVV|user ?name|user ID|login|API key|plate(?: number)?|SWIFT(?: ?/? ?BIC)?(?: code)?|BIC|routing number|ID|account number|license number|record number|beneficiary number|identifier)\W{1,8}(?:number |code )?(?:is |was |of |as )?[\"'`]?",
     r"(?=\S*[\d._@!$])[^\s,;\"'`]{3,}|[A-Z]{6,11}|[A-Z\d]{1,4}(?:[- ][A-Z\d]{1,4}){1,2}\b|\d{3,}"),
    (r"(?:password)\W{1,8}(?:is )?[\"'`]?", r"[^\s,;\"'`]{4,}"),
    (r"(?:cookie)\W{1,8}(?:is |was )?[\"'`]?", r"\w+=[^\n\"'`]+?(?=[.,]? (?:is|was|has|for|and|with) |[.,]?(?:[\"'`\n]|$))"),
    (r"address(?:\*\*)?(?::| is| at)(?:\*\*)? ", r"\d+[\w /'-]*?[A-Z][\w '/#-]*|[A-Z][\w '.-]+,? \d+\w?"),
    (r"(?:I|I am|my name is|this is|Dear|Hello|Hi|guest|patient|employee|customer|owner|driver|signed by|submitted by|applicant|consumer|holder|student),? ", r"[A-Z][a-z][\w'-]+(?: [A-Z][\w'-]+)?(?=[,.\n]| is| was| has|'s|$)"),
    (r"", r"[A-Z][a-z][\w'-]+(?: [A-Z][\w'-]+)?(?=,? (?:who )?(?:was |is )?(?:born|residing|living|lives|resides|with (?:the )?(?:email|phone|date of birth|social|customer|employee)))"),
    (r"(?:Mr|Mrs|Ms|Dr)\.? ", r"[A-Z][\w'-]+(?: [A-Z][\w'-]+)?"),
    (r"(?:[Nn]ame)(?:\*\*)?(?::| is)(?:\*\*)? ", r"[A-Z][\w'-]+(?: [A-Z][\w'-]+)?"),
]


# Words that also name a field or a street and are no name of a person.
FIELDS = set("Street St Ave Avenue Rd Road Dr Drive Ln Lane Blvd Ct Court Way Pl Place First Last Name Address Number Email Phone North South East West".split())


def known_names(rows):
    """Words that are more often private than not when they start with a capital letter."""
    count = {}
    for text, private in rows:
        inside = places(text, private)
        for m in re.finditer(r"[A-Z][a-z'-]+", text):
            c = count.setdefault(m.group(), [0, 0])
            c[any(a <= m.start() and m.end() <= b for a, b in inside)] += 1
    return {w for w, (no, yes) in count.items() if yes > no and yes > 0} - FIELDS


def find(text, names):
    items = [m.group() for p in SHAPES for m in re.finditer(r"(?<![\w.])(?:" + p + r")(?!\w)", text)]
    items += [m.group(1).rstrip(".*") for before, value in BEFORE for m in re.finditer(r"(?i:(?<!\w)" + before + r")(" + value + ")", text)]
    # A known name and the word with a capital letter behind it.
    for m in re.finditer(r"[A-Z][\w'-]+(?: [A-Z][\w'-]+)*", text):
        words = m.group().split(" ")
        for i, w in enumerate(words):
            if w in names:
                items.append(" ".join(words[i:i + 2]))
                break
    return "\n".join(items) or "none"


if __name__ == "__main__":
    names, test = known_names(table("train.csv")), table("test.csv")
    right, safe = score(test, [find(t, names) for t, _ in test])
    print(f"rules: {right} of {len(test)} right, {safe} with nothing private left")
