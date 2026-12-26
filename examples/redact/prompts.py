"""Writes the questions for the model before the training, with one of three prompts.

Run with: python3 prompts.py words|examples|advice ROWS.csv:FROM:TO > prompts.jsonl
"""
import json, sys

from lib import table

WORDS = """Copy every private item from the text, one on each line, exactly as it is written there. Private are: names of people, street addresses, mail addresses, phone and fax numbers, user names, dates of birth, passwords, PINs, API keys, cookies, IP and MAC addresses and every number or code of a person, account, card, document, device or vehicle.
Not private are: companies, cities, countries, jobs, web pages, times and dates that are not a birth date.
Write only the items and nothing else. If there is none write: none"""
ADVICE = """
Read the text from start to end and leave no private item out. A first name alone is private too. Keep a first and a last name together on one line. Copy the value and not the name of the field. Never explain."""


def prompt(style, shots):
    text = WORDS + (ADVICE if style == "advice" else "")
    if style != "words":
        for t, private in shots:
            text += f"\n\nText:\n{t}\nPrivate items:\n{private}"
    return text


if __name__ == "__main__":
    style, where = sys.argv[1:]
    name, start, end = where.split(":")
    shots = table("train.csv")[:8]
    for text, _ in table(name)[int(start):int(end)]:
        messages = [{"role": "system", "content": prompt(style, shots)}, {"role": "user", "content": "Text:\n" + text + "\nPrivate items:"}]
        print(json.dumps({"messages": messages}, ensure_ascii=False))
