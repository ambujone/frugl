"""Blacks out what is private in a text, on your computer, and puts it back into the answer.

Run with: python3 redact.py --ai redact-ai letter.txt > safe.txt
Paste safe.txt into any AI, save its answer and get the names back:
          python3 redact.py --back letter.txt.private answer.txt
The private items stay in letter.txt.private on your computer.
"""
import argparse, json, os, re, subprocess, sys, tempfile

from lib import places, table

LONGEST = 350  # letters in one question, as in the training


def pieces(text, longest=LONGEST):
    """The text in parts that are as long as the texts of the training, cut after a line or a sentence."""
    out = [""]
    for part in re.findall(r".*?(?:\n+|(?<=[.!?])\s+|$)", text, re.S):
        while len(part) > longest:
            cut = part.rfind(" ", 1, longest) + 1 or longest
            out.append(part[:cut])
            part = part[cut:]
        if len(out[-1]) + len(part) > longest:
            out.append("")
        out[-1] += part
    return [p for p in out if p.strip()]


def ask(ai, texts, out):
    """One question for each text. The answers go to the file `out` as JSON lines."""
    with tempfile.TemporaryDirectory() as tmp:
        prompts = os.path.join(tmp, "prompts.jsonl")
        with open(prompts, "w", encoding="utf-8") as f:
            f.writelines(json.dumps({"prompt": t}, ensure_ascii=False) + "\n" for t in texts)
        subprocess.run([os.environ.get("FRUGL", "frugl"), "sample", f"{ai}/job.frugl", "--load", f"{ai}/learned.safetensors",
                        "--tokenizer", f"{ai}/tokenizer.json", "--prompts", prompts, "--temperature", "0", "--tokens", "200",
                        "-o", out, *os.environ.get("BACKEND", "").split()], check=True, stdout=sys.stderr)


def main():
    args = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    args.add_argument("file", nargs="?")
    args.add_argument("--ai", default="redact-ai", help="the folder that run.sh wrote (default: redact-ai)")
    args.add_argument("--back", metavar="PRIVATE", help="put the items of this file back into the text")
    args.add_argument("--test", metavar="CSV", help="ask all texts of a table and write the answers to -o")
    args.add_argument("-o", metavar="JSONL")
    args = args.parse_args()
    if args.test:
        return ask(args.ai, [t for t, _ in table(os.path.abspath(args.test))], args.o)
    if not args.file:
        sys.exit("Name a text file: python3 redact.py --ai redact-ai letter.txt")
    with open(args.file, encoding="utf-8") as f:
        text = f.read()
    if args.back:
        with open(args.back, encoding="utf-8") as f:
            for mark, item in json.load(f).items():
                text = text.replace(mark, item)
        return print(text, end="")

    found, parts, longest = "", pieces(text), LONGEST
    while parts:
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "answers.jsonl")
            ask(args.ai, parts, out)
            with open(out, encoding="utf-8") as f:
                answers = [json.loads(line) for line in f]
        found += "".join(a["text"] + "\n" for a in answers if a["end"] != "length")
        # An answer without an end lacks private items, so the AI gets those parts again in shorter ones.
        parts = [parts[a["line"] - 1] for a in answers if a["end"] == "length"]
        longest //= 2
        if parts and longest < 40:
            sys.exit(f"The AI finds no end for this part, so nothing is blacked out. Take it out of the file:\n{parts[0]}")
        parts = [short for part in parts for short in pieces(part, longest)]
    marks, safe, end = {}, "", 0
    for a, b in places(text, found):
        mark = marks.setdefault(text[a:b], f"[PRIVATE {len(marks) + 1}]")
        safe, end = safe + text[end:a] + mark, b
    with open(args.file + ".private", "w", encoding="utf-8") as f:
        json.dump({mark: item for item, mark in marks.items()}, f, indent=1, ensure_ascii=False)
        f.write("\n")
    print(safe + text[end:], end="")


if __name__ == "__main__":
    main()
