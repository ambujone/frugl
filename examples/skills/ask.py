"""Asks any OpenAI-compatible model the rows of this job, with the task in words and examples.

Two uses. The first needs no key and no money: `frugl serve` the model you
downloaded, then ask it the sealed rows with finished examples in the prompt.
That is the "untrained with examples" number of the marks.

    frugl serve run/tune.frugl --tokenizer run/tokenizer.json &
    python3 ask.py --base-url http://127.0.0.1:8080/v1 --model frugl --out prompted.jsonl
    python3 score.py prompted.jsonl

The second compares with a large hosted model and costs money, so you decide:

    OPENAI_API_KEY=... python3 ask.py --base-url https://api.openai.com/v1 --model gpt-5 \
        --out hosted.jsonl --rows data/sealed-chat.jsonl

Nothing is sent anywhere unless you give --base-url. The rows are public job
adverts with names already replaced by the dataset.
"""

import argparse, json, os, sys, urllib.error, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")


def rows(path):
    out = []
    for line in open(path, encoding="utf-8"):
        row = json.loads(line)
        if "messages" in row:
            question = next(part["content"] for part in row["messages"] if part["role"] == "user")
            right = next(part["content"] for part in row["messages"] if part["role"] == "assistant")
        else:
            question, right = row["question"], row["answer"]
        out.append({"question": question, "right": right})
    return out


def prompt(count):
    """The task in words and, after it, finished examples from the training rows."""
    system = open(os.path.join(DATA, "system.txt"), encoding="utf-8").read().strip()
    if count:
        shown = [row for row in rows(os.path.join(DATA, "train.jsonl")) if row["right"] != "none"][: count - 1]
        shown += [row for row in rows(os.path.join(DATA, "train.jsonl")) if row["right"] == "none"][:1]
        system += "\n\nHere are finished examples.\n\n" + "\n\n".join(
            f"Sentence\n{row['question']}\nAnswer\n{row['right']}" for row in shown
        )
    return system


def ask(base_url, model, system, question, key, tokens):
    body = json.dumps(
        {
            "model": model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": question}],
            "temperature": 0,
            "max_tokens": tokens,
        }
    ).encode()
    request = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=body,
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
    )
    with urllib.request.urlopen(request, timeout=300) as answer:
        return json.load(answer)["choices"][0]["message"]["content"].strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", required=True, help="such as http://127.0.0.1:8080/v1")
    parser.add_argument("--model", default="frugl")
    parser.add_argument("--rows", default=os.path.join(DATA, "sealed-chat.jsonl"))
    parser.add_argument("--examples", type=int, default=5, help="finished examples in the prompt")
    parser.add_argument("--limit", type=int, help="ask only the first rows")
    parser.add_argument("--tokens", type=int, default=160)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    key = os.environ.get("OPENAI_API_KEY", "none")
    if args.base_url.startswith("https://") and key == "none":
        raise SystemExit("a hosted model needs OPENAI_API_KEY. Nothing was sent.")
    system = prompt(args.examples)
    asked = rows(args.rows)[: args.limit] if args.limit else rows(args.rows)
    with open(args.out, "w", encoding="utf-8") as out:
        for i, row in enumerate(asked, 1):
            try:
                given = ask(args.base_url, args.model, system, row["question"], key, args.tokens)
            except (urllib.error.URLError, TimeoutError) as error:
                raise SystemExit(f"row {i}: {error}")
            out.write(json.dumps({**row, "given": given}, ensure_ascii=False) + "\n")
            out.flush()
            if i % 50 == 0:
                print(f"  {i} of {len(asked)} rows", flush=True)
    print(f"wrote {args.out}. Score it: python3 score.py {args.out}")


if __name__ == "__main__":
    main()
