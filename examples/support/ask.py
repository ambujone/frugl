"""Asks a model that `frugl serve` runs for the next step of each test chat.

Run with: python3 ask.py ROW [--port 8080] [--limit N]
The replies go to replies.json, one list for each row. The rows are:
  after           the fine-tuned model, with no rulebook in the prompt
  before          the same prompt for the model as downloaded
  rulebook        the whole rulebook in the prompt (about 15,900 tokens)
  page            only the right page, picked with the answer key
  page-and-chats  the right page and 3 finished chats of the same kind
"""
import argparse, json, os, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROWS = ("after", "before", "rulebook", "page", "page-and-chats")


def messages(item, row, book):
    """The messages of a test chat with the shop's rules added to the system message."""
    extra = []
    if row == "rulebook":
        extra.append("Follow the shop's rulebook:\n\n" + "\n\n".join(book["pages"].values()))
    if row in ("page", "page-and-chats"):
        extra.append("Follow this page of the shop's rulebook:\n\n" + book["pages"][item["page"]])
    if row == "page-and-chats":
        extra.append("These are 3 finished chats with the same kind of problem. Each step is marked.")
        extra += [f"Chat {i}:\n{c}" for i, c in enumerate(book["solved"][item["page"]], 1)]
        # Three ways to word each prompt were tried on other chats. This one
        # got better with the advice and the rest did not.
        extra.append("Your earlier replies are the steps already taken. Do not repeat them. The steps of a page go in "
                     "order. Write the first step that is not taken yet and that fits what the customer said.")
    system, *rest = item["messages"]
    return [{"role": "system", "content": "\n\n".join([system["content"]] + extra)}] + rest


def main():
    args = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    args.add_argument("row", choices=ROWS)
    args.add_argument("--port", type=int, default=8080)
    args.add_argument("--limit", type=int, help="ask only the first N chats")
    args = args.parse_args()

    with open(os.path.join(HERE, "data", "test.jsonl")) as f:
        test = [json.loads(line) for line in f][:args.limit]
    with open(os.path.join(HERE, "data", "rulebook.json")) as f:
        book = json.load(f)
    texts = []
    for item in test:
        body = {"messages": messages(item, args.row, book), "temperature": 0, "max_tokens": 60}
        r = urllib.request.Request(f"http://127.0.0.1:{args.port}/v1/chat/completions", json.dumps(body).encode(),
                                   {"Content-Type": "application/json"})
        with urllib.request.urlopen(r, timeout=600) as reply:
            texts.append(json.load(reply)["choices"][0]["message"]["content"] or "")
        if len(texts) % 50 == 0 or len(texts) == len(test):
            print(f"{len(texts)} of {len(test)}", flush=True)

    path = os.path.join(HERE, "replies.json")
    replies = {}
    if os.path.exists(path):
        with open(path) as f:
            replies = json.load(f)
    replies[args.row] = texts
    with open(path, "w") as f:
        json.dump(replies, f, indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
