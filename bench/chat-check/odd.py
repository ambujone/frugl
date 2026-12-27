"""The learned tokens of 18 odd chats: python odd.py FOLDER PART

Reads odd_chats.json: tools, several replies in a row, an empty reply, a chat
that starts with a reply, line breaks of Windows and more. Compares the example
chat_tokens of frugl with transformers and with the function of Unsloth itself.
PART is 0 to 3, so that four run at once.
"""

import subprocess, sys

from killtest import *

ROOT = __file__.rsplit("/bench/", 1)[0]
FRUGL = ROOT + "/target/release/examples/chat_tokens"
CHATS = json.load(open(ROOT + "/bench/chat-check/odd_chats.json"))
MODELS = json.load(open(W + "/models.json"))
part = int(sys.argv[2])
count = {"tokens": [0, 0], "Unsloth": [0, 0]}
for model in MODELS[part::4]:
    tk = tokenizer(model["dir"])
    tk.chat_template = open(model["dir"] + "/chat_template.jinja").read()
    try:
        learn = train_on_responses_only(None, tokenizer=tk, return_function=True)
    except Exception:
        learn = None
    for name, chat in CHATS.items():
        messages, tools = chat["messages"], chat.get("tools")
        try:
            want = ids(tk, messages, tools=tools)
            text = tk.apply_chat_template(messages, tools=tools, tokenize=False)
        except Exception:
            continue  # The template refuses the chat.
        file = f"{W}/odd_{part}.json"
        json.dump(chat, open(file, "w"))
        out = subprocess.run([FRUGL, model["dir"], file], capture_output=True, text=True)
        got = json.loads(out.stdout) if out.returncode == 0 else None
        same = got is not None and got["train"] == want
        count["tokens"][0] += same
        count["tokens"][1] += 1
        if not same:
            print(model["id"], name, "other tokens", out.stderr[:200])
        if learn is None or got is None:
            continue
        first = bool(tk.bos_token) and text.startswith(tk.bos_token)
        row = list(tk(text, add_special_tokens=not first)["input_ids"])
        mask = [int(x != -100) for x in learn({"input_ids": [row]})["labels"][0]]
        view = got["views"].get("Unsloth", {"tokens": row, "learned": [0] * len(row)})
        same = view["tokens"] == row and view["learned"] == mask
        count["Unsloth"][0] += same
        count["Unsloth"][1] += 1
        if not same:
            print(model["id"], name, "other learned tokens")
print("same", count)
