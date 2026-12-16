"""Downloads the ABCD support chats and turns them into training chats and
held-out tests.

ABCD is by ASAPP Research under the MIT licence. The files go to source/ and
the result to data/. Run with: python3 prepare.py
"""
import collections, gzip, hashlib, json, os, random, re, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
SRC, OUT = os.path.join(HERE, "source"), os.path.join(HERE, "data")
ABCD = "https://raw.githubusercontent.com/asappresearch/abcd/6b8700ce67c6b37b062dd7a60abc76d7ef832a97"
FILES = {"LICENSE": "LICENSE", "guidelines.json": "data/guidelines.json", "ontology.json": "data/ontology.json",
         "abcd_v1.1.json.gz": "data/abcd_v1.1.json.gz"}
# The SHA-256 of the files that the README's numbers come from.
TESTED = {
    "train.jsonl": "cd52b857c906c5e50d1851c0206f0a0767f0864d2e8b384367506f22093f4df0",
    "test.jsonl": "d1245d3aa84144302c3840a13cfb2f2b17741e70f0f6a9f3a3dddc82aee8d009",
    "rulebook.json": "b859c26029115de7ac8c26f6cf62e1a6f49aad972afd3faa44049f7a28f35ade",
}
SEED = 20261216
TRAIN_CHATS, VAL_CHATS, TEST_CHATS = 6000, 80, 400

# The 20 buttons of the support system, with the names that the shop's rulebook uses.
STEPS = {
    "pull-up-account": "Pull up Account", "verify-identity": "Verify Identity",
    "validate-purchase": "Validate Purchase", "membership": "Membership Privileges",
    "ask-the-oracle": "Ask the Oracle", "record-reason": "Record Reason",
    "enter-details": "Enter Details", "shipping-status": "Shipping Status",
    "subscription-status": "Subscription Status", "update-order": "Update Order",
    "update-account": "Update Account", "offer-refund": "Offer Refund",
    "promo-code": "Promo Code", "make-purchase": "Make Purchase",
    "make-password": "Make Password", "send-link": "Send Link",
    "notify-team": "Notify Internal Team", "try-again": "Try Again",
    "log-out-in": "Log Out/In", "instructions": "Instructions",
}
PROMPT = (
    "You help the support agents of an online clothes shop. Read the chat and write the one step to take "
    "next in the support system. Write only the name of the step and then its details from the chat. "
    "For example: Pull up Account: Jane Doe\n"
    "The steps are: " + ", ".join(STEPS.values()) + "."
)
NO_NEWS = "(no new message)"
FAQ_FLOWS = ("single_item_query", "storewide_query")


def download():
    os.makedirs(SRC, exist_ok=True)
    for name, path in FILES.items():
        to = os.path.join(SRC, name)
        if not os.path.exists(to):
            print("downloading", path)
            urllib.request.urlretrieve(f"{ABCD}/{path}", to + ".part")
            os.replace(to + ".part", to)


def step_line(action, values, chat_text):
    """'Verify Identity: Chloe Zhang, 9KFY4AOHGQ', with the letter case the chat used."""
    shown = []
    for v in values:
        v = str(v).strip()
        if v.lower() in ("", "n/a", "na", "none"):
            continue
        at = chat_text.lower().find(v.lower())
        shown.append(chat_text[at:at + len(v)] if at >= 0 else v)
    return STEPS[action] + (": " + ", ".join(shown) if shown else "")


def turns(chat):
    """The chat as a list of ('say', text) and ('step', action, line)."""
    said, out = "", []
    for (who, text), x in zip(chat["original"], chat["delexed"]):
        kind, action, values = x["targets"][1:4]
        if kind == "take_action":
            out.append(("step", action, step_line(action, values, said)))
        elif who != "action":
            said += text + "\n"
            out.append(("say", f"{who.capitalize()}: {text.strip()}"))
    return out


def messages(ts, k):
    """The messages up to step number k. The last one is that step."""
    ms, lines = [{"role": "system", "content": PROMPT}], []
    for t in ts:
        if t[0] == "say":
            lines.append(t[1])
            continue
        ms.append({"role": "user", "content": "\n".join(lines) or NO_NEWS})
        ms.append({"role": "assistant", "content": t[2]})
        lines = []
        if k == 0:
            return ms
        k -= 1


def usable(chat):
    acts = [x["targets"][2] for x in chat["delexed"] if x["targets"][1] == "take_action"]
    return chat["scenario"]["flow"] not in FAQ_FLOWS and acts and all(a in STEPS for a in acts)


def rulebook():
    """Each page of the shop's rulebook as text, by (flow, subflow)."""
    book = json.load(open(os.path.join(SRC, "guidelines.json")))
    names = json.load(open(os.path.join(SRC, "ontology.json")))["intents"]["subflows"]
    pages = {}
    for flow, part in book.items():
        key = re.sub(r"[ -]", "_", flow.lower())
        if key in FAQ_FLOWS:
            continue
        assert len(names[key]) == len(part["subflows"]), flow
        for sub, (title, page) in zip(names[key], part["subflows"].items()):
            text = [f"## {flow}: {title}"] + page["instructions"][:1]
            for i, a in enumerate(page["actions"], 1):
                button = {"Enter Detail": "Enter Details"}.get(a["button"], a["button"])
                text.append(f"{i}. " + (f"[{button}] " if button != "N/A" else "") + a["text"])
                text += [f"   - {s}" for s in a["subtext"]]
            pages[f"{key}/{sub}"] = "\n".join(text + page["instructions"][1:])
    return pages


def page_key(chat):
    """The rulebook page for the chat. ABCD labels each chat with its kind of problem."""
    kind = chat["delexed"][0]["targets"][0]
    return f"{chat['scenario']['flow']}/" + {"status_delivery_date": "status_delivery_time"}.get(kind, kind)


def write(name, rows):
    with open(os.path.join(OUT, name), "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main():
    download()
    os.makedirs(OUT, exist_ok=True)
    data = json.load(gzip.open(os.path.join(SRC, "abcd_v1.1.json.gz")))
    rng = random.Random(SEED)
    pages = rulebook()

    def pick(split, n):
        """n chats in random order, each cut at one of its steps at random."""
        chats = [c for c in data[split] if usable(c)]
        rng.shuffle(chats)
        out = []
        for c in chats[:n]:
            ts = turns(c)
            steps = [t for t in ts if t[0] == "step"]
            k = rng.randrange(len(steps))
            out.append((c, ts, steps, k, messages(ts, k)))
        return out

    train = pick("train", TRAIN_CHATS)
    val, test = pick("dev", VAL_CHATS), pick("test", TEST_CHATS)
    write("train.jsonl", [{"messages": m} for *_, m in train])
    write("val.jsonl", [{"messages": m} for *_, m in val])

    solved = collections.defaultdict(list)
    for c, ts, *_ in train:
        if len(solved[page_key(c)]) < 3:
            solved[page_key(c)].append("\n".join(t[1] if t[0] == "say" else f"Step: {t[2]}" for t in ts))

    def items(rows):
        out = []
        for c, ts, steps, k, m in rows:
            key = page_key(c)
            out.append({"id": c["convo_id"], "page": key, "messages": m[:-1], "right": m[-1]["content"],
                        "before": [s[1] for s in steps[:k]], "action": steps[k][1]})
        return out

    write("test.jsonl", items(test))
    json.dump({"pages": pages, "solved": solved, "steps": STEPS}, open(os.path.join(OUT, "rulebook.json"), "w"), indent=1)
    print(f"wrote {len(train)} training chats, {len(val)} validation chats and {len(test)} test chats to {OUT}")
    for name, want in TESTED.items():
        with open(os.path.join(OUT, name), "rb") as f:
            if hashlib.sha256(f.read()).hexdigest() != want:
                print(f"note: {name} differs from the tested file, so your numbers will differ too")


if __name__ == "__main__":
    main()
