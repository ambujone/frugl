"""Makes the rows to learn from and the tests. It needs Python 3 and nothing else.

Run with: python3 prepare.py

Learn from: MASSIVE 1.0 (Amazon) and Taskmaster-1 (Google) under CC BY 4.0 and CLINC150 under CC BY 3.0.
Test on: Schema-Guided Dialogue (Google, CC BY-SA 4.0) and BFCL v3 live (Berkeley, Apache 2.0). The model
learns nothing from these two. People wrote the requests and people labelled them. Only the descriptions of the
tools to learn from are ours. They are in tools.json.
"""
import collections, hashlib, json, os, random, re, shutil, socket, tarfile, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
MASSIVE = "https://amazon-massive-nlu-dataset.s3.amazonaws.com/amazon-massive-dataset-1.0.tar.gz"
TASKMASTER = "https://raw.githubusercontent.com/google-research-datasets/Taskmaster/d92cb6af3005f1dc09c39e75e7daf4a04905e00b/TM-1-2019/self-dialogs.json"
CLINC = "https://raw.githubusercontent.com/clinc/oos-eval/828f8093932c8fe6ca7936c3d2e52903b1c523de/data/data_full.json"
SGD = "https://github.com/google-research-datasets/dstc8-schema-guided-dialogue/archive/e852981ae34990f4358979625854259302feaa78.tar.gz"
BFCL = "https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard/resolve/61fc0608cfd831fcfbbaa676ebdfef0ed963eeda/"
SEED = 20261225
VAL, PRACTICE, TEST, SHOWN = 100, 100, 400, 8  # SHOWN: tools in each list of the test
LONGEST = 2600  # Characters of a list to learn from, so that a row fits in the 1024 tokens of the program.
TAUGHT = {"Alarm", "Weather", "Music"}  # Test services that do a job of the training tools. They are left out.
FROZEN = {  # sha256 of the rows that the scores in README.md are from
    "practice": "55275da5416101dbdc6f1acf7c1f109745de24528692f0dc1edbc827200a46c1",
    "test": "7ac8db2669e3c86e317fba47bb2ddf4339c73d3a846959b0b10e99e899a1ca36",
    "bfcl": "5b116190fb1bbe629b443a58a4b03900ed355ad5b2c0ed8ee65a0151d210ed5e",
}
SYSTEM = ("Pick the one tool that does what the user asks and call it. Fill in only the arguments that the user "
          "gave and leave out all others. If no tool in the list fits the request, reply with the word none.")
socket.setdefaulttimeout(60)


def download(url, path):
    if not os.path.exists(path):
        print("downloading", url, flush=True)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with urllib.request.urlopen(url) as src, open(path + ".part", "wb") as out:
            shutil.copyfileobj(src, out)
        os.replace(path + ".part", path)
    return path


def unpacked(url, path, wanted):
    """The files of an archive whose names end as `wanted` says, as {name: text}."""
    with tarfile.open(download(url, path)) as tar:
        return {m.name: tar.extractfile(m).read().decode() for m in tar if m.isfile() and re.search(wanted, m.name)}


def words(text):
    return re.findall(r"\w+", text.lower())


def tool(name, description, params):
    return {"name": name, "description": description, "parameters": {"type": "object", "properties": params}}


# ---- rows to learn from: (request, name of the tool or None, arguments)

def massive(tools):
    for line in unpacked(MASSIVE, "source/massive.tar.gz", r"en-US\.jsonl$").popitem()[1].splitlines():
        r = json.loads(line)
        found = re.findall(r"\[\s*([a-z_]+)\s*:\s*([^\]]+?)\s*\]", r["annot_utt"])
        args = dict(found)
        # A tool takes each argument once and our tools leave out the details that are rare in MASSIVE.
        if r["partition"] == "train" and r["intent"] in tools and len(args) == len(found) and set(args) <= set(tools[r["intent"]][1]):
            yield r["utt"], r["intent"], args


def taskmaster(tools):
    with open(download(TASKMASTER, "source/taskmaster.json"), encoding="utf-8") as f:
        dialogs = json.load(f)
    for d in dialogs:
        turn = next((u for u in d["utterances"] if u["speaker"] == "USER"), {})
        spans = {(a["name"], s["text"]) for s in turn.get("segments", []) for a in s["annotations"]}
        names = {n.split(".")[0] for n, _ in spans}
        if len(names) != 1 or not names <= set(tools) or any(n.endswith(".reject") for n, _ in spans):
            continue
        name = names.pop()
        params = tools[name][1]
        found = {(re.sub(r"^\w+\.|\.accept$", "", n), text) for n, text in spans}
        found = {(params[n][0], text) for n, text in found if n in params}
        if len(dict(found)) == len(found):
            yield turn["text"], name, dict(sorted(found, key=lambda f: (turn["text"].find(f[1]), f)))


def clinc(tools):
    with open(download(CLINC, "source/clinc.json"), encoding="utf-8") as f:
        data = json.load(f)
    for text, name in data["train"]:
        if name in tools:
            yield text, name, {}
    for text, _ in data["oos_train"] + data["oos_val"]:
        yield text, None, {}


def styled(name, style):
    parts = name.split("_")
    return name if style == "snake" else "".join(p.capitalize() if i or style == "Pascal" else p for i, p in enumerate(parts))


def training(rnd, near_test):
    with open("tools.json", encoding="utf-8") as f:
        known = json.load(f)
    schema, source = {}, {}
    for s in ("massive", "taskmaster", "clinc"):
        for name, (description, params) in known[s].items():
            params = {v[0]: v[1] for v in params.values()} if s == "taskmaster" else params
            schema[name], source[name] = (description, params), s
    apart = collections.defaultdict(set)
    for group in known["near"]:
        group = [n for g in group for n in (known["clinc"] if g == "*" else [g])]
        for a in group:
            apart[a] |= {b for b in group if source[b] != source[a]}
    rows, seen, count = [], set(), collections.Counter()
    for read, s in ((massive, "massive"), (taskmaster, "taskmaster"), (clinc, "clinc")):
        for text, name, args in read(known[s]):
            key = tuple(words(text))
            if key in seen:
                count["repeats"] += 1
            elif near_test(text):
                count["near copies of a test request"] += 1
            else:
                seen.add(key)
                count[s] += 1
                rows.append((text, name, args))
    print("rows to learn from:", dict(count))
    rnd.shuffle(rows)
    out = []
    for i, (text, name, args) in enumerate(rows):
        none = name is None or i % 6 == 0  # The right tool is taken out of the list, with all that are near to it.
        same = {n for n in schema if name and n.split("_")[0] == name.split("_")[0]}
        bad = apart[name] | (same if none else {name})
        others = [n for n in schema if n not in bad]
        # Tools of the same family are the hard ones to tell apart, so some of them come first.
        rnd.shuffle(others)
        others.sort(key=lambda n: n not in same)
        close = [n for n in others if n in same][:3]
        far = [n for n in others if n not in same]
        listed = ([] if none else [name]) + close + far
        listed = listed[:rnd.randint(2, 8)]
        style = rnd.choice(("snake", "camel", "Pascal"))
        param = "snake" if style == "Pascal" else style
        tools = [tool(styled(n, style), schema[n][0], {styled(p, param): {"type": "string", "description": d}
                 for p, d in schema[n][1].items()}) for n in listed]
        while len(json.dumps(tools)) > LONGEST:
            tools.pop()  # The right tool is the first.
        rnd.shuffle(tools)
        right = None if none else {"name": styled(name, style), "arguments": {styled(k, param): v for k, v in args.items()}}
        out.append(chat(text, tools, right))
    return out


def chat(text, tools, right):
    reply = {"role": "assistant", "content": "none"} if right is None else {"role": "assistant", "content": "", "tool_calls": [
        {"type": "function", "function": {"name": right["name"], "arguments": json.dumps(right["arguments"], ensure_ascii=False)}}]}
    return {"tools": [{"type": "function", "function": t} for t in tools],
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}, reply]}


# ---- the tests: {"id", "messages", "tools", "right"}. An argument in `right` lists every value that counts.

def dialogue(files, part, skip):
    """First requests of Schema-Guided Dialogue, the same number for each tool as far as there are enough."""
    rnd = random.Random(SEED)
    texts = {n: json.loads(t) for n, t in files.items() if f"/{part}/" in n}
    tools = {}
    for service in next(v for n, v in texts.items() if n.endswith("schema.json")):
        slots = {s["name"]: s for s in service["slots"]}
        for i in service["intents"]:
            params = {}
            for n in i["required_slots"] + list(i["optional_slots"]):
                params[n] = {"type": "string", "description": slots[n]["description"]}
                if slots[n]["is_categorical"]:
                    params[n]["enum"] = slots[n]["possible_values"]
            tools[service["service_name"], i["name"]] = tool(i["name"], i["description"], params)
    domain = lambda t: {"Media": "Movies"}.get(t[0].split("_")[0], t[0].split("_")[0])
    groups, seen = collections.defaultdict(list), set()
    for name in sorted(texts):
        for d in texts[name] if "dialogues" in name else []:
            turn = d["turns"][0]
            state = turn["frames"][0]["state"]
            key = (turn["frames"][0]["service"], state["active_intent"])
            text = turn["utterance"]
            if len(turn["frames"]) == 1 and key in tools and not skip(key[0]) and tuple(words(text)) not in seen:
                seen.add(tuple(words(text)))
                groups[key].append((d["dialogue_id"], text, state["slot_values"]))
    for rows in groups.values():
        rnd.shuffle(rows)
    order, count = [], max(map(len, groups.values()))
    for i in range(count):
        order += [(k, groups[k][i]) for k in sorted(groups) if i < len(groups[k])]
    for i, (key, (id, text, args)) in enumerate(order):
        none = i % 5 == 4  # The service with the right tool is taken out of the list.
        others = [t for t in tools if domain(t) != domain(key)]
        listed = [] if none else [t for t in tools if t[0] == key[0]]
        for t in rnd.sample(others, len(others)):
            if len(listed) < SHOWN and tools[t]["name"] not in {tools[x]["name"] for x in listed}:
                listed.append(t)
        rnd.shuffle(listed)
        yield {"id": f"sgd-{part}-{id}", "messages": [{"role": "user", "content": text}], "tools": [tools[t] for t in listed],
               # "dontcare" is a label of this data that no tool names, so such an argument can be left out.
               "right": None if none else {"name": key[1], "arguments": {k: [""] + v if "dontcare" in v else v for k, v in args.items()}}}


def json_schema(p):
    """BFCL names types as Python does."""
    names = {"dict": "object", "float": "number", "tuple": "array", "any": "string"}
    p = dict(p, type=names.get(p.get("type"), p.get("type")))
    if "properties" in p:
        p["properties"] = {k: json_schema(v) for k, v in p["properties"].items()}
    if isinstance(p.get("items"), dict):
        p["items"] = json_schema(p["items"])
    return p


def bfcl():
    parts = []
    for name in ("BFCL_v3_live_multiple.json", "possible_answer/BFCL_v3_live_multiple.json"):
        with open(download(BFCL + name, "source/" + name), encoding="utf-8") as f:
            parts.append({r["id"].split("-")[0]: r for r in map(json.loads, f)})  # The rest of one id has a typo.
    plain = lambda n: n.replace(".", "_")  # As the leaderboard does for models that take no dots in names.
    for id, q in parts[0].items():
        (name, args), = parts[1][id]["ground_truth"][0].items()
        yield {"id": id, "messages": q["question"][0], "right": {"name": plain(name), "arguments": args},
               "tools": [dict(f, name=plain(f["name"]), parameters=json_schema(f["parameters"])) for f in q["function"]]}


def main():
    os.chdir(HERE)
    os.makedirs("data", exist_ok=True)
    files = unpacked(SGD, "source/sgd.tar.gz", r"^[^/]+/(dev|test)/(schema|dialogues_\d+)\.json$")
    in_test = {s["service_name"] for n, t in files.items() if n.endswith("/test/schema.json") for s in json.loads(t)}
    taught = lambda s: s.split("_")[0] in TAUGHT
    test = list(dialogue(files, "test", taught))[:TEST]
    practice = list(dialogue(files, "dev", lambda s: s in in_test or taught(s)))[:PRACTICE]
    known = list(bfcl())
    asked = [set(words(r["messages"][-1]["content"])) for r in test + practice + known]

    def near_test(text):
        w = set(words(text))
        return any(0.8 <= len(w) / len(a) <= 1.25 and len(w & a) >= 0.8 * len(w | a) for a in asked)

    train = training(random.Random(SEED), near_test)
    names = {re.sub(r"\W|_", "", t["function"]["name"].lower()) for r in train for t in r["tools"]}
    tested = {re.sub(r"\W|_", "", t["name"].lower()) for r in test + practice + known for t in r["tools"]}
    print("tools to learn from:", len(names), "tools in the tests:", len(tested), "in both:", sorted(names & tested))
    for name, rows in (("train", train[VAL:]), ("val", train[:VAL]), ("practice", practice), ("test", test), ("bfcl", known)):
        text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        if hashlib.sha256(text.encode()).hexdigest() != FROZEN.get(name, hashlib.sha256(text.encode()).hexdigest()):
            raise SystemExit(f"data/{name}.jsonl would differ from the test in README.md. Undo your change to prepare.py or update FROZEN.")
        with open(f"data/{name}.jsonl", "w", encoding="utf-8") as f:
            f.write(text)
        print(f"data/{name}.jsonl: {len(rows)} rows")


if __name__ == "__main__":
    main()
