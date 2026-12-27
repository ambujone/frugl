"""Downloads, near copies, prompts and the files in data/."""
import collections
import hashlib
import http.client
import json
import os
import re
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
EXAMPLES = 4  # Finished examples in the prompt of the untrained model.


def download(url, path, sha256):
    """Downloads a file once and stops if it is not the one that this job was made with."""
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        print("downloading", url, flush=True)
        for wait in (10, 60, 0):  # A lost connection does not end a run of hours.
            try:
                with urllib.request.urlopen(url, timeout=60) as r, open(path + ".part", "wb") as f:
                    while part := r.read(1 << 20):
                        f.write(part)
                    if r.length:
                        raise OSError(f"{r.length} bytes are missing")
                break
            except (OSError, http.client.HTTPException) as e:
                if not wait:
                    raise
                print(f"{e}. Trying again in {wait} s", flush=True)
                time.sleep(wait)
        os.replace(path + ".part", path)
    with open(path, "rb") as f:
        got = hashlib.sha256(f.read()).hexdigest()
    if got != sha256:
        raise SystemExit(f"{path} has the sha256 {got} and not {sha256}. Delete it and run this again. "
                         "If it stays so, the file changed at its source.")


def rows(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def words(text):
    return frozenset(re.findall(r"\w+", text.lower()))


def nearest(cases, pool, n):
    """For each case the n cases of the pool that share most of its words, as (share, case), the best first."""
    sets = [words(c["input"]) for c in pool]
    has = collections.defaultdict(list)
    for i, s in enumerate(sets):
        for w in s:
            has[w].append(i)
    out = []
    for c in cases:
        own, shared = words(c["input"]), collections.Counter()
        for w in own:
            shared.update(has.get(w, ()))
        # The place in the pool breaks a tie, so every run finds the same ones.
        best = sorted(((k / len(own | sets[i]), -i) for i, k in shared.items()), reverse=True)[:n]
        out.append([(share, pool[-i]) for share, i in best])
    return out


def write(system, hints, shown, train, val, dev, test):
    """Writes data/. Each case is {"id", "input", "right"}.

    train, val: what the model learns from and what shows its loss. dev: the rows for the check after 15 minutes.
    test: the sealed rows. For dev and test there are three files of prompts: `taught` is what the trained model
    reads, `four` has the examples in `shown` for every row and `near` the four most similar training rows."""
    from check import count
    for name, part in (("dev", dev), ("test", test)):
        close = [c["id"] for c, best in zip(part, nearest(part, train + val, 1)) if best and best[0][0] >= 0.7]
        if close:
            raise SystemExit(f"{len(close)} rows of {name} are near copies of training rows, such as {close[0]}")
    for c in dev + test:
        given, right, wanted = count(c["right"], c)
        if not given == right == wanted:
            raise SystemExit(f"the right answer of {c['id']} does not pass its own check")

    chat = lambda s, c: [{"role": "system", "content": s}, {"role": "user", "content": c["input"]}]
    show = lambda cases: "\n\n".join(f"Report: {c['input']}\nAnswer:\n{c['right']}" for c in cases)
    long = lambda cases: f"{system}\n\n{hints}\n\nFinished examples:\n\n{show(cases)}"

    os.makedirs("data", exist_ok=True)
    for name in os.listdir("data"):  # Replies to older prompts say nothing about these.
        if name.endswith(".replies.jsonl"):
            os.remove(f"data/{name}")

    def save(name, lines):
        with open(f"data/{name}.jsonl", "w", encoding="utf-8") as f:
            f.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in lines)

    for name, part in (("train", train), ("val", val)):
        save(name, [{"messages": chat(system, c) + [{"role": "assistant", "content": c["right"]}]} for c in part])
    for name, part in (("dev", dev), ("test", test)):
        save(name, part)
        save(f"{name}-taught", [{"id": c["id"], "messages": chat(system, c)} for c in part])
        save(f"{name}-four", [{"id": c["id"], "messages": chat(long(shown), c)} for c in part])
        # The most similar one stands last, next to the question.
        save(f"{name}-near", [{"id": c["id"], "messages": chat(long([e for _, e in best[::-1]]), c)}
                              for c, best in zip(part, nearest(part, train, EXAMPLES))])
    with open("data/system.txt", "w", encoding="utf-8") as f:
        f.write(system)
    print(f"{len(train)} training rows, {len(val)} for the loss, {len(dev)} for the early check and {len(test)} sealed")
