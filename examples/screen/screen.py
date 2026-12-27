"""The kill test: what the best simple method gets on 300 held-out rows of a job.

Every method reads at most the first 4,000 characters of a row, about as much of it as
a small model sees.

A job is worth teaching a small model only if a program that a person can write
in ten minutes does badly on it. This screens a job in about a minute, before
anybody trains anything.

Run with: pip install numpy pyarrow && python3 screen.py
One job: python3 screen.py --only esci-relevance. The table goes to results.json.

The simple methods are the four in MARKS.md: the most frequent answer, counting
words with a linear model, the nearest known row and rules over single words.
Every method sees the same rows and is scored the same way as a trained model
would be, with the check that the job names.
"""

import argparse, hashlib, json, os, re, socket, sys, urllib.parse, urllib.request

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SEED = 20261226
HELD_OUT = 300  # Rows kept back from every method, as MARKS.md says.
MAX_TRAIN = 8000  # Enough for a simple method and it keeps a job under a minute.
MANY = 500  # More different answers than this and rules over single words are left out.
BITS = 16  # 65,536 counted words. Collisions cost a simple method very little.
CHARS = 4000  # What a method reads of a long text, about what a small model sees of it.
WORD = re.compile(r"[a-z0-9]+")
socket.setdefaulttimeout(120)  # Else a download that gets stuck waits forever.


def api(url):
    with urllib.request.urlopen(url, timeout=120) as response:
        return json.load(response)


def parquet_urls(dataset, config, split):
    """The files that Hugging Face converted this split of the dataset to."""
    files = api(f"https://huggingface.co/api/datasets/{urllib.parse.quote(dataset)}/parquet")
    if config not in files:
        raise SystemExit(f"{dataset}: no config {config}, found {sorted(files)}")
    if split not in files[config]:
        raise SystemExit(f"{dataset}/{config}: no split {split}, found {sorted(files[config])}")
    return files[config][split]


def read_rows(job, cache, limit):
    """Downloads as few parquet files as the job needs and returns them as dicts."""
    import pyarrow.parquet as pq

    os.makedirs(cache, exist_ok=True)
    where = job.get("where", {})
    wanted = sorted({*as_list(job["text"]), job["label"], *where, *as_list(job.get("choices", [])), *([job["options"]] if "options" in job else [])})
    out = []
    for n, url in enumerate(parquet_urls(job["dataset"], job.get("config", "default"), job.get("split", "train"))):
        name = hashlib.sha256(url.encode()).hexdigest()[:16] + ".parquet"
        path = os.path.join(cache, name)
        if not os.path.exists(path):
            for last in (False, False, True):
                print(f"  downloading file {n} of {job['dataset']}", flush=True)
                try:
                    urllib.request.urlretrieve(url, path + ".part")
                    break
                except OSError as error:  # A download that failed or got stuck.
                    if last:
                        raise
                    print(f"    that failed ({error}), trying again", flush=True)
            os.replace(path + ".part", path)
        reader = pq.ParquetFile(path)
        for group in range(reader.num_row_groups):  # A piece at a time: a file of whole papers is big.
            table = reader.read_row_group(group, columns=wanted)
            out.extend(row for row in table.to_pylist() if all(row[field] == value for field, value in where.items()))
            if len(out) >= limit:
                break
        if len(out) >= limit:
            break
    return out


def as_list(value):
    return value if isinstance(value, list) else [value]


# ---------------------------------------------------------------- the features


def hashed(text, extra=()):
    """Counts of single words and word pairs, hashed into one row of numbers."""
    words = WORD.findall(text.lower())
    grams = list(words) + [a + "_" + b for a, b in zip(words, words[1:])] + list(extra)
    counts = {}
    for gram in grams:
        index = hash_gram(gram)
        counts[index] = counts.get(index, 0) + 1
    if not counts:
        return np.zeros(0, np.int32), np.zeros(0, np.float32)
    index = np.fromiter(counts.keys(), np.int32, len(counts))
    value = np.log1p(np.fromiter(counts.values(), np.float32, len(counts)))
    return index, value / max(np.linalg.norm(value), 1e-9)


def hash_gram(gram):
    return int.from_bytes(hashlib.blake2b(gram.encode(), digest_size=4).digest(), "little") % (1 << BITS)


def matrix(texts):
    """All rows as one list of (indices, values), the usual sparse table."""
    return [hashed(text) for text in texts]


# ---------------------------------------------------------------- the methods


def regression(train_x, train_y, test_x, classes, epochs, rate, many=False):
    """Softmax regression trained with SGD, or one model per label if many."""
    weights = np.zeros((1 << BITS, classes), np.float32)
    bias = np.zeros(classes, np.float32)
    order = np.arange(len(train_x))
    random = np.random.default_rng(SEED)
    for _ in range(epochs):
        random.shuffle(order)
        for start in range(0, len(order), 128):
            batch = order[start : start + 128]
            scores, rows, cols, vals = forward(weights, bias, [train_x[i] for i in batch])
            if many:
                error = 1.0 / (1.0 + np.exp(-np.clip(scores, -30, 30))) - train_y[batch]
            else:
                error = softmax(scores)
                error[np.arange(len(batch)), train_y[batch]] -= 1.0
            error = error * (rate / len(batch))
            np.add.at(weights, cols, -error[rows] * vals[:, None])
            bias -= error.sum(0)
    return forward(weights, bias, test_x)[0]


def bayes(train_x, train_y, test_x, classes):
    """The other ten-minute linear model over word counts: multinomial naive Bayes."""
    count = np.full((1 << BITS, classes), 0.1, np.float32)
    for (index, value), y in zip(train_x, train_y):
        np.add.at(count[:, y], index, value)
    weights = np.log(count / count.sum(0, keepdims=True))
    prior = np.log(np.bincount(train_y, minlength=classes) + 1e-9)
    return forward(weights, prior.astype(np.float32), test_x)[0]


def linear(train_x, train_y, test_x, classes, many=False, lopsided=False):
    """Counting words with a linear model, with the settings that do best on held-in rows.

    With `lopsided`, as when marking the few words of a phrase, the settings are chosen by
    the F1 of each answer averaged, because accuracy would choose a model that answers
    `none` to everything.
    """
    cut = max(len(train_x) - 500, len(train_x) // 2)
    first = max(cut - 2000, 0)  # The settings are chosen on a part, to keep a job cheap.
    inner_x, inner_y, check_x, check_y = train_x[first:cut], train_y[first:cut], train_x[cut:], train_y[cut:]
    best, chosen = -1.0, None
    tries = [("sgd", epochs, rate) for epochs in (8, 25) for rate in (2.0, 8.0, 32.0)]
    if not many:
        tries.append(("bayes", 0, 0.0))
    for kind, epochs, rate in tries:
        if kind == "bayes":
            scores = bayes(inner_x, inner_y, check_x, classes)
        else:
            scores = regression(inner_x, inner_y, check_x, classes, epochs, rate, many)
        if many:
            hit = np.mean([set(np.flatnonzero(s > 0)) == set(np.flatnonzero(y)) for s, y in zip(scores, check_y)])
        else:
            hit = macro_f1(scores.argmax(1), check_y, classes) if lopsided else float((scores.argmax(1) == check_y).mean())
        if hit > best:
            best, chosen = hit, (kind, epochs, rate)
    kind, epochs, rate = chosen
    if kind == "bayes":
        return bayes(train_x, train_y, test_x, classes)
    return regression(train_x, train_y, test_x, classes, epochs, rate, many)


def macro_f1(given, right, classes):
    """The F1 of each answer, averaged. Accuracy would let `always the most frequent` win
    a job whose answers are lopsided, such as marking the few words of a phrase."""
    out = []
    for answer in range(classes):
        said, gold = given == answer, right == answer
        if not gold.any():
            continue
        hit = float((said & gold).sum())
        out.append(2.0 * hit / (said.sum() + gold.sum()) if hit else 0.0)
    return float(np.mean(out)) if out else 0.0


def forward(weights, bias, rows_x):
    rows = np.concatenate([np.full(len(index), i, np.int32) for i, (index, _) in enumerate(rows_x)] or [np.zeros(0, np.int32)])
    cols = np.concatenate([index for index, _ in rows_x] or [np.zeros(0, np.int32)])
    vals = np.concatenate([value for _, value in rows_x] or [np.zeros(0, np.float32)])
    scores = np.tile(bias, (len(rows_x), 1))
    np.add.at(scores, rows, weights[cols] * vals[:, None])
    return scores, rows, cols, vals


def softmax(scores):
    scores = scores - scores.max(1, keepdims=True)
    exp = np.exp(scores)
    return exp / exp.sum(1, keepdims=True)


def nearest(train_x, test_x):
    """The nearest known row: the most similar training row by shared words."""
    dense = np.zeros((1 << BITS, len(test_x)), np.float32)
    for i, (index, value) in enumerate(test_x):
        dense[index, i] = value
    best = np.full(len(test_x), -1.0, np.float32)
    pick = np.zeros(len(test_x), np.int32)
    for start in range(0, len(train_x), 256):
        chunk = train_x[start : start + 256]
        rows = np.concatenate([np.full(len(index), i, np.int32) for i, (index, _) in enumerate(chunk)])
        cols = np.concatenate([index for index, _ in chunk])
        vals = np.concatenate([value for _, value in chunk])
        similarity = np.zeros((len(chunk), len(test_x)), np.float32)
        np.add.at(similarity, rows, dense[cols] * vals[:, None])
        local = similarity.argmax(0)
        score = similarity[local, np.arange(len(test_x))]
        better = score > best
        best[better] = score[better]
        pick[better] = start + local[better]
    return pick


def keywords(train_x, train_y, test_x, classes):
    """Rules over single words: the answer of the most telling word in the row."""
    count = np.zeros((1 << BITS, classes), np.float32)
    for (index, _), y in zip(train_x, train_y):
        np.add.at(count, index, np.eye(classes, dtype=np.float32)[y])
    total = count.sum(1, keepdims=True)
    share = (count + 0.5) / (total + 0.5 * classes)
    telling = share.max(1) * np.log1p(total[:, 0])  # A sure word that is not rare.
    rule = share.argmax(1)
    frequent = np.bincount(train_y, minlength=classes).argmax()
    out = []
    for index, _ in test_x:
        if len(index) == 0:
            out.append(frequent)
            continue
        out.append(int(rule[index[telling[index].argmax()]]))
    return np.array(out)


# ---------------------------------------------------------------- the checks


def exact(gold, said):
    return float(gold == said)


def set_match(gold, said):
    return float(set(gold) == set(said))


def spans(golds, saids):
    """Micro F1 over the spans found in all rows, the usual score for pulling names out."""
    hit = found = wanted = 0
    for gold, said in zip(golds, saids):
        gold, said = set(gold), set(said)
        hit += len(gold & said)
        found += len(said)
        wanted += len(gold)
    if not hit:
        return 0.0
    return 2 * hit / (found + wanted)


# ---------------------------------------------------------------- one job


def choice_rows(job, rows):
    """A question with a few given answers: the context, the options and the right one."""
    out = []
    for row in rows:
        options = [str(row[field] or "") for field in job["choices"]] if "choices" in job else [str(o) for o in row[job["options"]]]
        context = "\n".join(str(row.get(field) or "")[:CHARS] for field in as_list(job["text"]))
        if not context.strip() or not all(option.strip() for option in options):
            continue
        out.append((context, options, int(row[job["label"]])))
    return out


def screen_choice(job, rows):
    data = choice_rows(job, rows)
    if len(data) < 2000:
        return {"name": job["name"], "note": f"only {len(data)} rows", "rows": len(data)}
    order = np.random.default_rng(SEED).permutation(len(data))
    test = [data[i] for i in order[:HELD_OUT]]
    train = [data[i] for i in order[HELD_OUT : HELD_OUT + MAX_TRAIN]]
    width = max(len(options) for _, options, _ in data)
    scores = {}
    frequent = np.bincount([y for _, _, y in train], minlength=width).argmax()
    scores["most frequent"] = 100.0 * np.mean([y == frequent for _, _, y in test])

    def overlap(context, option):
        left, right = set(WORD.findall(context.lower())), set(WORD.findall(option.lower()))
        return len(left & right) / max(len(right), 1)

    scores["keyword rules"] = 100.0 * np.mean([np.argmax([overlap(c, o) for o in options]) == y for c, options, y in test])
    scores["nearest row"] = 100.0 * np.mean([np.argmax([cosine(c, o) for o in options]) == y for c, options, y in test])
    train_x, train_y = [], []
    for context, options, y in train:
        for i, option in enumerate(options):
            train_x.append(pair_features(context, option))
            train_y.append([float(i == y)])
    test_x = [pair_features(c, o) for c, options, _ in test for o in options]
    said = linear(train_x, np.array(train_y, np.float32), test_x, 1, many=True).reshape(len(test), -1)
    scores["linear"] = 100.0 * np.mean([int(row[: len(options)].argmax()) == y for row, (_, options, y) in zip(said, test)])
    return finish(job, scores, len(data), width)


def cosine(left, right):
    """How much two texts share, by the words they both use."""
    one, two = dict(zip(*hashed(left))), dict(zip(*hashed(right)))
    return sum(value * two.get(index, 0.0) for index, value in one.items())


def pair_features(context, option):
    words = set(WORD.findall(context.lower()))
    shared = [f"shared_{word}" for word in WORD.findall(option.lower()) if word in words]
    return hashed(option, extra=shared + [f"n_shared_{min(len(shared), 20)}"])


def span_set(tags):
    """The names in a row as (first word, last word, kind), from B-, I- and O tags."""
    out, start, kind = [], None, None
    tags = [str(tag) for tag in tags]
    for i, tag in enumerate(list(tags) + ["O"]):
        here = None if tag in ("O", "0", "") else tag.split("-", 1)[-1]
        if start is not None and (here is None or tag.startswith("B-") or here != kind):
            out.append((start, i, kind))
            start, kind = None, None
        if here and start is None:
            start, kind = i, here
    return out


def screen_spans(job, rows):
    data = []
    for row in rows:
        tokens = [str(token) for token in row[job["text"]]]
        if tokens:
            data.append((tokens, span_set(row[job["label"]])))
    if len(data) < 2000:
        return {"name": job["name"], "note": f"only {len(data)} rows", "rows": len(data)}
    order = np.random.default_rng(SEED).permutation(len(data))
    test = [data[i] for i in order[:HELD_OUT]]
    train = [data[i] for i in order[HELD_OUT : HELD_OUT + MAX_TRAIN]]
    golds = [gold for _, gold in test]
    scores = {"most frequent": 100.0 * spans(golds, [[]] * len(test))}

    known = {}
    for tokens, gold in train:
        for start, end, kind in gold:
            known.setdefault(tuple(word.lower() for word in tokens[start:end]), kind)
    longest = max((len(words) for words in known), default=1)
    said = []
    for tokens, _ in test:
        lower = [word.lower() for word in tokens]
        found, taken = [], set()
        for width in range(longest, 0, -1):  # The longest name that fits wins.
            for start in range(len(tokens) - width + 1):
                kind = known.get(tuple(lower[start : start + width]))
                if kind and not taken & set(range(start, start + width)):
                    found.append((start, start + width, kind))
                    taken |= set(range(start, start + width))
        said.append(found)
    scores["known names"] = 100.0 * spans(golds, said)

    train_x = matrix([" ".join(tokens) for tokens, _ in train])
    test_x = matrix([" ".join(tokens) for tokens, _ in test])
    said = []
    for row, i in zip(test, nearest(train_x, test_x)):  # The phrases of the nearest row, found again here.
        tokens, lower = row[0], [word.lower() for word in row[0]]
        neighbour, found, taken = train[i], [], set()
        for start, end, kind in neighbour[1]:
            words = [word.lower() for word in neighbour[0][start:end]]
            for at in range(len(tokens) - len(words) + 1):
                if lower[at : at + len(words)] == words and not taken & set(range(at, at + len(words))):
                    found.append((at, at + len(words), kind))
                    taken |= set(range(at, at + len(words)))
                    break
        said.append(found)
    scores["nearest row"] = 100.0 * spans(golds, said)

    kinds = sorted({kind for _, gold in train for _, _, kind in gold})
    number = {kind: i + 1 for i, kind in enumerate(kinds)}
    token_x, token_y = [], []
    for tokens, gold in train:
        tags = ["O"] * len(tokens)
        for start, end, kind in gold:
            for i in range(start, end):
                tags[i] = kind
        token_x.extend(token_features(tokens))
        token_y.extend(number.get(tag, 0) for tag in tags)
    flat = [feature for tokens, _ in test for feature in token_features(tokens)]
    guess = linear(token_x, np.array(token_y), flat, len(kinds) + 1, lopsided=True).argmax(1)
    said, at = [], 0
    for tokens, _ in test:
        tags = ["O" if g == 0 else "B-" + kinds[g - 1] for g in guess[at : at + len(tokens)]]
        at += len(tokens)
        said.append(span_set(join_runs(tags)))
    scores["linear"] = 100.0 * spans(golds, said)
    return finish(job, scores, len(data), len(kinds))


def token_features(tokens):
    """One row of features for every word: the word, its neighbours, its shape and its end."""
    out = []
    for i, token in enumerate(tokens):
        shape = "".join("A" if c.isupper() else "a" if c.islower() else "9" if c.isdigit() else "." for c in token[:8])
        out.append(
            hashed(
                "",
                extra=[
                    f"w_{token.lower()}",
                    f"p_{tokens[i - 1].lower() if i else '<s>'}",
                    f"n_{tokens[i + 1].lower() if i + 1 < len(tokens) else '</s>'}",
                    f"s_{shape}",
                    f"suf_{token[-3:].lower()}",
                    f"pw_{tokens[i - 1].lower() if i else '<s>'}_{token.lower()}",
                ],
            )
        )
    return out


def join_runs(tags):
    """Words of the same kind that touch are one name."""
    return [tag if tag == "O" or i == 0 or tags[i - 1] != tag else "I-" + tag[2:] for i, tag in enumerate(tags)]


def finish(job, scores, rows, classes):
    best = max(scores, key=scores.get)
    return {
        "name": job["name"],
        "rows": rows,
        "classes": classes,
        "kind": job["kind"],
        "scores": {name: round(float(value), 1) for name, value in scores.items()},
        "best simple": best,
        "best": round(float(scores[best]), 1),
        "S1 under 55": bool(scores[best] < 55.0),
    }


def answers(job, rows):
    """Turns the rows of the dataset into (text, answer) the way a user would see them."""
    texts, golds = [], []
    for row in rows:
        parts = [str(row.get(field) or "")[:CHARS] for field in as_list(job["text"])]
        if any(not part.strip() for part in parts):
            continue
        label = row[job["label"]]
        if label is None:
            continue
        if job["kind"] == "multilabel":
            if job.get("one_hot"):  # A 0 or 1 for each label in place of the labels.
                label = [i for i, on in enumerate(label) if on]
            label = tuple(sorted(str(one) for one in label))
            if not label:
                continue
        else:
            label = str(label)
        texts.append("\n".join(parts))
        golds.append(label)
    return texts, golds


def screen(job, cache):
    rows = read_rows(job, cache, job.get("rows", MAX_TRAIN + HELD_OUT + 2000))
    if job["kind"] == "choice":
        return screen_choice(job, rows)
    if job["kind"] == "spans":
        return screen_spans(job, rows)
    texts, golds = answers(job, rows)
    if len(texts) < 2000:
        return {"name": job["name"], "note": f"only {len(texts)} rows", "rows": len(texts)}
    order = np.random.default_rng(SEED).permutation(len(texts))
    test_i, train_i = order[:HELD_OUT], order[HELD_OUT : HELD_OUT + MAX_TRAIN]
    labels = sorted({golds[i] for i in train_i} | {golds[i] for i in test_i})
    number = {label: i for i, label in enumerate(labels)}
    check = set_match if job["kind"] == "multilabel" else exact
    train_x = matrix([texts[i] for i in train_i])
    test_x = matrix([texts[i] for i in test_i])
    train_y = np.array([number[golds[i]] for i in train_i])
    gold = [golds[i] for i in test_i]

    said = {}
    frequent = labels[int(np.bincount(train_y, minlength=len(labels)).argmax())]
    said["most frequent"] = [frequent] * HELD_OUT
    said["nearest row"] = [golds[train_i[i]] for i in nearest(train_x, test_x)]
    if len(labels) <= MANY:  # One rule for each of thousands of answer sets would be noise.
        said["keyword rules"] = [labels[i] for i in keywords(train_x, train_y, test_x, len(labels))]
    if job["kind"] == "multilabel":
        one = sorted({name for label in labels for name in label})
        where = {name: i for i, name in enumerate(one)}
        hot = np.zeros((len(train_i), len(one)), np.float32)
        for row, i in enumerate(train_i):
            hot[row, [where[name] for name in golds[i]]] = 1.0
        scores = linear(train_x, hot, test_x, len(one), many=True)
        said["linear"] = [tuple(one[i] for i in np.flatnonzero(row > 0)) for row in scores]
    else:
        said["linear"] = [labels[i] for i in linear(train_x, train_y, test_x, len(labels)).argmax(1)]
    scores = {name: 100.0 * sum(check(g, s) for g, s in zip(gold, got)) / HELD_OUT for name, got in said.items()}
    return finish(job, scores, len(texts), len(labels))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", help="screen one job by name")
    parser.add_argument("--cache", default=os.path.join(HERE, "cache"), help="where the downloads go")
    parser.add_argument("--out", default=os.path.join(HERE, "results.json"))
    args = parser.parse_args()
    jobs = json.load(open(os.path.join(HERE, "jobs.json"), encoding="utf-8"))
    if args.only:
        jobs = [job for job in jobs if job["name"] == args.only]
        if not jobs:
            raise SystemExit(f"no job named {args.only}")
    done = {}
    if os.path.exists(args.out):
        done = {row["name"]: row for row in json.load(open(args.out, encoding="utf-8"))}
    for job in jobs:
        if "scores" in done.get(job["name"], {}) and not args.only:
            continue  # A job that failed is tried again.
        print(job["name"], flush=True)
        try:
            result = screen(job, args.cache)
        except Exception as error:  # A dataset that moved should not stop the screening.
            result = {"name": job["name"], "note": f"{type(error).__name__}: {error}"[:200]}
        result["dataset"] = job["dataset"]
        done[job["name"]] = result
        print("   ", json.dumps(result.get("scores", result.get("note"))), flush=True)
        with open(args.out, "w", encoding="utf-8") as out:
            json.dump([done[name] for name in sorted(done)], out, indent=1)


if __name__ == "__main__":
    main()
