"""Sorts the mails of a shared inbox into queues and pulls out who writes, the order, the amount and the date.

python3 inbox.py teach mails.csv -o inbox-ai      writes what the AI learns from. run.sh trains it
python3 inbox.py sort new.mbox --ai inbox-ai      writes the table new-sorted.csv
python3 inbox.py ask new.mbox -o answers.json     writes only what the AI answers, for score.py

A file of mails is an .mbox file, a folder of .eml files or a table (CSV) with a column text and maybe from,
subject and date. It is read on this computer and sent nowhere.
"""
import argparse, collections, csv, datetime, email, email.policy, email.utils, html.parser, io, json, math, os, re, subprocess, sys
import urllib.error, urllib.request
from concurrent.futures import ThreadPoolExecutor

FIELDS = ("customer", "order", "amount", "date")
PERSON = "a person"  # as frugl score --sort says it, so that `frugl app` shows these rows first
COLUMNS = ("goes to", "why", "queue", *FIELDS, "from", "subject", "sent", "text")
TASK = ("Sort the mail and copy its fields. The queue is one of: {}. The customer is the full name of who writes. "
        "The order is every order number. The amount and the date are what the mail is about. Not in the mail: \"\".")
LONGEST = 1500  # letters of a mail that the AI reads
# A person checks a mail if the AI is less sure of an answer than this. MARKS.md says how it was chosen.
LIMIT = 0.65

# ---- reading mails ----

# The line above a quoted mail. It has a year or a time, or it could be a sentence of the mail.
SAID = r"(?:On|Am)\b(?=.{0,150}?(?:\b20\d\d\b|\d\d?:\d\d)).{5,200}?\b(?:wrote|schrieb)\b[^\n]{0,80}:"
OLDER = re.compile(
    rf"^[ \t]*(?:{SAID}[ \t]*$|-{{2,}} ?(?:Original Message|Urspr(?:ü|ue)ngliche Nachricht) ?-{{2,}}"
    r"|(?:From|Von): [^\n]+\n(?:(?:Sent|Gesendet|Date|Datum|To|An|Cc|Subject|Betreff): [^\n]*\n){2})", re.M | re.S)
FORWARDED = re.compile(r"^-{2,} ?(Forwarded message|Weitergeleitete Nachricht)|^Begin forwarded message:", re.M)


class Page(html.parser.HTMLParser):
    """The text of an HTML mail. What a blockquote holds goes to `older`."""
    LINES = {"p", "div", "br", "tr", "li", "table", "h1", "h2", "h3", "ul", "ol", "blockquote"}

    def __init__(self):
        super().__init__()
        self.text, self.older, self.quote, self.skip = [], [], 0, 0

    def handle_starttag(self, tag, attrs):
        self.quote += tag == "blockquote"
        self.skip += tag in ("style", "script", "title")
        self.add("\n" if tag in self.LINES else " " if tag in ("td", "th") else "")

    def handle_endtag(self, tag):
        self.add("\n" if tag in self.LINES else "")
        self.quote = max(0, self.quote - (tag == "blockquote"))
        self.skip = max(0, self.skip - (tag in ("style", "script", "title")))

    def handle_data(self, data):
        self.add(re.sub(r"\s+", " ", data))

    def add(self, text):
        if not self.skip:
            (self.older if self.quote else self.text).append(text)


def tidy(text):
    text = re.sub(r"[ \t\u00a0\u200b\u202f]+", " ", text.replace("\r\n", "\n").replace("\r", "\n"))
    return re.sub(r"\n{3,}", "\n\n", re.sub(r" ?\n ?", "\n", text)).strip()


def split_older(text, quoted):
    """What the sender wrote and the older mail that is quoted in it. `quoted` says that a quote of it was taken out."""
    new, older = [], []
    for line in text.split("\n"):
        (older if line.startswith(">") else new).append(line)
    text = "\n".join(new)
    found = OLDER.search(text)
    if found:
        after = text[found.end():].strip()
        # Answers can stand below a quote that is marked as one.
        below = (quoted or bool(older)) and re.match(rf"\s*{SAID}", found[0], re.S) is not None
        older.append(found[0] if below else text[found.start():])
        text = text[:found.start()] + ("\n" + after if below else "")
    return tidy(text), tidy("\n".join(older))


def mail(sender, subject, sent, body, page=False):
    older = ""
    if page:
        reader = Page()
        reader.feed(body)
        reader.close()
        body, older = "".join(reader.text), "".join(reader.older)
    text, quoted = split_older(tidy(body), bool(older.strip()))
    head = f"From: {tidy(sender)}\nSubject: {tidy(subject)}\n\n"
    return {"from": tidy(sender), "subject": tidy(subject), "sent": sent, "text": (head + text)[:LONGEST],
            "long": len(head + text) > LONGEST, "empty": not text, "older": tidy(older + "\n" + quoted)}


def parse(raw):
    return email.message_from_bytes(raw, policy=email.policy.default)


def of_message(m):
    """A message of Python's email package as a mail."""
    def head(name):
        try:
            return str(m[name] or "")
        except (ValueError, IndexError, AttributeError):  # what the package gives for some broken ones
            return ""
    part = m.get_body(preferencelist=("plain", "html"))
    body = ""
    if part is not None:
        try:
            body = part.get_content()
            unknown = part.get_content_charset() is None  # Python then drops each letter that is not ASCII
        except (LookupError, ValueError):  # a character set that Python does not know
            unknown = True
        if unknown:
            raw = part.get_payload(decode=True)
            try:
                body = raw.decode("utf-8")
            except UnicodeDecodeError:  # an older Windows program
                body = raw.decode("cp1252", "replace")
    try:
        sent = email.utils.parsedate_to_datetime(head("Date")).date().isoformat()
    except (TypeError, ValueError):
        sent = ""
    page = part is not None and part.get_content_subtype() == "html"
    return mail(head("From"), head("Subject"), sent, body, page)


def rows(path):
    """The rows of a table, whatever separates its columns."""
    with open(path, "rb") as f:
        raw = f.read()
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        text = raw.decode("utf-16", "replace")
    else:
        try:
            text = raw.decode("utf-8-sig")
        except UnicodeDecodeError:  # an older Windows program
            text = raw.decode("cp1252", "replace")
    first = text.split("\n", 1)[0]
    csv.field_size_limit(10 ** 9)
    table = csv.DictReader(io.StringIO(text, newline=""), delimiter=max(",;\t", key=first.count), restval="")
    names = [n.strip().lower() for n in table.fieldnames or []]
    if "text" not in names:
        sys.exit(f"{path} has no column named text. Its columns are {', '.join(names) or 'missing'}. Name the one with "
                 "the mail text")
    table.fieldnames = names
    return list(table)


def of_row(r):
    if "sent" in r and r["text"].startswith("From: "):  # a row of a table that this program wrote
        return dict({"from": "", "subject": ""}, **r, long=False, empty=False, older="")
    page = re.search(r"<(html|body|p|br|div)\b", r["text"], re.I) is not None
    return mail(r.get("from", ""), r.get("subject", ""), r.get("sent") or r.get("date", ""), r["text"], page)


def messages(path):
    """The mails of an .mbox file. A mail starts after an empty line with "From ", who and when."""
    lines, blank = [], True
    with open(path, "rb") as f:
        for line in f:
            if blank and re.match(rb"From .*\d\d:\d\d", line):
                if lines:
                    yield b"".join(lines)
                lines = []
            else:
                # The program that wrote the file put a > before such a line in a mail.
                lines.append(re.sub(rb"^>(>*From )", rb"\1", line))
            blank = not line.strip()
    yield b"".join(lines)


def read(path):
    """All mails of an .mbox file, a folder with .eml files, one .eml file or a table."""
    if not os.path.exists(path):
        sys.exit(f"There is no {path}. Give an .mbox file, a folder of .eml files or a .csv table")

    if path.lower().endswith((".csv", ".tsv")):
        return [of_row(r) for r in rows(path)]
    if os.path.isfile(os.path.join(path, "mbox")):  # what Apple Mail saves is a folder
        path = os.path.join(path, "mbox")
    if os.path.isdir(path):
        names = sorted(os.path.join(d, n) for d, _, all in os.walk(path) for n in all if n.lower().endswith(".eml"))
    elif path.lower().endswith(".eml"):
        names = [path]
    else:
        with open(path, "rb") as f:
            if f.read(5) != b"From ":
                sys.exit(f"{path} is no .mbox file, as those start with \"From \". Give an .mbox file, a folder of .eml "
                         "files or a .csv table")
        return [of_message(parse(m)) for m in messages(path)]
    mails = []
    for name in names:
        with open(name, "rb") as f:
            mails.append(of_message(parse(f.read())))
    if not mails:
        sys.exit(f"{path} has no .eml files")
    return mails


# ---- one form for each value ----

NAMES = ("January February March April May June July August September October November December "
         "Januar Februar März April Mai Juni Juli August September Oktober November Dezember").split()
MONTHS = {m[:3].lower(): i % 12 + 1 for i, m in enumerate(NAMES)}
MONTH = "|".join(NAMES + [m[:3] for m in NAMES])
DATE = re.compile(rf"\d{{4}}-\d\d-\d\d|\b\d\d?/\d\d?/(?:\d{{4}}|\d\d)\b|(?<![\d.,€$£])(?:[0-2]?\d|3[01])\.(?:0?\d|1[0-2])\.(?:\d{{4}})?|\b\d\d?"
                  rf"(?:st|nd|rd|th|\.)? (?:of )?(?:{MONTH})\b(?: \d{{4}})?|\b(?:{MONTH}) \d\d?\b(?:, \d{{4}})?")
MONEY = re.compile(r"(?:\b(?:EUR|USD|GBP|CHF)|[€$£]) ?\d(?:[\d.,]*\d)?|\b\d(?:[\d.,]*\d)? ?(?:[€$£]|(?:EUR|USD|GBP|CHF|Euros?)\b)", re.I)
SIGNS = {"€": "EUR", "$": "USD", "£": "GBP", "EURO": "EUR", "EUROS": "EUR"}


def as_date(text, sent=""):
    """The date as 2026-05-03, or None if it is none or can be read in two ways. Without a year it is the one that
    is nearest to the day on which the mail was sent."""
    t = text.strip().lower()
    word = r"([a-zä]{3})[a-zä]*\.?"
    if m := re.fullmatch(r"(\d{4})-(\d\d?)-(\d\d?)", t):
        y, mo, d = m.groups()
    elif m := re.fullmatch(r"(\d\d?)\.\s?(\d\d?)\.\s?(\d{4}|\d\d)?", t):
        d, mo, y = m.groups()
    elif m := re.fullmatch(r"(\d\d?)/(\d\d?)/(\d{4}|\d\d)", t):
        d, mo, y = m.groups()
        if int(d) <= 12 and int(mo) <= 12 and d.lstrip("0") != mo.lstrip("0"):
            return None
        if int(mo) > 12:
            d, mo = mo, d
    elif m := re.fullmatch(rf"(\d\d?)(?:st|nd|rd|th|\.)?\s?(?:of )?{word},?(?:\s(\d{{4}}))?", t):
        d, mo, y = m[1], MONTHS.get(m[2]), m[3]
    elif m := re.fullmatch(rf"{word}\s(\d\d?)(?:st|nd|rd|th)?,?(?:\s(\d{{4}}))?", t):
        d, mo, y = m[2], MONTHS.get(m[1]), m[3]
    else:
        return None
    d, mo = int(d), int(mo or 0)
    if y is None:
        if not re.match(r"\d{4}-\d\d-\d\d", sent):
            return None
        year, month = int(sent[:4]), int(sent[5:7])
        y = year + (month - mo > 6) - (mo - month > 6)
    y = int(y) + (2000 if int(y) < 100 else 0)
    try:
        return datetime.date(y, mo, d).isoformat()
    except ValueError:  # such as February 31
        return None


def as_amount(text):
    """The amount as 1249.50 EUR, or None if it is none."""
    m = re.fullmatch(r"([^\d\s.,-]*)\s*(\d[\d., ']*?)(?:,-|\.-)?\s*([^\d\s.,-]*)\.?", text.strip())
    if not m or (m[1] and m[3]):
        return None
    number = re.sub(r"[ ']", "", m[2])
    cents = re.search(r"[.,](\d\d?)$", number)
    whole = re.sub(r"[.,]", "", number[:cents.start()] if cents else number)
    unit = (m[1] or m[3]).upper()
    return f"{whole}.{(cents[1] if cents else '').ljust(2, '0')} {SIGNS.get(unit, unit)}".strip()


def orders(text):
    return [o for o in re.split(r"\s*[,;]\s*", text.strip()) if o]


# ---- a second opinion on the queue: naive Bayes on words and pairs of words ----

def words(text):
    all = re.findall(r"\w+", text.split("Subject: ", 1)[-1].lower())
    return set(all) | set(zip(all, all[1:]))


def counting(learn, texts):
    """The queue of each text by the words of the pairs of a text and its queue in `learn`."""
    seen, times = collections.defaultdict(collections.Counter), collections.Counter()
    for text, queue in learn:
        times[queue] += 1
        seen[queue].update(words(text))
    known = {w for c in seen.values() for w in c}

    def best(text):
        mine = words(text) & known
        return max(times, key=lambda q: math.log(times[q]) + sum(
            math.log((seen[q][w] + 0.1) / (times[q] + 0.2)) for w in mine))
    return [best(t) for t in texts]


# ---- asking the AI ----

def system(queues):
    return TASK.format(", ".join(queues))


def answer(r):
    return json.dumps({k: r[k].strip() for k in ("queue", *FIELDS)}, ensure_ascii=False, separators=(",", ":"))


def reply(choice):
    """The answers of a reply and how sure the AI is of each: the product of the probabilities of its tokens."""
    text = choice["message"]["content"] or ""
    try:
        got = json.loads(text[text.find("{"):text.rfind("}") + 1])
        got = {k: str(got[k]).strip() for k in ("queue", *FIELDS)}
    except (ValueError, KeyError, TypeError):
        return {}, {}
    raw, starts = b"", []
    for token in choice["logprobs"]["content"]:
        starts.append((len(raw), token["logprob"]))
        raw += bytes(token["bytes"])
    keys = [(raw.find(f'"{k}":'.encode()), k) for k in got]
    ends = sorted(at for at, _ in keys)[1:] + [len(raw)]
    sure = {}
    for (at, k), end in zip(sorted(keys), ends):
        at = at if sure else 0
        sure[k] = round(math.exp(sum(p for start, p in starts if at <= start < end)), 4)
    return got, sure


def ask(ai, texts):
    """The reply to each text and how sure the AI is, from `frugl serve` on this computer."""
    with open(os.path.join(ai, "system.txt"), encoding="utf-8") as f:
        task = f.read()
    # The program has the context of the mails that it learned from. A new mail can be longer.
    with open(os.path.join(ai, "job.frugl"), encoding="utf-8") as f:
        program = re.sub(r"\bT = \d+;", "T = 1024;", f.read(), count=1)
    with open(os.path.join(ai, "sort.frugl"), "w", encoding="utf-8") as f:
        f.write(program)
    command = [os.environ.get("FRUGL", "frugl"), "serve", f.name, "--load", os.path.join(ai, "learned.safetensors"),
               "--tokenizer", os.path.join(ai, "tokenizer.json"), "--port", "0", "--rows", "4", "--stop-with-stdin", *os.environ.get("BACKEND", "--weights bf16").split()]
    server = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    said = []
    for line in server.stdout:
        said.append(line)
        if found := re.search(r"at (http://127\.0\.0\.1:\d+)/v1", line):
            break
    else:
        sys.exit("frugl did not start:\n" + "".join(said))

    def one(text):
        body = {"messages": [{"role": "system", "content": task}, {"role": "user", "content": text}],
                "temperature": 0, "max_tokens": 160, "logprobs": True}
        request = urllib.request.Request(found[1] + "/v1/chat/completions", json.dumps(body).encode(),
                                         {"Content-Type": "application/json"})
        try:
            with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(request, timeout=900) as r:
                return reply(json.load(r)["choices"][0])
        except urllib.error.HTTPError:  # a mail that is too long or has a sign that the AI does not know
            return {}, {}

    replies = []
    with ThreadPoolExecutor(5) as pool:
        # The pool also reads what the server still says, or it would wait with a full pipe.
        pool.submit(lambda: collections.deque(server.stdout, 0))
        try:
            for r in pool.map(one, texts):
                replies.append(r)
                if len(replies) % 25 == 0 or len(replies) == len(texts):
                    print(f"{len(replies)} of {len(texts)} mails read", file=sys.stderr, flush=True)
        finally:
            server.stdin.close()
            server.wait()
    return replies


# ---- the table ----

ORDER = re.compile(r"\b(?:order|bestellung|auftrag|bestellnummer|auftragsnummer)\w*\W{1,4}(?:(?:no|nr|number|nummer)\W{1,3})?"
                   r"((?=[\w/-]*\d{3})[A-Z\d][\w/-]+)", re.I)


def shape(number):
    """The form of an order number: A-10001 and B-20482 have the same."""
    return re.sub(r"\d", "0", re.sub(r"[^\W\d_]", "a", number))


def check(m, got, sure, second, limit=LIMIT, queues=None):
    """The row of the table for the mail `m` with the answers `got`, and why a person has to look at it. `second` is the
    queue by counting words."""
    why = []
    if m["empty"]:
        why.append("the mail has no text")
    if m["long"]:
        why.append("the mail is long and was cut")
    if FORWARDED.search(m["text"]):
        why.append("the mail was forwarded")
    if not got:
        why.append("the AI gave no answer")
        got = dict.fromkeys(("queue", *FIELDS), "")
    row = dict(got)
    if queues and got["queue"] and got["queue"] not in queues:
        why.append(f"queue: {got['queue']} is none of yours")
        row["queue"] = ""
    if row["queue"] and row["queue"] != second:
        why.append(f"queue: by its words it is {second}")
    unsure = [k for k in got if sure.get(k, 0) < limit]
    if unsure and sure:
        why.append("not sure of the " + ", ".join(unsure))
    here = " ".join(m["text"].casefold().split())

    def there(value):
        # As a whole: 48213 is not in 482137 and 249.50 is not in 1,249.50.
        value = re.escape(" ".join(value.casefold().split()))
        return re.search(rf"(?<!\w)(?<!\w[-/])(?<!\d[.,]){value}(?!\w|[-/]\w|[.,]\d)", here)
    for k in FIELDS:
        for part in orders(got[k]) if k == "order" else [got[k]]:
            if part and not there(part):
                why.append(f"{k}: {part} is not in the mail")
                row[k] = ""
    text = m["text"].partition("\n")[2]  # without the sender
    for k, form in (("amount", MONEY), ("date", DATE)):
        if not got[k] and (left := form.search(text)):
            why.append(f"{k}: {left[0]} is in the mail and was left out")
    given = orders(got["order"])
    shapes = {shape(o) for o in given}
    missed = [n for n in re.findall(r"[\w#/-]*\d[\w/-]*", text) if shape(n) in shapes and n not in given]
    if not given:
        missed = ORDER.findall(text)
    if missed:
        why.append(f"order: {missed[0]} is in the mail and was left out")
    if len(given) > 1:
        why.append("two orders")
    if not row["order"] and ORDER.search(m["older"]):
        why.append("the older mail below has an order number")
    for k, form in (("date", as_date(row["date"], m["sent"])), ("amount", as_amount(row["amount"]))):
        if row[k] and form is None:
            why.append(f"{k}: {row[k]} can be read in two ways or is none")
        row[k] = form or row[k]
    return dict(row, why="; ".join(why), subject=m["subject"], sent=m["sent"], text=m["text"],
                **{"goes to": PERSON if why else "nobody", "from": m["from"]})


def write(path, table):
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        out = csv.DictWriter(f, COLUMNS)
        out.writeheader()
        for r in sorted(table, key=lambda r: r["goes to"] != PERSON):
            # Excel would run a subject that starts as a formula.
            out.writerow({k: "'" + v if v.startswith(("=", "+", "-", "@")) else v for k, v in r.items() if k in COLUMNS})
    n = sum(r["goes to"] == PERSON for r in table)
    print(f"{path} has {len(table)} mails: {n} for a person to check, which are at the top, and {len(table) - n} done")
    counts = collections.Counter(r["queue"] or "no queue" for r in table)
    print("  " + ", ".join(f"{n} {q}" for q, n in counts.most_common()))


def teach(path, out):
    """Writes the mails of a table with their right answers as the file that the AI learns from."""
    table = rows(path)
    lack = [k for k in ("queue", *FIELDS) if not table or k not in table[0]]
    if lack:
        sys.exit(f"{path} has no column {' and no column '.join(lack)}. Add it and leave a cell empty if the mail does not "
                 "say it")
    empty = [i for i, r in enumerate(table, 1) if not r["queue"].strip()]
    if empty:
        sys.exit(f"{path} row {empty[0]} below the names of the columns has no queue. Write one in it")
    task = system(sorted({r["queue"].strip() for r in table}))
    with open(out, "w", encoding="utf-8") as f:
        for r in table:
            talk = ("system", task), ("user", of_row(r)["text"]), ("assistant", answer(r))
            f.write(json.dumps({"messages": [{"role": a, "content": b} for a, b in talk]}, ensure_ascii=False) + "\n")


def main():
    args = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    args.add_argument("job", choices=("teach", "sort", "ask"))
    args.add_argument("file")
    args.add_argument("--ai", default="inbox-ai", help="the folder of the AI (default: inbox-ai)")
    args.add_argument("-o", metavar="FILE")
    args = args.parse_args()
    name = os.path.splitext(os.path.basename(os.path.normpath(args.file)))[0]
    if args.job == "teach":
        return teach(args.file, args.o or name + ".jsonl")
    mails = read(args.file)
    if not mails:
        sys.exit(f"{args.file} has no mails")
    replies = ask(args.ai, [m["text"] for m in mails])
    if args.job == "ask":
        with open(args.o or name + "-answers.json", "w", encoding="utf-8") as f:
            f.write("[\n" + ",\n".join(json.dumps(r, ensure_ascii=False) for r in replies) + "\n]\n")
        return
    learned = []
    for part in ("train", "val"):
        with open(os.path.join(args.ai, part + ".jsonl"), encoding="utf-8") as f:
            for _, asked, answered in (json.loads(line)["messages"] for line in f):
                learned.append((asked["content"], json.loads(answered["content"])["queue"]))
    second = counting(learned, [m["text"] for m in mails])
    queues = {q for _, q in learned}
    write(args.o or name + "-sorted.csv", [check(m, *r, s, queues=queues) for m, r, s in zip(mails, replies, second)])


if __name__ == "__main__":
    main()
