"""Writes made-up mails and the right answers for them, from templates and lists of invented names.

python3 mails.py learn data    writes data/learn.mbox and data/learn.csv
python3 mails.py test data     writes data/test.mbox and data/test.csv

The three sets learn, dev and test share no template, no sender and no form of an order number.
"""
import csv, datetime, email.message, email.policy, email.utils, html, json, os, random, sys

import inbox

HERE = os.path.dirname(os.path.abspath(__file__))
# The set: how many mails, first names, the two parts of last names, products, German products and order numbers.
SETS = {
    "learn": (1000, "Lina Marek Oda Tobias Femke Jonas Alva Peter Runa Henrik Clara Bastian Nora Emil Greta Louis Mina Jaro Sanne Theo Lotte Finn Edda Matteo Ines Pavel Rosa Till Nele Aron",
              "Bren Tol Mar Kel Ost Fen Hal Win Dar Rok Sund Pell Brand Heb Kas Lind Mos Rem Tarn Vos", "dorn wick ley mann stad berg low sen quist hoff feldt kamm sson rup vall ing holt",
              "desk lamp,office chair,box of copy paper,HDMI cable,wall shelf,coffee mug,label printer,paper bin,whiteboard,keyboard,shredder,ink cartridge,desk pad,coat stand,filing cabinet",
              "Schreibtischlampe,Bürostuhl,Drehstuhl,Wandregal,Kaffeebecher,Drucker,Aktenschrank,Tastatur,Papierkorb,Garderobe,Schreibunterlage",
              ["A-{5}", "{5}", "2026-{5}", "SO{5}", "{6}", "ORD-{4}", "{4}-{3}", "{4}/{4}", "{3}/{5}", "#{4}", "T{6}",
               "HX-{5}", "0{6}", "VK{6}", "{5}-{3}", "{6}/{3}", "JR-{6}", "{3}-{5}", "E{6}", "1{6}", "F-{4}", "C{4}"]),
    "dev": (144, "Tilda Anton Mira Oskar Vera Hugo", "Lam Stro Vil Ger Tam", "bach ström kamp dal feld",
            "floor lamp,stapler,monitor arm,notebook,door mat", "Stehlampe,Locher,Fußmatte",
            ["LB-{5}", "26/{5}", "00{5}", "N{6}"]),
    "test": (300, "Elsa Viktor Ylva Casper Hedda Moritz Selma Arne Philippa Konrad Thea Rasmus Ida Leopold",
             "Aver Grim Nor Schell Ulm Zan Eck Bir Hol Quen", "ström thal beck gard mark horst lund ner vik rath",
             "standing desk,extension lead,desk organiser,wall clock,picture frame,storage box,USB hub,laminator,footrest",
             "Stehpult,Wanduhr,Bilderrahmen,Ordner,Aktenvernichter,Mehrfachstecker",
             ["W-{4}-{3}", "PX{6}", "7{6}", "B{5}", "26-{6}", "{5}/26", "KD-{5}"]),
}
MONTHS = "January February March April May June July August September October November December".split()
MONATE = "Januar Februar März April Mai Juni Juli August September Oktober November Dezember".split()
SHOP = "Shop <orders@example.com>"
# What the shop wrote before, for mails that answer it. Its numbers are not the ones to read.
OLDER = {"en": ["Thank you for your order {o} of {d}. The total is {a}.\nWe will write again when it leaves our store.",
                "We got your message and will answer within two days.\nYour contact number is {t}.",
                "Your order {o} left our store on {d}.\nTracking number: {t}"],
         "de": ["vielen Dank für Ihre Bestellung {o} vom {d}. Die Summe ist {a}.\nWir melden uns beim Versand.",
                "wir haben Ihre Nachricht erhalten und antworten in zwei Tagen.\nIhre Vorgangsnummer ist {t}."]}


def digits(r, form):
    for n in "3456":
        form = form.replace("{" + n + "}", str(r.randint(10 ** (int(n) - 1), 10 ** int(n) - 1)))
    return form


def money(r, de):
    """An amount as a person writes it and in the one form of the table."""
    cents = r.randint(500, 9999) if r.random() < 0.6 else r.randint(10000, 299999)
    if r.random() < 0.2:
        cents -= cents % 100
    whole, part = f"{cents // 100:,}", f"{cents % 100:02}"
    if de:
        text, unit = whole.replace(",", ".") + "," + part, "EUR"
        return r.choice([f"{text} €", f"{text} EUR", f"{text} Euro"]), f"{cents // 100}.{part} {unit}"
    text = whole if part == "00" and r.random() < 0.6 else f"{whole}.{part}"
    form, unit = r.choice([("{} EUR", "EUR"), ("€{}", "EUR"), ("EUR {}", "EUR"), ("${}", "USD"), ("£{}", "GBP")])
    return form.format(text), f"{cents // 100}.{part} {unit}"


def day(r, near, de):
    """A date within 25 days of `near` as a person writes it and in the one form of the table."""
    d = near + datetime.timedelta(r.choice([-1, -1, 1]) * r.randint(1, 25))
    if de:
        text = r.choice([f"{d.day:02}.{d.month:02}.{d.year}", f"{d.day}. {MONATE[d.month - 1]} {d.year}",
                         f"{d.day}. {MONATE[d.month - 1]}", f"{d.day}.{d.month}.{d.year}"])
        return text, d.isoformat()
    m = MONTHS[d.month - 1]
    end = "th" if 10 < d.day < 14 else {1: "st", 2: "nd", 3: "rd"}.get(d.day % 10, "th")
    text = r.choice([f"{d.day} {m} {d.year}", f"{m} {d.day}, {d.year}", f"{d.day} {m}", f"{m} {d.day}", d.isoformat(),
                     f"{d.day}{end} of {m}", f"{m[:3]} {d.day}, {d.year}", f"{d.day:02}/{d.month:02}/{d.year}"])
    # Nobody can tell which of the two numbers of 03/05/2026 is the month.
    two_ways = "/" in text and d.day <= 12 and d.day != d.month
    return text, text if two_ways else d.isoformat()


def one(r, template, lists):
    """A mail and its right answers."""
    firsts, starts, ends, items, dinge, forms = lists
    de = template["lang"] == "de"
    first, last = r.choice(firsts.split()), r.choice(starts.split()) + r.choice(ends.split())
    name = f"{first} {last}"
    sent = datetime.date(2026, 1, 5) + datetime.timedelta(r.randrange(350))
    company = r.choice(["{} & Co", "Studio {}", "{} Office Service", "Verein {}"]).format(
        r.choice(starts.split()) + r.choice(ends.split()))
    order, order2 = (digits(r, r.choice(forms)) for _ in range(2))
    (amount, amount_is), (date, date_is) = money(r, de), day(r, sent, de)
    slots = {"name": name, "first": first, "company": company, "order": order, "order2": order2, "amount": amount,
             "date": date, "item": r.choice((dinge if de else items).split(",")), "customer_no": digits(r, "{6}"),
             "invoice_no": digits(r, r.choice(["RE-{5}", "INV{5}", "{6}"])), "tracking_no": digits(r, "{6}{6}"),
             "phone": digits(r, "0{3} 555 {4}"), "other_amount": money(r, de)[0], "other_date": day(r, sent, de)[0]}
    body, subject = template["body"], template["subject"]
    whole = subject + body
    has = {k: "{" + k + "}" in whole for k in slots}
    for k, v in slots.items():
        body, subject = body.replace("{" + k + "}", v), subject.replace("{" + k + "}", v)

    # Many mails do not say who writes in the From line, or only in part.
    signed = has["name"]
    shown = r.choices(["full", "turned", "none", "company", "first"], [45, 8, 20, 15, 12] if signed else [55, 0, 25, 0, 20])[0]
    sender = {"full": name, "turned": f"{last}, {first}", "none": "", "company": company, "first": first}[shown]
    address = r.choice([f"{first}.{last}@example.org", f"mail{r.randint(10, 999)}@example.org", "office@example.org",
                        f"{first[0]}{last}{r.randint(1, 99)}@example.org"]).lower()
    address = address.translate(str.maketrans({"ö": "o", "ä": "a", "ü": "u"}))
    customer = (name if signed else company if has["company"] else
                name if shown == "full" else first if shown == "first" or has["first"] else "")

    if signed and r.random() < 0.2:
        body += f"\n\n-- \n{name}\n{'Tel.' if de else 'Phone'} {digits(r, '0{3} 555 {4}')}"
        if r.random() < 0.5:
            body += f"\n{'Kundennummer' if de else 'Customer no.'} {digits(r, '{6}')}"
    older = ""
    if template["q"] != "other" and r.random() < 0.22:
        subject = subject if subject.lower().startswith("re:") else f"Re: {subject}"
        theirs = order if has["order"] and r.random() < 0.6 else digits(r, r.choice(forms))
        hello = "Guten Tag,\n" if de else "Hello,\n"
        older = hello + r.choice(OLDER[template["lang"]]).format(o=theirs, d=day(r, sent, de)[0], a=money(r, de)[0],
                                                                  t=digits(r, "{6}"))
    before = sent - datetime.timedelta(2)
    said = (f"Am {before:%d.%m.%Y} um 10:12 schrieb {SHOP}:" if de else f"On {before:%d %b %Y} at 10:12, {SHOP} wrote:")

    m = email.message.EmailMessage(policy=email.policy.default.clone(max_line_length=200))
    m["From"] = email.utils.formataddr((sender, address))
    m["To"] = "orders@example.com"
    m["Subject"] = subject
    m["Date"] = email.utils.format_datetime(datetime.datetime(sent.year, sent.month, sent.day, 9, r.randint(0, 59)))
    if r.random() < 0.2:
        page = "".join(f"<p>{html.escape(p)}</p>\n".replace("\x00", "<br>") for p in body.replace("\n\n", "\x01")
                       .replace("\n", "\x00").split("\x01"))
        if older:
            page += f"<div>{html.escape(said)}</div><blockquote>{html.escape(older)}</blockquote>"
        m.set_content(f"<html><head><style>p {{ margin: 0 }}</style></head><body>{page}</body></html>", subtype="html")
    else:
        if older and r.random() < 0.6:
            body += f"\n\n{said}\n" + "\n".join("> " + line for line in older.split("\n"))
        elif older:
            kind = "Ursprüngliche Nachricht" if de else "Original Message"
            body += f"\n\n-----{kind}-----\n{'Von' if de else 'From'}: {SHOP}\n\n{older}"
        m.set_content(body)
    right = {"queue": template["q"], "customer": customer, "order": order if has["order"] else "",
             "amount": amount if has["amount"] else "", "date": date if has["date"] else "",
             "amount_is": amount_is if has["amount"] else "", "date_is": date_is if has["date"] else "",
             "lang": template["lang"], "template": template["n"], "page": m.get_content_subtype() == "html",
             "answers": bool(older)}
    if has["order2"]:
        right["order"] += ", " + order2
    return m, right


def make(name, folder):
    count, *lists = SETS[name]
    with open(os.path.join(HERE, "templates", name + ".jsonl"), encoding="utf-8") as f:
        templates = [dict(json.loads(line), n=n) for n, line in enumerate(f, 1)]
    r = random.Random(name)
    picked = [t for _ in range(count // len(templates) + 1) for t in r.sample(templates, len(templates))][:count]
    made = [one(r, t, lists) for t in picked]
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, name)
    with open(path + ".mbox", "wb") as f:
        for m, _ in made:
            text = m.as_bytes().replace(b"\nFrom ", b"\n>From ")
            f.write(b"From orders@example.com Mon Jan  5 09:00:00 2026\n" + text + b"\n")
    with open(path + ".csv", "w", encoding="utf-8", newline="") as f:
        out = csv.DictWriter(f, [*made[0][1], "from", "subject", "sent", "text"], extrasaction="ignore")
        out.writeheader()
        mails = inbox.read(path + ".mbox")
        assert len(mails) == len(made)
        out.writerows({**right, **m} for (_, right), m in zip(made, mails))


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] not in SETS:
        sys.exit(__doc__)
    make(*sys.argv[1:])
