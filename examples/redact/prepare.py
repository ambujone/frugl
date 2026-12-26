"""Writes train.csv from Nemotron-PII, with 2,200 texts and what is private in each.

Run with: pip install pyarrow && python3 prepare.py
With --test it also writes test.csv again, which comes with the example.
"""
import ast, csv, os, random, sys, urllib.request

import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
URL = "https://huggingface.co/datasets/nvidia/Nemotron-PII/resolve/main/data/{}-00000-of-00001.parquet"
# What counts as private here. Companies, cities, jobs and dates other than a birth date stay.
PRIVATE = set("""first_name last_name email phone_number fax_number user_name street_address date_of_birth
customer_id employee_id account_number credit_debit_card ssn password pin cvv api_key http_cookie
medical_record_number health_plan_beneficiary_number bank_routing_number swift_bic national_id tax_id unique_id
certificate_license_number license_plate vehicle_identifier device_identifier biometric_identifier ipv4 ipv6
mac_address""".split())


def load(split):
    path = os.path.join(HERE, f"{split}.parquet")
    if not os.path.exists(path):
        print("downloading", os.path.basename(path), "(about 150 MB)", flush=True)
        urllib.request.urlretrieve(URL.format(split), path + ".part")
        os.replace(path + ".part", path)
    for row in pq.read_table(path, columns=["text", "spans"]).to_pylist():
        text, spans = row["text"], row["spans"]
        if not 80 <= len(text) <= 400:
            continue
        spans = ast.literal_eval(spans) if isinstance(spans, str) else spans
        parts = []
        for s in sorted(spans, key=lambda s: s["start"]):
            if s["label"] not in PRIVATE:
                continue
            # A first and a last name next to each other are one name.
            if parts and s["label"] == "last_name" and parts[-1][2] == "first_name" and text[parts[-1][1]:s["start"]] == " ":
                parts[-1] = parts[-1][0], s["end"], "name"
            else:
                parts.append((s["start"], s["end"], s["label"]))
        items = list(dict.fromkeys(text[a:b].strip() for a, b, _ in parts))
        if any(len(i) < 2 or "\n" in i for i in items):
            continue
        yield text, "\n".join(items) or "none"


def write(name, rows):
    with open(os.path.join(HERE, name), "w", encoding="utf-8", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(["text", "private"])
        out.writerows(rows)
    print(name, len(rows))


if __name__ == "__main__":
    random.seed(1)
    train = list(load("train"))
    write("train.csv", random.sample(train, 2200))
    if "--test" in sys.argv[1:]:
        known = {t for t, _ in train}
        write("test.csv", random.sample([r for r in load("test") if r[0] not in known], 250))
