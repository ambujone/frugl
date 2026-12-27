"""Writes the training data of the examples for a chip. It needs only Python.

    python3 examples/chip/data.py machine    # simulated readings of a machine, 1 second
    python3 examples/chip/data.py story      # stories with a sum, 1 second
    python3 examples/chip/data.py motion     # a phone's motion sensor, 58 MB

`machine` is the AI4I 2020 data by Stephan Matzka (CC BY 4.0), which is
simulated, and `motion` the
Human Activity Recognition data by Jorge Reyes-Ortiz and others. Both come from
the UCI Machine Learning Repository. This script makes the stories itself.
"""

import array
import csv
import hashlib
import io
import json
import pathlib
import random
import sys
import urllib.request
import zipfile

HERE = pathlib.Path(__file__).parent
URL = "https://archive.ics.uci.edu/static/public/"
FILES = {
    "601/ai4i+2020+predictive+maintenance+dataset.zip": "f601f14294bcf190f9d720676b7f0aea46a26cde9ab8ebc7b4f8174d9d26b252",
    "240/human+activity+recognition+using+smartphones.zip": "c00b803081a5c797cd5e4b83700a9810b38d53d9d84e01917e090e1fdbc81031",
}


def fetch(name):
    print("downloads", URL + name)
    data = urllib.request.urlopen(URL + name).read()
    if hashlib.sha256(data).hexdigest() != FILES[name]:
        raise SystemExit(f"{name} is not the file that this script expects")
    return zipfile.ZipFile(io.BytesIO(data))


def save(path, shape, x, label):
    """Writes the columns x, numbers of `shape` for each row, and label."""
    rows = len(label)
    columns = [("x", "F32", [rows, *shape], array.array("f", x)), ("label", "I32", [rows], array.array("i", label))]
    head, data = {}, b""
    for name, dtype, size, values in columns:
        if sys.byteorder == "big":
            values.byteswap()
        head[name] = {"dtype": dtype, "shape": size, "data_offsets": [len(data), len(data) + 4 * len(values)]}
        data += values.tobytes()
    head = json.dumps(head).encode()
    path.write_bytes(len(head).to_bytes(8, "little") + head + data)
    print(f"{path}: {rows} rows")


def machine():
    text = fetch("601/ai4i+2020+predictive+maintenance+dataset.zip").read("ai4i2020.csv").decode("utf-8-sig")
    rows = list(csv.DictReader(io.StringIO(text)))
    random.Random(0).shuffle(rows)

    def reading(r):
        # Numbers around 0. The program on the chip has to do the same.
        return [
            "LMH".index(r["Type"]),
            (float(r["Air temperature [K]"]) - 300) / 2,
            (float(r["Process temperature [K]"]) - 310) / 1.5,
            (float(r["Rotational speed [rpm]"]) - 1540) / 180,
            (float(r["Torque [Nm]"]) - 40) / 10,
            (float(r["Tool wear [min]"]) - 108) / 64,
        ]

    for part, some in [("test", rows[:2000]), ("train", rows[2000:])]:
        x = [v for r in some for v in reading(r)]
        save(HERE / "machine" / f"{part}.safetensors", [6], x, [int(r["Machine failure"]) for r in some])


def motion():
    outer = fetch("240/human+activity+recognition+using+smartphones.zip")
    files = zipfile.ZipFile(io.BytesIO(outer.read("UCI HAR Dataset.zip")))
    # Acceleration in g without and with gravity and rotation in radians per
    # second, as whole numbers of 8 bits.
    signals = [(f"{kind}_{axis}", scale) for kind, scale in [("body_acc", 100), ("body_gyro", 40), ("total_acc", 60)] for axis in "xyz"]
    for part in ["train", "test"]:
        read = lambda name: files.read(f"UCI HAR Dataset/{part}/{name}_{part}.txt").decode().splitlines()
        label = [int(v) - 1 for v in read("y")]
        columns = [
            [min(127, max(-128, round(float(v) * scale))) for line in read(f"Inertial Signals/{name}") for v in line.split()]
            for name, scale in signals
        ]
        x = [v for moment in zip(*columns) for v in moment]
        save(HERE / "motion" / f"{part}.safetensors", [128, 9], x, label)


def story():
    draw = random.Random(0)
    names = ["Anna", "Ben", "Carla", "Dev", "Emma", "Finn", "Grace", "Hugo", "Ivy", "Jonas", "Kira", "Leo"]
    things = ["pens", "books", "stamps", "folders", "apples", "tickets", "keys", "cards", "boxes", "letters"]
    more = ["buys {} more", "finds {} more", "gets {} more from a friend"]
    less = ["gives away {}", "loses {}", "sells {}"]

    def one():
        name, thing = draw.choice(names), draw.choice(things)
        count, change = draw.randint(1, 20), draw.randint(1, 20)
        adds = draw.random() < 0.5 or change > count
        does = draw.choice(more if adds else less).format(change)
        end = count + change if adds else count - change
        return f"{name} has {count} {thing}. {name} {does}. Now {name} has {end}.\n"

    stories = [one() for _ in range(80000)]
    known = set(stories)
    new = [s for s in (one() for _ in range(4000)) if s not in known]
    (HERE / "story").mkdir(exist_ok=True)
    (HERE / "story" / "train.txt").write_text("".join(stories))
    (HERE / "story" / "val.txt").write_text("".join(new))
    print(f"{HERE / 'story'}: {len(stories)} stories and {len(new)} new ones")


jobs = {"machine": machine, "story": story, "motion": motion}
if len(sys.argv) != 2 or sys.argv[1] not in jobs:
    raise SystemExit(__doc__)
jobs[sys.argv[1]]()
