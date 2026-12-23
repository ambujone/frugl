"""Downloads the Wine Quality data and writes it for wine.frugl.

    pip install numpy safetensors
    python3 examples/wine/wine.py

train.safetensors and test.safetensors get two columns with a row for each
wine: `x`, twelve numbers about it, and `y`, the grade that tasters gave it.
"""

import hashlib
import pathlib
import urllib.request

import numpy as np
from safetensors.numpy import save_file

URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/"
FILES = {
    "winequality-white.csv": "76c3f809815c17c07212622f776311faeb31e87610d52c26d87d6e361b169836",
    "winequality-red.csv": "4a402cf041b025d4566d954c3b9ba8635a3a8a01e039005d97d6a710278cf05e",
}
TEST = 1024


def fetch(name, sha256):
    data = urllib.request.urlopen(URL + name).read()
    if hashlib.sha256(data).hexdigest() != sha256:
        raise SystemExit(f"{name} is not the file this script expects")
    return np.loadtxt(data.decode().splitlines()[1:], delimiter=";")


# Eleven measurements, the grade and whether the wine is red.
white, red = (fetch(*file) for file in FILES.items())
rows = np.r_[np.c_[white, np.zeros(len(white))], np.c_[red, np.ones(len(red))]]
# Some wines are in the data more than once. One of them in both files would
# test the model on a row that it has seen.
rows = np.unique(rows, axis=0)
np.random.RandomState(0).shuffle(rows)
x, y = np.delete(rows, 11, axis=1), rows[:, 11]
# Every measurement gets the mean 0 and the spread 1 of the training rows.
x = (x - x[TEST:].mean(0)) / x[TEST:].std(0)
for part, keep in [("train", slice(TEST, None)), ("test", slice(TEST))]:
    path = pathlib.Path(__file__).with_name(f"{part}.safetensors")
    # The columns are 64-bit numbers here. frugl reads them as f32.
    save_file({"x": x[keep].copy(), "y": y[keep].copy()}, path)
    print(f"{path}: {len(y[keep])} wines")
