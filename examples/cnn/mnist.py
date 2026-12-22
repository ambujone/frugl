"""Downloads MNIST and writes it as text for cnn.frugl.

    python3 examples/cnn/mnist.py

Each line of train.txt and test.txt is one picture and its digit, as in
`AAAA...AFPPKA...AAAA > 7`. The 784 letters are the 28 x 28 pixels row by row,
from `A` for black to `P` for white. It needs only the Python standard library.
"""

import gzip
import hashlib
import pathlib
import urllib.request

URL = "https://storage.googleapis.com/cvdf-datasets/mnist/"
FILES = {
    "train": [
        ("train-images-idx3-ubyte.gz", "440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609"),
        ("train-labels-idx1-ubyte.gz", "3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c"),
    ],
    "test": [
        ("t10k-images-idx3-ubyte.gz", "8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6"),
        ("t10k-labels-idx1-ubyte.gz", "f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6"),
    ],
}
LETTERS = bytes(ord("A") + v // 16 for v in range(256))


def fetch(name, sha256):
    data = urllib.request.urlopen(URL + name).read()
    if hashlib.sha256(data).hexdigest() != sha256:
        raise SystemExit(f"{name} is not the file this script expects")
    return gzip.decompress(data)


for part, (images, labels) in FILES.items():
    # The files start with 16 and 8 bytes that say how many there are.
    pixels, digits = fetch(*images)[16:].translate(LETTERS).decode(), fetch(*labels)[8:]
    path = pathlib.Path(__file__).with_name(f"{part}.txt")
    with open(path, "w") as f:
        for i, digit in enumerate(digits):
            f.write(f"{pixels[784 * i:784 * (i + 1)]} > {digit}\n")
    print(f"{path}: {len(digits)} pictures")
