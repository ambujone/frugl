"""Downloads CIFAR-10 and writes it as text for cifar.frugl.

    python3 examples/cifar/cifar.py

Each line of train.txt and test.txt is one photo and the number of its kind, as
in `DEEG...HGFF > 6`. The 3072 letters are the 32 x 32 red values row by row,
then the green and the blue ones, from `A` for dark to `P` for bright. It needs
only the Python standard library.
"""

import hashlib
import io
import pathlib
import tarfile
import urllib.request

URL = "https://www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz"
SHA256 = "c4a38c50a1bc5f3a1c5537f2155ab9d68f9f25eb1ed8d9ddda3db29a59bca1dd"
FILES = {"train": [f"data_batch_{k}.bin" for k in range(1, 6)], "test": ["test_batch.bin"]}
LETTERS = bytes(ord("A") + v // 16 for v in range(256))
# Each photo is a byte with its kind and then its pixels.
SIZE = 1 + 3072

print(f"downloading {URL} (170 MB)", flush=True)
data = urllib.request.urlopen(URL).read()
if hashlib.sha256(data).hexdigest() != SHA256:
    raise SystemExit(f"{URL} is not the file this script expects")
with tarfile.open(fileobj=io.BytesIO(data)) as tar:
    for part, names in FILES.items():
        photos = b"".join(tar.extractfile(f"cifar-10-batches-bin/{n}").read() for n in names)
        path = pathlib.Path(__file__).with_name(f"{part}.txt")
        with open(path, "w") as f:
            for i in range(0, len(photos), SIZE):
                pixels = photos[i + 1 : i + SIZE].translate(LETTERS).decode()
                f.write(f"{pixels} > {photos[i]}\n")
        print(f"{path}: {len(photos) // SIZE} photos")
