"""Writes the files in `pictures` and the check sums of their pixels.

  python reference.py CAT

CAT is `chelsea` of scikit-image, a photo by Stefan van der Walt, CC0. Needs
Pillow, torch and torchvision, and `cjpeg` of libjpeg-turbo for the samplings
that Pillow does not write.
"""

import io
import pathlib
import random
import struct
import subprocess
import sys
import zlib

import numpy as np
import torch
from PIL import Image, ImageOps
from torchvision.transforms import InterpolationMode
from torchvision.transforms.v2.functional import resize

out = pathlib.Path(__file__).parent / "pictures"
cat = Image.open(sys.argv[1]).convert("RGB")
face = cat.crop((130, 60, 290, 170)).resize((43, 29))
random.seed(0)


def turned(n):
    exif = Image.Exif()
    exif[0x112] = n
    return exif


def jpeg(name, im=face, **options):
    im.save(out / f"{name}.jpg", quality=80, **options)


def cjpeg(name, *options):
    ppm = io.BytesIO()
    face.save(ppm, "PPM")
    done = subprocess.run(["cjpeg", *options], input=ppm.getvalue(), capture_output=True, check=True)
    (out / f"{name}.jpg").write_bytes(done.stdout)


def png(name, depth, kind, interlaced, clear=b""):
    """A PNG of smooth noise with all the filters."""
    channels = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}[kind]
    w, h = 21, 13
    passes = [(0, 0, 1, 1)]
    if interlaced:
        passes = [(0, 0, 8, 8), (4, 0, 8, 8), (0, 4, 4, 8), (2, 0, 4, 4), (0, 2, 2, 4), (1, 0, 2, 2), (0, 1, 1, 2)]
    raw = b""
    for x, y, dx, dy in passes:
        width = -((x - w) // dx)
        for row in range(-((y - h) // dy)):
            n = (width * channels * depth + 7) // 8
            raw += bytes([row % 5]) + bytes(random.choice([0, 0, 1, 40, 255]) for _ in range(n))
    chunk = lambda k, d: struct.pack(">I", len(d)) + k + d + struct.pack(">I", zlib.crc32(k + d))
    data = zlib.compress(raw, 9)
    file = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, depth, kind, 0, 0, interlaced))
    if kind == 3:
        file += chunk(b"PLTE", bytes(random.randrange(256) for _ in range(3 << depth)))
    if clear:
        file += chunk(b"tRNS", clear)
    file += chunk(b"IDAT", data[:30]) + chunk(b"IDAT", data[30:]) + chunk(b"IEND", b"")
    (out / f"{name}.png").write_bytes(file)


def pixels(im):
    """As transformers reads a picture, without its transparency."""
    return ImageOps.exif_transpose(im).convert("RGB")


out.mkdir(exist_ok=True)
jpeg("half", subsampling=2)
jpeg("half-progressive", subsampling=2, progressive=True)
jpeg("wide-restarts", subsampling=1, restart_marker_blocks=2)
jpeg("full-progressive", subsampling=0, progressive=True)
jpeg("grey", face.convert("L"))
jpeg("turned", face.crop((0, 0, 24, 13)), exif=turned(6))
cjpeg("tall", "-sample", "1x2,1x1,1x1")
cjpeg("quarter-progressive", "-sample", "4x1,1x1,1x1", "-progressive", "-restart", "1")
face.save(out / "photo.png", exif=turned(3))
png("grey1-interlaced", 1, 0, 1)
png("palette4", 4, 3, 0, bytes([0, 100, 200]))
png("palette2-interlaced", 2, 3, 1)
png("clear", 8, 2, 0, bytes(6))
png("grey-alpha", 8, 4, 0)
png("alpha16-interlaced", 16, 6, 1)

lines = []
for path in sorted(out.iterdir()):
    im = pixels(Image.open(path))
    tensor = torch.from_numpy(np.array(im)).permute(2, 0, 1)
    small = resize(tensor, [32, 64], interpolation=InterpolationMode.BICUBIC, antialias=True)
    sums = [zlib.crc32(im.tobytes()), zlib.crc32(small.permute(1, 2, 0).numpy().tobytes())]
    lines.append(f"{path.name} {im.width} {im.height} {sums[0]:08x} {sums[1]:08x}\n")
(out.parent / "pictures.txt").write_text("".join(lines))

# The check sum in a_large_picture_is_made_smaller_as_torchvision_does.
y, x = np.mgrid[0:3000, 0:4000].astype(np.int64)
rings = ((3 * x * x + 5 * y * y + x * y)[..., None] + 70 * np.arange(3)) % 256
tensor = torch.from_numpy(rings.astype(np.uint8)).permute(2, 0, 1)
small = resize(tensor, [864, 1152], interpolation=InterpolationMode.BICUBIC, antialias=True)
print(f"{zlib.crc32(small.permute(1, 2, 0).contiguous().numpy().tobytes()):08x}")
