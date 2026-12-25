#!/usr/bin/env python3
"""Writes the list of parts of a release as SPDX 2.3 JSON to stdout.

    scripts/sbom.py v0.5.13 > frugl.spdx.json

Run it in a clone at the tag, in a folder with the four archives of the
release, frugl-linux-x86_64.tar.gz and the others. What each binary says of
itself, such as the version of Rust, is read from the binary. NOTICE.md has the
notices of the code and data from others. Add a part here when it gets one.
"""

import datetime
import hashlib
import json
import pathlib
import re
import subprocess
import sys
import tarfile
import zipfile

REPO = "https://github.com/ambujone/frugl"
ROOT = pathlib.Path(__file__).resolve().parent.parent
LINUX = ["linux-x86_64", "linux-arm64"]
PLATFORMS = [*LINUX, "macos-arm64", "windows-x86_64"]

if len(sys.argv) != 2:
    sys.exit("name the tag of the release, such as: scripts/sbom.py v0.5.13")
tag = sys.argv[1]


def read_binary(platform):
    name = f"frugl-{platform}"
    if platform.startswith("windows"):
        with zipfile.ZipFile(f"{name}.zip") as z:
            return z.read(f"{name}/frugl.exe")
    with tarfile.open(f"{name}.tar.gz") as t:
        return t.extractfile(f"{name}/frugl").read()


def the_one(what, pattern, binaries):
    """What `pattern` finds in `binaries`, which must be the same in all."""
    found = {m.decode() for b in binaries for m in re.findall(pattern, b)}
    if len(found) != 1:
        sys.exit(f"the binaries should name one {what} and name {sorted(found)}")
    return found.pop()


try:
    binaries = {p: read_binary(p) for p in PLATFORMS}
except FileNotFoundError as e:
    sys.exit(f"{e.filename} is not here. Get it from {REPO}/releases/tag/{tag}")
linux = [binaries[p] for p in LINUX]
rust = the_one("version of Rust", rb"rustc version ([0-9.]+)", linux)
rust_commit = the_one("commit of Rust", rb"/rustc/([0-9a-f]{40})", binaries.values())
# GitHub updates its x86_64 and arm64 runners on different days.
gcc = {the_one("version of GCC", rb"GCC: \(Ubuntu ([^)]+)\)", [b]) for b in linux}
if "source = " in (ROOT / "Cargo.lock").read_text():
    sys.exit("Cargo.lock names a crate from elsewhere. List it in scripts/sbom.py")

packages, relations = [], []


def spdx_id(id):
    return "SPDXRef-" + id.replace("_", "-")


def package(id, name, license, download="NOASSERTION", version=None, comment=None, **more):
    p = {
        "SPDXID": spdx_id(id),
        "name": name,
        "downloadLocation": download,
        "filesAnalyzed": False,
        "licenseConcluded": "NOASSERTION",
        "licenseDeclared": license,
        "copyrightText": "NOASSERTION",
    }
    if version:
        p["versionInfo"] = version
    if comment:
        p["comment"] = comment
    packages.append(p | more)


def relate(a, kind, b):
    relations.append(
        {
            "spdxElementId": spdx_id(a),
            "relationshipType": kind,
            "relatedSpdxElement": spdx_id(b),
        }
    )


version = tag.removeprefix("v")
package(
    "source",
    "frugl",
    "MIT",
    f"git+{REPO}@{tag}",
    version,
    "The source code. Its Cargo.lock names only the crates of this repository.",
)
for p, binary in binaries.items():
    exe, ext = ("frugl.exe", "zip") if p.startswith("windows") else ("frugl", "tar.gz")
    package(
        p,
        f"frugl for {p}",
        "MIT",
        f"{REPO}/releases/download/{tag}/frugl-{p}.{ext}",
        version,
        f"The checksum is that of {exe} in the archive.",
        packageFileName=exe,
        checksums=[
            {"algorithm": "SHA256", "checksumValue": hashlib.sha256(binary).hexdigest()}
        ],
    )
    relate("DOCUMENT", "DESCRIBES", p)
    relate(p, "GENERATED_FROM", "source")

# What is inside the binaries: the platforms that hold it and the package.
MASSIVE = "https://github.com/alexa/massive"
INSIDE = [
    (
        PLATFORMS,
        "rust-std",
        "Rust standard library",
        "MIT OR Apache-2.0",
        f"git+https://github.com/rust-lang/rust@{rust_commit}#library",
        rust,
        "The only Rust code from outside the repository. The crates it is made of "
        f"are in https://github.com/rust-lang/rust/blob/{rust_commit}/library/Cargo.lock",
    ),
    (
        PLATFORMS,
        "unicode-9",
        "Unicode Character Database",
        "Unicode-3.0",
        "https://www.unicode.org/Public/9.0.0/ucd/",
        "9.0.0",
        "The tables in crates/frugl-train/src/nfc.rs are made from it.",
    ),
    (
        PLATFORMS,
        "unicode-16",
        "Unicode Character Database",
        "Unicode-3.0",
        "https://www.unicode.org/Public/16.0.0/ucd/",
        "16.0.0",
        "The tables in crates/frugl-train/src/tokenizer.rs are made from it.",
    ),
    (
        PLATFORMS,
        "libjpeg-turbo",
        "libjpeg-turbo",
        "IJG",
        "git+https://github.com/libjpeg-turbo/libjpeg-turbo",
        None,
        "Not the library: crates/frugl-image/src/jpeg.rs has its inverse cosine "
        "transform and smooth upsampling, rewritten in Rust and changed.",
    ),
    (
        PLATFORMS,
        "pillow",
        "Pillow",
        "MIT-CMU",
        "git+https://github.com/python-pillow/Pillow",
        None,
        "Not the library: crates/frugl-image/src/resize.rs computes the weights of "
        "its bicubic filter in the same way, in Rust.",
    ),
    (
        PLATFORMS,
        "massive",
        "MASSIVE",
        "CC-BY-4.0",
        f"git+{MASSIVE}",
        "1.0",
        "254 requests with the text of SLURP, shortened, as an example in frugl app: "
        "examples/requests/requests.jsonl",
    ),
    (
        LINUX,
        "gcc-startup",
        "GCC startup files",
        "GPL-3.0-or-later WITH GCC-exception-3.1",
        "https://launchpad.net/ubuntu/+source/gcc-11",
        " and ".join(sorted(gcc)),
        "crtbeginS.o and crtendS.o of Ubuntu's libgcc-11-dev, which the linker adds.",
    ),
    (
        LINUX,
        "glibc-startup",
        "glibc startup files",
        "LGPL-2.1-or-later",
        "https://launchpad.net/ubuntu/+source/glibc",
        None,
        "Scrt1.o, crti.o and crtn.o of Ubuntu 22.04's libc6-dev, which the linker adds.",
    ),
    (
        ["windows-x86_64"],
        "msvc-runtime",
        "Microsoft Visual C++ runtime",
        "NOASSERTION",
        "NOASSERTION",
        None,
        "Linked into frugl.exe.",
    ),
]
for platforms, id, *rest in INSIDE:
    package(id, *rest)
    for p in platforms:
        relate(p, "CONTAINS", id)

# What the computer of the user adds. None of it is in the download.
DYNAMIC, RUNTIME, OPTIONAL = "DYNAMIC_LINK", "RUNTIME_DEPENDENCY_OF", "OPTIONAL_DEPENDENCY_OF"
USER = "Not in the download. The user's computer has it. "
ADDED = [
    (LINUX, DYNAMIC, "glibc", "GNU C library", "libc.so.6 and libm.so.6"),
    (LINUX, DYNAMIC, "libgcc", "libgcc_s", "libgcc_s.so.1"),
    (["macos-arm64"], DYNAMIC, "libsystem", "libSystem", "The C library of macOS"),
    (["windows-x86_64"], DYNAMIC, "windows", "Windows system libraries", "Such as KERNEL32.dll"),
    (
        PLATFORMS,
        OPTIONAL,
        "cc",
        "C compiler",
        "Compiles the C that frugl writes: cc, or x86_64-w64-mingw32-clang on Windows. "
        "Without it frugl trains on the CPU with its own kernels",
    ),
    (LINUX, OPTIONAL, "openblas", "OpenBLAS", "Multiplies matrices if it is installed"),
    (LINUX, OPTIONAL, "cuda", "NVIDIA CUDA", "nvcc or NVRTC, cuBLAS and the driver, for --backend cuda"),
    (["macos-arm64"], RUNTIME, "accelerate", "Accelerate", "Multiplies matrices"),
    (["macos-arm64"], OPTIONAL, "metal", "Metal", "For --backend metal"),
    (PLATFORMS, OPTIONAL, "curl", "curl", "Downloads models from Hugging Face"),
]
for platforms, kind, id, name, comment in ADDED:
    package(id, name, "NOASSERTION", comment=f"{USER}{comment}.")
    for p in platforms:
        relate(*((p, kind, id) if kind == DYNAMIC else (id, kind, p)))

# The time of the commit, so that the same release gives the same file.
time = subprocess.check_output(
    ["git", "-C", ROOT, "log", "-1", "--format=%ct", tag], text=True
)
created = datetime.datetime.fromtimestamp(int(time), datetime.timezone.utc)
document = {
    "spdxVersion": "SPDX-2.3",
    "dataLicense": "CC0-1.0",
    "SPDXID": "SPDXRef-DOCUMENT",
    "name": f"frugl-{version}",
    "documentNamespace": f"{REPO}/releases/download/{tag}/frugl.spdx.json",
    "comment": "Lists what is in the frugl program of each archive. The archives also "
    "hold the examples and pictures of the repository.",
    "creationInfo": {
        "created": created.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "creators": ["Tool: frugl-scripts/sbom.py"],
    },
    "packages": packages,
    "relationships": relations,
}
print(json.dumps(document, indent=2))
