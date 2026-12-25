#!/usr/bin/env python3
"""Writes the static Hugging Face Space of spaces/papers to build/space-papers.

    python3 scripts/papers-space.py

It publishes nothing. spaces/README.md says how to put the Space online. The page runs the model
with wllama, llama.cpp as WebAssembly under the MIT license. Its files come from npm, are checked
against the hashes below and lie next to the page, so the page asks no other server for them.
"""
import hashlib, io, pathlib, shutil, tarfile, urllib.request

ROOT = pathlib.Path(__file__).resolve().parent.parent
PAGE, OUT = ROOT / "spaces/papers", ROOT / "build/space-papers"
NPM = "https://registry.npmjs.org/@wllama"
# The second one is for browsers without relaxed SIMD, such as Safari.
PACKAGES = [
    (f"{NPM}/wllama/-/wllama-4.1.0.tgz", "df8a6c894a2584247534c8a83f92a8b4e0633ad290c84964c4577caac3de366f",
     {"esm/index.js": "index.js", "esm/wasm/wllama.wasm": "wllama.wasm", "LICENCE": "LICENCE"}),
    (f"{NPM}/wllama-compat/-/wllama-compat-4.1.0.tgz", "9a487cb990da45084a835a871cb8860f87858b0876e55aef06138d6b369a8da2",
     {"wasm/wllama.wasm": "compat.wasm"}),
]

shutil.rmtree(OUT, ignore_errors=True)
shutil.copytree(PAGE, OUT)
shutil.copyfile(ROOT / "docs/favicon.svg", OUT / "favicon.svg")
shutil.copyfile(ROOT / "LICENSE", OUT / "LICENSE")
(OUT / "wllama").mkdir()
for url, sha256, files in PACKAGES:
    with urllib.request.urlopen(url, timeout=120) as r:
        data = r.read()
    if hashlib.sha256(data).hexdigest() != sha256:
        raise SystemExit(f"{url} is not the file that this script knows: compare its sha256 and change it here")
    with tarfile.open(fileobj=io.BytesIO(data)) as tar:
        for name, to in files.items():
            (OUT / "wllama" / to).write_bytes(tar.extractfile(f"package/{name}").read())
size = sum(f.stat().st_size for f in OUT.rglob("*") if f.is_file())
print(f"{OUT.relative_to(ROOT)}: {size:,} bytes")
