#!/bin/sh
# Builds the WebAssembly module for the web page in docs/ and copies the
# tiny and GPT-2 examples and NOTICE.md next to it. Serve docs/ with any static file
# server, for example `python3 -m http.server -d docs`.
set -eu
cd "$(dirname "$0")/.."
cargo build -p frugl-web --target wasm32-unknown-unknown --profile web
cp "${CARGO_TARGET_DIR:-target}/wasm32-unknown-unknown/web/frugl_web.wasm" docs/frugl.wasm
mkdir -p docs/tiny
cp examples/tiny/tiny.frugl examples/tiny/rhymes.txt examples/tiny/rhymes_val.txt docs/tiny/
mkdir -p docs/gpt2
cp examples/gpt2-124m/gpt2.frugl docs/gpt2/
cp NOTICE.md docs/
wc -c docs/frugl.wasm
