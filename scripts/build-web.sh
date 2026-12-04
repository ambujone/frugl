#!/bin/sh
# Builds the WebAssembly module for the web page in docs/ and copies the
# tiny example next to it. Serve docs/ with any static file server, for
# example `python3 -m http.server -d docs`.
set -eu
cd "$(dirname "$0")/.."
cargo build -p frugl-web --target wasm32-unknown-unknown --profile web
cp "${CARGO_TARGET_DIR:-target}/wasm32-unknown-unknown/web/frugl_web.wasm" docs/frugl.wasm
mkdir -p docs/tiny
cp examples/tiny/tiny.frugl examples/tiny/rhymes.txt examples/tiny/rhymes_val.txt docs/tiny/
wc -c docs/frugl.wasm
