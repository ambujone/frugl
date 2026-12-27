#!/bin/sh
# Writes the code that blocks.frugl learns: the Rust of frugl's front end in
# code.txt and that of its graphs, which it never trains on, in code_val.txt.
set -eu
cd "$(dirname "$0")"
cat ../../crates/frugl-front/src/*.rs > code.txt
cat ../../crates/frugl-ir/src/*.rs > code_val.txt
wc -c code.txt code_val.txt
