#!/bin/sh
# Downloads the code that blocks.frugl learns, 7.5 MB of frugl at one commit:
# the Rust of its front end goes to code.txt and that of its graphs, which
# the model never trains on, to code_val.txt.
set -eu
cd "$(dirname "$0")"
commit=cdea77f9cedd425065d3c9b28dee32e40a485ba3
curl -fsSL "https://codeload.github.com/ambujone/frugl/tar.gz/$commit" -o frugl.tar.gz
tar -xzf frugl.tar.gz
cat "frugl-$commit"/crates/frugl-front/src/*.rs > code.txt
cat "frugl-$commit"/crates/frugl-ir/src/*.rs > code_val.txt
rm -r "frugl-$commit" frugl.tar.gz
wc -c code.txt code_val.txt
