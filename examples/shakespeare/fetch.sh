#!/bin/sh
# Downloads tiny Shakespeare (1.1 MB of plays) from Karpathy's char-rnn
# repository and splits it into shakespeare.txt, the first 90% for
# training, and shakespeare_val.txt, the rest for evaluation.
set -eu
cd "$(dirname "$0")"
url=https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
curl -fsSL "$url" -o input.txt
n=$(wc -c < input.txt)
cut=$((n * 9 / 10))
head -c "$cut" input.txt > shakespeare.txt
tail -c +"$((cut + 1))" input.txt > shakespeare_val.txt
rm input.txt
wc -c shakespeare.txt shakespeare_val.txt
