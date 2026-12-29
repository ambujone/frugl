#!/bin/sh
# Downloads tiny Shakespeare (1.1 MB of plays, public domain) from Karpathy's
# char-rnn repository in three parts: train.txt, the first 90%, val.txt, the
# next 5%, and test.txt, the last 5%. rules.txt holds their sha256.
set -eu
cd "$(dirname "$0")"
url=https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
curl -fsSL -r 0-1003853 "$url" -o train.part
curl -fsSL -r 1003854-1059623 "$url" -o val.part
curl -fsSL -r 1059624- "$url" -o test.part
if command -v sha256sum >/dev/null; then sum="sha256sum"; else sum="shasum -a 256"; fi
for f in train val test; do
  want=$(awk -v f="$f.txt" '$2 == f {print $3}' rules.txt)
  got=$($sum "$f.part" | cut -c1-64)
  [ "$want" = "$got" ] || { echo "$f.part is not the expected text, run ./fetch.sh again" >&2; exit 1; }
done
for f in train val test; do mv "$f.part" "$f.txt"; done
wc -c train.txt val.txt test.txt
