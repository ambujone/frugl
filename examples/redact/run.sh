#!/bin/bash
# Teaches a small AI what is private and scores it on 250 texts that it never saw.
#
#   examples/redact/run.sh look          score the answers of our run on your computer, in a second
#   examples/redact/run.sh               the whole run
#   examples/redact/run.sh letters.csv   your own rules: a text and its private items in each row
#
# FRUGL names the frugl command (default: frugl). Words in BACKEND go to frugl,
# such as BACKEND="--backend cuda" for an NVIDIA GPU or "--backend metal" for a Mac.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
frugl=${FRUGL:-frugl}
read -ra backend <<<"${BACKEND:-}"

if [ "${1:-}" = look ]; then
  exec python3 "$here/score.py"
fi

if [ $# -eq 0 ] && [ ! -f "$here/train.csv" ]; then
  # pyarrow reads the public dataset. It goes to a folder of its own.
  [ -d "$here/env" ] || python3 -m venv "$here/env"
  "$here/env/bin/pip" install -q pyarrow
  "$here/env/bin/python" "$here/prepare.py"
fi

file=${1:-$here/train.csv}
out=redact-ai
steps=(--steps 500)
if [ $# -gt 0 ]; then
  out=$(basename "${file%.*}")-ai
  # A table of 1,000 rows or more gets the steps of the run above. For a smaller one frugl takes them from its rows.
  # frugl says what is wrong with a file that Python cannot read.
  rows=$(python3 -c 'import csv, sys; print(sum(1 for _ in csv.reader(open(sys.argv[1], encoding="utf-8", newline=""))))' "$file" 2>/dev/null || echo 0)
  [ "$rows" -gt 1000 ] || steps=()
fi
"$frugl" new "$file" --job answers --model microsoft/Sico-GUI-0.8B --context 256 ${steps[@]+"${steps[@]}"} -o "$out" | sed '/^Next, /,$d'
"$frugl" train "$out/job.frugl" ${backend[@]+"${backend[@]}"} --tokenizer "$out/tokenizer.json" --save "$out/learned.safetensors"
if [ $# -gt 0 ]; then
  "$frugl" score "$out/job.frugl" ${backend[@]+"${backend[@]}"} --load "$out/learned.safetensors" --tokenizer "$out/tokenizer.json" --no-untrained
else
  python3 "$here/redact.py" --ai "$out" --test "$here/test.csv" -o "$out/answers.jsonl"
  python3 "$here/rules.py"
  echo "your AI: $(python3 "$here/score.py" "$out/answers.jsonl")"
fi
echo "Black out a text of yours: python3 $(printf %q "$here/redact.py") --ai $(printf %q "$out") letter.txt"
