#!/bin/bash
# Teaches a small AI to sort texts and scores it on texts that it never saw.
#
#   examples/requests/run.sh             the requests that come with frugl
#   examples/requests/run.sh mail.csv    your own: a text and its label in each row
#
# The AI goes to a new folder with the name of the file. FRUGL names the frugl
# command (default: frugl).
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
frugl=${FRUGL:-frugl}
file=${1:-$here/requests.jsonl}
out=$(basename "${file%.*}")-ai

# The commands that it prints next are the ones below.
"$frugl" new "$file" --job labels -o "$out" | sed '/^Next, /,$d'
"$frugl" train "$out/job.frugl" --tokenizer "$out/tokenizer.json" --save "$out/learned.safetensors"
# Your own file is scored on the rows that frugl kept back from the training.
test=()
[ $# -gt 0 ] || test=(--test "$here/new-requests.csv")
"$frugl" score "$out/job.frugl" --load "$out/learned.safetensors" --tokenizer "$out/tokenizer.json" ${test[@]+"${test[@]}"}
echo
echo "Your AI is the folder $out. Ask it:"
q=$(printf %q "$out")
echo "  frugl chat $q/job.frugl --load $q/learned.safetensors --tokenizer $q/tokenizer.json --system \"\$(cat $q/system.txt)\" --temperature 0"
