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
"$frugl" train "$out"
# Your own file is scored on the rows that frugl kept back from the training.
test=()
[ $# -gt 0 ] || test=(--test "$here/new-requests.csv")
"$frugl" score "$out" ${test[@]+"${test[@]}"}
echo
echo "Your AI is the folder $out. Ask it:"
echo "  frugl chat $(printf %q "$out") --temperature 0"
