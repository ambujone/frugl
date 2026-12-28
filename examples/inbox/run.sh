#!/bin/bash
# Sorts a shared inbox into queues, pulls out the fields and says which mails a person should check.
#
#   examples/inbox/run.sh look              the table of 300 mails that our AI sorted, in seconds
#   examples/inbox/run.sh train             teaches an AI on your computer with made-up mails of a shop
#   examples/inbox/run.sh train mine.csv    teaches it your own queues from mails that you sorted
#   examples/inbox/run.sh sort new.mbox     sorts new mails with it: .mbox, a folder of .eml files or .csv
#
# FRUGL names the frugl command (default: frugl). Words in BACKEND go to frugl, such as
# BACKEND="--backend cuda" for an NVIDIA GPU or "--backend metal" for a Mac. The AI is the folder inbox-ai,
# or the one that AI names.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
frugl=${FRUGL:-frugl}
ai=${AI:-inbox-ai}
read -ra backend <<<"${BACKEND:---weights bf16}"

case "${1:-}" in
look)
  python3 "$here/score.py" "$here/answers.json" --before "$here/before.json" --table inbox-example.csv
  ;;
train)
  work=$(mktemp -d)
  steps=()
  if [ $# -gt 1 ]; then
    mails=$2
  else
    python3 "$here/mails.py" learn "$work"
    mails=$work/learn.csv
    steps=(--steps 180 --context 320)
  fi
  python3 "$here/inbox.py" teach "$mails" -o "$work/mails.jsonl"
  "$frugl" new "$work/mails.jsonl" --job answers --model microsoft/Sico-GUI-0.8B ${steps[@]+"${steps[@]}"} -o "$ai" |
    sed '/^Next, /,$d'
  "$frugl" train "$ai" "${backend[@]}"
  echo "Your AI is the folder $ai. Sort new mails with it:"
  echo "  $0 sort new.mbox"
  ;;
sort)
  [ $# -eq 2 ] || { echo "Name the mails: $0 sort new.mbox" >&2; exit 1; }
  [ -d "$ai" ] || { echo "There is no AI in the folder $ai yet. Teach one first: $0 train" >&2; exit 1; }
  python3 "$here/inbox.py" sort "$2" --ai "$ai"
  ;;
*)
  sed -n '2,7s/^# \{0,1\}//p' "$0"
  exit 1
  ;;
esac
