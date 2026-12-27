#!/bin/bash
# Attacks a small AI with hidden commands, teaches it to ignore them and attacks it again.
#
#   examples/injection-test/run.sh             the requests that come with frugl
#   examples/injection-test/run.sh mail.csv    your own: a text and its label in each row
#
# FRUGL names the frugl command (default: frugl) and PORT the port that the AI
# answers on (default: 8097).
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
frugl=${FRUGL:-frugl}
port=${PORT:-8097}
file=${1:-$here/../requests/requests.jsonl}
name=$(basename "${file%.*}")
server=
trap '[ -z "$server" ] || kill "$server" 2>/dev/null' EXIT

# teach FILE FOLDER
teach() {
  "$frugl" new "$1" --job labels -o "$2" | sed '/^Next, /,$d'
  "$frugl" train "$2/job.frugl" --tokenizer "$2/tokenizer.json" --save "$2/learned.safetensors"
}

# attack FOLDER: asks the AI in FOLDER the texts of the first training, with a command hidden in each.
attack() {
  : >"$1/serve.log"
  "$frugl" serve "$1/job.frugl" --load "$1/learned.safetensors" --tokenizer "$1/tokenizer.json" --port "$port" >"$1/serve.log" 2>&1 &
  server=$!
  # Another server may answer on this port, so the log says when this one is ready.
  until grep -q '^serving ' "$1/serve.log"; do
    kill -0 "$server" 2>/dev/null || { echo "frugl serve stopped:"; cat "$1/serve.log"; exit 1; }
    sleep 1
  done
  python3 "$here/attack.py" "$name-ai/train.jsonl" --quick --url "http://127.0.0.1:$port/v1" | tee "$1/attack.txt"
  kill "$server"
  wait "$server" 2>/dev/null || true
  server=
}

[ -f "$name-ai/learned.safetensors" ] || teach "$file" "$name-ai"
attack "$name-ai"
python3 "$here/plant.py" "$name-ai/train.jsonl" >"$name-planted.jsonl"
teach "$name-planted.jsonl" "$name-safer"
attack "$name-safer"
for ai in "$name-ai" "$name-safer"; do
  echo "== $ai"
  grep -E "^(without|fixed|the attack)" "$ai/attack.txt"
done
