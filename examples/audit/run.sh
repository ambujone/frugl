#!/bin/bash
# Records the training of a small AI, checks it, then changes six steps of it in
# secret and checks that too.
#
#   examples/audit/run.sh
#
# FRUGL names the frugl command (default: frugl).
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
export FRUGL=${FRUGL:-frugl}

"$FRUGL" new "$here/../requests/requests.jsonl" --job labels -o requests-ai | sed '/^Next, /,$d'
"$FRUGL" train requests-ai --record 20
echo
echo "== an audit of one part"
"$FRUGL" audit requests-ai
echo
echo "== somebody trains six steps on other answers and hides it"
python3 "$here/cheat.py" requests-ai
echo
echo "== an audit of every part"
if "$FRUGL" audit requests-ai-cheat --parts all; then
  echo "the audit missed the change" >&2
  exit 1
fi
