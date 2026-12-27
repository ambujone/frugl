#!/bin/bash
# Teaches Qwen3-0.6B the next step of a support desk and scores it before and after.
#
#   examples/support/run.sh look          score our run on your computer, with no GPU
#   examples/support/run.sh               the whole run, on an NVIDIA GPU with 16 GB
#   examples/support/run.sh chats.jsonl   the same model on your own chats
#
# FRUGL names the frugl command (default: frugl), BACKEND the place that trains
# (default: cuda) and STEPS the steps of the training (default: 1500).
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
frugl=${FRUGL:-frugl}
backend=${BACKEND:-cuda}
port=8080

if [ $# -gt 0 ] && [ "$1" != look ]; then
  out=$(basename "${1%.*}")-ai
  "$frugl" new "$1" --job answers --model Qwen/Qwen3-0.6B -o "$out"
  "$frugl" train "$out/job.frugl" --backend "$backend" --tokenizer "$out/tokenizer.json" --save "$out/learned.safetensors"
  "$frugl" score "$out/job.frugl" --backend "$backend" --load "$out/learned.safetensors" --tokenizer "$out/tokenizer.json"
  exit
fi

cd "$here"
[ -f data/test.jsonl ] || python3 prepare.py
if [ $# -gt 0 ]; then
  python3 board.py --check ../../docs/jobs/support.json
  exit
fi

server=
trap '[ -z "$server" ] || kill "$server" 2>/dev/null' EXIT
# ask FOLDER ROW: starts the model in FOLDER, asks it the 400 chats and stops it.
ask() {
  : >serve.log
  "$frugl" serve "$1" --backend "$backend" --context 4096 --port "$port" >serve.log 2>&1 &
  server=$!
  # Another server may answer on this port, so the log says when this one is ready.
  until grep -q '^serving ' serve.log; do
    kill -0 "$server" 2>/dev/null || { echo "frugl serve stopped:"; cat serve.log; exit 1; }
    sleep 1
  done
  python3 ask.py "$2" --port "$port" ${LIMIT:+--limit "$LIMIT"}
  kill "$server"
  wait "$server" 2>/dev/null || true
  server=
}

qwen=https://huggingface.co/Qwen/Qwen3-0.6B/resolve/c1899de289a04d12100db370d81485cdf75e47ca
mkdir -p base tuned
for file in config.json generation_config.json tokenizer.json tokenizer_config.json model.safetensors; do
  [ -f "base/$file" ] && continue
  curl -fL --retry 5 -C - -o "base/$file.part" "$qwen/$file"
  mv "base/$file.part" "base/$file"
done
cp data/train.jsonl data/val.jsonl base/
[ -f base/new.frugl ] || "$frugl" new base/config.json --lora 16 --chat --batch 4 --context 512 -o base/new.frugl
# A lower learning rate and fewer checks on the chats that are kept out of the training.
sed -e 's/lr = 1e-3/lr = 2e-4/' -e 's/every 50 on val batches 10/every 200 on val batches 20/' base/new.frugl >base/support.frugl

ask base before
"$frugl" train base/support.frugl --backend "$backend" --tokenizer base/tokenizer.json --steps "${STEPS:-1500}" --seed 0 --save support.ck
"$frugl" export base/support.frugl --load support.ck --merge-lora -o tuned/model.safetensors
ask tuned after
python3 score.py
