#!/bin/bash
# Trains a small AI for three jobs and makes the page of each to show around.
#
#   examples/score-page/run.sh             tickets, orders and invoices
#   examples/score-page/run.sh tickets     one of them
#
# It needs Python 3 and curl. The pages go to score-page/ in this folder.
# FRUGL names the frugl command (default: frugl).
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
frugl=${FRUGL:-frugl}
hf=https://huggingface.co
mkdir -p score-page/data score-page/model
cd score-page

# get FILE URL: downloads what is not there yet.
get() {
  [ -f "$1" ] && return
  curl -fL --retry 5 -o "$1.part" "$2"
  mv "$1.part" "$1"
}
model=$hf/slm4all/SLM4ALL-v1/resolve/3fd03548d35dc2dad5bef625ba71083bb7645420
for file in config.json tokenizer.json tokenizer_config.json model.safetensors; do
  get "model/$file" "$model/$file"
done
get data/bank-train.csv https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/57ec275d8078af65b7731c2a98be812d844a6d6b/banking_data/train.csv
get data/electronics.csv $hf/datasets/May-Ma/electronics_order_extraction_en_v1/resolve/9534d0ad6b78c50563d5d18dd0fbcf5708190254/electronics_order_dataset.csv
get data/invoices.jsonl $hf/datasets/HIMANSHUKUMARJHA/halo-ft-hf-invoice-extraction/resolve/57bc5421ac123c523fcca10019a65b1d28b4a236/train.jsonl
python3 "$here/prepare.py" data

for name in ${1:-tickets orders invoices}; do
  job=fields
  [ "$name" != tickets ] || job=labels
  other=()
  [ "$name" = invoices ] || other=(--other "data/$name-rules.csv")
  [ -d "$name" ] || "$frugl" new "data/$name.csv" --job "$job" --model model -o "$name"
  [ -f "$name/learned.safetensors" ] ||
    "$frugl" train "$name/job.frugl" --tokenizer "$name/tokenizer.json" --save "$name/learned.safetensors"
  "$frugl" score "$name/job.frugl" --load "$name/learned.safetensors" --tokenizer "$name/tokenizer.json" \
    ${other[@]+"${other[@]}"} --page "$name.html" -o "$name.jsonl"
done
