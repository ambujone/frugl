#!/bin/sh
# Trains moe.frugl and gpt.frugl for the same steps on the same text with
# seeds 0, 1 and 2 and prints the loss of the next character on the val
# text of each. moe.frugl also learns the token after next and the balance
# of its experts, so its eval line reports more than the next character.
# A copy of it that reads only the next character, with a learning rate of
# 0, takes one step from the checkpoint that changes no weight and reports
# that. Usage: compare.sh OUT_DIR [STEPS]
set -eu
here=$(cd "$(dirname "$0")" && pwd)
out=$1
steps=${2:-2000}
frugl=${FRUGL:-frugl}
mkdir -p "$out"
sed -e 's|return next + AUX \* aux / L + DRAFT \* after;|return next + 0.0 * (AUX * aux / L + DRAFT * after);|' \
    -e 's|AdamW(lr = 1e-3, min_lr = 1e-4,|AdamW(lr = 0.0, min_lr = 0.0,|' \
    -e 's|eval      every 250 on val batches 200;|eval      every 1 on val batches 200;|' \
    -e "s|\"\\.\\./shakespeare/|\"$here/../shakespeare/|g" \
    "$here/moe.frugl" > "$out/moe_next.frugl"
for seed in 0 1 2; do
  for model in gpt moe; do
    "$frugl" train "$here/$model.frugl" --seed "$seed" --steps "$steps" --no-check \
      --save "$out/$model-$seed.ck" --log "$out/$model-$seed.jsonl" > "$out/$model-$seed.out" 2>&1
  done
  "$frugl" train "$out/moe_next.frugl" --load "$out/moe-$seed.ck" --steps 1 --no-check \
    --log "$out/moe-next-$seed.jsonl" > "$out/moe-next-$seed.out" 2>&1
  gpt=$(grep -v '"val":null' "$out/gpt-$seed.jsonl" | tail -1)
  moe=$(tail -1 "$out/moe-next-$seed.jsonl")
  echo "seed $seed gpt $gpt"
  echo "seed $seed moe $moe"
done
