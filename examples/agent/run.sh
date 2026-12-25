#!/bin/bash
# Trains the model behind agent.py on its own runs and scores the agent
# before and after, on kinds of questions that it did not train on.
#
#   examples/agent/run.sh [FRUGL_OPTIONS...]
#
# FRUGL names the frugl command (default: frugl). Options after the script go
# to every frugl command, such as `--backend cuda`.
set -euo pipefail
cd "$(dirname "$0")"
frugl=${FRUGL:-frugl}

for file in tokenizer.json tokenizer_config.json model.safetensors; do
  [ -f "$file" ] && continue
  curl -fL --retry 5 --retry-all-errors -C - -o "$file.part" \
    "https://huggingface.co/Qwen/Qwen3-0.6B/resolve/main/$file"
  mv "$file.part" "$file"
done
python3 make.py

serve=(--tokenizer tokenizer.json "$@")
echo "before:"
python3 score.py heldout.jsonl agent.frugl --load model.safetensors "${serve[@]}"
"$frugl" train agent.frugl --tokenizer tokenizer.json --seed 1 --save agent.ck "$@"
echo "after:"
python3 score.py heldout.jsonl agent.frugl --load agent.ck "${serve[@]}"
