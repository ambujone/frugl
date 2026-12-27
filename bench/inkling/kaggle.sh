#!/usr/bin/env bash
# Writes the run of SCRIPT, or of one_t4.py, to FOLDER as a Kaggle kernel:
# run.py, which carries the changes of the commit HEAD since origin/main, or
# since $BASE, and kernel-metadata.json. It starts nothing.
#
#   KAGGLE_USERNAME=you bench/inkling/kaggle.sh FOLDER [SCRIPT]
#   kaggle kernels push -p FOLDER --accelerator NvidiaTeslaT4 -t 7200
set -euo pipefail
folder="$(realpath -m "${1:?say the folder to write}")"
user="${KAGGLE_USERNAME:?set KAGGLE_USERNAME to your Kaggle user}"
script="$(realpath "${2:-$(dirname "$0")/one_t4.py}")"
name="$(basename "$(dirname "$script")")-$(basename "$script" .py | tr _ -)"
cd "$(dirname "$0")/../.."
base="$(git merge-base HEAD "${BASE:-origin/main}")"
mkdir -p "$folder"
{
  echo "SHA = \"$(git rev-parse HEAD)\""
  echo "BASE = \"$base\""
  # The tests and the docs are not needed there.
  printf 'CHANGES = "'
  git diff-tree -p --binary "$base" HEAD -- crates ':!crates/*/tests' | xz -9 | base64 | tr -d '\n'
  echo '"'
  cat "$script"
} > "$folder/run.py"
cat > "$folder/kernel-metadata.json" <<JSON
{"id": "$user/$name", "title": "$name", "code_file": "run.py", "language": "python",
 "kernel_type": "script", "is_private": true, "enable_gpu": true, "enable_internet": true,
 "machine_shape": "NvidiaTeslaT4", "dataset_sources": [], "competition_sources": [], "kernel_sources": []}
JSON
wc -c "$folder/run.py"
