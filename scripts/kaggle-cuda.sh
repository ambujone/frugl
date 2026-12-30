#!/usr/bin/env bash
# Runs the CUDA backend's GPU checks on a free Kaggle GPU.
#
#   scripts/kaggle-cuda.sh [STAGE...]
#
# The stages are those of scripts/kaggle_cuda_run.py: test, cache, tiny,
# gpt3m, gpt2, torch, driver, lora, 8gb, host, memory, waits, devices, overlap,
# free, q14b, split30b, full4b and moe. Without arguments the first six run: driver
# downloads more than 1 GB, host and waits take up to 27 minutes each and the
# kernel has 30. devices, overlap, free and q14b need two GPUs, which
# NvidiaTeslaT4 gives.
# All they run stops 25 minutes after the start:
#
#   scripts/kaggle-cuda.sh devices free q14b
#   scripts/kaggle-cuda.sh overlap devices
#
# split30b also needs two GPUs and a run of its own. full4b needs one GPU and
# a run of its own: scripts/kaggle-cuda.sh full4b
#
# The script runs the commit HEAD (so commit first) in a private Kaggle
# kernel with a GPU for at most 30 minutes, waits for it and prints its log.
# The kernel gets the newest commit that HEAD shares with origin/main from
# GitHub. The changes since then are packed into the kernel's code, so HEAD
# does not need to be on GitHub. Kaggle takes at most 1 MiB of code and the
# whole source is larger. A kernel with a private dataset attached stayed in
# the queue for over an hour, so the changes do not go through a dataset. It
# needs the Kaggle CLI with a logged-in user.
# Environment:
#
#   KAGGLE_USERNAME        the Kaggle user, required
#   FRUGL_KAGGLE_KERNEL    the kernel's slug (default frugl-cuda-check)
#   FRUGL_KAGGLE_GPU       the accelerator (default NvidiaTeslaT4)
#   FRUGL_KAGGLE_OUT       where to put the kernel's output (default: a
#                          temporary directory, removed at the end)
set -euo pipefail
cd "$(dirname "$0")/.."

user="${KAGGLE_USERNAME:?set KAGGLE_USERNAME to your Kaggle user}"
kernel="$user/${FRUGL_KAGGLE_KERNEL:-frugl-cuda-check}"
gpu="${FRUGL_KAGGLE_GPU:-NvidiaTeslaT4}"
stages="${*:-test cache tiny gpt3m gpt2 torch}"
sha="$(git rev-parse HEAD)"
base="$(git merge-base HEAD origin/main)"

tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
out="${FRUGL_KAGGLE_OUT:-$tmp/out}"

# The Kaggle CLI sometimes fails with a network error. Try a few times.
retry() {
  local n
  for n in 1 2 3 4 5; do
    "$@" && return 0
    sleep 10
  done
  return 1
}

mkdir "$tmp/kernel"
{
  echo "SHA = \"$sha\""
  echo "STAGES = \"$stages\""
  echo "BASE = \"$base\""
  printf 'CHANGES = "'
  git diff-tree -p --binary "$base" HEAD | xz -9 | base64 | tr -d '\n'
  echo '"'
  cat scripts/kaggle_cuda_run.py
} > "$tmp/kernel/run.py"
cat > "$tmp/kernel/kernel-metadata.json" <<JSON
{"id": "$kernel", "title": "${kernel#*/}", "code_file": "run.py", "language": "python",
 "kernel_type": "script", "is_private": true, "enable_gpu": true, "enable_internet": true, "machine_shape": "$gpu",
 "dataset_sources": [], "competition_sources": [], "kernel_sources": []}
JSON
# A refused push can exit with 0.
pushed="$(retry kaggle kernels push -p "$tmp/kernel" --accelerator "$gpu" -t 1800 2>&1)" || true
echo "$pushed"
case "$pushed" in
  *successfully*) ;;
  *)
    echo "Kaggle did not take the kernel. Its code is $(($(wc -c < "$tmp/kernel/run.py"))) bytes and Kaggle takes at most 1048576." >&2
    exit 1
    ;;
esac
echo "started the kernel $kernel with the stages: $stages"

while :; do
  sleep 30
  status="$(kaggle kernels status "$kernel" 2> /dev/null || true)"
  case "$status" in
    *COMPLETE* | *ERROR* | *CANCEL*) break ;;
  esac
done
echo "$status"
mkdir -p "$out"
retry kaggle kernels output "$kernel" -p "$out" -q
# The log is a JSON array of the lines the kernel printed.
python3 - "$out" <<'PY'
import glob, json, sys
for path in glob.glob(sys.argv[1] + "/*.log"):
    for entry in json.load(open(path)):
        sys.stdout.write(entry.get("data", ""))
PY
case "$status" in
  *COMPLETE*) ;;
  *) exit 1 ;;
esac
