#!/usr/bin/env bash
# Trains and scores the model that fills in safety forms on a free Kaggle machine with two T4s.
#
#   KAGGLE_USERNAME=you ./kaggle.sh
#
# It needs the Kaggle CLI with a logged-in user. It starts a private kernel
# with this folder as it is here, waits for it, prints its log and copies the
# results to kaggle/. The kernel ends by itself, after at most five hours.
set -euo pipefail
cd "$(dirname "$0")"

user="${KAGGLE_USERNAME:?set KAGGLE_USERNAME to your Kaggle user}"
kernel="$user/frugl-safety-forms"
# The commit of frugl that trains.
frugl=1f25cedcbe432778ae34d34a8c1ae57b5e0987f9

tmp="$(mktemp -d)"
{
  echo "FRUGL = '$frugl'"
  printf 'FILES = "'
  tar -c ./*.py marks.json | xz -9 | base64 | tr -d '\n'
  echo '"'
  cat <<'PY'
import base64, io, os, subprocess, tarfile

def sh(command):
    print("$", command, flush=True)
    subprocess.run(["bash", "-eo", "pipefail", "-c", command], check=True)

# The model and the build stay out of the results of the kernel.
os.makedirs("/tmp/work", exist_ok=True)
os.chdir("/tmp/work")
with tarfile.open(fileobj=io.BytesIO(base64.b64decode(FILES)), mode="r:xz") as tar:
    tar.extractall("safety-forms", filter="data")
sh("nvidia-smi -L; df -h /tmp | tail -1")
# A cargo that is there may be too old for frugl.
sh("curl -sSf --retry 5 https://sh.rustup.rs | sh -s -- -y --profile minimal -q")
os.environ["PATH"] = os.path.expanduser("~/.cargo/bin") + ":" + os.environ["PATH"]
sh(f"""git init -q frugl && cd frugl && git fetch -q --depth 1 https://github.com/ambujone/frugl {FRUGL}
git checkout -q FETCH_HEAD && cargo build --release -q -p frugl-cli""")
os.environ["PATH"] = "/tmp/work/frugl/target/release:" + os.environ["PATH"]
out = "/kaggle/working/safety-forms"
os.makedirs(out)
# The saves of the training go straight to the results.
os.symlink(out, "safety-forms/out")
try:
    sh("python3 safety-forms/run.py")
finally:
    sh(f"cp safety-forms/data/*.replies.jsonl safety-forms/data/test.jsonl {out}/ || true")
PY
} > "$tmp/run.py"
cat > "$tmp/kernel-metadata.json" <<JSON
{"id": "$kernel", "title": "frugl-safety-forms", "code_file": "run.py", "language": "python", "kernel_type": "script",
 "is_private": true, "enable_gpu": true, "enable_internet": true, "machine_shape": "NvidiaTeslaT4",
 "dataset_sources": [], "competition_sources": [], "kernel_sources": []}
JSON
# A refused push can exit with 0.
pushed="$(kaggle kernels push -p "$tmp" --accelerator NvidiaTeslaT4 -t 18000 2>&1)" || true
echo "$pushed"
case "$pushed" in *successfully*) ;; *) echo "Kaggle did not take the kernel" >&2; exit 1 ;; esac

while :; do
  sleep 60
  status="$(kaggle kernels status "$kernel" 2> /dev/null || true)"
  case "$status" in *COMPLETE* | *ERROR* | *CANCEL*) break ;; esac
done
echo "$status"
mkdir -p kaggle
kaggle kernels output "$kernel" -p kaggle -q
python3 - kaggle <<'PY'
import glob, json, sys
for path in glob.glob(sys.argv[1] + "/*.log"):
    for entry in json.load(open(path)):
        sys.stdout.write(entry.get("data", ""))
PY
