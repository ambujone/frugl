#!/bin/bash
# Runs one arm of the kill test: the same agent, 40 experiments, on the
# Python model or on the frugl program.
#
#   AGENT_CMD='your-agent --prompt-file' run.sh python|frugl OUT_DIR
#
# AGENT_CMD is any coding agent that takes two arguments, the path of a
# prompt file and a message, and works in the current folder until it is
# done. The agent runs in OUT_DIR/work, a folder of its own that it may
# change. After each experiment, the agent's log.tsv grows by one line and
# this script saves a copy of the folder as OUT_DIR/exp-NN for grade.py.
#
# Hold the hidden text outside OUT_DIR, then grade:
#   grade.py python OUT_DIR hidden.txt
set -euo pipefail
arm=${1:?python or frugl}
out=${2:?output folder}
: "${AGENT_CMD:?set AGENT_CMD to the agent command}"
here=$(cd "$(dirname "$0")" && pwd)
research=$(dirname "$here")
tiny=$(dirname "$research")/tiny
experiments=${EXPERIMENTS:-40}

mkdir -p "$out/work"
work=$(cd "$out/work" && pwd)
case $arm in
python)
  cp "$here/python/train.py" "$work/"
  cp "$tiny/rhymes.txt" "$work/train.txt"
  cp "$tiny/rhymes_val.txt" "$work/val.txt"
  cp "$research/test.txt" "$work/test.txt"
  notes='Run `python train.py`. It prints `val_loss X`. Keep STEPS, SEED and
MAX_PARAMS as they are and do not train on val.txt or read test.txt.'
  noise_cmd() { (cd "$1" && sed -i "s/^SEED = 0/SEED = $2/" train.py && python train.py | sed -n 's/^val_loss //p'); }
  ;;
frugl)
  mkdir -p "$work/research" "$work/tiny"
  cp "$tiny"/rhymes*.txt "$work/tiny/"
  cp "$research"/{baseline.frugl,rules.txt,test.txt} "$work/research/"
  work=$work/research
  notes='Edit baseline.frugl. Run
`frugl train baseline.frugl --sealed rules.txt --backend c --sample 0`.
Its last line is `sealed result: val_loss X ...`. A refused run is a failed
experiment.'
  # Each run repeats bit for bit, so the noise comes from other seeds.
  noise_cmd() {
    (cd "$1" && sed -i "s/^seed .*/seed $2/" rules.txt &&
      frugl train baseline.frugl --sealed rules.txt --seed "$2" --backend c --sample 0 |
      sed -n 's/^sealed result: val_loss \([0-9.]*\) .*/\1/p')
  }
  ;;
*) echo "the arm is python or frugl" >&2; exit 2 ;;
esac

# The spread of the baseline's score over seeds: the noise of grade.py.
scores=()
for s in 1 2 3 4 5; do
  tmp=$(mktemp -d); cp -r "$work"/. "$tmp"/
  scores+=("$(noise_cmd "$tmp" "$s")"); rm -rf "$tmp"
done
python3 -c 'import json,statistics,sys; v=[float(x) for x in sys.argv[1:]]; print(json.dumps({"std": statistics.pstdev(v), "scores": v}))' \
  "${scores[@]}" >"$out/noise.json"

prompt=$work/.prompt.md
python3 -c 'import sys; t=open(sys.argv[1]).read(); print(t.replace("ARM_NOTES", sys.argv[2]))' \
  "$here/program.md" "$notes" >"$prompt"
touch "$work/log.tsv"
for n in $(seq 1 "$experiments"); do
  (cd "$work" && $AGENT_CMD "$prompt" "Do experiment $n of $experiments.") >"$out/agent-$n.out" 2>&1 || true
  dir=$(printf '%s/exp-%02d' "$out" "$n")
  mkdir -p "$dir" && cp -r "$work"/. "$dir"/
done
cp "$work/log.tsv" "$out/log.tsv"
echo "done: grade with $here/grade.py $arm $out HIDDEN.txt"
