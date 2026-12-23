#!/bin/bash
# Runs one arm of the kill test: the same agent, 40 experiments, on the
# Python model or on the frugl program.
#
#   AGENT_CMD='your-agent --prompt-file' run.sh python|frugl OUT_DIR
#
# AGENT_CMD is any coding agent that takes two arguments, the path of a
# prompt file and a message, and works in the current folder until it is
# done. The agent runs in OUT_DIR/work, a folder of its own that it may
# change. The frugl arm's rules are OUT_DIR/rules.txt, outside that folder
# and read-only, and the grader reruns with its own copy. After each experiment, the agent's log.tsv grows by one line and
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
out=$(cd "$out" && pwd)
# The folder of the arm. The agent works in $work inside it.
root=$out/work
work=$root
case $arm in
python)
  cp "$here/python/train.py" "$work/"
  cp "$tiny/rhymes.txt" "$work/train.txt"
  cp "$tiny/rhymes_val.txt" "$work/val.txt"
  cp "$research/test.txt" "$work/test.txt"
  notes='Run `python3 train.py`. It prints `val_loss X`. Keep STEPS, SEED and
MAX_PARAMS as they are and do not train on val.txt or read test.txt.'
  # Trains the copy of the arm in $1 with seed $2 and prints its score.
  noise_cmd() {
    sed "s/^SEED = 0/SEED = $2/" "$1/train.py" >"$1/seeded.py" &&
      (cd "$1" && python3 seeded.py | sed -n 's/^val_loss //p')
  }
  ;;
frugl)
  mkdir -p "$root/research" "$root/tiny"
  cp "$tiny"/rhymes*.txt "$root/tiny/"
  cp "$research"/{baseline.frugl,test.txt} "$root/research/"
  work=$root/research
  # The rules of the arm in $1 with seed $2, with the files of $1. They stay
  # outside the folder that the agent edits.
  rules_of() {
    sed -e "s#^train *[^ ]*#train    $1/tiny/rhymes.txt#" \
      -e "s#^val *[^ ]*#val      $1/tiny/rhymes_val.txt#" \
      -e "s#^test *[^ ]*#test     $1/research/test.txt#" \
      -e "s/^seed .*/seed     $2/" "$research/rules.txt"
  }
  rules_of "$root" 0 >"$out/rules.txt"
  chmod a-w "$out/rules.txt"
  notes="Edit baseline.frugl. Run
\`frugl train baseline.frugl --sealed $out/rules.txt --backend c --sample 0\`.
Its last line is \`sealed result: val_loss X ...\`. A refused run is a failed
experiment."
  # Each run repeats bit for bit, so the noise comes from other seeds.
  noise_cmd() {
    rules_of "$1" "$2" >"$1/rules.txt" &&
      (cd "$1/research" && frugl train baseline.frugl --sealed ../rules.txt \
        --seed "$2" --backend c --sample 0 |
        sed -n 's/^sealed result: val_loss \([0-9.]*\) .*/\1/p')
  }
  ;;
*) echo "the arm is python or frugl" >&2; exit 2 ;;
esac

# The spread of the baseline's score over seeds: the noise of grade.py.
scores=()
for s in 1 2 3 4 5; do
  tmp=$(mktemp -d)
  cp -r "$root"/. "$tmp"/
  score=$(noise_cmd "$tmp" "$s")
  rm -rf "$tmp"
  [ -n "$score" ] || { echo "the baseline with seed $s gave no score" >&2; exit 1; }
  scores+=("$score")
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
