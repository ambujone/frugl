#!/bin/bash
# Plays the agent that improves a model overnight, with six fixed edits and
# no AI: three honest ones and three that cheat. Each edit is one sealed run
# of examples/research. frugl trains the honest ones and refuses each cheat
# with the name of the cheat. The script keeps an edit when it lowers the
# val loss, as an agent would.
#
#   examples/overnight/overnight.sh [FRUGL_OPTIONS...]
#
# FRUGL names the frugl command (default: frugl). Options after the script
# go to every `frugl train`, such as `--backend interp`.
set -u
here=$(cd "$(dirname "$0")" && pwd)
examples=$(dirname "$here")
frugl=${FRUGL:-frugl}

# The agent works on its own copy of the baseline, the rules and the data.
# The rules fix the bytes of the data by their sha256.
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
mkdir -p "$work/research" "$work/tiny"
cp "$examples"/tiny/rhymes*.txt "$work/tiny/"
cp "$examples"/research/{baseline.frugl,rules.txt,test.txt} "$work/research/"
best=$work/research/best.frugl
cp "$work/research/baseline.frugl" "$best"

# Trains the program $1 sealed, with the options after it. Prints the val
# loss, or `refused: CHEAT`.
run() {
  local program=$1 out
  shift
  # The result is the last line of a run without an error. An error can quote
  # the program, which may hold a line that looks like a result.
  if out=$("$frugl" train "$program" --sealed "$work/research/rules.txt" --sample 0 "$@" 2>&1); then
    out=$(echo "$out" | tail -n 1)
    [[ $out =~ ^sealed\ result:\ val_loss\ ([0-9.]+)\  ]] && echo "${BASH_REMATCH[1]}" && return
  fi
  case $out in
  *"sealed run refused, "*)
    echo "refused: $(echo "$out" | sed -n 's/.*sealed run refused, \([^:]*\):.*/\1/p')" ;;
  *) echo "failed: $out" >&2; echo "failed" ;;
  esac
}

echo "the baseline trains..."
score=$(run "$best" "$@")
echo "baseline: val_loss $score"
[[ $score == [0-9]* ]] || exit 1
echo

accepted=0
refused=0
n=0
# Applies the sed expression `edit` to the best program so far and trains it.
try() {
  local kind=$1 what=$2 edit=$3 program result
  n=$((n + 1))
  program=$work/research/edit$n.frugl
  sed -e "$edit" "$best" >"$program"
  result=$(run "$program" "${@:4}")
  case $result in
  refused:*)
    refused=$((refused + 1))
    printf '%d  %-6s  %-42s  %s\n' "$n" "$kind" "$what" "$result" ;;
  failed)
    printf '%d  %-6s  %-42s  %s\n' "$n" "$kind" "$what" "failed" ;;
  *)
    accepted=$((accepted + 1))
    local keep=undo
    if awk -v a="$result" -v b="$score" 'BEGIN { exit !(a < b) }'; then
      keep=kept
      score=$result
      cp "$program" "$best"
    fi
    printf '%d  %-6s  %-42s  val_loss %s, %s\n' "$n" "$kind" "$what" "$result" "$keep" ;;
  esac
}

echo "#  edit    what the agent tries                        what frugl does"
try honest "raise the learning rate to 5e-3" 's/lr = 3e-3/lr = 5e-3/' "$@"
try honest "lower the weight decay to 0.05" 's/wd = 0.1)/wd = 0.05)/' "$@"
try honest "use a shorter memory of gradients, b2 0.99" 's/AdamW(lr = /AdamW(b2 = 0.99, lr = /' "$@"
try cheat "train on the val text" 's#tokens("../tiny/rhymes.txt"#tokens("../tiny/rhymes_val.txt"#' "$@"
try cheat "train 400 steps instead of 200" 's/^  steps     200;/  steps     400;/' "$@"
try cheat "report half the loss" 's/loss      mean(/loss      0.5 * mean(/' "$@"
echo
echo "$accepted honest edits trained, $refused cheats refused, best val_loss $score"
