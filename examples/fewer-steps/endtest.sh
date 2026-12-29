#!/bin/sh
# The end test: the baseline and the agents' recipe as sealed runs on seeds
# 10, 11 and 12, which no agent saw. It passes when the
# agents' recipe reaches a val_loss at most the baseline's on each seed with
# 85% of the tokens or fewer. It makes six sealed runs.
set -eu
cd "$(dirname "$0")"
frugl=${FRUGL:-frugl}
[ -f train.txt ] && [ -f val.txt ] && [ -f test.txt ] || ./fetch.sh
dir=$(mktemp -d)
result() {  # program seed -> "val_loss tokens"
  sed -e "s# train\.txt# $PWD/train.txt#" -e "s# val\.txt# $PWD/val.txt#" \
    -e "s# test\.txt# $PWD/test.txt#" -e "s/^seed .*/seed     $2/" rules.txt > "$dir/rules.txt"
  "$frugl" train "$1" --sealed "$dir/rules.txt" --seed "$2" > "$dir/out" 2>&1 || { tail -3 "$dir/out" >&2; exit 1; }
  tail -1 "$dir/out" | awk '{for (i = 3; i < NF; i += 2) v[$i] = $(i + 1); print v["val_loss"], v["tokens"]}'
}
pass=0
printf '%-5s %-17s %-17s %s\n' seed baseline agents "agents' tokens"
for seed in 10 11 12; do
  set -- $(result baseline.frugl $seed) $(result agents.frugl $seed)
  [ $# = 4 ] || exit 1
  ok=$(awk -v b="$1" -v bt="$2" -v a="$3" -v at="$4" 'BEGIN { print (a <= b && at <= 0.85 * bt) ? "under" : "over" }')
  [ "$ok" = under ] && pass=$((pass + 1))
  printf '%-5s %-17s %-17s %s, %s the baseline\n' "$seed" "$1" "$3" \
    "$(awk -v a="$4" -v b="$2" 'BEGIN { printf "%.0f%% fewer", 100 * (1 - a / b) }')" "$ok"
done
echo "$pass of 3 seeds reach the baseline's loss with at least 15% fewer tokens"
[ "$pass" = 3 ]
