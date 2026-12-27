#!/usr/bin/env bash
# Checks in five minutes, after a build, that frugl trains right on your
# graphics card.
#
#   scripts/check-card.sh [chat]
#
# It needs Linux, Rust, curl and the driver of the card. It trains two small
# models on the card and in frugl's interpreter and compares every loss. With
# `chat` it also downloads Qwen3-0.6B (1.5 GB) and compares an answer of 30
# tokens with the one of the processor.
# FRUGL names a frugl that is built already. Every command stops at its limit.
set -uo pipefail
cd "$(dirname "$0")/.."
out=$(mktemp -d)
frugl=${FRUGL:-target/release/frugl}
bad=0

say() { printf '%-4s %s\n' "$1" "$2" | tee -a "$out/report.txt"; }
# run SECONDS NAME COMMAND...: keeps what the command prints in $out/NAME.txt
# and its messages in $out/NAME.err. Its input is $asked.
asked=
run() {
  timeout "$1" "${@:3}" >"$out/$2.txt" 2>"$out/$2.err" <<<"$asked" && return
  say FAIL "$2 stopped with exit code $? (124 is the time limit of $1 s):"
  tail -n 5 "$out/$2.err" | tee -a "$out/report.txt"
  bad=1
  return 1
}
# losses NAME PROGRAM STEPS: every loss has to be within 1e-4 of the
# interpreter's, relative to it.
losses() {
  run 90 "$1-card" "$frugl" train "$2" --backend vulkan --steps "$3" --log "$out/$1-card.log" || return
  run 90 "$1-interp" "$frugl" train "$2" --backend interp --steps "$3" --log "$out/$1-interp.log" || return
  local worst
  worst=$(paste "$out/$1-card.log" "$out/$1-interp.log" | awk -v steps="$3" '
    { split($0, part, /"loss": *|"loss":/); a = part[2] + 0; b = part[3] + 0
      if (b == 0) next
      d = (a - b) / b; if (d < 0) d = -d; if (d > w) w = d; n++ }
    END { if (n < steps) print "missing"; else printf "%.1e", w }')
  if awk -v w="$worst" 'BEGIN { exit !(w != "missing" && w + 0 < 1e-4) }'; then
    say PASS "$1: $3 losses, the furthest is $worst from the interpreter's (at most 1e-4)"
  else
    say FAIL "$1: the furthest loss is $worst from the interpreter's (at most 1e-4)"
    bad=1
  fi
}

if [ -z "${FRUGL:-}" ]; then
  echo "building frugl"
  run 900 build cargo build --release -p frugl-cli || exit 1
fi
start=$SECONDS
say "" "$("$frugl" --version), $(uname -sm)"
[ -f examples/shakespeare/shakespeare.txt ] || (cd examples/shakespeare && run 60 data ./fetch.sh)
losses tiny examples/tiny/tiny.frugl 50
card=$(sed -n 's/^Vulkan step compiled.*GEMM: //p' "$out/tiny-card.err" "$out/tiny-card.txt")
say "" "the card: ${card:-none}"
case $card in *llvmpipe* | *SwiftShader*) say "" "this is a driver for the processor and not a card" ;; esac
losses shakespeare examples/shakespeare/shakespeare.frugl 5
if [ "${1:-}" = chat ]; then
  model=Qwen/Qwen3-0.6B
  asked="Write a Python function that adds two numbers."
  ask=(--weights q4 --temperature 0 --tokens 30)
  if run 900 chat-card "$frugl" chat "$model" --backend vulkan "${ask[@]}" &&
    run 300 chat-c "$frugl" chat "$model" --backend c --portable-gemm "${ask[@]}"; then
    if cmp -s "$out/chat-card.txt" "$out/chat-c.txt"; then
      say PASS "chat: the same answer as on the processor"
    else
      say FAIL "chat: another answer than on the processor"
      bad=1
    fi
  fi
fi
echo
if [ $bad = 0 ]; then say PASS "all of it in $((SECONDS - start)) s"; else say FAIL "see $out"; fi
echo "Please send $out/report.txt to https://github.com/ambujone/frugl/issues"
exit $bad
