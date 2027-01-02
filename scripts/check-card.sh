#!/usr/bin/env bash
# Checks in at most ten minutes, after a build, that frugl trains right on your
# graphics card, and times a step on the card and on the processor.
#
#   scripts/check-card.sh [chat]
#
# It needs Linux, Rust, curl and the driver of the card. It trains two small
# models on the card and in frugl's interpreter and compares every loss. Then it
# trains one of 12.6M params on the card and on the processor. It downloads tiny
# Shakespeare (1.1 MB). With `chat` it also downloads Qwen3-0.6B (1.5 GB) and
# compares an answer of 30 tokens with the one of the processor, which takes
# longer. It ends with a few lines to paste into an issue and sends nothing.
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
# losses NAME PROGRAM STEPS [BACKEND]: every loss has to be within 1e-4 of the
# one of BACKEND, which is the interpreter, relative to it.
losses() {
  local worst with=${4:-interp}
  run 80 "$1-card" "$frugl" train "$2" --backend vulkan --steps "$3" --log "$out/$1-card.log" || return
  run 80 "$1-$with" "$frugl" train "$2" --backend "$with" --steps "$3" --log "$out/$1-$with.log" || return
  worst=$(paste "$out/$1-card.log" "$out/$1-$with.log" | awk -v steps="$3" '
    { split($0, part, /"loss": *|"loss":/); a = part[2] + 0; b = part[3] + 0
      if (b == 0) next
      d = (a - b) / b; if (d < 0) d = -d; if (d > w) w = d; n++ }
    END { if (n < steps) print "missing"; else printf "%.1e", w }')
  if awk -v w="$worst" 'BEGIN { exit !(w != "missing" && w + 0 < 1e-4) }'; then
    say PASS "$1: $3 losses, the furthest is $worst from the one of --backend $with (at most 1e-4)"
  else
    say FAIL "$1: the furthest loss is $worst from the one of --backend $with (at most 1e-4)"
    bad=1
  fi
}

# step LOG: the time of a step in the second half of a run.
step() {
  awk '{ split($0, part, /"seconds":/); at[NR] = part[2] + 0 }
    END { half = int(NR / 2)
      if (half) printf "%.1f ms a step", (at[NR] - at[half]) * 1000 / (NR - half)
      else print "not measured" }' "$1" 2>/dev/null || echo "not measured"
}
# gemm NAME: what multiplies the matrices in the run NAME.
gemm() { sed -n 's/^.*step .*GEMM: //p' "$out/$1.err" "$out/$1.txt" 2>/dev/null; }

if [ -z "${FRUGL:-}" ]; then
  echo "building frugl"
  run 900 build cargo build --release -p frugl-cli || exit 1
fi
start=$SECONDS
say "" "$("$frugl" --version), $(uname -sm)"
[ -f examples/shakespeare/shakespeare.txt ] || (cd examples/shakespeare && run 60 data ./fetch.sh)
losses tiny examples/tiny/tiny.frugl 50
card=$(gemm tiny-card)
card=${card:-none, driver none}
say "" "the card: $card"
steps=20
case $card in *llvmpipe* | *SwiftShader*)
  say "" "this is a driver for the processor and not a card"
  steps=6
  ;;
esac
losses shakespeare examples/shakespeare/shakespeare.frugl 5
# The tiny model with more and wider layers and longer pieces of text.
cp examples/tiny/*.txt "$out"
sed -E 's/maxT = 16;/maxT = 128;/; s/ T = 16;/ T = 128;/; s/const C = 32;/const C = 512;/
  s/ L = 2;/ L = 4;/; s/NH = 4;/NH = 8;/; s/lr = 3e-3/lr = 1e-4/; /^  (eval|budget|allow) /d' \
  examples/tiny/tiny.frugl >"$out/time.frugl"
losses time "$out/time.frugl" "$steps" c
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
right=right
if [ $bad = 0 ]; then
  say PASS "all of it in $((SECONDS - start)) s"
else
  right="FAILED: $(sed -n 's/^FAIL \([a-z]*\).*/\1/p' "$out/report.txt" | sort -u | xargs)"
  echo "FAIL see $out"
fi
processor=$(sed -n 's/^model name[^:]*: //p' /proc/cpuinfo | head -n 1)
echo
echo "Please paste these lines into https://github.com/ambujone/frugl/issues/new"
echo
cat <<END
card: ${card%, driver *}
driver: ${card##*, driver }
losses: $right
step on the card: $(step "$out/time-card.log")
step on the processor: $(step "$out/time-c.log"), $(nproc) threads of ${processor:-$(uname -m)}, $(gemm time-c)
with: $("$frugl" --version), $(uname -sm)
END
exit $bad
