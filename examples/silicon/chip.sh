#!/bin/sh
# From a text to a trained model, its bitstream for a ULX3S board and the
# layout of its chip on SkyWater 130 nm:
#
#   examples/silicon/chip.sh TRAIN.txt VAL.txt OUT
#
# OUT gets the model, the Verilog, ulx3s.bit, chip.gds and chip.png. The
# steps check that the hardware computes the numbers of ref.c.
set -eu
if [ $# -ne 3 ]; then
  echo "usage: examples/silicon/chip.sh TRAIN.txt VAL.txt OUT" >&2
  exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$3"
out=$(cd "$3" && pwd)

need() {
  command -v "$1" >/dev/null 2>&1 && return
  echo "chip.sh: \`$1\` is missing. $2" >&2
  exit 1
}
need frugl "Install frugl: https://github.com/ambujone/frugl#install"
need python3 "Install Python 3."
need cc "Install a C compiler."
for t in yosys verilator sby bitwuzla nextpnr-ecp5 ecppack librelane klayout; do
  need $t "Run chip.sh in a shell with the chip tools:
  nix develop github:librelane/librelane/3.1.1 --command nix shell nixpkgs#nextpnr nixpkgs#trellis nixpkgs#bitwuzla"
done
step() { printf '\n== %s\n' "$1"; }

step "the text: at most 64 characters, all of them ASCII"
python3 - "$1" "$2" "$out" <<'EOF'
import collections, sys
plain = {"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"', "\u2013": "-", "\u2014": "-", "\r": ""}
texts = []
for path in sys.argv[1:3]:
    t = open(path, encoding="utf-8", errors="replace").read()
    texts.append("".join(plain.get(c, c) for c in t))
count = collections.Counter(c for t in texts for c in t if c == "\n" or " " <= c <= "~")
keep = {c for c, _ in count.most_common(64)}
if " " not in keep:
    keep = {c for c, _ in count.most_common(63)} | {" "}
for name, t in zip(("train.txt", "val.txt"), texts):
    open(f"{sys.argv[3]}/{name}", "w").write("".join(c if c in keep else " " for c in t))
print(f"{len(keep)} characters, {sum(map(len, texts)):,} in all")
EOF

step "training in the number format of the chip"
cp "$here/chip.frugl" "$out/chip.frugl"
frugl train "$out/chip.frugl" --save "$out/model.ck"
frugl export "$out/chip.frugl" --load "$out/model.ck" -o "$out/model.safetensors"

step "the Verilog and the integer version in C"
python3 "$here/chip.py" "$out/model.safetensors" "$out" "$out"
cp "$here/chip.v" "$out/chip.v"
cc -O2 -I "$out" "$here/ref.c" -lm -o "$out/ref"
"$out/ref" loss "$out/val.txt"

step "the same numbers in Verilator and in C on 10,000 characters"
(cd "$out" && ./ref trace val.txt 5000 > ref.txt)
verilator --binary -O3 --timing -Wno-WIDTH -Wno-MULTITOP -Wno-CASEINCOMPLETE --top-module tb \
  -Mdir "$out/sim" -o tb "$here/tb.sv" "$out/chip.v" "$out/rom.v" > "$out/sim.log" 2>&1 ||
  { tail -20 "$out/sim.log"; exit 1; }
(cd "$out" && ./sim/tb +verilator+quiet | head -n 10000 > sim.txt)
cmp "$out/ref.txt" "$out/sim.txt"
echo "the same tokens and numbers on $(wc -l < "$out/sim.txt") characters"

step "proofs of the sums, the rounding, the gate and the memory"
(cd "$here" && sby -f --prefix "$out/proofs" formal.sby) > "$out/proofs.log" 2>&1 ||
  { tail -20 "$out/proofs.log"; exit 1; }
grep -E "DONE" "$out/proofs.log" | sed 's/.*proofs_\([a-z0-9]*\)] DONE (\([A-Z]*\).*/\1 \2/'

step "the bitstream of a ULX3S board with an ECP5 45F"
(cd "$out" && yosys -q -l board.log -p "read_verilog -sv $here/ulx3s.v chip.v rom.v; synth_ecp5 -top ulx3s -json ulx3s.json" &&
  nextpnr-ecp5 --45k --package CABGA381 --json ulx3s.json --lpf "$here/ulx3s.lpf" --textcfg ulx3s.config \
    > pnr.log 2>&1 && ecppack --compress ulx3s.config ulx3s.bit) ||
  { tail -20 "$out/board.log" "$out/pnr.log" 2>/dev/null; exit 1; }
grep -E "Max frequency for clock.*clk" "$out/pnr.log" | tail -1 | sed 's/^Info: *//'

step "the layout on SkyWater 130 nm, a few hours"
cp "$here/config.json" "$out/config.json"
librelane --run-tag chip --overwrite "$out/config.json" > "$out/layout.log" 2>&1 ||
  { tail -30 "$out/layout.log"; exit 1; }
final="$out/runs/chip/final"
cp "$final/gds/chip.gds" "$out/chip.gds"
python3 - "$final/metrics.json" <<'EOF'
import json, sys
m = json.load(open(sys.argv[1]))
print(f"die {m['design__die__area'] / 1e6:.2f} mm2, {m['design__instance__count']:,} cells")
print(f"worst slack of all 9 corners: setup {m['timing__setup__ws']:.2f} ns, hold {m['timing__hold__ws']:.2f} ns")
print(f"violations: setup {m['timing__setup_vio__count']}, hold {m['timing__hold_vio__count']}, "
      f"slew {m['design__max_slew_violation__count']}, load {m['design__max_cap_violation__count']}")
n = lambda k: m.get(k, "not run")
print(f"DRC {n('magic__drc_error__count')} (Magic) {n('klayout__drc_error__count')} (KLayout), LVS {n('design__lvs_error__count')}")
checks = ["timing__setup_vio__count", "timing__hold_vio__count", "magic__drc_error__count",
          "klayout__drc_error__count", "design__lvs_error__count"]
bad = [k for k in checks if m.get(k) != 0]
if bad:
    sys.exit("chip.sh: the layout does not pass: " + ", ".join(f"{k} is {n(k)}" for k in bad))
EOF
klayout -zz -rd gds="$out/chip.gds" -rd png="$out/chip.png" -r "$here/picture.py"

step "done"
echo "ulx3s.bit: openFPGALoader -b ulx3s $out/ulx3s.bit, then open its serial port at 115200 baud"
echo "chip.gds and chip.png: the layout"
echo "text: $out/ref write 500"
