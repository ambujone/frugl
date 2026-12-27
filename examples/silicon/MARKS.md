# From the training to a chip: the marks

Written on 26 December 2026 before the first measurement. A missed mark
ends the work. No mark moves later.

## Part 1: the count

SkyWater 130 nm, the open SKY130 kit, one character model of 5,000 to 50,000
parameters with weights of 1.58 to 4 bits:

1. The whole model fits in 10 mm2 by the count.
2. It writes at least 1,000 characters a second.
3. Its loss on held-out text is at most 0.15 nats above the same model in f32.
4. No tool takes a language model from the training to the layout in one
   command yet.

An FPGA that open tools program from start to end:

1. The whole model fits by the count in a board of at most $300.
2. It writes at least 1,000 characters a second.
3. The same mark for the loss.
4. No tool takes a language model from the training to that board in one
   command yet.

Each target needs all four of its marks.

## Part 2: the Verilog

1. Verilator gives the same tokens and the same integers inside as an integer
   version in C on 10,000 characters.
2. For each kind of block Yosys or an SMT solver proves that the hardware
   equals the integer definition. Where a proof does not finish, say so.
3. At most 1,500 lines and no new dependency of the crates.

## Part 3: the layout

1. No timing violation at the chosen clock.
2. DRC and LVS are clean by the tools.

## Part 4: one command

A second model with other text goes through the same command and no line is
changed by hand.

## How each number is measured

Fixed before the first measurement.

- The model: 2 layers of 64 channels, a gated memory of 96 numbers in
  each layer and 64 characters, 45,440 weights. Weights have 4 bits (-7 to
  7 eighths), values 8 bits. It trains on stories from TinyStories that use
  only plain letters and punctuation, 95% for training and 5% held out.
- The quality mark: the same program trains twice for 6,000 steps, once in
  f32 and once in the number format of the chip. The f32 loss is frugl's
  loss on 40 batches of held-out text. The chip's loss comes from the
  integer version in C on all held-out text in windows of 128 characters,
  with the memory cleared at the start of each window as in training.
- The speed mark: the clock comes from the timing report of the layout
  or for part 1 from the count. The cycles for a character come from
  Verilator.
- The area mark: the count in part 1 is the cell area that Yosys gives for
  one real layer against the SKY130 cells, scaled to the model, divided by
  a cell density of 50%.

## Results

Measured on 26 and 27 December 2026 with frugl built from 08a2ac75. The
machine restarted during both layouts. Each went on from its last finished
step with `librelane --from`.

| Mark | Result | Met |
|---|---|---|
| SKY130: fits in 10 mm2 by the count | 0.87 mm2 (Yosys: one layer of weights 0.042 mm2, all weights 0.089 mm2, the rest 0.346 mm2, at 50% density) | yes |
| SKY130: 1,000 characters a second | count: 6,724 at 25 MHz. Layout: 2,689 at 10 MHz (3,718 clocks a character) | yes |
| Loss at most 0.15 nats above f32 | 1.2816 (integer C, 893,440 held-out characters) against 1.1482 (f32), 0.133 more | yes |
| No one-command tool | none found from the training to a layout or a bitstream of a language model | yes |
| FPGA: fits a board of at most $300 | ULX3S with ECP5 45F, listed at $135 to $235. 59% of the logic, 52 of 72 multipliers | yes |
| FPGA: 1,000 characters a second | 3,362 at 12.5 MHz. The routed design reaches 21.3 MHz | yes |
| Verilator equals C on 10,000 characters | the same tokens and integers, for both models of part 4 | yes |
| Each kind of block proven | dot16, both roundings, gate and memory proven by SymbiYosys with Bitwuzla | yes |
| At most 1,500 lines, no dependency | 1,135 lines in all, 985 of them code. No change to the crates but one test | yes |
| Layout: no timing violation at the chosen clock | missed at 16.7 MHz, the first clock with a finished layout, by 14 ns in the slow corner. At 10 MHz, chosen after that: no setup or hold violation in all 9 corners, worst slack 21.3 ns setup and 0.11 ns hold | no at first, yes at 10 MHz |
| Layout: DRC and LVS clean | DRC 0 (Magic), 0 (KLayout), LVS 0 on a die of 4.40 mm2 | yes |
| A second text through the same command | Shakespeare, no line changed: Verilator equals C, proofs pass, bitstream at 20.2 MHz, layout 4.41 mm2 with no setup or hold violation in 9 corners (worst 30.4 ns), DRC 0, LVS 0 | yes |

No chip was made and no board ran the bitstream. The speeds are clocks
counted in Verilator times the clock of the timing report.

The tables of weights and biases, the adder of the bias, the sequencer, xorshift and the choice of
the next character are checked by simulation only. Not proven.

The layout of the stories also has 54,842 pins over the slew limit and 918
nets over the load limit in some corner, most of them inside the weight
tables, and 9 nets with antenna violations (Shakespeare: 58,932, 1,248 and
14). The tools report these as warnings. It has no
Caravel harness. So it is not ready for a shuttle as it is.

The first layouts did not pass. At 25 MHz with 45%, 30% and 20% of the area
in cells, one table of 64 bits did not route. Sixteen tables of 4 bits
routed at 18% and 14%. At 16.7 MHz the slow corner missed by 14 ns. A
synthesis without buffers did not finish its repair in two hours. The
settings in config.json are the ones that passed.
