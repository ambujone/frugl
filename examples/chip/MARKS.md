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
