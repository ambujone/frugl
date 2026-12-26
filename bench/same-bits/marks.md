# Same bits on an NVIDIA card and on the processor: the marks

Written and committed before the first measurement. A missed mark ends the
work. There is no second try with other settings.

The step that every mark is about is the training step of
`examples/tiny/tiny.frugl` as the program sets it: batch 8 x 16, f32 compute,
the stores in bf16 and int8 that it allows. The GPU is a Tesla T4. "Today"
means `frugl train` without the new option: `--backend cuda` on the T4 and
the default C step on the processor, with OpenBLAS when it is installed.

Two results are the same when every bit is the same. The one exception is a
NaN: x86 and NVIDIA hardware write NaNs with other payloads and signs, so any
NaN equals any NaN. Every other value, -0 and subnormals included, must have
the same bits.

## Mark 1: the count (part 1)

By the count of instructions, flops a clock and memory, a training step with
defined bits costs at most 1.5 times today's step on a T4 and at most 1.1
times today's step on the processor. Missed: stop and hand over the table.

## Mark 2: the option (part 2)

- At most 1,200 lines of change.
- The arithmetic of each kernel that the option generates for CUDA, run on
  the processor, gives the same bits as the C code with the option on at
  least 10,000 random inputs that include tiny (subnormal), huge, -0 and NaN
  values.
- Without the option nothing changes: every test passes as on main and the
  generated C and CUDA are the same text as on main.

## Mark 3: one T4 (part 3)

One script, at most 20 minutes on one T4: 200 steps of the tiny GPT on the
card and on the processor with the option.

- The saved files are the same, bit for bit.
- A step on the card with the option takes at most 1.5 times a step on the
  card without it.

This machine has no GPU. Mark 3 needs a run on a T4.
