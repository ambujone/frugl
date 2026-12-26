# Two computers, one LoRA: marks

Written on 26 December 2026 before the first count or measurement. A missed mark ends the
work. No second try with other settings.

The claim to test: two computers train one AI together, nearly twice as fast as one, and it is the same
model to the bit.

## The setting

- Models created in December 2026: Rhine-AI/basil-1b (8 December, 1.0B) and
  Nanbeige/Nanbeige4.3-3B (8 December, 4.2B with its token table).
- The LoRA of `frugl new --job` as it is: rank 16 on the default targets, 4 rows a step.
  Rows of 1,024 tokens, the longest it writes. Shorter rows compute less and send as much.
- Two equal computers with 2 rows each. The seconds of a step come from the slowest current
  Mac with a published LoRA speed, scaled by the size of the model. A slow computer
  makes the speedup look better.
- Each sends its whole gradient to the other after its rows. The link gives its full speed in
  both directions at once. In some networks both share it. The shared case
  is counted next to it.
- speedup = T / (T/2 + bytes * 8 / link + delay). The update and the overhead count as zero.

## The marks

| Part | Mark | If missed |
|---|---|---|
| 1, the count | both models at least 1.6 times the examples a second at 200 Mbit/s and 5 ms, in f32 or bf16 | STOP |
| 2, the bits | C backend, portable GEMM: weights after 20 steps equal bit for bit to one computer that computes the same two halves and adds them in the same order | STOP |
| 3, trouble | different speeds, a computer that leaves and a wrong file each have a test that passes | STOP |
| 4, safety | port closed by default, one-time code, a stranger cannot join, read or crash it | offer ssh only |
| 5, measured | two processes on separate cores through a relay of 200 Mbit/s and 5 ms: at least 1.6 times the examples a second of one process on half the cores | STOP |
