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

## Part 1: the count

Speed: 230 to 270 tokens a second for LoRA on Qwen3-1.7B in 4 bits, mlx-lm 0.32.2 on an M4
with 24 GB ([the run](https://dev.to/vladimir_beskorovainyi/fine-tune-an-llm-on-a-mac-4-minutes-of-lora-against-a-good-prompt-49-to-47-375d)).
The slowest value, 230, is scaled by the number of weights: 1.72B there, 1.00B in basil-1b
and 4.17B in Nanbeige4.3-3B. Both models run some layers more than once, which the scaling
leaves out. With it their steps take about twice as long and the speedup rises.

LoRA values: 8,257,536 for basil-1b (by hand from its config, as `frugl new` does not take
its architecture) and 23,969,792 for Nanbeige4.3-3B (`frugl new --lora 16`).

| Model | Sent each way | One computer, s a step | Link | 50 Mbit/s | 200 Mbit/s | 900 Mbit/s |
|---|---|---|---|---|---|---|
| basil-1b | 33.0 MB, f32 | 10.4 | both ways at once | 0.99 | 1.59 | 1.89 |
| basil-1b | 16.5 MB, bf16 | 10.4 | both ways at once | 1.32 | **1.77** | 1.94 |
| basil-1b | 33.0 MB, f32 | 10.4 | shared by both ways | 0.66 | 1.32 | 1.79 |
| basil-1b | 16.5 MB, bf16 | 10.4 | shared by both ways | 0.99 | 1.59 | 1.89 |
| Nanbeige4.3-3B | 95.9 MB, f32 | 43.2 | both ways at once | 1.17 | 1.70 | 1.92 |
| Nanbeige4.3-3B | 47.9 MB, bf16 | 43.2 | both ways at once | 1.48 | **1.84** | 1.96 |
| Nanbeige4.3-3B | 95.9 MB, f32 | 43.2 | shared by both ways | 0.83 | 1.48 | 1.85 |
| Nanbeige4.3-3B | 47.9 MB, bf16 | 43.2 | shared by both ways | 1.17 | 1.70 | 1.92 |

The mark is met in bf16. A faster computer or shorter rows lower every number.
