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

## Part 5: the measurement, written before it

- Model: [ytu-ce-cosmos/CulTURLU-Gemma3-1B](https://huggingface.co/ytu-ce-cosmos/CulTURLU-Gemma3-1B),
  created on 15 December 2026, 1.0B weights. basil-1b does not run in frugl and
  Nanbeige4.3-3B does not fit twice in the 15 GB of this machine.
- `frugl new --lora 16 --batch 1` with `accumulate 4;`, so a step has 4 rows. A CPU is slower than
  a GPU and a slow step makes the speedup look better. So the rows have the length of
  32, 64, 128 or 256 tokens with which one process on 2 cores takes the time closest to 10.4 s a
  step, the shorter step of the count.
- One process: `frugl train` as it is, on cores 0 and 1 with 2 threads. Two processes: `--host` on
  cores 0 and 1 and `--join` on 2 and 3 with 2 threads each, through `bench/relay.py` with
  200 Mbit/s each way and 5 ms.
- The time of a step is that of `--warmup 2`. 6 steps, and one, two, one, two in turns. The speedup is the
  mean of one over the mean of two. Compiling is not counted.
- Mark: at least 1.6.

## Part 5: the result

26 December 2026, a cloud machine with 4 virtual CPU cores and 15 GB, OpenBLAS. In the runs that
choose the length a step took 12.8 s with 32 tokens, 16.2 with 64, 19.0 with 128 and 31.0 with
256. So the rows have 32 tokens.

| Run | s a step | Tokens a second |
|---|---|---|
| one process, first | 11.596 | 11 |
| two processes, first | 7.182 | 18 |
| one process, second | 11.438 | 11 |
| two processes, second | 7.061 | 18 |

11.517 / 7.121 = **1.62 times the examples a second. The mark of 1.6 is met by a small margin.**
With the times of the process that joins it is 1.61. Each sent 26.1 MB a step.

All four files of the two runs with two processes have the same sha256 and so has the file of one
process with `--parts 2,2`. The plain run of one process has another one, as it sums the four rows
in one go.

This was one machine and a relay. A network whose two directions share its speed gives less, as the count above shows.

## Two real machines

26 December 2026. Two rented machines in one data centre, 4 CPU cores each, OpenBLAS, `--threads 4`. The network
between them gave 1.0 Gbit/s and a round trip of 0.36 ms. The same model and job with rows of 256 tokens, the longest above.
The marks were written before the run: at least 1.5 times as fast, the same file everywhere and nothing lost if one is killed.

| Seconds a step after 2 warmup steps | First machine | Second machine |
|---|---|---|
| two machines, first | 13.84 | 13.95 |
| one machine with `--parts 2,2`, first | 22.92 | 24.84 |
| two machines, second | 11.10 | 10.99 |
| one machine with `--parts 2,2`, second | 20.31 | 20.92 |

The mean of one machine doing the same work over that of two, by the time of the one that hosts, is
22.25 / 12.47 = **1.78 times**. The speed of these machines moves by a fifth from run to run.

All files of two machines and of one with `--parts 2,2` have the same sha256. Each side was killed once with `kill -9` after
step 3 of 8. The other one went on alone and wrote the file of one machine.

The one that hosts listens on IPv4 and this network has only IPv6, so `socat` passed the port on.
