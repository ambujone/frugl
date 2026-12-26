# Many computers, one AI: marks

Written on 26 December 2026 before the first measurement. A missed mark ends the bet. No second
try with other settings.

The claim to test: "Five home computers, Windows, Mac and Linux, teach one AI together over plain
wifi, and nobody has to trust the others."

## Part 0: is it there already

If somebody already lets strangers with home computers fine-tune one model with checked work and
one open command, the work stops here.

## Part 1a: few exchanges

Each worker trains alone for K steps on rows of its own. Then all take the average of their trained
weights. Each keeps the optimizer state of its own AdamW. All workers use the learning rate and
the batch of the one worker and read random windows of the same text, each with its own seed. Rows
that are alike on all computers help the claim. Real homes have rows that differ more.

**The small job, which gives the whole table.** `examples/shakespeare` as it is (0.8M weights, 12
rows of 64 characters, all weights train), seeds 1, 2 and 3. N = 1,000 steps of one worker. 1, 2, 4
and 8 workers, K = 10, 50 and 100. Two ways to average:

- plain: the new weights are the average.
- outer: the average change goes through Nesterov momentum with 0.9 and a rate of 0.7, the setting
  of OpenDiLoCo (arXiv 2407.07852).

**The LoRA job, which decides.** `frugl new --lora 16 --batch 4 --context 64` for
Kuantum-ai1/TinyCode2-360M-Python-Base (created on 9 December 2026, 361.8M weights, a Llama), as
written: rate 1e-3, LoRA on all seven linear layers, 8.68M trained values. Text: tiny Shakespeare in
the split of `examples/shakespeare/fetch.sh`. If a step on 4 cores takes more than 3 s the rows get
32 tokens. N = 250 steps of one worker. 4 workers, K = 10, 50 and 100, with the way to average that
took fewer steps with 4 workers in the small job, summed over K and seeds. The held-out loss is that
of 40 batches spread over the held-out text, the same for all.

| Mark | If missed |
|---|---|
| A1: for one K, 4 workers reach the held-out loss that one worker has after N steps in at most N/2.5 = 100 steps each | STOP |
| A2: for the same K each worker sends and receives at most 1 MB a second on average. One exchange is the trained weights in bf16 once up and once down. The step time is that of the LoRA job here | STOP |

A2 is also counted for a laptop with a faster step, to see where it ends. Shown next to it: one
worker with a batch four times as large for as many steps, which is what the exchange at every step
gives at best.

## Part 1b: the check

A piece is a part of a worker's job that another computer can compute again from a known start: the
K steps between two exchanges, from the shared weights and the saved optimizer state. One liar gives
a wrong result in 1 of 10 of its pieces.

| Mark | If missed |
|---|---|
| B1: extra work of all honest workers together, at most 15% with 99% certainty to catch the liar within the job. The extra work is what is computed again and the SHA-256 of what is kept for the check | trust part STOP |
| B2: a checked worker is at most 2 times slower than one without a check. The check needs the portable GEMM. The step of the LoRA job with `--portable-gemm` against the same step with OpenBLAS, 4 threads, the time after 3 warmup steps, taken in turns, three times each | trust part STOP |
| B3: no honest worker is accused. The same steps of the LoRA job and of the small job give the same bits when compiled for AVX-512, for AVX2 and for neither, with 1, 2 and 4 threads, and with a C library that is told that the processor has no AVX2 and no FMA | trust part STOP |

B1 is a count: with n pieces for a worker and a share p of them computed again, the liar gets away
with probability (1 - p)^(n/10). It says how many pieces and steps a job needs for the mark and what
happens to a worker that lies once.

## What follows

- A and B hold: GO.
- Only A holds: the smaller job without trust, for people who know each other, if it beats onepool in
  something that a user feels.
- A fails: STOP.
