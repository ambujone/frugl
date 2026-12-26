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

# The results

26 December 2026, a cloud machine with 4 virtual CPU cores (Intel Xeon, AVX-512) and 15 GB,
Ubuntu 24.04, gcc 13.3, glibc 2.39.

## Part 0

[CrowdGPT](https://github.com/Vxtzq/CrowdGPT) (GPL-3.0) is closest. Strangers train one model of
1.01B weights on Windows, Mac and Linux, on a GPU or a CPU, after one install line. Its
[counter](https://server.crowdgpt.net/api/stats) showed 489 people and 41 active GPUs on this day.
Each task runs on two computers and
[counts if both changes point about the same way](https://crowdgpt.net/docs/comparing-results/)
(a cosine of at least 0.5). A small push stays unseen and
[about half of the computing goes into checking](https://crowdgpt.net/docs/limits/).

It trains its own model from nothing. For another model a group
[runs the server and changes the code](https://crowdgpt.net/docs/run-a-server/index.html). So nobody was found
who lets strangers fine-tune a model of their choice with one command and an exact check, and the
work went on. "The first AI that home computers train together with checked work" would be false.

## Part 1b: the check

**B2, the speed: met on a CPU.** Milliseconds a step, 4 threads, after 3 warmup steps:

| | 1 | 2 | 3 | mean |
|---|---|---|---|---|
| OpenBLAS | 1702 | 2019 | 1703 | 1808 |
| portable GEMM | 1816 | 1807 | 1807 | 1810 |

The means are equal. By the median the portable GEMM takes 1.06 times as long. This says nothing
about a computer with a GPU, which has to train on its processor to be checked.

**B3, no honest worker accused: met on x86-64 Linux.** Compiled for AVX-512, for AVX2 and for
neither, with 1, 2 and 4 threads, the files of 300 steps of the small job are the same, and so are
those of 3 steps of the LoRA job. With 4 threads they also stay the same when glibc is told that there is no
AVX2 and no FMA, for which it takes another `logf`. It was one machine and not two processors.

Where defined bits end:

- Windows, Mac and Linux on ARM. There `exp` is the C library's. On x86-64 Linux it is frugl's own, which
  differs from glibc's `expf` in 6.6% of the inputs between -87 and 88 that were tried (one in 17, none closer
  to 0 than 0.001). Softmax calls it, so by the code an x86-64 Linux checker would accuse an honest Windows or
  Mac computer. That was not run. `logf`, `powf`, `sinf` and `cosf` come from the C library everywhere.
- GPUs, OpenBLAS and Accelerate, which add in an order of their own. A compiler that joins a product
  and a sum to one FMA changes the bits too, so frugl turns that off.

**B1, the extra work: missed for the LoRA job.** The state that is kept for a check is the trained
weights and the two sums of AdamW, 104 MB. frugl's SHA-256 takes 0.48 s for it (216 MB/s). With 15%
extra work for both the hash and the pieces computed again:

| Steps in a piece | Hash | Pieces computed again | Pieces that a worker needs | Steps that a worker needs |
|---|---|---|---|---|
| 1 | 26.7% | none left | | |
| 2 | 13.3% | 1.7% | 2,729 | 5,458 |
| 4 | 6.7% | 8.3% | 530 | 2,120 |
| 10 | 2.7% | 12.3% | 350 | 3,500 |
| 50 | 0.5% | 14.5% | 295 | 14,750 |

The LoRA job has 100 steps for each of 4 workers. With K = 100 that is 1 piece where 289 are needed, which is
28,900 steps. With K = 10 it is 10 pieces and one lie, which is caught with 99% certainty only if 99% of the
work is done twice. Pieces shorter than the time between two exchanges need 2,120 steps at best with the SHA-256
that frugl has. Even if the hash cost nothing a worker would need 284 pieces, so at least 284 steps.

A worker that lies once is caught as often as pieces are computed again, at
most 1 time in 7 with 15% extra work. Then its exact piece is the proof and it is put out. The other 6
times nobody notices.

## Part 1a: the small job

One worker has a held-out loss of 2.093, 2.091 and 2.089 after 1,000 steps (seeds 1, 2 and 3).
Steps for each of 4 workers until the average of their weights has it, looked at every 50 steps
(every 100 with K = 100):

| | seed 1 | seed 2 | seed 3 | fewer steps than one worker |
|---|---|---|---|---|
| K = 10, plain | 650 | 600 | 650 | 1.6 times |
| K = 10, outer | 600 | 550 | 550 | 1.8 times |
| K = 50, plain | 700 | 750 | 800 | 1.3 times |
| K = 50, outer | 650 | 650 | 700 | 1.5 times |
| K = 100, plain | 800 | 800 | 900 | 1.2 times |
| K = 100, outer | 800 | 800 | 800 | 1.25 times |
| one worker, batch 4 times as large | 400 | 450 | 450 | 2.3 times |

No K comes to 2.5 times. Outer took fewer steps, so the LoRA job uses it.

2 and 8 workers were not run, though the marks promise them. The job allowed two hours for this part and they
were over. The marks choose the way to average from 4 workers, so the decision does not change.

## Part 1a: the LoRA job

A step on 4 cores takes 1.81 s, so the rows keep 64 tokens. All runs use the portable GEMM and seed 1.
The held-out loss is 3.754 before training. One worker has 3.279, 3.301, 3.265, 3.257 and **3.2567** after 50,
100, 150, 200 and 250 steps.

| 4 workers, outer | after 50 steps | after 100 steps | A1: at most 3.2567 in 100 steps | A2: MB a second, 34.7 MB for each exchange |
|---|---|---|---|---|
| K = 10 | 3.351 | 3.317 | missed | 1.92, missed |
| K = 50 | 3.267 | 3.2579 | missed | 0.38 |
| K = 100 | | **3.229** | **met** | **0.19, met** |
| one worker, batch 4 times as large | 3.251 | 3.202 | met in 50 steps | exchange at every step |

**A1 and A2 are met with K = 100.** This is weak proof:

- It is one seed and one exchange, after the last step that counts. Outer goes 1.33 times as far as the average
  change at the first exchange. Plain averages were not run on this job.
- The loss of the one worker moves by up to 0.036 from one look to the next. K = 100 passes by 0.027 and K = 50
  misses by 0.001.
- The smaller K did worse here and better in the small job, where K = 100 gives 1.25 times and not 2.5.
- The workers exchanged f32. A2 counts bf16, whose rounding was not tried.

A2 ends at faster computers. An exchange of 34.7 MB in 100 steps stays under 1 MB a second as long as a step
takes 0.35 s or more. An M4 at the speed that `two-computers.md` counts with takes 0.23 s for these rows (1.5 MB a
second) and 3.7 s for rows of 1,024 tokens (0.09).

# The decision: STOP

| Mark | Result |
|---|---|
| A1 | met with K = 100 only, one seed |
| A2 | met with K = 100, 0.19 MB a second |
| B1 | **missed**: with K = 100 the job has 1 piece for each worker and needs 289 |
| B2 | met on a CPU, 1.00 times by the mean and 1.06 by the median |
| B3 | met on x86-64 Linux |

The part with trust ends at B1. Even without that mark it would not carry the sentence at the top, as the code
for Windows and Mac calls another `exp` than that for x86-64 Linux.

The smaller job without trust, for people who know each other, is what
[onepool](https://github.com/one-pool/onepool) does by its README, which is all we looked at: LoRA on mixed
computers in one network, about 100 steps between exchanges, changes sent in int8 and a command with a code. The
only K that passed here is the same 100. Nothing measured here is better in a way that a user feels, so it is not
built either.
