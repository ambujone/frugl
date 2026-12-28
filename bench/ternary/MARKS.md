# Marks: LoRA on Ternary-Bonsai-2.5-27B on one 16 GB T4

Your job on Ternary-Bonsai-2.5-27B (created 2026-11-24, 1,715,200 downloads on 28 December) with
one free T4. Try every command first on a computer without a GPU:

```
python3 bench/ternary/one_t4.py --try Ternary-Bonsai-2-2B-Q2_0.gguf llama-server FOLDER
```

Written 2026-12-28 before the first measured run. A missed mark ends the claim,
not the patch. No second try of a missed mark with other settings.

Claim: "You fine-tune the 27B model everyone runs, on a free GPU, and it stays ternary."

## Without a GPU
| # | what | mark |
|---|---|---|
| 1 | every ternary weight that frugl holds in memory against the file (Q2_0 and PTQ1_0) | equal bit for bit |
| 2 | logits of a small copy (real Ternary-Bonsai-2 2B, and small random models) against llama.cpp on the CPU | norm of the difference at most 1e-3 of the norm of the reference |
| 3 | logits of the real 27B against llama.cpp on the CPU, one text of at least 32 tokens | the same 1e-3 |
| 4 | generated C with the portable GEMM against the interpreter, with ternary weights | equal bit for bit |
| 5 | plan of a LoRA step on all 64 blocks, 1 x 1,024 tokens, `--budget 13GiB` | fits |
| 6 | the same, `--budget 7.5GiB` | fits |
| 7 | frozen weights on the GPU | at most 2.25 bits a weight, never more than 16 MiB of them widened at once |
| 8 | CPU run of a LoRA on the 2B, held-out loss after at most 30 steps | below the loss before by 10% or more |
| 9 | the exported adapter in llama.cpp against frugl's own logits with the adapter (2B) | the same 1e-3, and the adapter moves the logits by at least ten times that |

If llama.cpp's own two ways (batch of one and of many, or 1 and 4 threads) differ
by more than 1e-3 from each other, 2, 3 and 9 are reported next to that number.
The mark stays 1e-3.

## With one free T4 (script, not run here)
| # | what | mark |
|---|---|---|
| 10 | memory of the card, highest during training | at most 14.5 GiB |
| 11 | loss before training on the T4 against the C program on the CPU, same rows | within 2% |
| 12 | seconds a step of 1 x 1,024 tokens, median of steps 3 to 10 | at most 45 |
| 13 | the job: rows right of the sealed rows, after against before | at least 20 points more |
| 14 | the same rows with the best method without a GPU model (nearest example) | training is at least 10 points above it |
| 15 | whole script | at most 3 hours |
| 16 | llama.cpp loads the ternary file with the adapter and gives the same answers as frugl | at least 9 of 10 rows |

## Added at 16:20 UTC on 28 December, before the first logits of frugl
Measured: llama.cpp with the 2B Q2_0 file gives logits that differ from its own
with a batch of one token by 5.2e-3, and with the PTQ1_0 file, which has the
same weights, by 5.3e-3. On a CPU it rounds the input of each matrix product to
int8. No program that does not round the same way can be within 1e-3 of it.

So marks 2, 3 and 9 are reported twice: against llama.cpp as it is, which the
mark names, and against llama.cpp with one function changed so that a product
with Q2_0 weights reads its input in f32 (`dot_q2_0_f32`). The second one is
what says whether frugl computes the model of its makers. `llama-f32.patch`
in this folder is that change.

## Added at 18:05 UTC on 28 December, before any run on a GPU
The training step of the job reads 4 rows of up to 256 tokens and not one of
1,024, as the rows are short. Marks 10 and 12 are also taken on 10 steps of
1 x 1,024 tokens. Mark 14 now counts the untrained model with the 8 most
similar examples in its prompt too: training is at least 10 points above the
better of the two. The run stops before it trains if 13 or 14 cannot be reached.

| # | what | mark |
|---|---|---|
| 17 | memory of the card in 5 steps of 1 x 1,024 tokens with `--budget 7.5GiB` | at most 8.0 GiB |

## Added at 18:35 UTC on 28 December, before the run
One step of the real 27B ran on the CPU in a 12 GiB plan. This run has 10.

| # | what | mark |
|---|---|---|
| 18 | the real 27B on a CPU in 12 GiB, LoRA 16 on all blocks, 10 steps of 4 rows with the program of the job, loss on 12 rows of `val` that it never trains on | at least 10% below the loss before |

# Results without a GPU, 28 December

Measured on a CPU, but for 5 to 7, which `frugl plan` works out.

| # | result | |
|---|---|---|
| 1 | all 26,869,760,000 weights of the real 27B equal, from Q2_0 and from PTQ1_0 | HELD |
| 2 | 2B, 40 tokens: 3.9e-5 against the f32 reference, 4.0e-3 against llama.cpp as it is, whose two ways differ by 4.1e-3 | HELD against f32, MISSED as shipped |
| 2 | small random models: at most 4.9e-5 and 3.1e-2 | HELD against f32, MISSED as shipped |
| 3 | 27B, 40 tokens: 3.6e-5 and 3.2e-3, the most likely token the same 40 of 40 times in both | HELD against f32, MISSED as shipped |
| 4 | the tests of the C and CUDA code with ternary weights | HELD |
| 5 | 13 GiB: fits with 4.79 MiB to spare | HELD |
| 6 | 7.5 GiB: fits with 23.09 MiB to spare, 2.82 GiB of frozen weights wait in host memory | HELD |
| 7 | 2.125 bits a weight, at most 8 MiB of a matrix in f16 at once | HELD |
| 8 | 2B, 30 steps of one row, loss on 40 new rows 2.0335 to 1.1195, 45% lower | HELD |
| 9 | LoRA of 30 steps in llama.cpp: 4.4e-5 and 4.2e-3. It moves the logits by 0.26 | HELD against f32, MISSED as shipped |
| 18 | the real 27B, 10 steps at a learning rate of 1e-3: 0.8855 to 0.7108, 20% lower. After 5 steps it was 0.4589 | HELD |

At 1e-3 the loss of mark 18 falls and then rises again, so `frugl new` now writes 2e-4 for a model of
this size, the rate that was measured with Qwen3.8-27B. The T4 script takes that program. The run of
mark 18 was killed after step 5, as a build next to it used up the memory, and went on from its saved
state. Its adapter as a GGUF file loads in llama.cpp as shipped: on 40 tokens the logits differ from
frugl's by 3.3e-3 and the most likely token is the same 40 of 40 times.

The marks 10 to 17 need the T4. For mark 11 the C program on a CPU gives a loss of 0.8855 on the
first 12 rows that the job evaluates, before training.
