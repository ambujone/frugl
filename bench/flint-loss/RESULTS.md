# Flint 1.1 starts in frugl with the loss that it has in transformers

Before the first step a T4 printed a loss of 9.0438 for Flint 1.1
(`RecursiveSI/flint-v1.1`, 2026-12-02) on the 4 rows of
`examples/chat/val.jsonl`. The layers of transformers give 8.9972 with the same
weights in q4. `MARKS.md` calls that a STOP: transformers is near 9 too, so the
loss is that of the model and the text.

Flint thinks before it answers. It starts every reply with `<think>`, with a
probability of 1.00 on each of these rows. The replies of the rows start with
the answer, so their first token alone costs 17 to 41 nats. With an empty
`<think></think>` before each reply the loss falls from 9.00 to 4.95.

Everything here is measured on a processor on 2026-12-27 but for the lines of
the T4, which are those of its log.

| Test | Result | Mark |
|---|---|---|
| a. NVFP4 (`RecursiveSI/flint-v1.1-nvfp4`, 2026-12-01) against bf16, layers 0 to 3 with each of the 256 experts, the last norm and the head | relative error 0.094 to 0.096. Norms, sinks and routers are equal. The embedding is off by 3e-5 | passes |
| b. the second rounding to q4 | relative error 0.125 to 0.130 for a tensor. The loss of the 4 layers differs by 0.97, that of all 49 by 0.67 | the tensors pass, the loss misses 0.5 |
| c. token ids and mask against the chat template | every id is equal | passes |
| d. 4 layers in bf16, frugl against transformers | largest difference 3.0e-4 of 85.3 and the same top token at 87 of 87 places | passes |
| e. the CUDA code as C against the C backend | logits with weights in bf16: largest difference 2.6e-4 of 87.0. The loss in q4 with the experts in host memory: 49.98704 against 49.98703 | passes |
| All 49 layers in q4 through the CUDA code for sampling as C, in blocks of 2 to 5 layers | 8.9094 against 8.9972 in transformers. The 4 rows are 0.49, 0.23, 0.22 and 0.26 apart | each within 0.5 |
| Test a for layers 4 to 48, 35,145 tensors | relative error 0.046 to 0.096 for what NVFP4 holds and at most 1.1e-5 for the rest | passes |
| The T4 before the first step | 9.0438 against 8.9972 in transformers | near 9, without a number for how near |
| The T4 at step 1 | 9.7487 against 9.57 in transformers | within 0.5 |
| An empty think block | 4.95 against 9.00 | falls by more than 2 |

Each block of layers takes the hidden states of the one before it, rounded to
bf16. That adds to the differences of the 49 layers.

There are two means. frugl reads 10 batches, in which the 4 rows count 3, 2, 3
and 2 times. The lines of the T4 and of the think block are that mean. In the
plain mean of the 4 rows, which test b takes, all 49 layers of transformers give
8.81 in bf16, 8.16 in NVFP4 and 8.83 in q4.

These tests cover the loss before the first step. No real GPU has compared the
copies of the experts yet. `one_t4.py` does it.

## ZAYA1.5 8B

The same rows start at 5.49 with ZAYA1.5 8B (`Zyphra/ZAYA1.5-8B-Diffusion`,
2026-12-09) on a T4. The template of that model writes an empty think block
before each reply and the one of Flint does not. With one, Flint has 4.95.

| Test | Result | Mark |
|---|---|---|
| token ids against the chat template | every id is equal | passes |
| the loss of 40 layers in q4, frugl with the C backend against transformers | 5.4938 against 5.4675 | within 0.05 |
| the T4 against transformers | 5.49 against 5.4675 | within 0.5 |

## What else the log shows

- Steps 2 to 10 of the T4 are 0.7 to 41 above the loss of the untrained model
  on their rows. Step 7 has 47.6 and the untrained model 6.6. So the rise starts
  after the first update. Its cause is not known.
- frugl trained each row of about 30 tokens as 1,024, since a head with a sink
  had no shorter step. Now there is one for 64 tokens. It takes 0.68 TFLOP and
  the step for 1,024 tokens of the program 16.66, counted and not timed.
- The format of a reply stays that of the model's template, which writes no
  empty think block. A run on a GPU has to show first that training gains from
  one.
