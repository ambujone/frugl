# Marks for a coding agent on a 16 GB graphics card

Written on 2026-12-28 before the first count and before any run. A missed mark ends the
claim. There is no second try with other settings.

The sentence to earn: "Give your coding agent a 35B AI on your own 16 GB graphics card. Your
code never leaves your computer."

Model: Qwen/Qwen4-35B-A3B, created 2026-12-03, in q4 with its experts in the memory of the
computer. The files are those of Qwen/Qwen4-35B-A3B-FP8, created 2026-12-03.

## Step 1, one free Kaggle T4, at most 90 minutes with the build and the download

| Mark | Needs |
|---|---|
| Memory | 32,768 tokens of context with at most 15.0 GiB on the card |
| First prompt | the first 13,000 tokens are read in at most 60 s |
| Next request | the next request of the same session starts to answer in at most 5 s |

The run stops at the first miss that makes the rest pointless.

## Step 2, only if step 1 passes

20 small jobs in small Python projects made for the test, each checked by hidden tests. pi
first, then Claude Code. The same jobs with the same model in llama.cpp.

| Mark | Needs |
|---|---|
| Jobs right | at least 14 of 20 |
| Time | a median of at most 5 minutes a job |

## Before the run, counted without a GPU

- The count has to explain the one speed that was measured: 88 tokens a second while held to
  6.5 GiB, within a quarter. If it does not, it decides nothing.
- A change to how prompts are read is worth building if the same count gives at least 217
  tokens a second within 13 GiB, with copies at 6 GB/s.
- A change has to give what the interpreter gives: the same bits from the generated C with the
  portable GEMM, and from the CUDA code built as C what its tests allow.
