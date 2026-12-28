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

How [step1_t4.py](step1_t4.py) measures them, written before its first run:

- `frugl serve` runs with `--budget 13GiB --context 32768`. A T4 lets a program use
  14.56 GiB, so a budget near 15 GiB cannot run. Memory is the most that `nvidia-smi` shows
  in use, with what CUDA keeps for itself. All of a T4 is 15.0 GiB, so what misses this mark
  is a server that does not start or runs out of memory.
- The first prompt is a system prompt, 4 tools and Python files, at least 13,000 tokens as the
  reply counts them. The time is that from sending the request to the first piece of the
  streamed answer, on a server that has read nothing before.
- The next request goes on with that conversation. It has the reply, which calls a tool, and
  a result of 19 lines of code, about 400 new tokens in all. The time is again that to the first piece.
  The reply is written by the script if the model calls no tool, so the prompt always has the
  same form.
- The first request asks for a number that stands in one of the files, about a quarter into the
  prompt. An answer without it means that the model reads long prompts wrongly, and then no
  speed counts.
- The first prompt decides first. If it misses, the script still measures the next request,
  which takes seconds, and then ends.
- If both hold, a third request with a result of about 1,500 tokens is measured too. It has no
  mark.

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

## Result of step 1 on 2026-12-28

One T4 of Kaggle at commit `19edc94d`.

| Mark | Result |
|---|---|
| Memory | met: 13.31 GiB with 32,768 tokens of context |
| First prompt | missed: 95.1 s for 13,563 tokens, the mark is 60 s |
| Next request | met: 3.7 s with 325 new tokens |

The answer had the number from the prompt. A missed mark ends the claim, so step 2 did not
run and nothing says that this is fast enough for a coding agent.
