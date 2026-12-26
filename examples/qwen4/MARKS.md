# Marks for Qwen4-35B-A3B on two T4s

Written on 2026-12-26 before the first plan. They do not move after a result.

## The plan

`frugl plan tune.frugl --backend cuda --devices 2 --budget B` for LoRA of rank
16 on the attention and the Gated DeltaNets, q4 weights and one row, with B of
13.5 and 14.5 GiB and rows of 512 and 1,024 tokens.

A T4 lets a program use 14.56 GiB. That is the lowest figure that we know of.
A plan passes if all of these hold:

1. GPU: the line `on a CUDA GPU ... in all` is at most 13.56 GiB for each GPU.
   This counts what CUDA keeps for itself, so 1 GiB stays free.
2. Memory of the computer: loading and training take at most 27.0 GiB. Kaggle
   gives 29 GB, read here as 29 x 10^9 bytes.
3. Disk: the files and 5 GB more fit in the free space outside
   `/kaggle/working`. Kaggle publishes no size and others report from 70 GB to
   1.1 TB. If the files need more than 70 GB the plan passes only on a session
   that shows the space, so a script has to check it before the download.

If no plan passes, look for the smallest change that makes one pass and give
its cost. If none is reasonable the answer is STOP.

## The small copy on a CPU

The same model with random weights trains 3 steps split over two devices and on
one, with the C step and with the CUDA step built as C. Losses, trained params
and optimizer state have to be the same bit for bit, with bf16 and q4 weights.

## The check on Kaggle

Written on 2026-12-26 before any run with the real weights.
[two_t4.py](two_t4.py) stops at the first mark that it misses.

- Before the download: two GPUs, 119 GB of free disk (the files take 113.7 GB)
  and 26 GiB of free memory. Both programs plan at most 13.56 GiB on each GPU.
- The download takes at most 60 minutes. The check takes at most 30 minutes
  after it.
- The loss on 32 pieces of 1,024 tokens of the WikiText-2 test text is within
  0.25 of 2.1444 before any training. That is the
  [perplexity of 8.5368](https://unsloth.ai/docs/get-started/fine-tuning-llms-guide/gguf-training)
  that Unsloth gives for the bf16 weights. The page does not say how it cuts
  the text, so the mark leaves room for that and for q4.
- 20 steps with one row of 1,024 tokens end. No loss is NaN and the loss on the
  32 pieces is at most 0.05 higher than before.
- At least 1,024 MiB stay free on each GPU and 1 GiB in the memory of the
  computer.
- At least 5 of 6 questions with a well known answer are right.

## The job on Kaggle

A request to a home assistant becomes an action with its details, as in
[jobs/assistant](../jobs/README.md#assistant). The data is the US English part
of [MASSIVE 1.0](https://github.com/alexa/massive) under
[CC BY 4.0](https://github.com/alexa/massive/blob/main/NOTICE.md).

- The score is on 150 requests of the test set: numbers 401 to 550 in the random
  order of jobs/lib.py. Earlier jobs used the first 400. No run and no choice
  has seen these. Training requests that share 80% of their words with one of
  them are left out.
- [score.py](score.py) gives the score. An answer is right if the action and
  every detail are the same as the label.
- Four ways answer: the model before training with the task and all names of
  actions and details in its prompt, the same with 4 finished examples, the
  trained model with the short prompt that it learned with and a method
  without an AI that counts words. That method got 49 of 100 development rows
  right. All ways of the model answer without thinking, at temperature 0.
- Training: LoRA of rank 16, 4 rows of 128 tokens a step, learning rate 2e-4,
  900 steps or as many as fit in 80 minutes. One run with seed 0.
- It passes if the trained model gets 60% right or more and is 15 points ahead
  of the best other way.
- There is no result if fewer than 100 rows have an answer from each way, if
  fewer than 300 steps ran or if a loss is NaN.
- The script stops before training if the model without training gets 51% or
  more. Then it is not weak at this job.
- All of it takes at most 4 hours after the check.

A run that misses a mark is not tried again with other settings.

Three details, added before any run with the real weights. They move no mark.

- Two requests share 80% of their words if the words that both have are 80% of
  all the different words of the two.
- Training requests with more than 130 letters with their answer are left out
  of the training, since they would be cut at 128 tokens. The method without an
  AI still reads them.
- score.py also prints the range of the lead over new draws of the rows.
