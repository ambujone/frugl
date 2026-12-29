# Marks for Qwen4-35B-A3B on T4s

Written on 2026-12-26 before the first plan. They do not move after a result.

[one_t4.py](one_t4.py) holds the marks for [one T4](#one-t4), which come on top
of those for the check and the job. The run on two T4s ended on Kaggle with an
error and an empty log. It has no result, so its script is not here.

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
The script stops at the first mark that it misses.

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

## One T4

Written on 2026-12-26 before any run of the real weights on one GPU.
`one_t4.py` runs the same check and the same job on one T4, with one
row of 512 tokens for the first five steps. It reads
[Qwen/Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8), whose
files take 60.2 GB. These marks come on top of those above:

- Before the download: one T4, 66 GB of free disk and 26 GiB of free memory. All
  programs plan at most 13.56 GiB on the GPU.
- First the model loads and trains five steps, in at most 15 minutes.
- The GPU has at most 14.5 GiB in use, with what the driver keeps for itself.
- The computer has at most 26 GiB of its memory in use, with all other programs.
- A step of 512 tokens takes at most 10 s, the median of steps 2 to 4. A slower
  one misses the mark and the run goes on. More than 20 s stops it.
- All of it takes at most 6 hours. The script ends itself after 345 minutes.

The marks of the check and of the job stay as they are above. "Each GPU" is the
one GPU there.

## On a CPU

Written on 2026-12-29 before any run of the whole model on a CPU.
`one_cpu.py` teaches the model on the free Kaggle machine without a
graphics card: 2 cores of a Xeon at 2.2 GHz with AVX2, 30 GiB of memory, 20 GB
of disk that stays and 12 hours a session. The job is to write a question as a
program of the query language KoPL, as in
[../queries](../queries/queries.py).

- The rows are from [KQA Pro](https://arxiv.org/abs/2007.03875), in
  [this copy](https://huggingface.co/datasets/drt/kqa_pro) at revision
  0b26da66. The copy says MIT and
  [the authors](https://github.com/shijx12/KQAPro_Baselines) say
  [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), which is the
  stricter one and counts. 500 rows are to learn from, 100 to try things on and
  200 are sealed. None to learn from shares 80% of its words with one of the
  others. All three ways to answer get the same 500.
- An answer is right if it is the same program. The two sides of And and Or have
  no order. A code block around it, a separator at an end and a last full stop
  do not matter.
- Before the download: 26 GiB of free memory. The plan of the whole model is at
  most 24 GiB, so that 6 GiB of the 30 are left for the system and the rows of
  the n-gram table that it keeps in memory.
- The model is Qwen/Qwen4-35B-A3B-FP8 and on a disk with less than 66 GB free
  nvidia/Qwen4-35B-A3B-NVFP4. Both train in 4 bits.
- Training: LoRA of rank 16, two rows of 168 tokens a step, learning rate 2e-4,
  500 steps with seed 0. That reads each row twice. The longest one has 168
  tokens.
- The first five steps are timed with a thread for each core and with all
  threads and the faster way trains. If 500 of its steps would take more than 10
  hours the script stops.
- It also stops if the untrained model gets more than 60% of the first 40
  practice rows right, with a description of the whole language and the 8 nearest
  of the 500 rows. Then it is not weak at this job. In 2 bits it got 16 of them
  and in 4 bits it may get some more.
- The training may stop at the end of a session and go on in the next one. It
  gives the same losses as in one go. The mark of 10 hours counts all sessions.
- The 200 sealed rows are asked three ways: the trained model, the untrained
  one as above and a method without an AI, which fills the names and numbers of a
  question into the program of the nearest one. That one gets 4 of the 100
  practice rows right.
- It passes if the trained model has more right answers than each of the other
  two and the 95% range of its lead over new draws of the rows is above 0. That
  takes about 10 points more than the better one.

A run that misses a mark is not tried again with other settings.

## Result

The check on one T4 with the code of this folder, on 2026-12-26:

| | Result | Mark |
|---|---|---|
| Load and five steps | 4.4 min | 15 min |
| A step of 512 tokens | 5.46 s | 10 s |
| Most of the GPU in use | 13.45 GiB | 14.5 GiB |
| Most of the computer's memory in use | 20.0 GiB | 26 GiB |
| Loss on WikiText-2 | 2.1302 | within 0.25 of 2.1444 |
| The same after 20 steps | 1.9403 | at most 0.05 higher |
| Known answers | 6 of 6 | 5 |

The job ran once with an earlier version of the code and missed its mark. It is
not tried again with other settings.
