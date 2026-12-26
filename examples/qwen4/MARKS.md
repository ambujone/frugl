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
