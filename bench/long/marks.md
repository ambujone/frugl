# Marks: one 4B model learns from whole 100-page documents on one T4

Written on 2026-12-26 before the first plan or count. They do not move. A missed mark ends the
bet: no second try with other settings.

The case: nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16 (created 2026-12-20), LoRA of rank 16
on every linear layer that `frugl new --lora 16` adapts, frozen weights in q4, one row of
8,000, 16,000, 32,000 and 50,000 tokens, one Tesla T4. 100 pages are about 50,000 tokens.

## Mark 1, by the count

All three have to hold for a step of 32,000 tokens with a fused forward and backward
attention that never stores the T x T scores:

1. It fits in 14.5 GiB, with all that CUDA takes.
2. It takes at most 90 s.
3. It is at least 3 times faster than main of today (436d7f09), or main fits at most a third
   of the length in the same memory.

Missed: STOP and hand over the table.

How seconds are counted. The operations of the step are those of `frugl plan`, divided by a
rate. Two rates are fixed here:

- 2.0 TFLOP/s, the rate that `frugl plan` uses for a T4. It comes from measured LoRA steps.
- 6.2 TFLOP/s, the kind one. It is that of the best kernels frugl has: 16,000 tokens of
  Qwen3-0.6B read in 5.46 s with the attention kernel of pull request 514, for about 19 TFLOP
  of linear layers and 15 TFLOP of attention.

Mark 1.2 is judged with the kind rate, so a miss is a miss at any rate that was measured.

## Mark 2, of the build

1. Gradients equal those of the plain program within 1e-5 relative on random inputs and agree
   with finite differences.
2. Memory grows linearly with the length.
3. Short texts are not slower.
4. At most 1,500 lines.

## Mark 3, on one T4 in at most 40 minutes

1. Time and memory at the four lengths against main.
2. A fact that stands only on one of the first pages is learned from 32,000 tokens and answered.
