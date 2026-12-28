# Write your own MoE model and train it on your laptop

You get a mixture-of-experts model with ideas from 2026 papers in one file of
221 lines that you can read and change. It trains on Shakespeare on a laptop
CPU. From the folder that holds `examples`:

```sh
frugl train examples/new-design/moe.frugl --save moe.ck
```

Get the text once first, as [examples/shakespeare/fetch.sh](../shakespeare/fetch.sh) does.

[moe.frugl](moe.frugl) has 12.9M params and these parts:

- Two layers of every three see only the last 64 characters, the third sees
  all of them, as in the [Gemma 4 report](https://arxiv.org/abs/2607.02770).
- 16 experts of which each character takes 4, and a shared expert.
- [Attention residuals](https://arxiv.org/abs/2603.15031): each sublayer reads a
  softmax over the outputs of earlier blocks in place of their sum.
- A head that guesses the character after the next one.

The idea came from [Open-Neon](https://github.com/kyegomez/Open-Neon), one
PyTorch file of 1,077 lines without blank and comment lines that nobody had
trained. Its small config with the same weights gives the loss and the
gradients of moe.frugl at that size:
[new_design.rs](../../crates/frugl-train/tests/new_design.rs) checks it.

## Is it better than a plain GPT?

Yes, on this text. After 2,000 steps of 6 x 128 characters it guesses the next
character of the held-out text with a loss of 1.588 for each of the seeds 0, 1
and 2. A GPT of the same size reached 1.761 to 1.771:

| Seed | GPT | moe.frugl |
|---|---|---|
| 0 | 1.770 | 1.588 |
| 1 | 1.761 | 1.588 |
| 2 | 1.771 | 1.588 |

Both trained with the same AdamW, schedule, clipping and batches. Each step
computes all 16 experts and keeps the 4 that a character picked, which is faster
here than to gather the weights of each character's experts.

[compare.sh](compare.sh) runs it again. [gpt.frugl](gpt.frugl) is the GPT of
[examples/nanogpt](../nanogpt/README.md) with 0.9% more params.

## Change it

Change a line, such as `TOPK`, `E` or `WIN`, and train again. `frugl plan
examples/new-design/moe.frugl` says how much memory a step takes before you
start: 601.77 MiB. The whole process took 687 MiB here.
