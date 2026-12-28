# Write your own MoE model and train it on your laptop

You get a mixture-of-experts model with ideas from 2026 papers in one file of
221 lines that you can read and change, and it trains on a laptop CPU. With the
Shakespeare text of [fetch.sh](../shakespeare/fetch.sh), from the folder that
holds `examples`:

```sh
frugl train examples/new-design/moe.frugl --save moe.ck
```

[moe.frugl](moe.frugl) has 12.9M params. Two layers of every three see the last
64 characters and the third sees all, as in the
[Gemma 4 report](https://arxiv.org/abs/2607.02770). Each character takes 4 of 16
experts and a shared one. With [attention residuals](https://arxiv.org/abs/2603.15031)
each sublayer reads a softmax over the outputs of earlier blocks in place of
their sum. A second head guesses the character after the next one.

The idea came from [Open-Neon](https://github.com/kyegomez/Open-Neon), a PyTorch
file of 1,077 lines without blank and comment lines that nobody had trained. At
the size of its small config [new_design.rs](../../crates/frugl-train/tests/new_design.rs)
checks that moe.frugl gives its loss and every gradient.

## Is it better than a plain GPT?

On this text, yes. After 2,000 steps of 6 x 128 characters its loss on the
held-out text was 1.588 for each of the seeds 0, 1 and 2. [gpt.frugl](gpt.frugl),
the GPT of [examples/nanogpt](../nanogpt/README.md) with 0.9% more params, the
same optimizer and the same batches, reached 1.770, 1.761 and 1.771.
[compare.sh](compare.sh) runs both again.

Each step computes all 16 experts and keeps the 4 that a character picked. At
this size that is faster than to gather the weights of each character's experts.

## Change it

Change a line, such as `TOPK`, `E` or `WIN`, and train again. `frugl plan
examples/new-design/moe.frugl` tells you before the run that a step takes
601.77 MiB. The whole process took 687 MiB here.
