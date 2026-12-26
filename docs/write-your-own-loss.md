# Write your own loss function for an LLM

**You write 4 lines and frugl works out every gradient.** You say what a mistake costs and the compiler
makes the training step. This loss puts more weight on the hard tokens:

```rust
fn focal(z: f32[B, T, Vp], tgt: i32[B, T]) -> f32 {
  let ce = cross_entropy(z, tgt, classes = V);
  return mean((1.0 - exp(-ce)) ** 2 * ce);
}
```

Train a whole GPT with it on your computer in three small steps and with no download. frugl is a
programming language and compiler for training LLMs, free and open source.

## 1. Copy a program

Run this in the folder that [holds `examples`](guide.md#install):

```
cp examples/tiny/tiny.frugl examples/tiny/focal.frugl
```

## 2. Write the loss

Put the 4 lines from the top of this page above the line `train tiny {` in `examples/tiny/focal.frugl`.

`z` has the scores of the model for each token and `tgt` the right tokens. `ce` is the usual loss of
each token. A token that the model already knows now counts for almost nothing.

## 3. Use it

In the `train` block write this in place of the `loss` line:

```rust
  loss      focal(forward(model, batch.idx), batch.tgt);
```

`frugl check examples/tiny/focal.frugl` checks the shapes and names the line of a mistake. Then train
it:

```
frugl train examples/tiny/focal.frugl
```

The loss now counts in other units, so compare runs that have the same loss. A model this tiny writes made-up
words.

## Fine-tune an LLM with your loss

This gets a model and writes its program for [your chats](fine-tune-on-your-chats.md#your-file):

```
frugl new chats.jsonl --job answers -o my-loss
```

Open `my-loss/job.frugl` and put this above the line `train finetune {`. `mask` is 1 for the tokens of a
reply and 0 for the rest, so the model learns from the replies:

```rust
fn focal(z: f32[B, T, V], tgt: i32[B, T], mask: f32[B, T]) -> f32 {
  let ce = cross_entropy(z, tgt);
  return sum((1.0 - exp(-ce)) ** 2 * ce * mask) / sum(mask);
}
```

Write this in place of the `loss` line and train:

```rust
  loss      focal(forward(model, batch.idx), batch.tgt, batch.mask);
```

```
frugl train my-loss/job.frugl --tokenizer my-loss/tokenizer.json --save my-loss/learned.safetensors
```

## Losses to start from

| You want | Where |
|---|---|
| the reply that people prefer (DPO, SimPO, ORPO) | [Training on preferences](guide.md#training-on-preferences-dpo) |
| a higher score in a test that you write | [Training with a reward](guide.md#training-with-a-reward-grpo) |
| to learn from the scores of a larger model | [Your own columns](guide.md#your-own-columns) |
| to guess a number, a class or a rating | [Your own columns](guide.md#your-own-columns) |
| the functions that a loss can use | [Builtins](language.md#builtins) |
| to find the line that made the loss NaN | [When the loss turns NaN](guide.md#when-the-loss-turns-nan) |
