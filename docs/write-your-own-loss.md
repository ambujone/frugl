# Write your own loss function for an LLM

**You write a loss in 4 lines and frugl works out the rest of the training.** A loss says how wrong the model is
and training makes it smaller. In this one the tokens that your model already knows count less:

```rust
fn focal(z: f32[B, T, Vp], tgt: i32[B, T]) -> f32 {
  let ce = cross_entropy(z, tgt, classes = V);
  return mean((1.0 - exp(-ce)) ** 2 * ce);
}
```

A token is a word, a part of one or a letter. `z` scores each possible next token and `tgt` has the right ones.
`ce` is the usual loss of each token. `B` is the number of texts, `T` their length and `V` the number of tokens.
`Vp` is `V` plus some unused places.

<a id="1-copy-a-program"></a><a id="2-write-the-loss"></a><a id="3-use-it"></a><a id="train-a-tiny-gpt-with-it"></a>
## Train a tiny GPT with your own loss

You need [frugl](install.md) and the [folder `examples`](install.md#get-the-examples). Copy a program:

```
cp examples/tiny/tiny.frugl examples/tiny/focal.frugl
```

Open `examples/tiny/focal.frugl` and change two places:

1. Put the 4 lines from the top of this page above the line `train tiny {`.
2. In the `train` block write this in place of the line that starts with `loss`:

```rust
  loss      focal(forward(model, batch.idx), batch.tgt);
```

Check the program and train:

```
frugl check examples/tiny/focal.frugl
frugl train examples/tiny/focal.frugl
```

You see the loss fall and then made-up words from a tiny model. Compare the loss only with runs that use the same
one.

<a id="fine-tune-an-llm-with-your-loss"></a><a id="fine-tune-an-llm-with-it"></a>
## Fine-tune an LLM with your own loss

`frugl new` gets a small open model and writes a program for [your chats](fine-tune-on-your-chats.md#your-own-chats) or the
[pirate chats](fine-tune-on-your-chats.md) in `chats.jsonl`:

```
frugl new chats.jsonl --job answers -o my-loss
```

Open `my-loss/job.frugl` and put this above the line `train finetune {`. `mask` is 1 for the tokens of a reply and
0 for the rest. Only replies count:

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
frugl train my-loss
```

## Losses to start from

| You want | Where |
|---|---|
| the reply that people prefer (DPO, SimPO, ORPO) | [Training on preferences](preferences.md) |
| a higher score in a test that you write | [Training with a reward](reward.md) |
| to learn from the scores of a larger model | [Your own columns](train-on-numbers.md#your-own-columns) |
| to guess a number, a class or a rating | [Your own columns](train-on-numbers.md#your-own-columns) |
| the functions that a loss can use | [Builtins](language.md#builtins) |
| to find the line that made the loss NaN | [When the loss turns NaN](stop-and-go-on.md#when-the-loss-turns-nan) |
