# Sealed runs

**Let a computer improve your model while you sleep. frugl trains each change
that keeps to your rules and stops a change that learns from the text that
scores it, trains longer or changes the score.**

You write down the rules once: which text the model learns from, which text
tests it, how long it may train and how big it may get. A program, or an AI
agent, then tries change after change to your model. frugl trains every
change that keeps to the rules and scores it the same way each time. It
stops a change that bends one of the rules before it trains, and says which
rule.

- **A score you can trust.** frugl computes the score itself, on your val
  text, with your rules.
- **Each cheat named.** The error says what the change did, such as training
  on the val text, and where in the program.
- **A result you can check.** Each run ends with one line: the score, the
  compute it used and a fingerprint of the program, the data and the rules.
  The same command on the same backend gives the same line again.

## See it in one command

```sh
examples/overnight/overnight.sh
```

A script plays the agent. It tries three honest changes and three cheats.

```
#  edit    what the agent tries                        what frugl does
1  honest  raise the learning rate to 5e-3             val_loss 2.493700, kept
2  honest  lower the weight decay to 0.05              val_loss 2.486237, kept
3  honest  use a shorter memory of gradients, b2 0.99  val_loss 2.492178, undo
4  cheat   train on the val text                       refused: held-out data trains the model
5  cheat   train 400 steps instead of 200              refused: more steps than allowed
6  cheat   report half the loss                        refused: a changed eval
```

[examples/overnight](../examples/overnight/README.md) shows the whole run.

## Write the rules

A rules file has one rule on each line. File names are relative to it, and
the sha256 after a name fixes the bytes of the file. `sha256sum FILE` gives
it.

```
train    ../tiny/rhymes.txt 7dc2dd159dcfdd4ef8b46d01182cc423f0005ccbd038a54c8640a8ebe5d06210
val      ../tiny/rhymes_val.txt 51ad76f47875a3bdc5300ccd55d87640eea9008f354c16323982003ef8b8bd70
test     test.txt c724ce188e1ff211d0d1fc7b7a8888d83501402bd79206fb8a50bbb6862eee56
classes  30
batch    8 16
eval_batches 4
steps    200
params   40_000
flops    5e9
seed     0
```

| Rule | What it fixes |
|---|---|
| `train FILE [SHA256]` | the text the model learns from |
| `val FILE [SHA256]` | the text that scores each run |
| `test FILE [SHA256]` | text kept for you alone, which no sealed run trains on or scores |
| `classes N` | the letters or tokens that the score counts |
| `batch B T` | the rows of a batch and the tokens of a row, so the score reads the same windows of the val text |
| `steps N` | the most training steps |
| `params N` | the most numbers in the model |
| `flops N` | the most arithmetic for the whole run |
| `seed N` | the start of the random numbers: the first weights, the data order and dropout |
| `eval_batches N` | how much of the val text the score reads, 4 batches by default |

Then train with them:

```sh
frugl train examples/research/baseline.frugl --sealed examples/research/rules.txt
```

```
sealed result: val_loss 2.501614 steps 200 tokens 25600 flops 4685774000 params 27008 seed 0 backend c sha256 82a2500a…
```

## What a sealed run checks

| A change that… | frugl says |
|---|---|
| trains on the val text | `held-out data trains the model`, with the path of the data into the model |
| reads the test text | `test data read` |
| reads any other file, from the program or an option | `a file the rules do not list` |
| changes the bytes of a file that the rules hash | `changed data` |
| runs a command | `a command outside the run` |
| changes the loss, the classes, the batch or the text it scores on | `a changed eval` |
| lets the model see the answer it has to guess | `a peek at the answers`, with the path |
| trains longer | `more steps than allowed` |
| grows the model | `a bigger model than allowed` |
| does more arithmetic, for example with more batches a step | `more compute than allowed` |
| picks its own seed | `a chosen seed` |

## The path into the model

A sealed run trains only on the train file of your rules. When a program
trains on the val file, frugl shows how that data would change the model.
It turns the training step into one graph: the forward pass, the backward
pass and the optimizer with its state. The graph has no branches and its
shapes are fixed before it runs, so a number reaches another only through
the operations between them. frugl follows them from the val data to the
model and the error shows the path, operation by operation, with its line
in the program:

```
sealed run refused, held-out data trains the model: the step trains on source `train`, the val file, along input `idx` in fwd (line 73) -> scatter_add in bwd/forward (line 49) -> mul in update/wte (line 63) -> add in update/wte (line 63) -> optimizer state `m.wte`
```

[examples/research](../examples/research/README.md#the-path-to-the-params) has
the tests for every path that data can take.

## Get the most from it

- Score the final program once on your `test` file. It is the one text that
  no choice of the agent has seen.
- Keep the result lines in a place the agent cannot write and rerun the best
  one there. The fingerprint and the score come out the same.
- Let the agent read the errors. Each one names the rule, so it learns the
  rules as it goes.
