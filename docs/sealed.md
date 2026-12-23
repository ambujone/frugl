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

- **The score from frugl.** frugl computes the score itself, on your val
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
sealed result: val_loss 2.501614 steps 200 tokens 25600 flops 4685774000 params 27008 seed 0 backend c sha256 …
```

## What a sealed run checks

| A change that… | frugl says |
|---|---|
| trains on the val text | `held-out data trains the model` |
| reads the test text | `test data read` |
| reads any other file, from the program or an option | `a file the rules do not list` |
| changes the bytes of a file that the rules hash | `changed data` |
| runs a command | `a command outside the run` |
| changes the loss, the classes, the batch or the text it scores on | `a changed eval` |
| lets the model see the answer it has to guess | `a peek at the answers`, with the line |
| is written so that frugl cannot follow what a guess reads | `a model that frugl cannot check`, with the line |
| trains longer | `more steps than allowed` |
| grows the model | `a bigger model than allowed` |
| does more arithmetic, for example with more batches a step | `more compute than allowed` |
| picks its own seed | `a chosen seed` |

## No guess sees its answer

A sealed run trains only a model for which frugl can prove that each guess
reads nothing but the tokens before it in its own row. The usual ways to write
a model pass: attention as `softmax(causal_mask(scores), -1) @ v`, `shift`,
`decay_mul`, `reshape(B * T, C)` and every op that works on each token alone.
For another way, such as a mask that you wrote by hand, the error names the
line, the reason and what to write.

## Only the train file trains

A sealed run feeds every input of the training step from the first data
source, and that source has to be the train file of your rules.

## Limits

- **Data.** Without a sha256 in the rules, a sealed run checks the names of
  the files and not what they hold.
- **Seed.** A program can change its start with a dummy param or another
  init scale, as a new seed would. Picking the best of many such runs fits
  the val text a little. Your `test` file shows it.
- **One run.** A sealed run checks the run in front of it. The choice of the
  next program, made by an agent that saw the earlier scores, is the
  agent's.

## Get the most from it

- Score the final program once on your `test` file. It is the one text that
  no choice of the agent has seen.
- Keep the result lines in a place the agent cannot write and rerun the best
  one there. The fingerprint and the score come out the same.
- Let the agent read the errors. Each one names the rule, so it learns the
  rules as it goes.
