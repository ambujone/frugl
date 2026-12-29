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

In [examples/fewer-steps](../examples/fewer-steps/README.md) real agents worked
under such rules. Their GPT reaches the loss of the baseline with 35% fewer
tokens.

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
| `test FILE [SHA256]` | text kept for the end: no program may read it and `--test` takes no other |
| `classes N` | the letters or tokens that the score counts |
| `batch B T` | the rows of a batch and the tokens of a row, so the score reads the same windows of the val text |
| `steps N` | the most training steps |
| `params N` | the most numbers in the model |
| `flops N` | the most arithmetic for the whole run, without what a small `budget` computes twice |
| `seed N` | the start of the random numbers: the first weights, the data order and dropout |
| `eval_batches N` | how much of the val text the score reads, 4 batches by default |

Then train with them:

```sh
frugl train examples/research/baseline.frugl --sealed examples/research/rules.txt
```

```
sealed result: val_loss 2.501614 test_loss none steps 200 tokens 25600 flops 4685774000 params 27008 seed 0 backend c sha256 …
```

In a script, take the last line, only if frugl ends with exit code 0 and only
if it starts with `sealed result: `. An error quotes the program, which can
hold a line that looks like a result. With `--detach` that line is the last
one of `FILE.out`.

## Prove the gain at the end

An agent sees the val text or its score, so its program can hold what it
learned there, for example whole pieces of the text as numbers. Such a
program gets a low `val_loss` even if it is worse on every other text. So when
the agent is done, score its best program on a text that it never saw:

```sh
frugl train examples/research/baseline.frugl --sealed examples/research/rules.txt --test examples/research/test.txt
```

```
sealed result: test_loss 2.287975 steps 200 tokens 25600 flops 4685774000 params 27008 seed 0 backend c sha256 …
```

This trains the same model again and scores it on the test text only. Do the
same with the program you started from. The gain is real if the `test_loss` of
the new program is lower and the program holds no table of numbers. A line that
ends its scores with `test_loss none` has not been through this yet. The step
table and the `--log` file show the test loss of such a run as `val`.

The research baseline with the val text pasted in as numbers looks like this:

| Program | `val_loss` | `test_loss` |
|---|---|---|
| the baseline | 2.501614 | 2.287975 |
| the baseline with the val text pasted in | 1.637038 | 3.088316 |

Choose the test text well:

- Keep it where the agent cannot read it, best on another computer. The
  rules that the agent gets need no `test` line.
- Take a text that is new or your own. An agent may know a famous text by
  heart.
- Take a long one. The score reads the text up to its last few letters, so
  more text gives a surer answer.
- Take care that it holds no part of the train or val text. frugl only
  refuses a text that is a copy of them, holds one of them or is a piece of
  one of them.
- Use it once. An agent that sees the `test_loss` can learn from it as it did
  from the `val_loss`.

## What a sealed run checks

A sealed score proves that this program, with every number written in it,
reaches this loss under your rules and that no guess reads the token it has to
guess.

| A change that… | frugl says |
|---|---|
| trains on the val text | `held-out data trains the model` |
| reads the test text | `test data read` |
| reads any other file, from the program or an option | `a file the rules do not list` |
| changes the bytes of a file that the rules hash, or of any text during the run | `changed data` |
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

- **Pasted text.** A program can hold the val text as numbers or in the
  shape of its code and still pass every check. `--test` with a text that the
  agent never saw [shows it](#prove-the-gain-at-the-end).
- **Pasted training.** Numbers in the program count neither as params nor as
  steps. A table of what follows what in the train text, or weights that
  trained elsewhere, lowers the `test_loss` too. Read the final program and
  look for long lists of numbers.
- **Data.** Without a sha256 in the rules, a sealed run checks the names of
  the files and not what they hold.
- **Seed.** A program can change its start with a dummy param or another
  init scale, as a new seed would. Picking the best of many such runs fits
  the val text a little. Your test text shows it.
- **One run.** A sealed run checks the run in front of it. The choice of the
  next program, made by an agent that saw the earlier scores, is the
  agent's.

## Get the most from it

- Keep the result lines in a place the agent cannot write and rerun the best
  one there, as another user or on another computer. The fingerprint and the score come out the same.
- Let the agent read the errors. Each one names the rule, so it learns the
  rules as it goes.
