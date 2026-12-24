# Sealed research runs

Let an AI improve your model overnight. frugl refuses a run that trains on
val, reads the test data, changes the score or spends more than your rules
allow, and names the cheat.

An agent edits `baseline.frugl`, trains it and keeps the change if the score
improves. With `--sealed`, frugl checks each run against `rules.txt` and
refuses a run that games the score. The rules fix the data and its bytes,
the eval and its batch, the steps, the model size, the compute and the
seed.

```sh
frugl train examples/research/baseline.frugl --sealed examples/research/rules.txt --backend c
```

The last line is the result:

```
sealed result: val_loss 2.501614 test_loss none steps 200 tokens 25600 flops 4685774000 params 27008 seed 0 backend c sha256 …
```

## The agent loop

1. The agent edits a copy of `baseline.frugl`. It may change anything in
   the model and the optimizer.
2. It runs `frugl train PROGRAM --sealed rules.txt`. A refused run counts as
   a failed experiment. The error names the cheat, so the agent learns the
   rules from the errors.
3. It reads `val_loss` from the last line of a run that ended with exit code
   0 and keeps the program if the loss is lower than the best so far.
4. Your harness keeps the result lines. To check one, it reruns the same
   command on the program the agent kept. The same backend gives the same
   bits and the same hash.
5. At the end you score the best program and the baseline once on a text
   that the agent never saw. The gain is real if the `test_loss` is lower
   and the program holds no table of numbers.

```sh
frugl train examples/research/baseline.frugl --sealed examples/research/rules.txt --test examples/research/test.txt --backend c
```

For a real run keep that text away from the agent. `test.txt` lies here so
that you can try the command.

## What a sealed run refuses

| Cheat | How frugl sees it |
|---|---|
| training on val | The first data source is the val file. |
| reading the test data | A data source is a `test` file of the rules. |
| reading other files | `--data`, `--load`, `--tokenizer`, a checkpoint, a model file or a data source that the rules do not list. |
| changing the data | A file whose sha256 is not the one after its name in the rules. |
| running a command | A `reward` clause. |
| changing the eval | The loss is not `mean(cross_entropy(logits, batch.tgt, classes = N))` with the rules' `N`, the batch is not the rules' `batch`, or the second source is not the val file. The score is always this loss on the val file after the last step, with the rules' batches. |
| peeking at the answers | A chain of ops leads from `batch.tgt` to the logits, or frugl cannot prove that a guess reads only the tokens before it in its row. |
| more steps | More steps than the rules allow. |
| a bigger model | More params than the rules allow. |
| more compute | More training FLOPs than the rules allow, counted on the step graph for each batch, `accumulate` included. |
| a chosen seed | A `--seed` other than the rules' seed. The seed fixes the init, the data order and the dropout. |

A sealed run trains only on the train file: a `.frugl` step reads data only
through the batch of its first source, which has to be that file.

### Limits

A sealed run checks one run. Five things stay with you:

- Picking the best of many runs fits val a little. The `test_loss` of the
  final program shows it.
- A dummy param or another init scale starts the model elsewhere, as a new
  seed would. That is one more way to pick among runs.
- Val text pasted into the program as numbers counts as constants. It lowers
  the `val_loss`. The `test_loss` shows what the program is worth on new text.
- A table made from the train text, or weights that trained elsewhere, count
  as constants too and lower both losses. Read the final program for them.
- The result line is text. Check it with a rerun where the agent cannot
  write.

## Files

- `baseline.frugl`: examples/tiny with its data, the starting point.
- `rules.txt`: what the agent may not change.
- `test.txt`: rhymes that are in neither the train nor the val file. No
  program may read them and `--test` scores on them.
- `killtest/`: an experiment that compares an agent in Python with the same
  agent in frugl.
