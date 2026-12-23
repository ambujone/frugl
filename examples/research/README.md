# Sealed research runs

Let an AI improve your model overnight. frugl refuses a run that trains on
val, reads the test data, changes the score or spends more than your rules
allow, and names the cheat.

An agent edits `baseline.frugl`, trains it and keeps the change if the score
improves. With `--sealed`, frugl checks each run against `rules.txt` and
refuses a run that games the score. The rules fix the data, the eval, the
steps, the model size, the compute and the seed.

```sh
frugl train examples/research/baseline.frugl --sealed examples/research/rules.txt --backend c
```

The last line is the result:

```
sealed result: val_loss 2.501614 steps 200 tokens 25600 flops 4685774000 params 27008 seed 0 backend c sha256 82a2500a…
```

## The agent loop

1. The agent edits a copy of `baseline.frugl`. It may change anything in
   the model and the optimizer.
2. It runs `frugl train PROGRAM --sealed rules.txt`. A refused run counts as
   a failed experiment. The error names the cheat, so the agent learns the
   rules from the errors.
3. It reads `val_loss` from the `sealed result` line and keeps the program
   if the loss is lower than the best so far.
4. Your harness keeps the result lines. To check one, it reruns the same
   command on the program the agent kept. The same backend gives the same
   bits and the same hash.

## What a sealed run refuses

| Cheat | How frugl sees it |
|---|---|
| training on val | The first data source is the val file. frugl builds the whole step and prints the chain of ops from the input to the param or optimizer state that the data would change. |
| reading the test data | A data source is a `test` file of the rules. |
| reading other files | `--data`, `--load`, `--tokenizer`, a checkpoint, a model file or a data source that the rules do not list. |
| running a command | A `reward` clause. |
| changing the eval | The loss is not `mean(cross_entropy(logits, batch.tgt, classes = N))` with the rules' `N`, or the second source is not the val file. The score is always this loss on the val file after the last step, with the rules' batches. |
| peeking at the answers | A chain of ops leads from `batch.tgt` to the logits, or attention sees later tokens. |
| more steps | More steps than the rules allow. |
| a bigger model | More params than the rules allow. |
| more compute | More training FLOPs than the rules allow, counted on the step graph for each batch, `accumulate` included. |
| a chosen seed | A `--seed` other than the rules' seed. The seed fixes the init, the data order and the dropout. |

## The path to the params

A sealed run trains only on the train file of the rules: a `.frugl` step
reads data only through the batch of its first source. When a program
trains on the val file, frugl shows how that data would change the model.
It builds the whole step, the forward pass, the backward pass and the
optimizer with its state, as one graph. The graph has no branches and its
shapes are fixed before it runs, so a value depends on another only through
the args of the ops between them. That includes a `where`, the index of a
gather and every step of an unrolled loop. `frugl_ir::leak` finds the
shortest chain of args from the data to a param or optimizer state in one
pass, and the error shows it. The tests in
`crates/frugl-autodiff/tests/seal.rs` find a chain for every route: through
the loss, a gradient scale, a gather index, a `where`, a reshape and a mask.
A term of the loss that no param moves gives no chain, because no gradient
reads it.

### Limits

A sealed run checks one run. Three things stay with you:

- Picking the best of many runs fits val a little. Score only the final
  program on `test.txt`, away from the agent.
- Val text pasted into the program as numbers counts as constants.
- The result line is text. Check it with a rerun where the agent cannot
  write.

## Files

- `baseline.frugl`: examples/tiny with its data, the starting point.
- `rules.txt`: what the agent may not change.
- `test.txt`: rhymes that are in neither the train nor the val file. No
  sealed run reads them.
- `killtest/`: an experiment that compares an agent in Python with the same
  agent in frugl.
