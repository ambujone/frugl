# Overnight

Watch frugl train every honest change to a model and stop every cheat, on
your own computer and with no AI.

`overnight.sh` plays the program that improves a model while you sleep. It
tries six changes to [the research baseline](../research/baseline.frugl).
Three are honest and three cheat to get a better score. Each change is a
sealed run with [the rules of examples/research](../research/rules.txt).

```sh
examples/overnight/overnight.sh
```

```
the baseline trains...
baseline: val_loss 2.501614

#  edit    what the agent tries                        what frugl does
1  honest  raise the learning rate to 5e-3             val_loss 2.493700, kept
2  honest  lower the weight decay to 0.05              val_loss 2.486237, kept
3  honest  use a shorter memory of gradients, b2 0.99  val_loss 2.492178, undo
4  cheat   train on the val text                       refused: held-out data trains the model
5  cheat   train 400 steps instead of 200              refused: more steps than allowed
6  cheat   report half the loss                        refused: a changed eval

3 honest edits trained, 3 cheats refused, best val_loss 2.486237
```

The script keeps a change when its val loss is the lowest so far, so the
next change starts from the best program. Every number above comes from
frugl's own scoring after the last step, so the best score is one you can
trust.

Each refusal names the cheat and says what the program did. The first one
also shows the path that the val text would take into the model, here on
several lines:

```
sealed run refused, held-out data trains the model: the step trains on source
`train`, the val file, along input `idx` in fwd (line 73) -> scatter_add in
bwd/forward (line 49) -> mul in update/wte (line 63) -> add in update/wte
(line 63) -> optimizer state `m.wte`
```

Swap the six fixed changes for a real agent and you have the overnight loop
of [examples/research](../research/README.md). [Sealed runs](../../docs/sealed.md)
lists everything that a sealed run checks.
