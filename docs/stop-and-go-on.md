# Resume a training and fix a loss that is NaN

<a id="stop-go-on-and-repair-a-training"></a>
**You go on with a training that stopped and find the line that broke a loss.** When a loss turned NaN, `frugl train` named
the right line in all 8 broken programs we tried. This trains in two parts:

```
frugl train my.frugl --steps 200 --save my.ck
frugl train my.frugl --steps 200 --load my.ck --save my.ck
```

The second command goes on after the step that the one before it ended with. In f32 and with the C backend you get the
same model as from 400 steps in one go. Give both parts the same `--seed`, `--weights` and `--budget` and set `steps` in
the program to at least 400.

Run the commands below that name `examples/` in the folder that [holds it](install.md#get-the-examples).

<a id="checkpoints-and-sampling"></a>
## Resume training or write text from a checkpoint

`frugl train --save FILE` writes the trained params and optimizer state to a
checkpoint and `--load FILE` resumes from one. To train in parts, load the
file that the last part saved, as the commands at the top of this page do.

`--steps` counts the steps of each part. Checkpoints hold f32, so in
f32 and with the C backend, training 200 steps and resuming for 200 more
gives the same model as training 400. That holds with int8 optimizer
state too and with `accumulate`, DPO and GRPO. Give each part the same
`--seed`, `--weights` and `--budget` and set `steps` in the program to at
least the steps of the whole run. With `--portable-gemm` the parts can run on
[different kinds of computers](train-here-finish-there.md).

A program with a [`freeze`](language.md#the-train-block) line and
`model ... from "FILE"` leaves the frozen weights of that file out of the
checkpoint, so a [LoRA fine-tune](lora.md#save-only-what-trained) saves a small file.
Any other program saves the whole model.

The format is a short text header
with the step, the vocabulary and each tensor's name and shape, then the
values as little-endian f32. It is documented in
`crates/frugl-train/src/checkpoint.rs`. A C program from `frugl build
--emit-main` saves and loads its own raw format instead. Each side
says so when given the other's file.

A run with `--save` saves to that file every 10 minutes while it trains and
once more at its end. `--save-every 2` saves every 2 minutes. The saves do not
change what the run learns. When something ends the run, such as a crash or a
power cut, `frugl status FILE` shows the command that goes on from the last
save:

```
died: process 28377 ended at step 5920 of 9000, loss 0.7256 and did not say why. tiny.ck has step 5690.
Somebody stopped it, the memory ran out, frugl crashed or the computer restarted.
go on from step 5690: frugl train tiny.frugl --save tiny.ck --load tiny.ck --steps 3310
```

There is always a whole model in the file, also in the middle of a save. If the
file has the model of another run, that model gets another name such as
`tiny-2.ck` before a run that is not done or has fewer steps writes to it. If
the disk is full at the end, frugl keeps the model in memory, says so and saves
it as soon as there is room.

Ctrl-C during a run with `--save` ends it after the step it is in and
saves what it learned until then. Press it again to quit without saving.
On macOS and Linux `kill` and a closed terminal do the same as Ctrl-C.
The run prints the command that goes on from there.

A name that ends in `.safetensors` saves only the params that trained,
without the optimizer state. [Save only what trained](lora.md#save-only-what-trained)
says when to use which.

`sample` generates text with a checkpoint. It runs the forward model in C
by default or in the interpreter with `--backend interp`. `--tokens`,
`--temperature` and `--seed` set the length, the variety and the draws.
The same seed gives the same text. At `--temperature 0` it always
takes the most likely character.

<a id="training-that-goes-on-without-the-shell"></a>
### Keep a training running after the shell closes

With `--detach` the training runs in a process of its own and `frugl train`
returns at once. The run goes on when the shell ends or is killed, as the shell
of a coding agent often does after a few minutes. This works on
macOS and Linux and on Windows in WSL 2.

```
frugl train examples/tiny/tiny.frugl --steps 150000 --save tiny.bin --detach
training runs in process 94054 and goes on when this shell ends
status file: tiny.bin.status
all that it prints: tiny.bin.out
end it early and save what it learned: kill -INT 94054
check it: frugl status tiny.bin --wait 60
```

A missing file, a wrong option or a mistake in the program is shown at once
as without the flag. The losses and the saved file are the same too.

`frugl status tiny.bin` says how the run is doing and what to run next. With
`--wait 60` it waits until the run ends but at most 60 seconds, so it fits
in the time limit of the shell:

```
running: step 35750 of 150000, loss 0.7154, about 1 min 4 s left (process 94054)
check again: frugl status tiny.bin --wait 60
```

The first word is `running`, `done`, `failed` or `died`. A run that failed
shows its error. A run that was killed says `died`. For these two the exit
code is 1. `tiny.bin.status` holds the same as JSON.

Every run with `--save` writes this file, also without `--detach`. It is
written about once a second. While a run goes on no other run can save to
the same file.

## When the loss turns NaN

When the loss of a step turns NaN or infinite, `frugl train` names the line of
your program that did it, the row of data that set it off and what to write.
It named the right line in all 8 broken programs we tried, from a `log` of 0
to a learning rate that is too high. A run whose loss stays finite took the same
time as before: `examples/tiny` trains at 0.503 ms a step on a T4 with and
without it (medians of 5 runs of 40,000 steps, which spread by up to 3%). Try it:

```
frugl train examples/nan/nan.frugl
...
step  loss
   1  3.3657
  25  NaN
examples/nan/nan.frugl:19:24: error: step 25: `log` of 0 is -inf
 19 |   return mean(-sum(p * log(p), -1));
    |                        ^^^^^^
  = note: it comes from the tokens 1778 to 1794 of `train`, "the farmer's wif"
  = note: write `log(max(p, 1e-12))`
error: the params are NaN or infinite after step 25 and no later step can repair them. frugl ran steps 1 to 23 again and checked every value of steps 24 to 25
```

A step gives the same bits when it runs again, so the run keeps nothing for
this. When the loss breaks, frugl runs the steps before it again from where the
run started, on the same backend, and then runs the last two in its
interpreter with every value checked: the forward pass, the gradients and the
optimizer's update. From the loss or the param that broke, frugl goes back
through the values that are NaN or infinite to the first of them and names its
line and, for data in columns, the row of the file, counted from 0. An infinity
that reaches neither, such as one that a mask leaves out, is not to blame. A run
whose params stay finite goes on to its end and gets the same report as a warning.
So does one whose loss stays finite while a gradient is too large for the state of
the optimizer: the warning names the state and what frugl found in the data.

You never wait long for an answer. If the search would take more than two
minutes, frugl says at once at which step the loss broke and what the losses
and the data show, such as a loss that grew a thousand times or a row a million
times larger than the others. It also prints the command that finds the line,
which starts from the last save if there is one. From a save frugl does not know
the losses before it, so a learning rate that is too high can then show up as the
line that overflowed:

```
frugl train my.frugl --load my.ck --check-step 5001
```

Some causes sit on another line than the first value that broke, and frugl
names that line:

| What broke | The line frugl names | What it says to write |
| --- | --- | --- |
| `log` of 0 | the `log` | `log(max(x, 1e-12))` |
| a division by a sum that is 0 | the `/` | `a / max(b, 1e-12)` |
| `rsqrt` or `sqrt` of 0 in a norm | the `rsqrt` | `rsqrt(var + 1e-5)` |
| a value too large for `as f16` | the `as f16` | keep it in f32 |
| a `softmax` over a row that is all -inf | the `softmax` | -1e9 in place of -inf |
| an overflow from one row of data a million times larger than the others | the line that overflowed, with the row | fix or drop the row |
| an overflow in step 1 behind a param that makes values over 4 times larger | the `param` | a smaller `normal(...)` |
| an overflow after the loss grew a thousand times | the `optimizer` clause | a learning rate 10 times smaller |
