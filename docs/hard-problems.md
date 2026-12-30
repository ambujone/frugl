# Hard problems, solved for you

**You fine-tune all 1.2 billion weights of Llama 3.2 1B on a 16 GB MacBook Air: 8.25 GiB
for a training step that takes 15.40 GiB as written.** Ask frugl what your own computer
can do:

```
frugl fit unsloth/Llama-3.2-1B --task lora
```

<img src="../assets/llama-memory.png" width="830" alt="Fine-tune all 1.2 billion weights of Llama 3.2 1B on a 16 GB MacBook Air. One training step of 128 tokens plans 15.40 GiB as written and 8.25 GiB with frugl.">

<sub>50 steps of 128 tokens on a fanless M4 MacBook Air. The whole process peaked at 9.0
GB. [The run](run-gemma-llama-and-more.md#llama-32-1b-from-hugging-face).</sub>

Training a model repeats one step many times: read some examples, see how wrong the model
is and change its weights a little. frugl reads that whole step before it runs. That is
how it can do the work below for you.

## Know the memory before you start

**6.31 GiB for Qwen3-0.6B, and you know it before you download the model.** Training can
stop with "out of memory" after minutes or hours. Here you ask before you start. frugl
lists every value that the step needs, finds when each one is in use and adds up the
fullest moment. If it is too much for your computer you get the line to write that makes
it fit.

```
frugl fit Qwen/Qwen3-0.6B --task lora
```

```
 3/4 of a 16 GB computer   ████████████████████████  12.00 GiB
 the training step         █████████████              6.31 GiB   it fits
```

<sub>A rank-16 LoRA at batch 1x1024. CI [plans the numbers
again](https://ambujone.github.io/frugl/what-can-you-train.html).</sub>

## Train a bigger model in the memory that you have

**15.40 GiB becomes 8.25 GiB.** You name a limit and frugl finds a way to stay under it.
Values that are never needed at the same time share one place. Some are dropped and
computed again when they are needed, which gives the same bits on a processor. If you allow it
with a line in your program, frugl also stores the notes of the optimizer in 8 bits. See
it work on GPT-2, where the plan falls from 6.28 to 2.96 GiB with the same bits:

```
frugl plan examples/gpt2-124m/gpt2_16x256.frugl --budget 3.1GiB
```

```
 as written   ███████████████████████████████  15.40 GiB
 with frugl   █████████████████                 8.25 GiB
```

<sub>Llama 3.2 1B on an M4 MacBook Air, [the run](run-gemma-llama-and-more.md#llama-32-1b-from-hugging-face).
[How the planner works](how-the-planner-works.md).</sub>

## Stop and go on without losing a bit

**0 bits differ after 50 steps, with a stop after step 30 or without one.** Press
Ctrl-C when you need the computer or train in parts that fit the hours of a free GPU. The
file that frugl saves has the model, the optimizer and the place in your data, so the next
command goes on as if nothing had happened.

```
frugl train examples/tiny/tiny.frugl --steps 100 --save my.ck &&
frugl train examples/tiny/tiny.frugl --steps 100 --load my.ck --save my.ck
```

```
 one go      step 1 ------------------------> 200   model A
 two parts   step 1 ----> 100   stop   101 -> 200   model A, the same to the bit
```

<sub>Test: `resuming_from_a_checkpoint_continues_the_run` in
[train.rs](../crates/frugl-train/tests/train.rs) runs in CI. Give both parts the [same
options](stop-and-go-on.md#checkpoints-and-sampling).</sub>

The second part can run on another kind of computer: [train on your laptop, finish on a
server](train-here-finish-there.md).

## Change the loss and skip the calculus

**Two separate programs train a small GPT for 50 steps and 0 bits differ.** A training
step needs the gradient: how much each weight has to move. Worked out by hand it is easy
to get wrong and a wrong one still seems to train. You write the loss as a formula and
frugl derives the gradient. One program runs it slowly and plainly, the other is the C
code that you use, and the tests compare the two.

```
frugl train examples/tiny/tiny.frugl --backend interp
```

```
 your loss --> gradient --+--> plain interpreter --> losses  \
                          |                                    the same bits
                          +--> generated C       --> losses  /
```

<sub>With the matrix multiply of frugl. The gradient rules are checked against differences
in 64 bits too. [What is tested](trust.md#tested).</sub>

## Keep your data in the building

**0 connections to the internet while you train, test and ask.** Get the model once and
pull the plug. Your files, the training and the answers stay on your computer and your
security team can repeat the check.

```
frugl download HuggingFaceTB/SmolLM2-135M-Instruct
```

```
 internet --(the model, once)--> your computer [ your data -> training -> your AI -> answers ]
```

<sub>Every network call of frugl 0.5.13 on Linux, listed with `strace`: [do it
yourself](air-gapped.md).</sub>

## Your turn

Bring a file of your own work and get the commands to train on it:

```
frugl new tickets.csv --job labels -o tickets
```

The [guide](teach-your-data.md#from-a-data-file-to-a-model) goes on from there.
