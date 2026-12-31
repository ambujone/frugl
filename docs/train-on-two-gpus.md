# Train an LLM on two GPUs

**You add `--devices 2` and fine-tune a model with 30 billion parameters on two 16 GB cards.** frugl
spreads the work for you:

```
frugl train my-ai --backend cuda --devices 2
```

`my-ai` is the folder from [Fine-tune an LLM on your chats](fine-tune-on-your-chats.md). To see both
cards work before you have data take the example that comes with frugl:

```
frugl train examples/tiny/tiny.frugl --backend cuda --devices 2
```

No two GPUs? [Kaggle](https://www.kaggle.com/code/adwee59412/frugl-quickstart) lends you two T4 cards for
free. Set up each computer once with [three lines for CUDA](use-your-graphics-card.md#cuda).

## What frugl does for you

- **The model fits on one card.** Each card trains its own batch at the same time. A step learns from
  two batches in place of one. The result is the same in every bit as on one card with `accumulate 2;`
  in the program.
- **The model is too large for one card.** frugl keeps part of the weights in the memory of the computer
  or puts the first layers on one card and the others on the second. It takes the way that it
  estimates to be faster and prints which.

## See if it fits before you buy or rent

`frugl plan` shows what each of two GPUs holds before you have one. These lines need no GPU and download the config of the
model, a few kB:

```
frugl new Qwen/Qwen4-35B-A3B --lora 16 --chat --weights q4 --batch 1 --context 1024 -o qwen4.frugl
frugl plan qwen4.frugl --backend cuda --devices 2 --budget 13.5GiB
```

Qwen4 with 35 billion parameters plans 13.88 GiB on each of two cards with 16 GB. A budget of 13.5 GiB
leaves room for CUDA on such a card. The computer holds 37.12 GiB of the weights for that. If yours has less
than 49.50 GiB of memory, frugl puts half of the layers on each card, with 14 GiB on the fuller one. For cards of 24 GB write `--budget 21GiB`.

<a id="go-on-after-a-stop"></a>
## Stop and resume the training

Give `--save` a name that ends in `.ck`, such as `my-ai/learned.ck`. Press Ctrl-C when you like. frugl saves
what it learned and prints the command that trains the rest.

<sub>The 30 billion parameters: LoRA on Qwen3-30B-A3B took 13,909 MiB on the fuller of two Tesla T4, weights in 4 bits, LoRA of rank 8 on all layers with their experts,
one row of 1,024 tokens, `--budget 13.5GiB` ([the test](#a-test-on-two-cards-with-16-gb)).</sub>

## How the cards share the work

You need nothing below to train. It says what frugl does with your two cards and when the numbers stay the same.

`--devices N` trains on N cards of one machine. Each card holds the whole model and takes one batch at a time. A step
takes N times the batches of the program's `accumulate` clause, or N batches without one.

**How the gradients come together.** The cards compute the gradients of their batches at once. A card copies the sum of
a gradient to host memory, the memory of the computer, as soon as the batch no longer changes it. The other cards add it
to theirs. They add up the sums in the order of the batches. Then every card makes the same update. With more than 8
cards the host adds up the sums.

**The same bits as one card.** `--devices 2` trains to the bit as `accumulate 2` on one card, with the same losses and
the same checkpoint. The losses of a LoRA differ in their last digits. One card keeps its large gradients in f16 and
several keep them in f32. `--matmul f32` gives the same bits on both.

**What works.** `--save`, `--load`, frozen params and LoRA work as on one card. A program with a `reward` clause and a
run with `--sealed` train on one card.

**Memory.** The budget and the GPU memory that `frugl train` prints hold for each card. The line also names the host
memory for the sums. It is 4 bytes for each trained param on each card, about 1 GB for GPT-2 124M on two.

### See if the second card helps

After the third step `frugl train` prints how long a step runs the batches, adds up the gradients after them and makes
the update. From these times it estimates one card doing the same step. If one card would clearly be faster, the line
says so and names the `accumulate` that gives one card the same steps. It says nothing when it is close.

One card can be faster for a model with many params and small batches. Adding up the gradients then takes longer than a
batch. Longer rows or more of them in a batch give the cards more to compute meanwhile.

### Go on with the same bits

A run that goes on with `--load` takes as many batches a step as you give it. Give it the same `--devices` to keep the
bits of a run that never stopped. To go on with one card leave out `--devices 2` and set `accumulate 2;` in the train
block, or twice the number that is there. After a split leave the train block as it is.

## When the model is too large for one card

A step may not fit in the budget on one card or in the memory that is free. Then `--devices 2` does one of two things:

- **Two copies.** Each card trains a copy of the step and [frozen weights wait in host
  memory](more-than-your-card-holds.md#frozen-weights-in-host-memory).
- **A split.** The first layers go on GPU 0 and the others on GPU 1. frugl picks the layer where it cuts so that both
  fit. It recomputes on each card only what that card needs.

frugl takes the one that trains more rows a second and prints which and why before the run. It always splits in two
cases. The copies hold the weights in the memory of the computer twice and may need more than 3/4 of it. Or too few
weights can wait, as in a model whose weights all train.

Both cards get the same budget. It is at most what is free on the one that has less free, minus what CUDA needs for
itself. What the other has free on top stays unused. `frugl plan` prints the same without a card if you give it a
budget:

```
frugl new Qwen/Qwen3-30B-A3B --lora 8 --weights q4 --batch 1 --context 1024 -o moe.frugl
frugl plan moe.frugl --backend cuda --devices 2 --budget 13.5GiB
frugl train moe.frugl --backend cuda --devices 2 --budget 13.5GiB --sample 0
```

The two copies of this step take 32.24 GiB of host memory. On a computer with less than 42.99 GiB, such as a Kaggle
notebook, `frugl train` splits the layers. `frugl plan` prints that split below the copies: 13.78 GiB on GPU 0 with
layers 0 to 24 and 13.95 GiB on GPU 1 with layers 25 to 47, with what CUDA keeps for itself.

### What a split needs

- The model needs a loop over its layers, `for l in 0..L`.
- A split writes no text. Leave out `--sample` and `--prompt`. If you give them, frugl takes the copies if they fit and
  stops with an error if they do not. Write text from the checkpoint with `frugl sample` after the run.
- A split ignores `allow store int8 for optimizer` and says so.

### Go on after a split

The two ways take different steps. Each step of the copies takes two times the batches of the program's `accumulate`
clause and a split takes those of the program. `frugl train` prints a command that goes on with a run that ended early.
If the memory that is free made the choice, the command names it as the budget, so the run goes on with the same choice.
Give the same `--budget` if you write the command yourself. The checkpoint of a split loads on one card or on two.

### When a split gives the same bits

With `--matmul f32` such a split trains to the bit as one card does, with the same losses and the same checkpoint. The
losses can differ in their last digits in these cases, as a split may store other values in fewer bits:

- a LoRA without `--matmul f32`
- `allow store bf16 for activations` or `--matmul f16`
- both cards train one matrix, such as a token table that is also the head
- both cards multiply a value that no norm comes before

In a long run such differences grow. `frugl plan` and `frugl train` print a note then.

### A test on two cards with 16 GB

LoRA on Qwen3-14B with 9 GiB on each of two T4 cards took 9,283 MiB on one card and 9,255 MiB on the other. On one card
it took 13,937 MiB with the same losses and the same checkpoint.

Qwen3-30B-A3B in q4 with LoRA of rank 8 on the attention and every expert trains more weights than the program above.
With one row of 1,024 tokens and `--budget 13.5GiB` it took:

| | Layers | Planned | Used |
|---|---|---|---|
| GPU 0 | 0 to 23 | 14,275 MiB | 13,887 MiB |
| GPU 1 | 24 to 47 | 14,295 MiB | 13,909 MiB |

A step took 8.23 s, over 8 steps after 2 to warm up. On one T4 with the same budget and 10.12 GiB of the weights in host
memory it took 9.83 s, with the same losses. That run shows the memory and the time and not what the model learns.
