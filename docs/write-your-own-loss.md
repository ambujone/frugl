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

## Write a training method from a paper

**11 of 12 training methods from papers of October to December 2026 were written directly in frugl at a small size. Each gave the
first losses of its PyTorch code within 0.00001.** Most papers add three things to a loss: a value that stays from step to step, a second optimizer
and numbers to watch. This [needs the newest code](install.md#the-newest-code). Try it on a tiny GPT that keeps the
average of its weights:

```sh
git clone --depth 1 https://github.com/ambujone/frugl && cd frugl
frugl train examples/teacher/teacher.frugl --save teacher.ck
```

### Teachers, averages, queues and running means

This student learns from the slow average of its own past weights, as in DINO and BYOL:

```rust
train distill {
  model     Net;
  data      train = columns("train.safetensors");
  batch     a: f32[B, D], b: f32[B, D];
  state     teacher = model;
  state     center: f32[K] = zeros;
  let       want = net(teacher, batch.a);
  let       got = net(model, batch.b);
  let       match = mean(got * want);
  loss      distance(got, want - center);
  optimizer AdamW(lr = 1e-3);
  clip_grad_norm 1.0;
  log       match, grad_norm;
  update    teacher = 0.996 * teacher + 0.004 * model;
  update    center = 0.9 * center + 0.1 * mean(want, 0);
  steps     1000;
}
```

- `state teacher = model;` keeps a copy of the params that no optimizer trains. Pass it to any function that takes the
  model. No gradient flows into it, so it needs no `stop_gradient`. `state teacher = model for head_*;` copies only these params.
- `state center: f32[K] = zeros;` keeps an `f32` tensor from step to step: a running mean, a queue or a counter.
- `update` gives a state its next value after the optimizer. `model` is then the model after the step. Each state
  and each `let` has its value from before the updates, in any order of the lines. In the update of a copy, `teacher` and `model` are one
  param at a time, so one line updates all of them.
- `let` names a value for the lines below it. `let a, b = f(x);` takes two.
- A `let` can hold the next value of a state, as `let next = ...;`. Then `update center = next;` and the log can both use it.
- `log` prints the `let`s that you name at each step. Each is one number, so take the `mean` of a tensor. `grad_norm` needs no `let`. It is
  the norm of all gradients before `clip_grad_norm`.

### Two optimizers, as in a GAN

Write a `step` block for each update. The blocks run in the order of the program and each one sees the params that
the one before it left:

```rust
  state average = model for gen_*;
  step critic {
    let       real = mean(score(model, batch.x));
    let       fake = mean(score(model, generate(model, batch.z)));
    loss      fake - real;
    optimizer AdamW(lr = 4e-4) for critic_*;
    clip_grad_norm 1.0;
    log       real, fake;
  }
  step generator every 5 {
    loss      -mean(score(model, generate(model, batch.z)));
    optimizer AdamW(lr = 1e-4, b1 = 0.0) for gen_*;
    update    average = 0.999 * average + 0.001 * model;
  }
```

- All params are in one `model`, so give each net a prefix. `for critic_*` names the params that the optimizer trains. The others
  stand still in this block.
- `every 5` runs a block in steps 5, 10, 15 of the run. `every 5 from 1` runs it in 1, 6, 11 and `from 1000` in each step
  from 1000 on. The optimizer counts only the steps of its own block. The first block with a loss has to run in step 1.
- `loss`, `optimizer`, `clip_grad_norm`, `let`, `log` and `update` go into the blocks. `model`, `data`, `batch`, `state`,
  `steps`, `eval` and `freeze` stay outside. A `let` counts only in its own block.
- The log calls the loss of the first block `loss` and that of another one by its name, here `generator`. The values of a block are
  `critic.real` and `critic.fake`, also in the first one.

### What papers do and how to write it

| In the paper | In frugl |
|---|---|
| `x.detach()`, `torch.no_grad()` | `stop_gradient(x)` |
| a warmup | `let lr = 1e-3 * min(batch.step / 100, 1.0);`, `optimizer AdamW(lr = lr);` and `log lr;` |
| no weight decay for norms and biases | `optimizer AdamW(lr = 1e-3, wd = 0.1) for critic_* with wd = 0 for critic_b;` |
| a clip for each net | `clip_grad_norm 1.0 for gen_*;` and `clip_grad_norm 0.1 for critic_*;` |
| an average that starts after 1000 steps | `update avg = where(batch.step > 1000, 0.99 * avg + 0.01 * model, model);` |
| a queue of the last `Q` rows | `state queue: f32[Q, D] = normal(1.0);` and `update queue = concat(x, queue[0:Q-B], axis = 0);` |
| a batch norm with running means | `state mean_x: f32[D] = zeros;` and `update mean_x = 0.9 * mean_x + 0.1 * mean(x, 0);` |
| a number for each picture or user that is kept | `state seen: f32[N] = zeros;`, read it with `seen[batch.id]` and see [below](#a-memory-for-each-example) |
| the step `s` from 0 | `batch.step - 1.0`, as `batch.step` is 1 in the first step |
| a loss that changes after step 500 | `where(batch.step > 500, a, b)` |
| a loss of the masked tokens | `sum(ce * batch.mask) / sum(batch.mask)` |
| `log_softmax(z)` | `log(softmax(z, -1))` |
| `sigmoid(x)`, `x.std()` | `1.0 / (1.0 + exp(-x))` and `sqrt(sum((x - mean(x)) ** 2) / (N - 1))` |
| `floor(x)` and `round(x)` for `x` from 0 | `x as i32 as f32` and `(x + 0.5) as i32 as f32` |
| a Fourier transform over `n` places | `x @ cos(a)` and `x @ sin(a)` with `a = 2.0 * 3.14159265 / n * (u * v)` for the places `u` and `v` |
| `nn.GELU()` | `gelu(x)` is the form with `tanh`, the exact one is [in the reference](language.md#parts-that-come-with-frugl) |
| noise | `randn(B, D)` and `rand(B, D)`, new in each step |
| `nn.Linear` starts from a uniform draw | `uniform(1.0 / sqrt(IN))` |
| frozen layers | `freeze base_*;` outside of the blocks |

### A memory for each example

There is no `m[id] = value`. Go over the rows, so that an example that is twice in the batch counts twice in the right order:

```rust
fn remember(m: f32[N], id: i32[B], x: f32[B]) -> f32[N] {
  var out = m;
  for i in 0..B {
    out = where(arange(N) == (id[i] as f32), 0.9 * out + 0.1 * x[i], out);
  }
  return out;
}
```

`update seen = remember(seen, batch.id, ce);` keeps the average of each one.

### Check and use it

- **Check it against the paper's code.** Write the starting weights and the batches of the paper's code to safetensors files and read them with
  `model Net from "start.safetensors";` and `columns("train.safetensors")`. Tensors have the names of the params, states and columns.
  With `B` rows in the file each step reads them all, so the order does not matter. With more rows each pass has a new order. Then compare the first losses. `--log run.jsonl` writes them in full.
- **Use the average.** `frugl export FILE.frugl --load run.ck --state teacher -o teacher.safetensors` writes it as a model.
- **Know the memory first.** `frugl plan` counts the copies and all blocks before the run. They share one memory.

[All lines of the `train` block](language.md#values-that-stay-from-step-to-step) are in the language reference.

## Losses to start from

| You want | Where |
|---|---|
| the reply that people prefer (DPO, SimPO, ORPO) | [Training on preferences](preferences.md) |
| a higher score in a test that you write | [Training with a reward](reward.md) |
| to learn from the scores of a larger model | [Your own columns](train-on-numbers.md#your-own-columns) |
| to guess a number, a class or a rating | [Your own columns](train-on-numbers.md#your-own-columns) |
| the functions that a loss can use | [Builtins](language.md#builtins) |
| to find the line that made the loss NaN | [When the loss turns NaN](stop-and-go-on.md#when-the-loss-turns-nan) |
