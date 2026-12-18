# Memory planning

frugl plans the memory of every buffer in a training step before the step
runs. This page explains how the planner packs buffers, how it fits a step
in a memory budget and what lower-precision storage does. The
[guide](guide.md#will-training-fit) shows `frugl fit`, which checks a model from
its config.json.

Sizes here are planned memory: the params, the optimizer state and the
temporary buffers of one training step. They do not count the rest of the
process, such as the training data or the program itself.

## Budgets

You can give a training step a memory budget. A train block sets it with a
line such as `budget 64 MiB;`, and `frugl plan`, `frugl build` and
`frugl train` take `--budget SIZE` to override it.

If the step does not fit, the compiler has three ways to make it smaller:

- It recomputes activations in the backward pass instead of keeping them
  from the forward pass. The step still gives the same losses and params,
  bit for bit, so this is always allowed. GPT-2 124M at batch 4x64 fits in
  1.59 GiB with 15% more FLOPs and at batch 16x256 it goes from 6.28 GiB
  to 2.48 GiB with 16% more.
- It stores the activations kept for the backward pass in bf16 (bfloat16,
  a 16-bit float with the range of f32) or f16. GPT-2 at batch 16x256 then
  fits in 2.40 GiB.
- It stores optimizer state in int8, with one scale for each block of 256
  values. GPT-2 at batch 4x64 then fits in 924 MiB, and at batch 16x256 in
  1.71 GiB with bf16 activations as well.

The last two change results a little. The compiler uses them only where
the train block has an `allow` line and only when no plan with as little
extra work fits. Before it recomputes more, it also tries to compute a
loss over many tokens [in chunks](#losses-in-chunks), which takes no more
FLOPs.

The compiler tries its plans in order of extra work and picks the first one
that fits. Lower precision can save work as well as memory: with bf16
allowed, GPT-2 at batch 16x256 fits a 4 GiB budget with 0.16% more work
instead of 7%. If no plan fits, the compiler rejects the program with an
itemised report of the smallest plan it found.

A smaller budget takes more computing:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/memory-budget-dark.svg">
  <img src="img/memory-budget-light.svg" width="830" alt="As the budget falls from 8.87 GiB to 3.08 GiB, the planned memory of a GPT-2 124M step follows it down and the extra FLOPs rise to 16.1%. Below 3.08 GiB the program is refused. Measured peaks: PyTorch eager 6.90 GiB, PyTorch with checkpointing 5.32 GiB, PyTorch tuned by hand 3.82 GiB, frugl 3.13 GiB.">
</picture>

*GPT-2 124M at batch 16x256. The plans are from `frugl plan` at each budget. The measured peaks are for the whole process on an Apple M4 CPU. In four runs with and without a budget frugl peaked at most 0.07 GiB above its plan. The chart is from before two changes: the gradient of the loss is now written over the logits and the steps of a gelu are no longer kept. The plan without a budget is now 6.28 GiB and the smallest one 2.48 GiB.*

## Packing buffers

`frugl-plan` runs each optimizer update as soon as its gradient is
complete, so gradients do not wait for the end of the backward pass. It
finds when each transient buffer is live in the kernel order and packs the
buffers into one arena (a single block of memory that holds every buffer)
with greedy-by-size best fit, so buffers that are never live at the same
time share memory. A kernel may write its output over an input that dies in
it, such as a gradient sum over one of its terms or a softmax over its
scores. The gradient of the cross entropy goes over the logits that way,
unless something reads the logits later, such as a second loss. A verifier
checks every layout for overlap, alignment and arena bounds. With the
portable GEMM (general matrix multiply), the planned build gives
bit-identical results to a build without reuse.

On a GPU, a kernel waits for the kernels before it that touch the same
bytes, even when it only reuses memory that one of them is done with.
So for a GPU, a buffer of at most 64 KiB keeps its memory for 8 more
kernels after its last use. That costs a few KiB and lets more of the
small kernels of a model that decodes one token at a time run side by
side.

On CUDA one GEMM can compute the gradients of several LoRA matrices. Their
updates then run after it.

## Recomputation

Which values the backward pass recomputes is a minimum cut between the
forward and the backward pass: the cheapest set of values to keep, by
bytes, from which the backward pass can recompute everything else with the
ops it may repeat. The budget search tries plans in order of extra work.
First it recomputes cheap ops in layer 0, then layers 0 and 1 and so on.
Cheap ops are elementwise arithmetic, reductions such as a layernorm's mean
and variance, masks and views: everything but matmuls, softmax and ops like
`exp` and `tanh`. Then it recomputes whole layers from their input, which
keeps only the residual stream at layer boundaries. Each plan is scheduled
and packed. The first one whose real planned size fits is used. A plan is
skipped when a lower bound on its size shows that it is over the budget
and bigger than a plan already made, so that it can neither fit nor be the
smallest. The bound adds up the values that must be alive at once between
two nodes, without scheduling the step. A short
chain of arithmetic ops is recomputed inside each kernel that reads it, so
it needs no memory of its own.

Some values are not kept even without a budget. The backward pass of a
SwiGLU layer reads the gate `z`, `t = tanh(z / 2)`, `s = t / 2 + 1 / 2` and
`z * s`. It keeps `z` and `t`, so a few ops inside the kernels that read
`s` and `z * s` give them back. The step then has no more kernels than
before. This applies to a value that takes at most 8 arithmetic ops on at
most two values that are kept anyway. The steps of a gelu are another case.

Tests check that the recomputed step gives
bit-identical losses and params on the tiny and Shakespeare models, in the
interpreter and in C with either GEMM.

## Losses in chunks

The logits of a step have one value per token of the batch and per word of
the vocabulary. For Qwen3-0.6B at batch 4x128 that is 512 x 151,936 f32
values or 297 MiB. The step needs them all only because it computes the
loss of every token before the first gradient. A chunk of tokens needs
nothing from the others. So the planner can compute the logits, the losses,
their gradient and the gradient of the last hidden state for 256 tokens,
then for the next 256. Only the logits of one chunk are then in memory,
which is 148 MiB here.

Each chunk reads the whole LM head twice, so small chunks take longer. From
about 200 tokens on, the computing takes a Tesla T4 longer than these reads
by the numbers of its data sheet. So a chunk has 256 tokens or the largest
multiple of 256 whose logits take at most 160 MiB, such as 768 for
SmolLM2. With CUDA every plan has chunks, since a frozen bf16, f16 or q4
head also needs a copy of the gradient of the logits in f16 there. On the
CPU and with Metal only a budget leads to them: the search tries each plan
whole first, then in chunks and only then one with more recomputation.

When no plan fits, the search starts again with chunks of a quarter of that
size, 64 tokens or 37 MiB of logits here. They give the smallest plans, but
the step takes longer, which the extra FLOPs in the report do not count.
The two matmuls of the head then move 5.45 GB per step of this example in
place of 1.71 GB with 256 tokens and 1.09 GB whole. None of this was timed
yet. `frugl plan` says what it picked: `logits computed in chunks: 64 of
512 rows at a time`.

A loss stays whole when something else reads its logits, when its head
trains or has a bias and when the batch is no larger than a chunk. A full
fine-tune trains its head, so this is mostly for LoRA. With the portable
GEMM the losses and params have the same bits as without chunks. A BLAS
library may round the last bits of a smaller product differently.

## Lower-precision activations

With `allow store bf16 for activations;` (or `f16`) in the train block, the
planner may store the forward values the backward pass reads in that format
instead of f32. Arithmetic stays f32: a store rounds to nearest, ties to
even, and a load widens exactly. The generated C converts with plain bit
operations. Each value is rounded once, right after the forward pass
computes it. Matmuls in the backward pass read an f32 copy that lives only
while they run. Other ops read the narrow copy directly. The budget
search counts one FLOP per element converted and merges these plans into
its list by extra work, with the f32 plan first on a tie, so a step that
fits without them keeps every value in f32. Params and gradients stay f32
and `allow` items for them are ignored with a note. Tests check that a
lowered step gives the same bits in the interpreter and in C with the
portable GEMM, and that the tiny model trained for 200 steps with bf16
activations ends within 1% of the f32 training and validation losses. With
the C backend and `--budget 900KiB`, the loss at step 200 is 2.4415 against
2.4419 in f32.

## int8 optimizer state

With `allow store int8 for optimizer;`, the planner may store each
optimizer state that starts at zero, such as AdamW's `m` and `v`, as one
signed byte per value. Each block of 256 values (or fewer, if 256 does not
divide the state) keeps its largest magnitude as an f32 scale. A value is
stored as the fourth root of its ratio to the scale, times 127 and rounded,
and read back as the code over 127 to the fourth power, times the scale.

A linear map would round small values to zero and that hurts Adam's second
moment `v` most: it is a mean of squared gradients, so its values in one
block can differ by many orders of magnitude, and Adam divides by its
square root. 8-bit Adam in bitsandbytes uses a nonlinear map for this
reason, with more codes near zero. The fourth root is a simple map of that
kind: it needs no table, only square roots and products, which give the
same bits in Rust and C. Its smallest code is 4*10^-9 of the scale, against
8*10^-3 for a linear map. A value within a factor of 10 of the scale is off
by at most 3%, and one at 10^-4 of it by at most 17%. A value that is not
zero never gets the code 0, so `sqrt(v)` stays above zero wherever `m` is
not zero.

The step reads the codes back and computes each new state value again for
each op that stores it, so no f32 copy of a whole state is kept. The budget
search counts these ops as extra work, so a step that fits without int8
keeps its state in f32. Checkpoints still hold the f32 values: storing them
again gives the same codes, so an int8 run resumes exactly, and old
checkpoints load either way. Tests check that an int8 step gives the same
bits in the interpreter and in C with the portable GEMM, and that the tiny
model trained for 200 steps ends within 1% of the f32 training and
validation losses.

## Examples with `frugl plan`

`frugl plan` builds a program's training step with its optimizer, plans its
memory and prints the arena sizes and the largest buffers live at the peak.
It fits the step in the program's `budget`, or in the one `--budget` gives.
When the step needs recomputation to fit, `plan` says what it recomputes
and what that costs:

```
./target/release/frugl plan examples/gpt2-124m/gpt2.frugl --budget 1.75GiB
persistent             1.39 GiB  (1493710848 bytes)  params 474.84 MiB, optimizer state 949.68 MiB
transient planned    363.77 MiB  (381439232 bytes)
total planned          1.75 GiB  (1875150080 bytes)
...
budget 1.75 GiB: fits, 3.72 MiB to spare
recomputed in the backward pass: cheap ops in layers 0-7
  573 values, 47.22 MFLOP more per step (+0.02%), 1.80 GiB planned without recomputation
```

If no plan fits, `plan` fails with the smallest plan it found, what that
plan recomputes and what is live at its peak. This search has to rule out
every plan. After 2 seconds, frugl says on stderr that it is still
searching.

```
./target/release/frugl plan examples/gpt2-124m/gpt2.frugl --budget 1.5GiB
error: examples/gpt2-124m/gpt2.frugl: training step does not fit: budget 1.50 GiB, smallest plan 1.59 GiB, over by 96.27 MiB
  recomputing cheap ops outside the layers, every op in layers 0-11
  persistent           1.39 GiB  params 474.84 MiB, optimizer state 949.68 MiB
  transient planned  207.75 MiB
  peak live          207.75 MiB  at k392 (matmul f32[50304,768], bwd/forward)
  live at the peak:
    147.38 MiB  n3674 f32[38633472]  bwd/forward  live k392..k1819
     49.12 MiB  n3659 f32[12877824]  bwd  live k387..k392
...
```

How to read the report:

- `persistent` is the params and the optimizer state, which stay for the
  whole run. It lists alignment padding too when a buffer's size is not a
  multiple of 64 bytes.
- `transient planned` is the arena for the step's temporary buffers, after
  buffers that are never live together share memory. Persistent plus
  transient planned is the size of the plan.
- `peak live` is the most temporary memory in use at one time, and the
  kernel where that happens. The arena cannot be smaller than this. It is
  a little larger when packing leaves gaps.
- `live at the peak` lists the largest buffers in use at that kernel. A
  line gives the size, the graph node the buffer holds (`n3674`), its type
  and number of elements, where it comes from in the program
  (`bwd/forward` is the backward pass of `forward` and `l0` is layer 0)
  and the first and last kernel that use it. The lines add up to the peak.
- Each `with` line says what an `allow` line the train block does not have
  would give. If none of them makes the step fit, the last line gives the
  smallest budget that fits the program as it is.

A plan that fits prints the same lines, plus `transient no reuse`, the
size of the temporary buffers if each had its own memory. Its first line
counts the updates of params and optimizer state. An update written in
place goes straight into its persistent buffer. The others go through a
temporary buffer, which the plan counts.

GPT-2 at batch 4x64 cannot go below 1.59 GiB this way. The peak is where
the LM head's GEMM computes its part of the gradient of the tied embedding
`wte`, 147 MiB, from the 49 MiB gradient of the logits. The 147 MiB buffer
stays live for the whole backward pass. At the end, the gradient of the
embedding's gather is added into the same buffer, so `wte` needs only one
gradient buffer. `examples/gpt2-124m/gpt2_16x256.frugl` is `gpt2.frugl`
with `const B = 16;` and `const T = 256;`. There activations dominate and
recomputation matters more:

| GPT-2 124M, batch 16x256 | planned | extra FLOPs | `--budget` |
|---|---|---|---|
| nothing for a budget | 6.28 GiB | 0 | `none` |
| cheap ops in every layer | 4.87 GiB | 0.04% | `4.9GiB` |
| also every op in every layer | 2.48 GiB | 16% | `2.5GiB` |
| also activations in bf16 | 2.40 GiB | 16% | `1.7GiB` (fails) |
| also optimizer state in int8 | 1.71 GiB | 17% | `1.7GiB` (fails) |

Each row is `frugl plan examples/gpt2-124m/gpt2_16x256.frugl --budget SIZE`.
The file has no `allow` line, so the last two rows come from the failure
report at `1.7GiB`. They need `allow store bf16 for activations;` and
`allow store int8 for optimizer;` in the train block. With int8 state and
f32 activations, the smallest plan is 1.79 GiB. With the bf16 line, the
planner can trade precision for work as well as for memory. At
`--budget 4GiB` it recomputes cheap ops in layers 0-8 and stores 113
values in bf16, 4.00 GiB with 0.16% more work. The f32 plan also recomputes
every op in layers 0-4, 3.87 GiB with 6.72% more. Here `gpt2_bf16.frugl`
is `gpt2_16x256.frugl` with the `allow` line for bf16 added:

```
./target/release/frugl plan gpt2_bf16.frugl --budget 4GiB
...
recomputed in the backward pass: cheap ops in layers 0-8
  637 values, 849.94 MFLOP more per step (+0.03%), 6.28 GiB planned without recomputation
stored in bf16 for the backward pass: 113 values in layers 0-11 and outside the layers
  1.23 GiB less than in f32, 3.99 GFLOP of conversions per step (+0.13%)
```

Without the `allow` line, the failure report ends with what bf16 and int8
would give. At `--budget 2.45GiB`:

```
  with `allow store bf16 for activations` it fits: 2.40 GiB, recomputing every op in layers 0-11 and outside the layers
  with `allow store int8 for optimizer` it fits: 2.38 GiB, recomputing cheap ops in layers 9-11 and outside the layers, every op in layers 0-8
```

At batch 4x64, bf16 barely lowers the floor. Its smallest plan stores 14
values in bf16 and is 4.88 MiB smaller, still 1.59 GiB. Going lower needs
the 950 MiB of optimizer state in lower precision. The failure report at
`--budget 1.5GiB` above ends with what int8 would give:

```
  with `allow store bf16 for activations` the smallest plan is 1.59 GiB, still over by 91.39 MiB
  with `allow store int8 for optimizer` it fits: 1.11 GiB, recomputing nothing
```

With `allow store int8 for optimizer;` the state takes 241 MiB instead of
950 MiB. The step needs no recomputation down to 1.11 GiB, at 8.85% more
work: at batch 4x64 the step does little work per param and the int8
update reads each state value several times. The smallest plan is 924 MiB,
which also recomputes every op in layers 0-11. A 1 GiB budget fits in
1018 MiB.

## Measured against PyTorch

These runs check the plans against real processes and against PyTorch. Each
trains GPT-2 124M with AdamW at batch 16x256 for 5 steps, in f32 on the CPU
of an Apple M4 with 16 GB, from random weights and without evaluation.
They are from before the gradient of the loss was written over the logits
and before the steps of a gelu were no longer kept. frugl now plans 6.28 GiB
without a budget and 2.48 GiB at the smallest.
PyTorch is 2.15 with the same model and AdamW settings. The first two runs
are in eager mode (`bench/torch_gpt.py --config gpt2-124m`). The checkpointed run wraps each
layer in `torch.utils.checkpoint`, which keeps only the layer's input for
the backward pass and runs the layer again there.

The tuned run (`bench/torch_budget.py`) is the lowest peak found by trying
PyTorch's settings by hand. It compiles the layer and the head with the loss
as separate graphs with torch.compile, at an activation memory budget of 0,
which recomputes as much as it can in each. It also updates each param as
soon as its gradient is complete, and reads the weights from a file straight
into the params.

Memory is that of the
whole process as `/usr/bin/time -l` reports it, so it includes the runtime
and, for frugl, the compiled step. Max RSS (resident set size) is the most
memory the process held in RAM. The peak memory footprint also counts
pages that macOS compressed.

| GPT-2 124M, batch 16x256 | planned | max RSS | peak footprint |
|---|---|---|---|
| PyTorch eager | | 6.90 GiB | 7.12 GiB |
| PyTorch, checkpointing each layer | | 5.32 GiB | 5.26 GiB |
| PyTorch, tuned by hand | | 3.82 GiB | 3.76 GiB |
| frugl, no budget | 8.87 GiB | 8.91 GiB | 8.92 GiB |
| frugl, `--budget 5.5GiB` | 5.49 GiB | 5.56 GiB | 5.55 GiB |
| frugl, `--budget 4GiB` | 3.88 GiB | 3.95 GiB | 3.94 GiB |
| frugl, `--budget 3.1GiB` | 3.08 GiB | 3.13 GiB | 3.14 GiB |

Each frugl process peaks at most 0.07 GiB above its plan. With
`--budget 5.5GiB` frugl recomputes cheap ops in every layer, for 0.05% more
FLOPs, and peaks below PyTorch eager. With `--budget 3.1GiB`, the smallest
budget that fits, it recomputes every op in every layer, for 16% more FLOPs.
Its max RSS is about 0.7 GiB below that of PyTorch tuned by hand and 2.19 GiB
below PyTorch with checkpointing. Part of these gaps does not depend on the
plan: PyTorch's process holds about 0.3 GiB besides the params before training
starts. Except in the tuned run, PyTorch also keeps every gradient, 0.46 GiB,
until `opt.step()`. frugl applies each update as soon as its gradient is
complete.

Without a budget frugl plans 8.87 GiB and peaks at 8.91 GiB, more than
PyTorch eager. The plan keeps every value the backward pass reads, such as
the 48 MiB attention matrix of each layer and the steps of each gelu.
PyTorch's fused attention and gelu kernels do not keep them.

Recomputation changes no result here either. Every frugl row in the table
gives the same loss at each step, 10.9791 at step 1 and 10.9743 at step 5.
The params and AdamW state saved after the `5.5GiB` and `4GiB` runs are
the same bytes. PyTorch gives 10.9781 and 10.9716, with and without
checkpointing. Started from PyTorch's initial weights, frugl gives 10.9781
and 10.9716 too, to the four decimals both print. That run reads the
weights from a file and, at `--budget 3.1GiB`, peaks at 3.14 GiB like the
run from random weights. The Mac ran on battery in Low Power Mode, so these
runs do not compare time.

The tuned PyTorch row comes from a later session with another file of random
tokens and Low Power Mode off. It had the same peaks in 3 runs. In that session
frugl at `--budget 3.1GiB` peaked at 3.14 GiB in 3 runs, since runs differ by
about 0.01 GiB. From the same initial weights, its loss is within 0.0001 of
PyTorch's at every step, 10.9867 at step 1 and 10.9802 at step 5. PyTorch was
faster there, with a median of 3.25 s a step against 3.61 s for frugl.

To rerun, put an llm.c token file in `TOKENS.bin`. The runs above used 2^20
random tokens below 50257 and the memory does not depend on the tokens.
Run one process at a time on an otherwise idle machine. When memory is
short, macOS compresses or swaps pages and the max RSS comes out too low.
`gpt2_rand.frugl` is `examples/gpt2-124m/gpt2_16x256.frugl` with
`model GPT2;`, `data train = tokens("TOKENS.bin", B, T);` and no `eval`
line. Run each command under `VECLIB_MAXIMUM_THREADS=4 /usr/bin/time -l`:

```
python bench/torch_gpt.py --config gpt2-124m --data TOKENS.bin --steps 5 --warmup 1 --threads 4
python bench/torch_gpt.py --config gpt2-124m --data TOKENS.bin --steps 5 --warmup 1 --threads 4 --checkpoint --init-out init.bin
python bench/torch_budget.py --data TOKENS.bin --init init.bin --region parts --budget 0 --per-layer --opt-in-backward
frugl train gpt2_rand.frugl --backend c --threads 4 --steps 5 --warmup 1 --budget 3.1GiB
```

The other frugl rows change `--budget` or leave it out.

For the same initial weights, use the `init.bin` that the second command
writes and train a copy of `gpt2_rand.frugl` with
`model GPT2 from "init.bin";`.

## Does int8 state train as well?

The table compares the tiny model and the 3.2M-param GPT, each trained with
the C backend from the same seed, once with f32 state and once within a
budget that needs int8 state. Neither budget changes anything else, since
recomputation gives the same bits. Losses are on the training batch. The
3.2M runs were 1,000 steps on 4 threads, with an evaluation every 100 steps
on 8 batches:

| | f32 state | int8 state |
|---|---|---|
| tiny GPT, step 200 | 2.4419, val 2.5016 | 2.4421, val 2.5014 |
| 3.2M GPT, step 200 | 1.5153, val 2.4271 | 1.4986, val 2.3780 |
| 3.2M GPT, step 1000 | 0.1533, val 4.7108 | 0.1420, val 4.6751 |

The 3.2M GPT learns the 3.6 KB of rhymes by heart after about 200 steps, so
its validation loss then rises in both runs. To rerun, use only
`allow store int8 for optimizer;` in `tiny.frugl`, or add it to
`bench/gpt_3m.frugl` with `eval every 100 on val batches 8;`, and train with
`--backend c --budget 700KiB` or `--budget 60MiB --steps 1000`, against a
run without a budget.

## What recomputation costs in time

`train` and `build` take `--budget` too and use the planned step, with the
recomputation the budget needs. `build` with `--no-reuse` gives every
buffer its own memory instead. What recomputation costs on the 3.2M-param
GPT (`bench/gpt_3m.frugl`), trained with the C backend on one core of a
fanless MacBook Air (M4, 16 GB). Max RSS (resident set size) is the most
memory the whole process held:

| `--budget` | planned | recomputed | extra FLOPs | ms/step | max RSS |
|---|---|---|---|---|---|
| none | 198.5 MiB | nothing | 0 | 56 | 231 MB |
| `110MiB` | 109.5 MiB | cheap ops in every layer | 0.23% | 57 | 135 MB |
| `68MiB` | 67.5 MiB | also every op in layers 0-2 | 17.5% | 76 | 92 MB |

These are medians of 5 runs of 200 steps after 10 warmup steps, with
`--threads 1` under `VECLIB_MAXIMUM_THREADS=1 /usr/bin/time -l`, from runs
that loaded the compiled step from the cache. Newer versions plan less:
142.5, 106.5 and 64.5 MiB for the three rows. Recomputing the cheap ops
made a step about 2% slower, more than the spread of the 5 runs. Extra FLOPs
are not the same as extra time: at `68MiB` 17.5% more FLOPs made a step 35%
slower. To rerun:
`frugl train bench/gpt_3m.frugl --backend c --warmup 10 --threads 1 --budget 68MiB`.

## Questions

**Why a language, when JAX also sees the whole step?** A language is not the
only way to plan memory. JAX can report what a compiled step needs. In a
frugl program you also write the budget and which values may be stored in fewer
bits. So the compiler can refuse a step and name the line that would make it
fit.

**Does PyTorch have a memory budget?** Yes. torch.compile has one for
activations (the intermediate values kept for computing gradients). It is a
fraction from 0 (recompute as much as it can) to 1 (the default).

PyTorch tuned by hand with it trains
[the GPT-2 above](#measured-against-pytorch) in 3.82 GiB against 3.13 GiB for
frugl. PyTorch is also faster there: 3.25 s a step against 3.61 s for
frugl at the 3.1 GiB budget. That setup compiles each layer on its own at 0 and
updates each param as soon as its gradient is ready. It was found by trying
settings and measuring each run.

frugl's budget is in bytes and also covers the params (the weights) and the
optimizer state. You get a plan or a refusal before the run.

## Prior art

nanoGPT and llm.c are hand-written trainers for one model. PyTorch, MLX and
tinygrad are frameworks that run on GPUs. Recomputing activations to save
memory is an old idea. PyTorch's activation checkpointing and
`jax.checkpoint` let you mark what to recompute. torch.compile's
AOTAutograd picks what to recompute with a min cut and has an activation
memory budget. XLA rematerializes values to meet a memory limit.
Checkmate finds the best plan under a budget with an integer program.

frugl's search is simpler. It tries a fixed list of plans in order of extra
FLOPs and takes the first that fits, so its plan is not an optimum. What it
adds is one budget for the params, the optimizer state and the packed
buffers together. It also gives a compile error with a report when the step
cannot fit.
