# Memory planning

frugl plans the memory of every buffer in a training step before the step
runs. This page explains how the planner packs buffers, how it fits a step
in a memory budget and what lower-precision storage does. The
[guide](check-the-memory.md#will-training-fit) shows `frugl fit`, which checks a model from
its config.json.

Sizes here are planned memory: the params, the optimizer state and the
temporary buffers of one training step. They do not count the rest of the
process, such as the training data or the program itself.

## Budgets

frugl refuses a training step that needs too much memory and names the
line that makes it fit:

<picture>
  <source media="(max-width: 600px)" srcset="../assets/frugl-demo-phone.svg">
  <img src="../assets/frugl-demo.svg" width="830" alt="A terminal: frugl new writes SmolLM2-135M-Instruct as a program and a small edit adds a trainable gain to each MLP neuron. frugl plan refuses the training step at 380 MiB, 9 MiB over, and names the allow line that makes it fit. With that line it plans 372 MiB instead of 891 MiB. After a short fine-tune on 207 pirate chats, the model answers 'How do I save money?' with 'Save a few pounds a week, matey, and you'll be rich in no time.'">
</picture>

*A recording with training and compiling sped up. The question was picked from 10. ([What it shows](quick-start.md#the-recording-in-the-readme).)*

You can give a training step a memory budget. A train block sets it with a
line such as `budget 64 MiB;`, and `frugl plan`, `frugl build` and
`frugl train` take `--budget SIZE` to override it.

If the step does not fit, the compiler has four ways to make it smaller:

- It computes the LM head and the loss for a few rows of tokens at a time,
  so the logits of the whole batch are never in memory. This takes no extra
  FLOPs and is always allowed. The smallest plan of GPT-2 124M at batch
  16x256 is 501 MiB smaller that way. [Logits in pieces](#logits-in-pieces)
  says more.
- It recomputes activations in the backward pass instead of keeping them
  from the forward pass. This is always allowed. On the CPU the step still
  gives the same losses and params, bit for bit, and on an NVIDIA GPU some
  LoRA losses can differ slightly. GPT-2 at batch 4x64 then fits in
  1.57 GiB with 15% more FLOPs and at batch 16x256 in 1.99 GiB with 15%
  more.
- It stores the activations kept for the backward pass in bf16 (bfloat16,
  a 16-bit float with the range of f32) or f16. GPT-2 at batch 16x256 then
  fits in 1.90 GiB.
- It stores optimizer state in int8, with one scale for each block of 256
  values. GPT-2 at batch 4x64 then fits in 900 MiB, and at batch 16x256 in
  1.21 GiB with bf16 activations as well.

The last two change results a little. The compiler uses them only where
the train block has an `allow` line and only when no plan with as little
extra work fits.

The compiler tries its plans in order of extra work and picks the first one
that fits. Lower precision can save work as well as memory: with bf16
allowed, GPT-2 at batch 16x256 fits a 4 GiB budget with 0.16% more work
instead of 7%. If no plan fits, the compiler rejects the program with an
itemised report of the smallest plan it found.

A smaller budget takes more computing:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/memory-budget-dark.svg">
  <img src="img/memory-budget-light.svg" width="830" alt="As the budget falls from 8.87 GiB to 3.08 GiB, the planned memory of a GPT-2 124M step follows it down and the extra FLOPs rise to 16.1%. Below 3.08 GiB the program is refused. With a budget of 3.1 GiB the measured peak is 3.13 GiB.">
</picture>

*GPT-2 124M at batch 16x256. The plans are from `frugl plan` at each budget. The measured peak is for the whole process on an Apple M4 CPU. In four runs with and without a budget frugl peaked at most 0.07 GiB above its plan. The chart is from before three changes: the gradient of the loss is now written over the logits, the steps of a gelu are no longer kept and a budget can cut the logits into pieces. The plan without a budget is now 6.28 GiB and the smallest one 1.99 GiB.*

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

## Logits in pieces

The logits of a language model hold batch x tokens x vocabulary numbers.
With Qwen3's 151,936 tokens and a batch of 4x512 that is 1.16 GiB, often the
largest buffer of the step. If the step does not fit, the planner cuts the
rows of tokens into up to 16 pieces of 128 rows or more. For each piece the
step computes the logits, the losses and the gradients that come from them,
then goes on to the next piece in the same memory. What stays is the loss of each token, the gradient
of the hidden states and the gradient of the head, if it trains.

You do not have to write anything for it. It works for tied heads, heads of
their own, heads with LoRA and frozen heads in any type, with `batch.mask`,
with `accumulate` and with more than one use of the losses. The planner cuts
logits of 16 MiB and more that only the losses read.

The gradient of the head is a sum over all tokens. Each piece goes on with
the sums of the piece before (`matmul_add`), in the order in which one GEMM
adds them. So with the portable GEMM the losses and the params have the same
bits as with whole logits. A library such as OpenBLAS picks its order by the
size of the matrices, so there the last digits can differ.

An evaluation during training runs in the memory of the step and computes
its logits in pieces as well if they do not fit there whole.

`frugl plan` and `frugl train` count the whole run: the step, evaluation, the
text at the end and the replies of GRPO. If one of them takes more than the
step, `plan` prints what the run takes in all. A run keeps to its budget: it
draws fewer replies at once, which takes longer, and leaves out the
text at the end unless `--sample` asks for it. `frugl sample` writes text with
the saved model.

## Recomputation

Which values the backward pass recomputes is a minimum cut between the
forward and the backward pass: the cheapest set of values to keep, by
bytes, from which the backward pass can recompute everything else with the
ops it may repeat. The budget search tries plans in order of extra work.
First it recomputes cheap ops in layer 0, then layers 0 and 1 and so on.
Cheap ops are elementwise arithmetic, reductions such as a layernorm's mean
and variance, masks and views: everything but matmuls, softmax and ops like
`exp` and `tanh`. Then it weighs each byte kept against the work of
computing it again: a quarter of the layers at a time, it also recomputes
the ops that cost up to 16 FLOPs for each byte they free, then up to 256.
An f32 product of a matmul costs half its inner axis in FLOPs for each of
its bytes. So at 256 a layer recomputes the scores of heads of 64 values
and keeps the outputs of its large linear layers. On an NVIDIA GPU it then recomputes the scores of attention
of a quarter of the layers, then of half of them and so on, if those of a layer
take more than 16 MiB. A softmax over `T` tokens has `T * T` values for each
head, so over long texts the scores take most of the memory and little of the
work. The kernels of attention also run for some of the heads at a time there
if the heads divide into such parts, nothing is dropped from the scores and the
step takes no more memory so. It then holds only a part of the recomputed
scores of a layer. Then the planner recomputes whole layers from their input,
which keeps only the residual stream at layer boundaries. On an NVIDIA GPU such
a layer can compute large scores twice: once for its output and once for its own
backward pass. If the heads divide into parts, both run in parts, so the layer
never holds all of its scores or of their gradient. `frugl plan` says `attention scores twice in layers 0-34`
where it does that.

If a step is still over the budget, the planner recomputes a short stretch
at a time: one sublayer, such as an attention or an MLP, in place of a whole
layer. It keeps the few values that are alive between two stretches and finds
the places to cut where they take the fewest bytes. So the backward pass holds
the values of one sublayer at once, however many a layer has. This also works
for a model without a loop over its layers. A LoRA step of
[Dory 2.0](run-gemma-llama-and-more.md#dory-20) (created 2026-12-20), whose layers have up to 24
sublayers each, so plans 8,192 tokens in 13.83 GiB on the GPU with q4 weights,
while 1.12 GiB of them [wait in host memory](#frozen-weights-in-host-memory).
`frugl plan` says `every op a short stretch at a time in layers 0-3` where it
does that.

If the logits are large, it tries all of this with the logits in
[pieces](#logits-in-pieces) too.
The planner counts the pieces as extra work when it orders its plans: half the
work of the head with pieces of 128 rows and less with larger ones. Each plan
is scheduled and packed. The first one whose real planned size fits is used. A
plan is skipped when a lower bound on its size shows that it is over the budget
and bigger than a plan already made, so that it can neither fit nor be the
smallest. The bound adds up the values that must be alive at once between two
nodes, without scheduling the step. A short chain of arithmetic ops is
recomputed inside each kernel that reads it, so it needs no memory of its own.

Some values are not kept even without a budget. The backward pass of a
SwiGLU layer reads the gate `z`, `t = tanh(z / 2)`, `s = t / 2 + 1 / 2` and
`z * s`. It keeps `z` and `t`, so a few ops inside the kernels that read
`s` and `z * s` give them back. The step then has no more kernels than
before. This applies to a value that takes at most 8 arithmetic ops on at
most two values that are kept anyway. The steps of a gelu are another case.

Tests check that the recomputed step gives
bit-identical losses and params on the tiny and Shakespeare models, in the
interpreter and in C with either GEMM.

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
the C backend and `--budget 900KiB`, the loss at step 200 is 2.4400 against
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

## Frozen weights in host memory

A rank-16 LoRA of Qwen3-8B at batch 4x512 plans 6.22 GiB with q4 weights and
`--budget 6.5GiB`:

```
frugl new Qwen/Qwen3-8B --lora 16 --weights q4 --batch 4 --context 512 -o lora.frugl
frugl plan lora.frugl --backend cuda --budget 6.5GiB
...
frozen weights in host memory: 667.69 MiB of wte, lm_head
  338.34 MiB copied to the GPU per step. At 12 GB/s that takes 30 ms and the GPU waits for 0.4 ms of it
on a CUDA GPU 6.72 GiB in all, with 56.00 MiB for matmuls outside the arena and 512.00 MiB for CUDA itself
```

On an NVIDIA GPU, the frozen weights of a LoRA can wait in the memory of the
computer. A step copies one layer of a weight at a time to the GPU and
reuses that memory for the next layer. Nothing is copied back, since a frozen
weight never changes. The computer holds the weights in its own memory
anyway, from the time it reads their file.

frugl knows the order of all reads before the run. So each copy starts
while the GPU still computes with earlier weights, as soon as the budget has
memory for it. Of the token embedding only the rows of the tokens in the
batch are copied. `frugl plan` estimates how long the GPU waits for the
copies, for the speed of a Tesla T4 and 12 GB/s to the GPU.

The planner does this by itself when no plan with all weights on the GPU
fits the budget. It starts with all of them in host memory and brings back
each one that the budget has room for. The last to come back are those that
free the most for each byte copied. What stays free goes to less
recomputation. With `--batch 1` the same LoRA plans 5.49 GiB in all with
`--budget 5GiB`.

Weights stored in f16, bf16, q8 or q4 can wait. Tests check that the step
gives the bits of the same step with all weights on the GPU, for the
losses, the trained params and the optimizer state.

## Experts in host memory

Qwen4-35B-A3B, created on 3 December 2026, plans 13.00 GiB on a GPU
where all of its weights in q4 take 18.37 GiB:

```
frugl serve Qwen/Qwen4-35B-A3B --backend cuda --weights q4 --budget 13GiB
```

A model with a mixture of experts reads few of its weights for a token: 8 of
the 256 experts of each layer. When not all of them fit on an NVIDIA GPU,
`frugl serve` keeps the experts in the computer's memory and as many on the
GPU as the budget has room for. Before a layer runs, the host looks at which
experts it picks and copies those that the GPU does not hold over the ones
that were used longest ago. A long prompt picks more experts than fit. Then
the GPU keeps those of the layers that run next, so each part of the prompt
copies only the ones that did not fit. All layers share this memory, so a layer
that needs more experts gets more. A model that you taught runs the same way from
the same files.

Texts pick the same experts again and again. Of 573,440 picks of this model in
seven texts, 98.1% were among the 6,346 experts used last, which are 62% of
all ([count](../bench/expert-cache/MARKS.md)).

Tests check that a small model of this kind with a LoRA gives the same bits
with 8 of its 32 experts on the GPU as with all of them.

## Optimizer states in host memory

frugl plans a step that trains all 4.1 billion weights of
NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16 (2026-12-20) with AdamW and its sums in 8
bits in 14.47 GiB. On a Tesla T4 it took 14.1 GiB
and a step 12.9 seconds, 2.09 times a LoRA step.
[Download it and set 2 loops](run-gemma-llama-and-more.md#dory-20) first:

```
frugl new dory/config.json --chat --weights bf16 --batch 1 --context 1024 -o full.frugl
frugl plan full.frugl --backend cuda --budget 14GiB
...
optimizer states and gradients in host memory: 19.98 GiB beside 0 B of frozen weights
  19.99 GiB copied to the GPU and 19.98 GiB back per step. At 12 GB/s that takes 1789 ms and the GPU waits for 566.1 ms of it
on a CUDA GPU 14.47 GiB in all, with 40.00 MiB for matmuls outside the arena and 512.00 MiB for CUDA itself
```

Each param is updated as soon as its last gradient is there. The optimizer
states of that param are on the GPU only then: one copy brings them and one
takes the new values back, both while the GPU computes something else. They
wait in the types that the step stores them in, so int8 states also move
faster. A gradient that is needed again much later waits there too. That is
the gradient of a layer that runs in a loop, which adds up over the loops. With
`clip_grad_norm` it is every gradient, since the norm needs all of them before
the first update. The step clips by the exact norm.

The planner does this by itself when no other plan fits the budget, for any
optimizer and also for a LoRA. It brings back the states that the budget has
room for. The sums of `accumulate` stay on the GPU. Tests check that the losses,
the params and the states have the bits of the same step with all of them on
the GPU, also after a stop and a restart.

`store bf16 for params;` in the train block halves the memory of the params. A
state for each param keeps what bf16 rounds off, and the next update starts from
the sum of both. So updates of two millionths of a param still add up, or of
6e-8 for a param below 0.03.

## Texts of 80 pages

Plan a LoRA step of Qwen3.5-4B on 32,768 tokens within 13 GiB of a 16 GB GPU,
where it needed more than 70 GiB. This needs frugl 0.5.17 or newer:

```
frugl new Qwen/Qwen3.5-4B --lora 16 --weights q4 --batch 1 --context 32768 -o long.frugl
frugl plan long.frugl --backend cuda --budget 13GiB
```

frugl does this when no other plan fits. `rows.rs` computes attention for 64 or
more rows of queries at a time, forward and backward, and skips the keys that a
causal mask hides. The gradients of the keys and values go on with the sums of
the piece before (`matmul_add`), in the order of one GEMM. The forward values
that the backward pass reads much later wait in the computer's memory, up to 1.5
times the budget, and come back just before they are read. The planner recomputes
a quarter more of the layers at a time until the step fits.

## Examples with `frugl plan`

`frugl plan` builds a program's training step with its optimizer, plans its
memory and prints the arena sizes and the largest buffers live at the peak.
It fits the step in the program's `budget`, or in the one `--budget` gives.
When the step needs recomputation to fit, `plan` says what it recomputes
and what that costs:

```
frugl plan examples/gpt2-124m/gpt2.frugl --budget 1.75GiB
persistent             1.39 GiB  (1493710848 bytes)  params 474.84 MiB, optimizer state 949.68 MiB
transient planned    363.77 MiB  (381439232 bytes)
total planned          1.75 GiB  (1875150080 bytes)
...
budget 1.75 GiB: fits, 3.72 MiB to spare
recomputed in the backward pass: cheap ops in layers 0-7
  552 values, 47.22 MFLOP more per step (+0.02%), 1.80 GiB planned without recomputation
```

If no plan fits, `plan` fails with the smallest plan it found, what that
plan recomputes and what is live at its peak. This search has to rule out
every plan. After 2 seconds, frugl says on stderr that it is still
searching.

```
frugl plan examples/gpt2-124m/gpt2.frugl --budget 1.5GiB
error: examples/gpt2-124m/gpt2.frugl: training step does not fit: budget 1.50 GiB, smallest plan 1.57 GiB, over by 72.08 MiB
  recomputing cheap ops outside the layers, every op in layers 0-11
  computing the head and the loss in 2 pieces, with 24.56 MiB of logits at a time in place of 49.12 MiB
  persistent           1.39 GiB  params 474.84 MiB, optimizer state 949.68 MiB
  transient planned  183.57 MiB
  peak live          183.57 MiB  at k389 (matmul f32[50304,768], bwd/forward)
  live at the peak:
    147.38 MiB  n3672 f32[38633472]  bwd/forward  live k389..k1789
     24.56 MiB  n3667 f32[6438912]  bwd  live k387..k389
    768.00 KiB  n2237 f32[196608]  fwd/forward  live k3..k1772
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
  line gives the size, the graph node the buffer holds (`n3672`), its type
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

GPT-2 at batch 4x64 cannot go below 1.57 GiB this way. The peak is where
the LM head's GEMM adds the part of one piece to the gradient of the tied
embedding `wte`, 147 MiB, from the 25 MiB gradient of its logits. The
147 MiB buffer stays live for the whole backward pass. At the end, the
gradient of the embedding's gather is added into the same buffer, so `wte` needs only one
gradient buffer. `examples/gpt2-124m/gpt2_16x256.frugl` is `gpt2.frugl`
with `const B = 16;` and `const T = 256;`. There activations dominate and
recomputation matters more:

| GPT-2 124M, batch 16x256 | planned | extra FLOPs | `--budget` |
|---|---|---|---|
| nothing for a budget | 6.28 GiB | 0 | `none` |
| cheap ops in every layer | 4.87 GiB | 0.04% | `4.9GiB` |
| also every op in every layer | 2.48 GiB | 16% | `2.5GiB` |
| also the logits in pieces | 1.99 GiB | 15% | `2GiB` |
| also activations in bf16 | 1.90 GiB | 15% | `1.2GiB` (fails) |
| also optimizer state in int8 | 1.21 GiB | 15% | `1.2GiB` (fails) |

Each row is `frugl plan examples/gpt2-124m/gpt2_16x256.frugl --budget SIZE`.
The file has no `allow` line, so the last two rows come from the failure
report at `1.2GiB`. They need `allow store bf16 for activations;` and
`allow store int8 for optimizer;` in the train block. With int8 state and
f32 activations, the smallest plan is 1.30 GiB. With the bf16 line, the
planner can trade precision for work as well as for memory. At
`--budget 4GiB` it recomputes cheap ops in layers 0-8 and stores 113
values in bf16, 4.00 GiB with 0.16% more work. The f32 plan also recomputes
the matmuls that cost up to 256 FLOPs for each byte they free in layers
0-7, 3.84 GiB with 0.90% more. Here `gpt2_bf16.frugl`
is `gpt2_16x256.frugl` with the `allow` line for bf16 added:

```
frugl plan gpt2_bf16.frugl --budget 4GiB
...
recomputed in the backward pass: cheap ops in layers 0-8
  621 values, 849.94 MFLOP more per step (+0.03%), 6.28 GiB planned without recomputation
stored in bf16 for the backward pass: 113 values in layers 0-11 and outside the layers
  1.23 GiB less than in f32, 3.99 GFLOP of conversions per step (+0.13%)
```

Without the `allow` line, the failure report ends with what bf16 and int8
would give. At `--budget 1.95GiB`:

```
  with `allow store bf16 for activations` it fits: 1.92 GiB, recomputing cheap ops in layers 10-11 and outside the layers, every op in layers 0-9
  with `allow store int8 for optimizer` it fits: 1.79 GiB, recomputing cheap ops outside the layers, every op in layers 0-11
```

At batch 4x64, bf16 barely lowers the floor. Its smallest plan is
4.50 MiB smaller. Going lower needs the 950 MiB of optimizer state in lower
precision. The failure report at
`--budget 1.5GiB` above ends with what int8 would give:

```
  with `allow store bf16 for activations` the smallest plan is 1.57 GiB, still over by 67.58 MiB
  with `allow store int8 for optimizer` it fits: 1.11 GiB, recomputing nothing
```

With `allow store int8 for optimizer;` the state takes 241 MiB instead of
950 MiB. The step needs no recomputation down to 1.11 GiB, at 8.85% more
work: at batch 4x64 the step does little work per param and the int8
update reads each state value several times. The smallest plan is 900 MiB,
which also recomputes every op in layers 0-11. A 1 GiB budget fits in
1018 MiB.

## Measured against PyTorch

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/pytorch-memory-dark.svg">
  <img src="../assets/pytorch-memory-light.svg" width="830" alt="Peak memory to train GPT-2 124M: frugl 3.13 GiB, PyTorch tuned by hand 3.82 GiB.">
</picture>

These runs check the plans against real processes and against PyTorch tuned by
hand. Each trains GPT-2 124M with AdamW at batch 16x256 for 5 steps, in f32 on
the CPU of an Apple M4 with 16 GB, from random weights and without evaluation.
They are from before the gradient of the loss was written over the logits,
before the steps of a gelu were no longer kept and before a budget could cut
the logits into pieces. frugl now plans 6.28 GiB without a budget and
1.99 GiB at the smallest.

Memory is that of the
whole process as `/usr/bin/time -l` reports it, so it includes the runtime
and, for frugl, the compiled step. Max RSS (resident set size) is the most
memory the process held in RAM. The peak memory footprint also counts
pages that macOS compressed.

PyTorch is 2.15 with the same model and AdamW settings. The run
(`bench/torch_budget.py`) is the lowest peak found by trying its settings by
hand. It compiles the layer and the head with the loss as separate graphs with
torch.compile at an activation memory budget of 0, which recomputes as much as
it can in each. It also updates each param as soon as its gradient is complete
and reads the weights from a file straight into the params.

| GPT-2 124M, batch 16x256 | planned | max RSS | peak footprint |
|---|---|---|---|
| frugl, no budget | 8.87 GiB | 8.91 GiB | 8.92 GiB |
| frugl, `--budget 5.5GiB` | 5.49 GiB | 5.56 GiB | 5.55 GiB |
| frugl, `--budget 4GiB` | 3.88 GiB | 3.95 GiB | 3.94 GiB |
| frugl, `--budget 3.1GiB` | 3.08 GiB | 3.13 GiB | 3.14 GiB |
| PyTorch, tuned by hand | | 3.82 GiB | 3.76 GiB |

Each frugl process peaks at most 0.07 GiB above its plan. With
`--budget 5.5GiB` frugl recomputes cheap ops in every layer, for 0.05% more
FLOPs. With `--budget 3.1GiB`, the smallest budget that fit then, it
recomputes every op in every layer, for 16% more FLOPs.
That is about 0.7 GiB below PyTorch tuned by hand. About 0.3 GiB of it is what
PyTorch's process holds besides the params before training starts.

The PyTorch row comes from a later session with another file of random tokens
and Low Power Mode off. It had the same peaks in 3 runs. frugl peaked at 3.14
GiB in 3 runs there, since runs differ by about 0.01 GiB. From the same initial
weights its loss is within 0.0001 of PyTorch's at every step. A step took
frugl 3.61 s at this budget and PyTorch 3.25 s.

Without a budget the plan kept every value the backward pass reads, such as
the 48 MiB attention matrix of each layer and the steps of each gelu.

Recomputation changes no result here either. Every frugl row in the table
gives the same loss at each step, 10.9791 at step 1 and 10.9743 at step 5.
The params and AdamW state saved after the `5.5GiB` and `4GiB` runs are
the same bytes. PyTorch gives 10.9781 and 10.9716, with and without
checkpointing. Started from PyTorch's initial weights, frugl gives 10.9781
and 10.9716 too, to the four decimals both print. That run reads the
weights from a file and, at `--budget 3.1GiB`, peaks at 3.14 GiB like the
run from random weights. The Mac ran on battery in Low Power Mode, so these
runs do not compare time.

To rerun, put an llm.c token file in `TOKENS.bin`. The runs above used 2^20
random tokens below 50257 and the memory does not depend on the tokens.
Run one process at a time on an otherwise idle machine. When memory is
short, macOS compresses or swaps pages and the max RSS comes out too low.
`gpt2_rand.frugl` is `examples/gpt2-124m/gpt2_16x256.frugl` with
`model GPT2;`, `data train = tokens("TOKENS.bin", B, T);` and no `eval`
line. Run each command under `VECLIB_MAXIMUM_THREADS=4 /usr/bin/time -l`:

```
frugl train gpt2_rand.frugl --backend c --threads 4 --steps 5 --warmup 1 --budget 3.1GiB
```

The other frugl rows change `--budget` or leave it out.

For the same initial weights as PyTorch, write `init.bin` with the command below
and train a copy of `gpt2_rand.frugl` with `model GPT2 from "init.bin";`:

```
python bench/torch_gpt.py --config gpt2-124m --data TOKENS.bin --steps 5 --warmup 1 --threads 4 --checkpoint --init-out init.bin
```

The PyTorch row reads the same `init.bin`:

```
python bench/torch_budget.py --data TOKENS.bin --init init.bin --region parts --budget 0 --per-layer --opt-in-backward
```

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
142.5, 106.5 and 64.5 MiB for the three rows, with 0.15% and 17.4% more FLOPs
for the two budgets. Recomputing the cheap ops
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
