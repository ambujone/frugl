# How frugl plans the memory to train an LLM

<a id="how-the-planner-works"></a>
**GPT-2 at batch 16x256 goes from 6.28 GiB down to 1.21 GiB.** The planner packs the buffers, cuts large ones into pieces,
computes some values twice and stores others in fewer bits. You need nothing here to use it: a budget is enough. For fewer bits
you also add an `allow` line. See what it does to a program in the folder that
[holds `examples`](install.md#get-the-examples):

```
frugl plan examples/gpt2-124m/gpt2.frugl --budget 1.75GiB
```

[Plan the memory before you train](memory-planning.md) shows how to read that and how to set a budget.

## Packing buffers

`frugl-plan` runs each optimizer update as soon as its gradient is complete, so gradients do not wait for the end of the
backward pass. It finds when each transient buffer is live in the kernel order. Then it packs the buffers into one arena (a
single block of memory that holds every buffer) with greedy-by-size best fit. So buffers that are never live at the same time
share memory.

- **Writing over an input.** A kernel may write its output over an input that dies in it, such as a gradient sum over one of its
  terms or a softmax over its scores. The gradient of the cross entropy goes over the logits that way, unless something reads the
  logits later, such as a second loss.
- **The check.** A verifier checks every layout for overlap, alignment and arena bounds. With the portable GEMM (general matrix
  multiply) the planned build gives bit-identical results to a build without reuse.
- **On a GPU** a kernel waits for the kernels before it that touch the same bytes, even when it only reuses memory that one of
  them is done with. So a buffer of at most 64 KiB keeps its memory there for 8 more kernels after its last use. That costs a few
  KiB and lets more of the small kernels of a model that decodes one token at a time run side by side.
- **On CUDA** one GEMM can compute the gradients of several LoRA matrices. Their updates then run after it.

## Logits in pieces

The logits of a language model hold batch x tokens x vocabulary numbers. With Qwen3's 151,936 tokens and a batch of 4x512 that is
1.16 GiB, often the largest buffer of the step.

If the step does not fit, the planner cuts the rows of tokens into up to 16 pieces of 128 rows or more. For each piece the step
computes the logits, the losses and the gradients that come from them. Then it goes on to the next piece in the same memory. What
stays is the loss of each token, the gradient of the hidden states and the gradient of the head, if it trains. So the logits of
the whole batch are never in memory. This takes no extra FLOPs and is always allowed.

You do not have to write anything for it. It works for tied heads, heads of their own, heads with LoRA and frozen heads in any
type, with `batch.mask`, with `accumulate` and with more than one use of the losses. The planner cuts logits of 16 MiB and more
that only the losses read.

**The same bits.** The gradient of the head is a sum over all tokens. Each piece goes on with the sums of the piece before
(`matmul_add`), in the order in which one GEMM adds them. So with the portable GEMM the losses and the params have the same bits as
with whole logits. A library such as OpenBLAS picks its order by the size of the matrices, so there the last digits can differ.

**The whole run.** An evaluation during training runs in the memory of the step and computes its logits in pieces as well if they
do not fit there whole. `frugl plan` and `frugl train` count the whole run: the step, evaluation, the text at the end and the
replies of GRPO. If one of them takes more than the step, `plan` prints what the run takes in all. A run keeps to its budget: it
draws fewer replies at once, which takes longer, and leaves out the text at the end unless `--sample` asks for it. `frugl sample`
writes text with the saved model.

<a id="recomputation"></a>
## Recomputation, also called activation checkpointing

frugl saves memory when it computes values of the forward pass again in the backward pass. Which values it recomputes is a minimum cut between the forward and the backward pass. That is the cheapest set of
values to keep, by bytes, from which the backward pass can recompute everything else with the ops it may repeat. The search tries
plans in order of extra work. Tests check that the recomputed step gives bit-identical losses and params on the tiny and
Shakespeare models, in the interpreter and in C with either GEMM.

It goes further step by step until the plan fits:

1. **Cheap ops**, in layer 0, then in layers 0 and 1 and so on. These are elementwise arithmetic, reductions such as a layernorm's
   mean and variance, masks and views: everything but matmuls, softmax and ops like `exp` and `tanh`.
2. **Ops that free much for their work.** The planner weighs each byte kept against the work of computing it again. A quarter of
   the layers at a time, it also recomputes the ops that cost up to 16 FLOPs for each byte they free, then up to 256. An f32
   product of a matmul costs half its inner axis in FLOPs for each of its bytes. So at 256 a layer recomputes the scores of heads
   of 64 values and keeps the outputs of its large linear layers.
3. **The scores of attention**, on an NVIDIA GPU, if those of a layer take more than 16 MiB. It takes a quarter of the layers, then
   half of them and so on.
4. **Whole layers** from their input. That keeps only the residual stream at layer boundaries.
5. **A short stretch at a time**: one sublayer, such as an attention or an MLP, in place of a whole layer.

**The scores of attention.** A softmax over `T` tokens has `T * T` values for each head. So over long texts the scores take most of
the memory and little of the work. The kernels of attention also run for some of the heads at a time on an NVIDIA GPU. That needs
heads that divide into such parts, no dropout on the scores and a step that takes no more memory so. It then holds only a part of
the recomputed scores of a layer.

**Scores twice.** On an NVIDIA GPU a layer that is recomputed whole can compute large scores twice: once for its output and once
for its own backward pass. If the heads divide into parts, both run in parts, so the layer never holds all of its scores or of
their gradient. `frugl plan` says `attention scores twice in layers 0-34` where it does that.

**Short stretches.** The planner keeps the few values that are alive between two stretches and finds the places to cut where they
take the fewest bytes. So the backward pass holds the values of one sublayer at once, however many a layer has. This also works for
a model without a loop over its layers. A LoRA step of [Dory 2.0](run-gemma-llama-and-more.md#dory-20) (created 2026-12-20), whose
layers have up to 24 sublayers each, so plans 8,192 tokens in 12.94 GiB on the GPU with q4 weights. `frugl plan` says `every op a
short stretch at a time in layers 0-3` where it does that.

**With the logits in pieces.** If the logits are large, it tries all of this with the logits in [pieces](#logits-in-pieces) too. The
planner counts the pieces as extra work when it orders its plans: half the work of the head with pieces of 128 rows and less with
larger ones.

**Which plans it makes.** Each plan is scheduled and packed. The first one whose real planned size fits is used. A plan is skipped
when a lower bound on its size shows that it is over the budget and bigger than a plan already made, so that it can neither fit nor
be the smallest. The bound adds up the values that must be alive at once between two nodes, without scheduling the step. A short
chain of arithmetic ops is recomputed inside each kernel that reads it, so it needs no memory of its own.

**Without a budget** some values are not kept either. The backward pass of a SwiGLU layer reads the gate `z`, `t = tanh(z / 2)`, `s =
t / 2 + 1 / 2` and `z * s`. It keeps `z` and `t`, so a few ops inside the kernels that read `s` and `z * s` give them back. The step
then has no more kernels than before. This applies to a value that takes at most 8 arithmetic ops on at most two values that are
kept anyway. The steps of a gelu are another case.

## Lower-precision activations

With `allow store bf16 for activations;` (or `f16`) in the train block, the planner may store the forward values that the backward
pass reads in that format instead of f32. bf16 (bfloat16) is a 16-bit float with the range of f32.

- **Arithmetic stays f32.** A store rounds to nearest, ties to even, and a load widens exactly. The generated C converts with plain
  bit operations. Each value is rounded once, right after the forward pass computes it.
- **Reading.** Matmuls in the backward pass read an f32 copy that lives only while they run. Other ops read the narrow copy directly.
- **The search** counts one FLOP per element converted and merges these plans into its list by extra work, with the f32 plan first on
  a tie. So a step that fits without them keeps every value in f32.
- **Params and gradients** stay f32 and `allow` items for them are ignored with a note.

Tests check that a lowered step gives the same bits in the interpreter and in C with the portable GEMM. They also check that the tiny
model trained for 200 steps with bf16 activations ends within 1% of the f32 training and validation losses. With the C backend and
`--budget 700KiB`, the loss at step 200 is 2.4416 against 2.4419 in f32.

## int8 optimizer state

With `allow store int8 for optimizer;` the planner may store each optimizer state that starts at zero, such as AdamW's `m` and `v`,
as one signed byte per value. Each block of 256 values (or fewer, if 256 does not divide the state) keeps its largest magnitude as an
f32 scale. A value is stored as the fourth root of its ratio to the scale, times 127 and rounded. It is read back as the code over 127
to the fourth power, times the scale.

**Why the fourth root.** A linear map would round small values to zero and that hurts Adam's second moment `v` most. It is a mean of
squared gradients, so its values in one block can differ by many orders of magnitude, and Adam divides by its square root. 8-bit Adam
in bitsandbytes uses a nonlinear map for this reason, with more codes near zero. The fourth root is a simple map of that kind. It
needs no table, only square roots and products, which give the same bits in Rust and C.

**How exact it is.** Its smallest code is 4*10^-9 of the scale, against 8*10^-3 for a linear map. A value within a factor of 10 of the
scale is off by at most 3%, and one at 10^-4 of it by at most 17%. A value that is not zero never gets the code 0, so `sqrt(v)` stays
above zero wherever `m` is not zero.

**The extra work.** The step reads the codes back and computes each new state value again for each op that stores it, so no f32 copy of
a whole state is kept. The search counts these ops as extra work, so a step that fits without int8 keeps its state in f32.

**Checkpoints** still hold the f32 values. Storing them again gives the same codes, so an int8 run resumes exactly, and old checkpoints
load either way.

Tests check that an int8 step gives the same bits in the interpreter and in C with the portable GEMM. The tiny model trained for 200
steps ends [within 1%](memory-measured.md#does-int8-state-train-as-well) of the f32 training and validation losses.

## Prior art

nanoGPT and llm.c are hand-written trainers for one model. PyTorch, MLX and tinygrad are frameworks that run on GPUs. Recomputing
activations to save memory is an old idea:

- PyTorch's activation checkpointing and `jax.checkpoint` let you mark what to recompute.
- torch.compile's AOTAutograd picks what to recompute with a min cut and has an activation memory budget.
- XLA rematerializes values to meet a memory limit.
- Checkmate finds the best plan under a budget with an integer program.

frugl's search is simpler. It tries a fixed list of plans in order of extra FLOPs and takes the first that fits, so its plan is not an
optimum. What it adds is one budget for the params, the optimizer state and the packed buffers together. It also gives a compile error
with a report when the step cannot fit.
