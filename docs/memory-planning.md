# Plan the GPU memory before you train an LLM

<a id="plan-the-memory-before-you-train"></a>
<a id="memory-planning"></a>
**A fine-tune of Qwen3.5-4B on texts of 80 pages fits in 13 GiB of a 16 GB GPU.** It needed more than 70 GiB before.
frugl plans every buffer of a training step before the step runs, so you know the size before you start. Try it, with frugl
0.5.17 or newer. You need no graphics card for it:

<a id="texts-of-80-pages"></a>

```
frugl new Qwen/Qwen3.5-4B --lora 16 --weights q4 --batch 1 --context 32768 -o long.frugl
frugl plan long.frugl --backend cuda --budget 13GiB
```

The plan says what the step takes and what frugl did to make it fit. [Texts of 80
pages](more-than-your-card-holds.md#texts-of-80-pages) says how it works.

| You want to | Go to |
|---|---|
| know if a model fits your card | [Will it fit?](will-it-fit.md) |
| see how much memory a fine-tune takes, from the `config.json` of the model with `frugl fit` | [How much memory does it take?](check-the-memory.md#will-training-fit) |
| train or run a model that is larger than your card | [More than your card holds](more-than-your-card-holds.md) |
| see plans next to measured runs and PyTorch | [Memory, planned and measured](memory-measured.md) |
| know how the planner works | [How the planner works](how-the-planner-works.md) |

## Choose between time and memory

**A LoRA of a model with 32 billion parameters plans 89.58 GiB of a GPU at its fastest and 14.39 GiB at about 1.3 times the
time.**

This needs the newest code. `pip install --force-reinstall git+https://github.com/ambujone/frugl` [builds it with Rust](install.md#the-newest-code) in about two minutes.
`frugl plan --choices` shows the few plans worth having side by side. You need no graphics card for it:

```
frugl new Qwen/Qwen2.5-32B-Instruct --lora 16 --weights q4 --batch 1 --context 2048 -o lora.frugl
frugl plan lora.frugl --backend cuda --choices
choose between time and memory. Add the options of a row to
  frugl train lora.frugl --backend cuda
  graphics card   computer      disk  time of a step    options
      89.58 GiB          -         -            1.0x    --budget none
      14.39 GiB  16.58 GiB         -            1.3x*   --budget 14GiB
      22.26 GiB          -         -            1.4x*   --budget 21.875GiB
       4.37 GiB   9.76 GiB  9.49 GiB            1.5x*   --budget 3.875GiB --host-memory 12GiB
  the times are estimates, next to that of the fastest plan
  * computes some values again, so the last digits of a loss can differ
  a step that reads from the disk is counted at 1 GB a second
  CUDA keeps 512.00 MiB of the graphics card for itself, beside the budget
```

Pick a row, add its options to the command above the table and the run takes the memory of that row. frugl marks the fastest
row that fits your computer and says what your computer has. A plan takes at most three quarters of the
computer's memory and what has no room there waits on the disk.
The times are estimates, worked out from the operations of each plan and the bytes that it moves, for a GPU at the speed of a Tesla T4.

<a id="budgets"></a>
<a id="give-the-step-a-budget"></a>
## Set a memory budget for training

frugl refuses a training step that needs too much memory and names the line that makes it fit:

<picture>
  <source media="(max-width: 600px)" srcset="../assets/frugl-demo-phone.svg">
  <img src="../assets/frugl-demo.svg" width="830" alt="A terminal: frugl new writes SmolLM2-135M-Instruct as a program and a small edit adds a trainable gain to each MLP neuron. frugl plan refuses the training step at 380 MiB, 9 MiB over, and names the allow line that makes it fit. With that line it plans 372 MiB instead of 891 MiB. After a short fine-tune on 207 pirate chats, the model answers 'How do I save money?' with 'Save a few pounds a week, matey, and you'll be rich in no time.'">
</picture>

*A recording with training and compiling sped up. The question was picked from 10. ([What it shows](quick-start.md#the-recording-in-the-readme).)*

Write the budget in the train block, as in `budget 64 MiB;`. Or give `--budget SIZE` to `frugl plan`, `frugl build` or
`frugl train`. It overrides the one in the program.

Sizes here are planned memory: the params, the optimizer state and the temporary buffers of one training step. They do not
count the rest of the process, such as the training data or the program itself.

<a id="make-it-smaller"></a>
## Make a training step take less memory

If a training step does not fit, frugl has four ways to make it smaller. It does the first two by itself:

| What it does | Changes the result | GPT-2 124M at batch 4x64 | at batch 16x256 |
|---|---|---|---|
| computes the LM head and the loss [in pieces](how-the-planner-works.md#logits-in-pieces) | no | | the smallest plan is 501 MiB smaller |
| [recomputes](how-the-planner-works.md#recomputation) activations in the backward pass | no on the CPU | fits in 1.57 GiB with 15% more FLOPs | 1.99 GiB with 15% more |
| stores activations [in bf16 or f16](how-the-planner-works.md#lower-precision-activations) | a little | | 1.90 GiB |
| stores the optimizer state [in int8](how-the-planner-works.md#int8-optimizer-state) | a little | 900 MiB | 1.21 GiB with bf16 activations as well |

On the CPU a recomputed step gives the same losses and params bit for bit. On an NVIDIA GPU some LoRA losses can differ
slightly.

You allow the last two with a line in the train block:

```frugl
allow store bf16 for activations;
allow store int8 for optimizer;
```

The compiler then uses them only when no plan with as little extra work fits.

It tries its plans in order of extra work and picks the first one that fits. Lower precision can save work as well as
memory: with bf16 allowed, GPT-2 at batch 16x256 fits a 4 GiB budget with 0.16% more work instead of 7%. If no plan fits, the
compiler rejects the program with an itemised report of the smallest plan it found.

A smaller budget takes more computing:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/memory-budget-dark.svg">
  <img src="img/memory-budget-light.svg" width="830" alt="As the budget falls from 8.87 GiB to 3.08 GiB, the planned memory of a GPT-2 124M step follows it down and the extra FLOPs rise to 16.1%. Below 3.08 GiB the program is refused. With a budget of 3.1 GiB the measured peak is 3.13 GiB.">
</picture>

*GPT-2 124M at batch 16x256. The plans are from `frugl plan` at each budget. The measured peak is for the whole process on an Apple M4 CPU. In four runs with and without a budget frugl peaked at most 0.07 GiB above its plan. The chart is from before three changes: the gradient of the loss is now written over the logits, the steps of a gelu are no longer kept and a budget can cut the logits into pieces. The plan without a budget is now 6.28 GiB and the smallest one 1.99 GiB.*

<a id="examples-with-frugl-plan"></a>
<a id="read-the-report"></a>
## Read the memory report of frugl plan

`frugl plan` builds the training step of a program with its optimizer and prints what it takes. If the step needs
recomputation to fit, it says what it recomputes and what that costs:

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

| Line | What it says |
|---|---|
| `persistent` | the params and the optimizer state, which stay for the whole run. It lists alignment padding too when the size of a buffer is not a multiple of 64 bytes |
| `transient planned` | the arena for the temporary buffers of the step. Buffers that are never live together share memory. This and `persistent` are the size of the plan |
| `transient no reuse` | the size of the temporary buffers if each had its own memory |
| `peak live` | the most temporary memory in use at one time and the kernel where that happens. The arena cannot be smaller. It is a little larger when packing leaves gaps |
| `live at the peak` | the largest buffers in use at that kernel. The lines add up to the peak |

A line of `live at the peak` gives the size, the graph node that the buffer holds (`n3672`), its type and number of elements.
Then it says where the buffer comes from in the program: `bwd/forward` is the backward pass of `forward` and `l0` is layer 0.
Last come the first and the last kernel that use it.

The first line of a plan that fits counts the updates of params and optimizer state. An update written in place goes straight
into its persistent buffer. The others go through a temporary buffer, which the plan counts.

<a id="when-it-does-not-fit"></a>
## When training does not fit in memory

If a training step does not fit, `frugl plan` fails with the smallest plan it found, what that plan recomputes and what is live at its peak:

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

This search has to rule out every plan. After 2 seconds frugl says on stderr that it is still searching.

The report ends with `with` lines. Each says what an `allow` line that your train block does not have would give:

```
  with `allow store bf16 for activations` the smallest plan is 1.57 GiB, still over by 67.58 MiB
  with `allow store int8 for optimizer` it fits: 1.11 GiB, recomputing nothing
```

If none of them makes the step fit, the report ends with the nearest plans that do and the `--budget` of each. For a
step of less than 1 GiB it ends with the smallest budget that fits.

Here int8 does it. With `allow store int8 for optimizer;` the state takes 241 MiB instead of 950 MiB and the step needs no
recomputation down to 1.11 GiB. [What each step down costs](memory-measured.md#what-each-step-down-costs) has more plans of
GPT-2.

<a id="frozen-weights-in-host-memory"></a><a id="experts-in-host-memory"></a><a id="optimizer-states-in-host-memory"></a>
<a id="train-or-run-more-than-your-card-holds"></a>
## Train or run a model larger than your GPU memory

Weights, experts and optimizer states can wait in the computer's memory. frugl does it by itself when your budget needs it:

| Model | On the GPU | How |
|---|---|---|
| a rank-16 LoRA of Qwen3-8B at batch 4x512 | 6.47 GiB | [frozen weights wait](more-than-your-card-holds.md#frozen-weights-in-host-memory) |
| a rank-16 LoRA of Qwen3.5-122B-A10B at batch 64x256 | 12.93 GiB | [frozen weights on the disk](more-than-your-card-holds.md#a-model-of-122-billion-parameters) |
| Qwen4-35B-A3B with q4 weights of 18.37 GiB | 13.00 GiB | [experts wait](more-than-your-card-holds.md#experts-in-host-memory) |
| all 4.1 billion weights of Dory 2.0 4B | 14.49 GiB | [optimizer states wait](more-than-your-card-holds.md#optimizer-states-in-host-memory) |

<a id="measured-against-pytorch"></a><a id="does-int8-state-train-as-well"></a><a id="what-recomputation-costs-in-time"></a>
## Compare with PyTorch

frugl trains GPT-2 124M at batch 16x256 in 3.13 GiB, against 3.82 GiB for PyTorch tuned by hand. [Memory, planned and
measured](memory-measured.md#measured-against-pytorch) has the runs, the commands to repeat them and what the budget [costs in
time](memory-measured.md#what-recomputation-costs-in-time). It also shows that [int8 state trains as
well](memory-measured.md#does-int8-state-train-as-well).

<a id="packing-buffers"></a><a id="logits-in-pieces"></a><a id="recomputation"></a><a id="lower-precision-activations"></a><a id="int8-optimizer-state"></a><a id="prior-art"></a>
## Questions

**How does it find the plan?** [How the planner works](how-the-planner-works.md) has
[packing](how-the-planner-works.md#packing-buffers), the [logits in pieces](how-the-planner-works.md#logits-in-pieces), [recomputation](how-the-planner-works.md#recomputation) and
the [formats](how-the-planner-works.md#lower-precision-activations).

**Why a language, when JAX also sees the whole step?** A language is not the only way to plan memory. JAX can report what a
compiled step needs. In a frugl program you also write the budget and which values may be stored in fewer bits. So the
compiler can refuse a step and name the line that would make it fit.

**Does PyTorch have a memory budget?** Yes. torch.compile has one for activations (the intermediate values kept for computing
gradients). It is a fraction from 0 (recompute as much as it can) to 1 (the default).

frugl's budget is in bytes and also covers the params (the weights) and the optimizer state. You get a plan or a refusal
before the run.
