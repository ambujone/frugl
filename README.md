# frugl

frugl is a small language and compiler for training tiny GPT models on a CPU.
You write the model, the loss and the optimizer in about 80 lines. The
compiler derives the backward pass, plans every byte of memory the training
step needs and emits one plain C99 file. It is about 14,000 lines of Rust with
no third-party crates.

On a MacBook's CPU (Apple M4, 4 threads), frugl trained a 7.6M-param GPT on
TinyStories in 85 minutes: 12,000 steps of 16x128 tokens, with other jobs
running on the machine. Validation loss fell from 10.85 to 2.13, and the
model writes stories like this one (temperature 0.8, as generated, cut after
two paragraphs):

> Once upon a time, there was a little boy named Timmy. Timmy loved to play
> with his toys and run around outside. One day, Timmy's mom gave him a new
> toy to play with, but Timmy accidentally knocked over the toy box. It broke
> and soon he got a toy car that he was really sad.
>
> Timmy's mom saw that he was sad and asked him what was wrong. Timmy told
> him that his toy car was broken and couldn't play with his toy car. His mom
> explained, "Don't worry, we can fix it fix it together."

The program is [examples/tinystories/stories.frugl](examples/tinystories/stories.frugl).

Try it in your browser: [train the tiny GPT on nursery rhymes](https://ambujone.github.io/frugl/)
with nothing to install. The page runs frugl's interpreter compiled to
WebAssembly.

On an Apple M4 with one thread, the tiny example trains about 2x faster than
PyTorch and uses 17 MB of memory instead of about 315 MB:

| Model | frugl, C backend | PyTorch 2.15 |
|---|---|---|
| tiny GPT, 27k params, batch 8x16 | 0.47 ms/step, 17 MB | 0.93 ms/step, 315 MB |
| GPT, 3.2M params, batch 16x64 | 60 ms/step, 335 MB | 57 ms/step, 445 MB |

Both use one thread, float32 and the same data, with the median of 3 runs after
10 warmup steps. At 3.2M params PyTorch is about 5% faster on one thread,
and the two tie with 4 threads each, at about 40 ms/step. frugl runs large
kernels on a thread pool, with the same bits for any thread count. To rerun:
`frugl train <program> --backend c --warmup 10 --threads 1` and
`python bench/torch_gpt.py --config <tiny|3m> --threads 1`, both under
`VECLIB_MAXIMUM_THREADS=1 /usr/bin/time -l`.

`frugl train --save` keeps the trained model and `frugl sample` writes text
with it. The Shakespeare example (0.8M params) trains in about 2.5 minutes on
one M4 core and learns the shape of a play, with speaker names such as
`KING RICHARD III:` before each speech.

For GPT-2 124M at batch 4x64 with AdamW, `frugl plan` fits one training step
in 1.93 GiB: 1.39 GiB of params and optimizer state and 551 MiB of temporary
buffers, which would need 1.83 GiB without reuse. Loaded with the GPT-2 124M
weights, frugl's GPT-2 matches the logits, loss, gradients and 10 training
losses that llm.c checks its own CPU trainer against, as closely as llm.c
does. See [Checked against llm.c](#checked-against-llmc).

You can give a training step a memory budget. If the step does not fit, the
compiler recomputes activations in the backward pass instead of keeping them
from the forward pass, and picks the plan with the least extra work that
fits. The recomputed step gives the same losses and params, bit for bit.
GPT-2 124M at batch 4x64 fits in 1.68 GiB with 5% more FLOPs, and at
batch 16x256 it goes from 8.87 GiB to 3.08 GiB with 16% more FLOPs. A
program may also allow the activations kept for the backward pass to be
stored in bf16 or f16. That changes results a little, so the compiler does
it only where the program allows it and when no plan with as little extra
work fits. GPT-2 at batch 16x256 then fits in 2.62 GiB, and a 4 GiB budget
costs 0.18% more work instead of 11%. If no plan fits, the compiler rejects
the program with an itemised report of the smallest plan it found. A
program may also allow optimizer state in int8, with one scale for each
block of 256 values. GPT-2 at batch 4x64 then fits in 1014 MiB, and at
batch 16x256 in 1.93 GiB with bf16 activations as well.

## Status

Pre-alpha. The language front end, the intermediate representation, a
reference interpreter, reverse-mode autodiff, a C backend and a memory
planner exist today. The C backend fuses single-use elementwise ops into the
op that reads them and updates params and optimizer state in place. The
planner reuses memory, recomputes activations and, where a program allows
it, stores activations in bf16 or f16 and optimizer state in int8 to fit
a budget. `frugl train` runs in the
interpreter or, with `--backend c`, through the generated C.

What works:

- `frugl-ir`: the Graph IR (static-shape SSA tensor ops with documented
  semantics for every op), a validator for its invariants and the `.fgir`
  text format, which prints and parses back to an identical graph.
- `frugl-interp`: an interpreter that runs any valid graph in f32 or f64, and
  a central-difference gradient checker.
- `frugl-front`: the front end for `.frugl` programs. It checks names,
  shapes and dtypes, and lowers a program's loss to a forward graph by
  monomorphising and inlining every call and unrolling static loops.
  `examples/gpt2-124m/gpt2.frugl` is GPT-2 124M with AdamW,
  `examples/tiny/tiny.frugl` the same model at toy size and
  `examples/tinystories/llama.frugl` a small Llama.
- `frugl-autodiff`: reverse-mode autodiff on Graph IR (VJP rules for every
  forward op, each checked against central differences), param split for
  stacked per-layer params and step assembly. A program's own optimizer
  step is copied for every param. `.fgir` graphs, which have no optimizer,
  use the built-in SGD or AdamW.
- `frugl-train`: the training loop, in the interpreter or through the
  generated C step loaded as a shared library. It reads a train
  block's `.txt` data as one token per character and its `.bin` data as
  GPT-2 tokens in llm.c's format, draws random windows from a seed and
  evaluates on the source the `eval` clause names. It starts from the
  params of a `model ... from` file, a frugl checkpoint or an llm.c GPT-2
  model file. It saves and resumes checkpoints, and generates text with a
  temperature and a seed in either backend: from a prompt for models
  trained on text, and with llm.c's tokenizer file for models trained on
  GPT-2 tokens.
- `frugl-sched` and `frugl-codegen-c`: a Kernel IR, a scheduler that turns
  views into strides instead of copies and a C99 emitter. The generated step
  runs in one caller-supplied arena and uses Accelerate's `cblas_sgemm` on
  macOS or a portable GEMM elsewhere. The portable GEMM splits large
  products over the thread pool by tiles of the output, so its results do
  not depend on the thread count. With it the C backend matches the
  interpreter bit for bit on every test graph.
- `frugl-plan`: a memory planner for the generated step. It runs each
  optimizer update as soon as its gradient is complete, so gradients do not
  wait for the end of the backward pass. It finds when each transient buffer
  is live in the kernel order and packs the buffers into one arena with
  greedy-by-size best fit, so buffers that are never live at the same time
  share memory. An elementwise kernel may write its output over an input
  that dies in it, such as a gradient sum over one of its terms. A verifier
  checks every layout for overlap, alignment and arena bounds. With the
  portable GEMM, the planned build gives bit-identical results to a build
  without reuse.
- Recomputation to fit a budget, also in `frugl-plan`. Which values the
  backward pass recomputes is a minimum cut between the forward and the
  backward pass: the cheapest set of values to keep, by bytes, from which
  the backward pass can recompute everything else with the ops it may
  repeat. The budget search tries plans in order of extra work. First it
  recomputes cheap ops in layer 0, then layers 0 and 1 and so on. Cheap ops
  are elementwise arithmetic, reductions such as a layernorm's mean and
  variance, masks and views: everything but matmuls, softmax and ops like
  `exp` and `tanh`. Then it recomputes whole layers from their input, which
  keeps only the residual stream at layer boundaries. Each plan is
  scheduled and packed, and the first one whose real planned size fits is
  used. A short chain of arithmetic ops is recomputed inside each kernel
  that reads it, so it needs no memory of its own. Tests check that the
  recomputed step gives bit-identical losses and params on the tiny and
  Shakespeare models, in the interpreter and in C with either GEMM.
- Lower-precision storage, also in `frugl-plan`. With
  `allow store bf16 for activations;` (or `f16`) in the train block, the
  planner may store the forward values the backward pass reads in that
  format instead of f32. Arithmetic stays f32: a store rounds to nearest,
  ties to even, and a load widens exactly. The generated C converts with
  plain bit operations. Each value is rounded once, right after the
  forward pass computes it. Matmuls in the backward pass read an f32 copy
  that lives only while they run, and other ops read the narrow copy
  directly. The budget search counts one FLOP per element converted and
  merges these plans into its list by extra work, with the f32 plan first
  on a tie, so a step that fits without them keeps every value in f32.
  Params and gradients stay f32, and `allow` items for them are ignored
  with a note. Tests check that a lowered step gives the
  same bits in the interpreter and in C with the portable GEMM, and that
  the tiny model trained for 200 steps with bf16 activations ends with a
  loss of 2.250, against 2.247 in f32.
- int8 optimizer state, also in `frugl-plan`. With
  `allow store int8 for optimizer;`, the planner may store each optimizer
  state that starts at zero, such as AdamW's `m` and `v`, as one signed
  byte per value. Each block of 256 values (or fewer, if 256 does not
  divide the state) keeps its largest magnitude as an f32 scale. A value
  is stored as the fourth root of its ratio to the scale, times 127 and
  rounded, and read back as the code over 127 to the fourth power, times
  the scale. A linear map would round small values to zero, and that
  hurts Adam's second moment `v` most: it is a mean of squared
  gradients, so its values in one block can differ by many orders of
  magnitude, and Adam divides by its square root. 8-bit Adam in
  bitsandbytes uses a nonlinear map for this reason, with more codes near
  zero. The fourth root is a simple map of that kind: it needs no table,
  only square roots and products, which give the same bits in Rust and
  C. Its smallest code is 4*10^-9 of the scale, against 8*10^-3 for a
  linear map. A value within a factor of 10 of the scale is off by at
  most 3%, and one at 10^-4 of it by at most 17%. A value that is not
  zero never gets the code 0, so `sqrt(v)` stays above zero wherever `m`
  is not zero. The step reads the codes back
  and computes each new state value again for each op that stores it,
  so no f32 copy of a whole state is kept. The budget search counts
  these ops as extra work, so a step that fits without int8 keeps its
  state in f32. Checkpoints still hold the f32 values: storing them
  again gives the same codes, so an int8 run resumes exactly, and old
  checkpoints load either way. Tests check that an int8 step gives the
  same bits in the interpreter and in C with the portable GEMM, and that
  the tiny model trained for 200 steps ends with a loss of 2.243 and a
  validation loss of 2.496, against 2.247 and 2.503 in f32.
- `frugl`: a command-line tool that checks `.frugl` programs, lowers them to
  `.fgir`, checks, prints and runs `.fgir` files, derives a training step
  from a forward graph with `frugl grad`, plans its memory with
  `frugl plan`, compiles a step to C with `frugl build`, trains a program
  with `frugl train` and generates text from a checkpoint with
  `frugl sample`.
- `frugl-web`: the interpreter compiled to WebAssembly for the
  [browser demo](https://ambujone.github.io/frugl/) in `docs/`.
  `scripts/build-web.sh` rebuilds it.

## Quickstart

Requires Rust 1.88 or newer. `frugl build` output and
`frugl train --backend c` also need a C99 compiler. There are no other dependencies.

```
cargo build --release
./target/release/frugl check examples/mlp.fgir
./target/release/frugl check examples/gpt2-124m/gpt2.frugl
./target/release/frugl lower examples/tiny/tiny.frugl
./target/release/frugl run examples/mlp.fgir --set x=1,2,0,0,-1,1 --set y=7,1.5,1,2 --set lr=0.5
./target/release/frugl grad examples/mlp_forward.fgir --opt sgd
./target/release/frugl plan examples/gpt2-124m/gpt2.frugl
./target/release/frugl build examples/mlp.fgir -o build/mlp --emit-main
./target/release/frugl train examples/tiny/tiny.frugl
./target/release/frugl train examples/tiny/tiny.frugl --backend c --save tiny.bin
./target/release/frugl sample examples/tiny/tiny.frugl --load tiny.bin --prompt "mary "
cargo test
```

`examples/mlp.fgir` is a two-layer MLP with a hand-written backward pass and
one SGD step. `run` prints the loss, the predictions, the gradients and the
updated parameters:

```
loss : f32[] = 0.0390625
pred : f32[2,2] = [7.25, 1.625, 1.25, 2.125]
...
b2 <- [-0.125, 0.9375]
```

`examples/mlp_forward.fgir` is the same model with only the forward pass.
`grad` appends the backward pass and the update and prints the step graph,
which computes the same gradients and updates as the hand-written version.

`plan` builds a program's training step with its optimizer, plans its
memory and prints the arena sizes and the largest buffers live at the peak.
It fits the step in the program's `budget`, or in the one `--budget` gives.
When the step needs recomputation to fit, `plan` says what it recomputes and
what that costs:

```
./target/release/frugl plan examples/gpt2-124m/gpt2.frugl --budget 1.75GiB
...
total planned          1.74 GiB  (1863341312 bytes)
...
budget 1.75 GiB: fits, 14.98 MiB to spare
recomputed in the backward pass: cheap ops in layers 0-10
  759 values, 95.20 MFLOP more per step (+0.05%), 1.93 GiB planned without recomputation
```

If no plan fits, `plan` fails with the smallest plan it found, what that
plan recomputes and what is live at its peak:

```
./target/release/frugl plan examples/gpt2-124m/gpt2.frugl --budget 1.5GiB
error: examples/gpt2-124m/gpt2.frugl: training step does not fit: budget 1.50 GiB, smallest plan 1.68 GiB, over by 184.01 MiB
  recomputing cheap ops in layers 4-11 and outside the layers, every op in layers 0-3
  persistent           1.39 GiB  params 474.84 MiB, optimizer state 949.68 MiB
  transient planned  295.50 MiB
  peak live          295.50 MiB  at k1701 (scatter_add f32[50304,768], bwd/forward)
  live at the peak:
    147.38 MiB  n3674 f32[38633472]  bwd/forward  live k412..k1702
    147.38 MiB  n8350 f32[38633472]  bwd/forward  live k1701..k1702
...
```

GPT-2 at batch 4x64 cannot go below 1.68 GiB this way. The two 147 MiB
buffers are the gradient of the tied embedding `wte`: the LM head's part is
live for the whole backward pass and is added to the embedding's part at
the end. With `const B = 16;` and `const T = 256;` in `gpt2.frugl`,
activations dominate and recomputation matters more:

| GPT-2 124M, batch 16x256 | planned | extra FLOPs |
|---|---|---|
| no recomputation | 8.87 GiB | 0 |
| cheap ops in every layer | 5.47 GiB | 0.05% |
| also every op in every layer | 3.08 GiB | 16% |
| also activations in bf16 | 2.62 GiB | 16% |
| also optimizer state in int8 | 1.93 GiB | 17% |

The last two rows need `allow store bf16 for activations;` and
`allow store int8 for optimizer;` in the train block. With int8 state
and f32 activations, the smallest plan is 2.39 GiB.
With that line, the planner can trade precision for work as well as for
memory. At `--budget 4GiB` it recomputes cheap ops in layers 0-10 and
stores 103 values in bf16, 3.97 GiB with 0.18% more work. The f32 plan
also recomputes every op in layers 0-7, 3.88 GiB with 10.75% more. Here
`gpt2_16x256.frugl` is `gpt2.frugl` with `const B = 16;`, `const T = 256;`
and the `allow` line:

```
./target/release/frugl plan gpt2_16x256.frugl --budget 4GiB
...
recomputed in the backward pass: cheap ops in layers 0-10
  759 values, 1.52 GFLOP more per step (+0.05%), 8.87 GiB planned without recomputation
stored in bf16 for the backward pass: 103 values in layers 0-11 and outside the layers
  1.81 GiB less than in f32, 4.01 GFLOP of conversions per step (+0.13%)
```

Without the `allow` line, the failure report ends with what bf16 and
int8 would give. At `--budget 3GiB`:

```
  with `allow store bf16 for activations` it fits: 2.92 GiB, recomputing cheap ops in layers 9-11 and outside the layers, every op in layers 0-8
  with `allow store int8 for optimizer` it fits: 2.98 GiB, recomputing cheap ops in layers 9-11 and outside the layers, every op in layers 0-8
```

At batch 4x64, bf16 does not lower the 1.68 GiB floor, which the f32
gradient of `wte` sets, but the planner reaches it with 0.16% more work
instead of 5%. Going lower needs the 950 MiB of optimizer state in lower
precision. The failure report at `--budget 1.5GiB` above ends with what
int8 would give:

```
  with `allow store bf16 for activations` the smallest plan is 1.68 GiB, still over by 184.01 MiB
  with `allow store int8 for optimizer` it fits: 1.24 GiB, recomputing nothing
```

With `allow store int8 for optimizer;` the state takes 241 MiB instead of
950 MiB. The step needs no recomputation down to 1.24 GiB, at 8.84% more
work: at batch 4x64 the step does little work per param, and the int8
update reads each state value several times. The smallest plan is 1014
MiB, which also recomputes every op in layers 0-3, and a 1 GiB budget
fits in 1018 MiB.

Does int8 state train as well? The tiny model and the 3.2M-param GPT
below, trained with the C backend from the same seed, once with f32
state and once within a budget that needs int8 state. Neither budget
changes anything else, since recomputation gives the same bits. Losses
are on the training batch. The 3.2M runs were 1,000 steps on 4
threads, with an evaluation every 100 steps on 8 batches:

| | f32 state | int8 state |
|---|---|---|
| tiny GPT, step 200 | 2.4419, val 2.5016 | 2.4418, val 2.5011 |
| 3.2M GPT, step 200 | 1.5337, val 2.4775 | 1.5355, val 2.4250 |
| 3.2M GPT, step 1000 | 0.1281, val 4.5482 | 0.1553, val 4.4896 |

The 3.2M GPT learns the 3.6 KB of rhymes by heart after about 200 steps,
so its validation loss then rises in both runs. To rerun, use only
`allow store int8 for optimizer;` in `tiny.frugl`, or add it to
`bench/gpt_3m.frugl` with `eval every 100 on val batches 8;`, and train
with `--backend c --budget 800KiB` or `--budget 60MiB --steps 1000`,
against a run without a budget.

`train` and `build` take `--budget` too and use the planned step, with the
recomputation the budget needs. `build` with `--no-reuse` gives every buffer
its own memory instead. What recomputation costs on the 3.2M-param GPT
(`bench/gpt_3m.frugl`), trained with the C backend on one M4 core:

| `--budget` | planned | recomputed | extra FLOPs | ms/step | max RSS |
|---|---|---|---|---|---|
| none | 198.5 MiB | nothing | 0 | 101 | 322 MB |
| `110MiB` | 109.5 MiB | cheap ops in every layer | 0.23% | 103 | 231 MB |
| `68MiB` | 67.5 MiB | also every op in layers 0-2 | 17.5% | 141 | 186 MB |

These are medians of 5 runs of 200 steps after 10 warmup steps, with
`--threads 1` under `VECLIB_MAXIMUM_THREADS=1 /usr/bin/time -l`. Other jobs
were running on the machine, so every time is higher than the 60 ms/step
above, and the 2% for cheap ops is within the noise. To rerun:
`frugl train bench/gpt_3m.frugl --backend c --warmup 10 --threads 1 --budget 68MiB`.

`examples/tiny/tiny.frugl` is a 2-layer GPT with 27,008 params that learns
nursery rhymes one character at a time (30 characters, about 3.6 KB of
text). `train` runs the 200 steps its train block asks for, with batches of
8 windows of 16 characters:

```
step  loss
   1  3.4188
  10  3.0799
...
 200  2.4419  val 2.5016
200 steps in 3.97 s (4.09 s with evaluation), 6446 tokens/s
sample at temperature 0.8:
mpe wamen whe.
and cours the puve athe ilg
...
```

A uniform guess over 30 characters has a loss of ln 30 = 3.40. The held-out
rhymes reach 2.50. The time is for f64 in the interpreter on an Apple M4.
At the end, `train` prints 100 characters the model generates after the
first character of the text.
Options set the steps, the seed, another text file, f32 and the sample
(`--sample N`, `--prompt`, `--temperature` and `--sample-every-eval`).

`--save FILE` writes the trained params and optimizer state to a
checkpoint, and `--load FILE` resumes from one. Checkpoints hold f32, so in
f32 and with the C backend, training 200 steps and resuming for 200 more
gives the same model as training 400. That holds with int8 optimizer
state too. The format is a short text header
with the step, the vocabulary and each tensor's name and shape, then the
values as little-endian f32. It is documented in
`crates/frugl-train/src/checkpoint.rs`.

`sample` generates text with a checkpoint. It runs the forward model in C
by default or in the interpreter with `--backend interp`. `--tokens`,
`--temperature` and `--seed` set the length, the variety and the draws,
and the same seed gives the same text. At `--temperature 0` it always
takes the most likely character.

`examples/shakespeare/shakespeare.frugl` is the same GPT with 4 layers,
128 channels and 811,776 params. It learns tiny Shakespeare, 1.1 MB of
plays, one character at a time. The text is not in the repository:
`fetch.sh` downloads it with `curl` and keeps 90% for training and 10% for
evaluation.

```
examples/shakespeare/fetch.sh
VECLIB_MAXIMUM_THREADS=1 ./target/release/frugl train examples/shakespeare/shakespeare.frugl --backend c --save shakespeare.bin
./target/release/frugl sample examples/shakespeare/shakespeare.frugl --load shakespeare.bin --prompt "ROMEO:" --tokens 400 --seed 1
```

On one core of an Apple M4, the 5,000 steps of 12 windows of 64
characters take about 2.5 minutes (143 s, or 147 s with evaluation) and
137 MB of memory. The loss falls from 4.21 at the first step (a uniform
guess over 65 characters gives 4.17) to 1.51 on the last training batch
and 1.72 on the held-out text. `sample` then writes:

```
ROMEO:
To me, but mine thine be or young mine to the crue
Is and that than a sworn to seemers and by ask
God mistary both your purderer for me,
And one though them buddle hote in the guilt.

First Senator:
A loggue in, and the Romeo's woll,
Deith to me thee.

QUEEN:
A mab.

KING RICHARD III:
The first; but not if with live a kisses pronasomes,
...
```

Data files ending in `.bin` hold GPT-2 tokens in the format of llm.c's
`dev/data` scripts: a header of 256 little-endian int32 values (the magic
number 20240520, the version 1 and the number of tokens), then the tokens as
uint16. Every token must be below the `classes` of the loss. frugl holds
the tokens in memory at 2 bytes each. It was checked on the
tinyshakespeare files that llm.c's `dev/data/tinyshakespeare.py` writes:
a small GPT trains on them in both backends.

To turn tokens into text, `train` and `sample` take `--tokenizer` with the
`gpt2_tokenizer.bin` that llm.c's `train_gpt2.py` writes. frugl only
decodes: it cannot split text into GPT-2 tokens, so these models take no
`--prompt`. Like llm.c, sampling starts after the end-of-text token 50256,
which also separates the stories in TinyStories.

`examples/tinystories/llama.frugl` is a small Llama with the sizes of
`stories.frugl`: RMSNorm, rotary position embeddings (RoPE), a SwiGLU MLP
and no biases, with 7,644,800 params to the GPT's 7,645,184. Its LM head is
tied to the token embedding like the GPT's, since the embedding holds 6.4M
of the params. RoPE needs no new op: `arange(n)` counts from 0 to n-1, and
`sin` and `cos` of positions times frequencies give the rotation, once per
step. It reads the same data files. In a short check, both programs trained
300 steps with the same seed and settings on an M4 with 2 threads, with
other jobs running. Validation loss on 20 batches:

| step | GPT, `stories.frugl` | Llama, `llama.frugl` |
|---|---|---|
| 100 | 5.18 | 4.86 |
| 200 | 4.08 | 3.68 |
| 300 | 3.77 | 3.35 |

Both took about 0.75 s per step. This only shows that the Llama learns. It
has not had a full run.

`examples/gpt2-124m/gpt2.frugl` fine-tunes GPT-2 124M on the TinyStories
token files that `python dev/data/tinystories.py` writes in llm.c. Copy
`TinyStories_train.bin` and `TinyStories_val.bin` next to the program,
with `gpt2_124M.bin` from the
[llmc starter pack](https://huggingface.co/datasets/karpathy/llmc-starter-pack),
and run it with `--backend c`. The training file has 926M tokens, which
frugl holds in about 1.9 GB of memory.

`model GPT2 from "gpt2_124M.bin"` sets the params training starts from,
with fresh optimizer state. The file is a frugl checkpoint or a GPT-2
model file as llm.c's `train_gpt2.py` writes it, in f32 or bf16. llm.c
stores its 16 tensors in a fixed order, so the program declares its
params in that order, and frugl checks every shape against the file's
header. `--load` resumes a checkpoint instead.

## Checked against llm.c

`crates/frugl-train/tests/llmc.rs` runs the check that llm.c's
`test_gpt2.c` runs on llm.c's own CPU trainer. It loads the GPT-2 124M
weights into `examples/gpt2-124m/gpt2.frugl` and reads llm.c's debug
state: a batch of 4x64 tokens with the logits, loss and gradients that
PyTorch computes for it. Then it trains 10 AdamW steps on that batch (lr
1e-4, weight decay 0.01) and compares the losses with the 10 that
`test_gpt2.c` lists. The largest differences from PyTorch's values, next
to llm.c's own on the same machine:

| | frugl, C backend | llm.c `test_gpt2` |
|---|---|---|
| logits | 7.2e-4 | 1.3e-3 |
| loss at step 0 | 1.9e-6 | 6.0e-6 |
| gradients | 3.2e-4 | 3.4e-4 |
| losses of the 10 steps | 1.2e-4 | 1.5e-4 |

`test_gpt2.c` accepts 1e-2 for the logits and losses and 2e-2 for the
gradients. The interpreter gets the logits within 1.7e-3 and the loss
within 2.9e-6. frugl reads the gradients from AdamW's first moment after
one step with b1 = 0, which equals the gradient.

The first run of this check found the loss 1.2e-4 off, 20 times further
than llm.c. Softmax added the exponentials of a 50,257-wide row one at a
time to an f32 sum, so the many small ones rounded away. Both backends
now add them in f64.

To rerun, put `gpt2_124M.bin` and `gpt2_124M_debug_state.bin` from the
[llmc starter pack](https://huggingface.co/datasets/karpathy/llmc-starter-pack)
in a directory DIR. The check takes about 1.5 minutes and 4 GB of memory:

```
FRUGL_LLMC_DIR=DIR cargo test --release -p frugl-train --test llmc -- --ignored --nocapture
```

The llm.c numbers come from `make test_gpt2` and
`OMP_NUM_THREADS=4 ./test_gpt2` at llm.c commit f1e2ace.

Speed on the same M4 (GPT-2 124M, batch 4 x 64 tokens, mean time per step
after warmup, on tiny Shakespeare):

| | 4 threads | 1 thread |
|---|---|---|
| frugl, C backend with Accelerate | 277 ms | 513 ms |
| llm.c `train_gpt2` | 2,700 ms | 7,678 ms |
| frugl, C backend with its portable GEMM | 2,700 ms | 7,453 ms |

The first two 4-thread rows are the median of 3 runs, and the other
numbers are one run each. Other jobs were running on the machine, so
treat these as rough. Most of the gap is the matrix multiply: frugl calls
Accelerate's `cblas_sgemm`, while llm.c's CPU trainer is a readable
reference written in plain C loops. The frugl numbers come from
`VECLIB_MAXIMUM_THREADS=N frugl train gpt2.frugl --backend c --threads N --steps 20 --warmup 5`,
with `--portable-gemm` for the last row, and llm.c's from
`OMP_NUM_THREADS=N ./train_gpt2` at the same commit.

Without Accelerate, frugl now takes about as long as llm.c. The portable
GEMM is plain C99 that the compiler vectorizes. It packs blocks of both
matrices to fit the caches and splits each large product over the thread
pool by tiles of the output. It used to run a single product on one
thread, and then the same runs took 7,875 ms per step on 4 threads and
10,811 ms on 1. It does every multiply and add separately, without fused
multiply-add, so it still matches the interpreter bit for bit. On one M4
core it does about 29 GFLOP/s on GPT-2's matrix shapes.

On the 3.2M-param GPT (`bench/gpt_3m.frugl`), the portable GEMM step
takes 353 ms on 4 threads and 786 ms on 1, down from 778 ms and 812 ms.
The tiny example's matrices are too small to split, and its step takes
about 1.45 ms before and after. The 3.2M numbers are means of 20 steps
after 10 warmup steps, one run each, with other jobs running.

## The IR in brief

A graph declares parameters, optimizer state, batch inputs and runtime
scalars, then lists nodes in topological order:

```
param w: f32[4,3] = normal(0.02)
input x: f32[2,3]
%x = input(x) : f32[2,3]
%w = param(w) : f32[4,3]
%y = matmul(%x, %w, tb) : f32[2,4] loc("fwd/fc1")
output y = %y
```

The ops are leaves (`param`, `state`, `input`, `scalar`, `const`, `iota`), 10
unary and 13 binary elementwise ops, `where`, `cast`, the views `reshape`,
`permute`, `broadcast`, `slice` and `pad`, `reduce_sum` and `reduce_max`,
batched `matmul` with transpose flags, `gather` and `scatter_add`, and the
fused `softmax`, `causal_mask` and `softmax_xent` with their backward ops.
Elementwise ops never broadcast implicitly and there is no dtype promotion.
The exact rules are documented on `Op` in `crates/frugl-ir/src/graph.rs`.

## Roadmap

1. Baseline: time llm.c's `train_gpt2` (GPT-2 124M, CPU) on an Apple M4.
   This is the speed reference for the generated C (done, see
   [Checked against llm.c](#checked-against-llmc)).
2. Kernel IR: fused loop nests and GEMM calls over flat buffers (done).
3. Front end for the `.frugl` language, producing Graph IR (done).
4. Reverse-mode autodiff on Graph IR, checked with the gradient checker
   (done).
5. Fusion and a first C backend, checked against llm.c's GPT-2 reference
   numbers (done).
6. The memory planner: liveness, buffer packing, in-place updates,
   recomputation and lower-precision storage under a byte budget (done).

## License

Licensed under either the [MIT license](LICENSE-MIT) or the
[Apache License, Version 2.0](LICENSE-APACHE), at your option.
