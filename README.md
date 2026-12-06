# frugl

frugl is a small language and compiler for training GPT models on a CPU.
You write the model, the loss and the optimizer in about 80 lines. The
compiler derives the backward pass and plans every buffer of the training
step ahead of time. Give it a memory budget for the step (its params,
optimizer state and temporary buffers) and it recomputes activations to
fit, or tells you exactly why the step does not fit and what would make it
fit. Then it emits C99. It is about 18,000 lines of Rust with no
third-party crates, and runs on macOS and Linux.

Here it plans one GPT-2 124M training step for a 1.5 GiB budget, without
running anything:

```
$ frugl plan examples/gpt2-124m/gpt2.frugl --budget 1.5GiB
error: examples/gpt2-124m/gpt2.frugl: training step does not fit: budget 1.50 GiB, smallest plan 1.59 GiB, over by 96.27 MiB
  recomputing cheap ops outside the layers, every op in layers 0-11
  persistent           1.39 GiB  params 474.84 MiB, optimizer state 949.68 MiB
  transient planned  207.75 MiB
  peak live          207.75 MiB  at k404 (matmul f32[50304,768], bwd/forward)
  ...
  with `allow store bf16 for activations` the smallest plan is 1.59 GiB, still over by 91.39 MiB
  with `allow store int8 for optimizer` it fits: 1.24 GiB, recomputing nothing
```

<img src="assets/frugl-tinystories.svg" width="860" alt="frugl training a 7.6M-parameter GPT on TinyStories: the loss falls from 10.85 to 2.10 over 12,000 steps and the model writes a short story. Real log of an 85-minute run, sped up.">

## Try it

You need Rust 1.88 or newer and a C compiler. These commands build frugl,
train a 27k-param GPT on nursery rhymes for 200 steps and then write text
with it:

```
cargo build --release
./target/release/frugl train examples/tiny/tiny.frugl --save tiny.bin
./target/release/frugl sample examples/tiny/tiny.frugl --load tiny.bin --prompt "mary "
```

The tiny model is a quick check that everything works. After 200 steps it
writes text shaped like the rhymes but not real words. The
[TinyStories](#tinystories) model below writes real sentences.

You can also [train the same model in your browser](https://ambujone.github.io/frugl/)
with nothing to install. The page runs frugl's interpreter compiled to
WebAssembly.

## Why frugl

nanoGPT and llm.c are hand-written trainers for one model. PyTorch, MLX and
tinygrad are frameworks that run on GPUs and are much faster on big models.
frugl is a compiler for the training step itself. The whole step is known
before it runs, so the compiler can plan its memory, check the plan and
reject a program that will not fit before any data is loaded. Every stage
prints its output (`frugl lower`, `grad`, `plan` and `build`), so you can
follow a program from source to the generated C.
[How it works](docs/how-it-works.md) follows one line of the tiny model
through every stage.
The [language reference](docs/language.md) covers the syntax and the builtins.

Recomputing activations to save memory is an old idea. PyTorch's activation
checkpointing and `jax.checkpoint` let you mark what to recompute.
torch.compile's AOTAutograd picks what to recompute with a min cut, XLA
rematerializes to meet a memory limit, and Checkmate finds the best plan
under a budget with an integer program. frugl's search is simpler than
Checkmate's: it tries a fixed family of plans in order of extra FLOPs. It
plans the whole step, optimizer included, packs and checks the real buffer
layout, and when nothing fits it says why and which option would fit.
`frugl plan` prints what it chose and what that costs.

## TinyStories

On a MacBook's CPU (Apple M4, 4 threads), frugl trained a 7.6M-param GPT on
TinyStories in 85 minutes: 12,000 steps of 16x128 tokens, with other jobs
running on the machine. The loss fell from 10.85 at the first step to 2.13
on held-out stories, and the model writes stories like this one
(temperature 0.8, as generated, cut after two paragraphs):

> Once upon a time, there was a little boy named Timmy. Timmy loved to play
> with his toys and run around outside. One day, Timmy's mom gave him a new
> toy to play with, but Timmy accidentally knocked over the toy box. It broke
> and soon he got a toy car that he was really sad.
>
> Timmy's mom saw that he was sad and asked him what was wrong. Timmy told
> him that his toy car was broken and couldn't play with his toy car. His mom
> explained, "Don't worry, we can fix it fix it together."

The program is [examples/tinystories/stories.frugl](examples/tinystories/stories.frugl),
and [examples/tinystories/train.log](examples/tinystories/train.log) is the
log of that run.

To reproduce it, make the data with [llm.c](https://github.com/karpathy/llm.c).
In an llm.c checkout, `python dev/data/tinystories.py` writes
`TinyStories_train.bin` and `TinyStories_val.bin` to `dev/data/tinystories/`,
and `python train_gpt2.py` writes `gpt2_tokenizer.bin`. Copy the three files
to `examples/tinystories/` and run:

```
./target/release/frugl train examples/tinystories/stories.frugl --backend c --warmup 10 --tokenizer examples/tinystories/gpt2_tokenizer.bin --save stories.ck
./target/release/frugl sample examples/tinystories/stories.frugl --load stories.ck --tokenizer examples/tinystories/gpt2_tokenizer.bin
```

frugl maps the token files from disk instead of reading them into memory.
That run predates the change and peaked at 3.8 GB. With it, the same
program peaks at a 1.9 GB memory footprint.

## Against PyTorch

On an Apple M4 with one thread, the tiny example trains about 2x faster
than PyTorch in eager mode (no `torch.compile`) and uses 21 MB of memory
instead of about 330 MB:

| Model | frugl, C backend | PyTorch 2.15, eager |
|---|---|---|
| tiny GPT, 27k params, batch 8x16 | 0.47 ms/step, 21 MB | 0.94 ms/step, 332 MB |
| GPT, 3.2M params, batch 16x64 | 61 ms/step, 282 MB | 58 ms/step, 451 MB |

At 27k params most of PyTorch's memory is its own runtime, not the model.
At 3.2M params PyTorch is about 5% faster on one thread. With 4 threads
each, frugl is about 5% faster: 38 against 40 ms/step. frugl runs large kernels on a
thread pool. With the portable GEMM the results are the same bits for any
thread count. Accelerate's GEMM, the default on macOS, does not promise
that.

Both use one thread, float32 and the same data, with the median of 3 runs
after 10 warmup steps. Memory is the max RSS (resident set size: the most
memory the process held) that `/usr/bin/time -l` reports. To rerun:
`frugl train <program> --backend c --warmup 10 --threads 1` and
`python bench/torch_gpt.py --config <tiny|3m> --threads 1`, both under
`VECLIB_MAXIMUM_THREADS=1 /usr/bin/time -l`.

## Bigger models

`frugl train --save` keeps the trained model and `frugl sample` writes text
with it. The Shakespeare example (0.8M params) trains in just under 2 minutes
on one M4 core and learns the shape of a play, with speaker names such as
`GLOUCESTER:` before each speech.

For GPT-2 124M at batch 4x64 with AdamW, `frugl plan` fits one training step
in 1.93 GiB of planned memory. Planned memory counts the params, the
optimizer state and the temporary buffers of the step, not the whole
process. Here that is 1.39 GiB of params and optimizer state and 551 MiB of
temporary buffers, which would need 1.54 GiB without reuse. Loaded with the
GPT-2 124M weights, frugl's GPT-2 matches the logits, loss, gradients and 10
training losses that llm.c checks its own CPU trainer against, as closely
as llm.c does. See [Checked against llm.c](#checked-against-llmc).

## Memory budgets

You can give a training step a memory budget. If the step does not fit, the
compiler recomputes activations in the backward pass instead of keeping
them from the forward pass. It tries its plans in order of extra work and
picks the first one that fits. The recomputed step gives the same losses and params, bit for
bit. A program may also allow activations in bf16 (bfloat16, a 16-bit float
with the range of f32) and optimizer state in int8. Those change results a
little, so the compiler uses them only where the program allows it and when
no plan with as little extra work fits. Planned memory for GPT-2 124M at
batch 16x256:

| GPT-2 124M, batch 16x256 | planned | extra FLOPs |
|---|---|---|
| no recomputation | 8.87 GiB | 0 |
| cheap ops in every layer | 5.47 GiB | 0.05% |
| also every op in every layer | 3.08 GiB | 16% |
| also activations in bf16 | 2.62 GiB | 16% |
| also optimizer state in int8 | 1.93 GiB | 17% |

If no plan fits, the compiler rejects the program with an itemised report
of the smallest plan it found. [docs/memory-planning.md](docs/memory-planning.md)
explains how the planner works, with more examples and what int8 state does
to training.

## How it is checked

- Each op's backward rule is checked against central differences.
- The generated C matches the interpreter bit for bit on every test graph,
  with the portable GEMM. Functions such as `expf` come from the system's C
  library, so the bits can differ between machines.
- Plans that reuse memory or recompute activations give the same bits as a
  plan with no reuse.
- Loaded with the GPT-2 124M weights, frugl matches llm.c's reference
  check (see [Checked against llm.c](#checked-against-llmc)).
- CI runs the tests on macOS and Linux.

## Status

Pre-alpha. The language front end, the intermediate representation, a
reference interpreter, reverse-mode autodiff, a C backend and a memory
planner exist today. The C backend fuses single-use elementwise ops into the
op that reads them and updates params and optimizer state in place. The
planner reuses memory, recomputes activations and, where a program allows
it, stores activations in bf16 or f16 and optimizer state in int8 to fit
a budget. `frugl train` runs the generated C by default, the interpreter
with `--backend interp` and, on Apple silicon, the GPU with
`--backend metal`.

What works:

- `frugl-ir`: the Graph IR (static-shape tensor ops in SSA form, where each
  value is assigned once, with documented semantics for every op), a
  validator for its invariants and the `.fgir` text format, which prints
  and parses back to an identical graph.
- `frugl-interp`: an interpreter that runs any valid graph in f32 or f64, and
  a central-difference gradient checker.
- `frugl-front`: the front end for `.frugl` programs. It checks names,
  shapes and dtypes, and lowers a program's loss to a forward graph by
  monomorphising (making a copy of each generic function for the shapes it
  is called with) and inlining every call and unrolling static loops.
  `examples/gpt2-124m/gpt2.frugl` is GPT-2 124M with AdamW,
  `examples/tiny/tiny.frugl` the same model at toy size and
  `examples/tinystories/llama.frugl` a small Llama.
- `frugl-autodiff`: reverse-mode autodiff on Graph IR (VJP rules, the
  vector-Jacobian product that is each op's backward step, for every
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
  runs in one caller-supplied arena (a single block of memory that holds
  every buffer) and uses Accelerate's `cblas_sgemm` on macOS or a portable
  GEMM (general matrix multiply) elsewhere. The portable GEMM splits large
  products over the thread pool by tiles of the output, so its results do
  not depend on the thread count. With it the C backend matches the
  interpreter bit for bit on every test graph.
- `frugl-plan`: a memory planner for the generated step. It packs buffers
  that are never live at the same time into the same memory, runs each
  optimizer update as soon as its gradient is complete and lets elementwise
  kernels write over inputs that die in them. A verifier checks every
  layout. Under a budget it also recomputes activations and, where the
  program allows it, stores activations in bf16 or f16 and optimizer state
  in int8. Tests check that each of these gives the same bits in the
  interpreter and in C, that recomputation does not change results and
  that lower precision ends close to the f32 losses. See
  [docs/memory-planning.md](docs/memory-planning.md).
- `frugl`: a command-line tool that checks `.frugl` programs, lowers them to
  `.fgir`, checks, prints and runs `.fgir` files, derives a training step
  from a forward graph with `frugl grad`, plans its memory with
  `frugl plan`, compiles a step to C with `frugl build`, trains a program
  with `frugl train` and generates text from a checkpoint with
  `frugl sample`. `frugl help` lists the commands and options.
- `frugl-web`: the interpreter compiled to WebAssembly for the
  [browser demo](https://ambujone.github.io/frugl/) in `docs/`.
  `scripts/build-web.sh` rebuilds it.

## Quickstart

Requires Rust 1.88 or newer. `frugl build` output and the default
`frugl train` also need a C99 compiler. Without one, `train` and `sample`
run in the slower interpreter. There are no other dependencies.
To install only the `frugl` binary, without the examples, run
`cargo install --git https://github.com/ambujone/frugl frugl-cli`.

```
cargo build --release
./target/release/frugl check examples/mlp.fgir
./target/release/frugl check examples/gpt2-124m/gpt2.frugl
./target/release/frugl lower examples/tiny/tiny.frugl
./target/release/frugl run examples/mlp.fgir --set x=1,2,0,0,-1,1 --set y=7,1.5,1,2 --set lr=0.5
./target/release/frugl grad examples/mlp_forward.fgir --opt sgd
./target/release/frugl plan examples/gpt2-124m/gpt2.frugl
./target/release/frugl build examples/mlp.fgir -o build/mlp --emit-main
./target/release/frugl build examples/tiny/tiny.frugl -o build/tiny --emit-main
./target/release/frugl train examples/tiny/tiny.frugl --save tiny.bin
./target/release/frugl train examples/tiny/tiny.frugl --backend interp
./target/release/frugl train examples/tiny/tiny.frugl --backend metal
./target/release/frugl sample examples/tiny/tiny.frugl --load tiny.bin --prompt "mary "
cargo test --release
```

`cargo test --release` builds and runs every test in about 2 minutes on an
Apple M4, from a clean build with 4 jobs. A debug `cargo test` takes about
50% longer.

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

`build` writes the step as C to `build/mlp`: `mlp.c`, `mlp.h` and
`frugl_rt.h`, and with `--emit-main` also `mlp_main.c`, a small program that
runs the step. It prints the command that compiles them. On macOS:

```
cd build/mlp
cc -std=c99 -O2 -ffp-contract=off mlp.c mlp_main.c -o mlp -lm -pthread -framework Accelerate
./mlp
```

Elsewhere, leave out `-framework Accelerate`. `./mlp -n 3` runs 3 steps,
and the comment at the top of `mlp_main.c` lists its options. Without
`--feed`, the inputs are zero and `lr` is 0, and the driver says so.
With `./mlp -n 3 --scalar lr=0.5` the loss falls.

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

If no plan fits, `plan` fails with an itemised report. That search tries
every plan, so it can take a minute, and frugl says so on stderr after 2
seconds. [docs/memory-planning.md](docs/memory-planning.md) shows the
report and more examples.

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
200 steps in 0.17 s (0.18 s with evaluation), 148783 tokens/s
sample at temperature 0.8:
mpe wamen whe.
and cours the puve athe ilg
...
```

A uniform guess over 30 characters has a loss of ln 30 = 3.40. The held-out
rhymes reach 2.50. The time is for the C backend on an Apple M4. The first run also compiles
the step with `cc`, which takes a few seconds, and later runs reuse it.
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
`crates/frugl-train/src/checkpoint.rs`. A C program from `frugl build
--emit-main` saves and loads its own raw format instead, and each side
says so when given the other's file.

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
VECLIB_MAXIMUM_THREADS=1 ./target/release/frugl train examples/shakespeare/shakespeare.frugl --backend c --threads 1 --save shakespeare.bin
./target/release/frugl sample examples/shakespeare/shakespeare.frugl --load shakespeare.bin --prompt "ROMEO:" --tokens 400 --seed 1
```

On one core of an Apple M4, the 5,000 steps of 12 windows of 64
characters take just under 2 minutes (109 s, or 112 s with evaluation) and
136 MB of memory. The loss falls from 4.21 at the first step (a uniform
guess over 65 characters gives 4.17) to 1.51 on the last training batch
and 1.72 on the held-out text. `sample` then writes:

```
ROMEO:
To me, but mine thine be otes of his spose.

FRIAR LET:
Ay, and had a true, to seek up, the worst
His kips to confey our wife in his lase his moother's
neith valour the king adown mannest already
Did me any bless that that was how she defends!

HERMIONE:
I must of God's heart, sir, but a bed, frumbled.

GLOUCESTER:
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
frugl maps from disk.

`model GPT2 from "gpt2_124M.bin"` sets the params training starts from,
with fresh optimizer state. The file is a frugl checkpoint, a GPT-2 model
file as llm.c's `train_gpt2.py` writes it (f32 or bf16), or a safetensors
file. That includes Hugging Face's GPT-2 `model.safetensors`, so
`model GPT2 from "model.safetensors"` starts from
[openai-community/gpt2](https://huggingface.co/openai-community/gpt2)
directly. The program declares its params in llm.c's order, and frugl
checks every shape against the file. `--load` resumes a checkpoint
instead.

`frugl export gpt2.frugl --load ck.bin -o model.safetensors --hf-gpt2`
writes trained params as a Hugging Face GPT-2 model. Put GPT-2's
`config.json` next to it and `GPT2LMHeadModel.from_pretrained(dir)` loads
it. Without `--hf-gpt2` the file keeps frugl's names. On a batch of 4x64
tokens, frugl's GPT-2 logits from the Hugging Face weights match
transformers' to within 2.2e-4 (the largest logit is 128), and exporting
the downloaded file gives back every tensor bit for bit.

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
The tiny example's matrices are too small to split, so its step time did
not change. The 3.2M numbers are means of 20 steps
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
7. A Metal GPU backend for Apple silicon (in progress), then training
   GPT-2 124M on the GPU.
8. A CUDA backend.

## Contributing

Bug reports, examples and fixes are welcome. See
[CONTRIBUTING.md](CONTRIBUTING.md) for how to build, test and send a pull
request.

## License

Licensed under either the [MIT license](LICENSE-MIT) or the
[Apache License, Version 2.0](LICENSE-APACHE), at your option.
