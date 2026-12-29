# What is in frugl

This page lists what each crate does, how the results are checked and the
order in which frugl was built. [How frugl compiles a training step](how-it-works.md)
follows one program through the stages.

## Status

Pre-alpha. The language front end, the intermediate representation, a
reference interpreter, reverse-mode autodiff, a C backend and a memory
planner exist today. The C backend fuses single-use elementwise ops into the
op that reads them, runs elementwise loops over the same elements as one
loop and updates params and optimizer state in place. The
planner reuses memory, recomputes activations and, where a program allows
it, stores activations in bf16 or f16 and optimizer state in int8 to fit
a budget. `frugl train` runs the generated C by default, frugl's own kernels
on a computer without a C compiler, the interpreter
with `--backend interp`, on Apple silicon the GPU with
`--backend metal`, an NVIDIA GPU with `--backend cuda` and a Vulkan
driver with `--backend vulkan`. Metal runs
every example. It is faster than the C backend on the 3.2M-param GPT and
GPT-2 124M and slower on the tiny model.

## The crates

frugl is about 67,000 lines of Rust (not counting tests, comments and blank
lines) with no third-party crates. It calls the system C compiler, if there
is one, plus Accelerate on macOS. Every stage prints its output (`frugl lower`, `grad`,
`plan` and `build`).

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
  `crates/frugl-train/tests/models/llama.frugl` a small Llama.
  It also formats a program and tells an editor the shapes of one that is
  half typed, for `frugl fmt` and `frugl lsp`.
- `frugl-autodiff`: reverse-mode autodiff on Graph IR (VJP rules, the
  vector-Jacobian product that is each op's backward step, for every
  forward op except `put_along_axis`, which fills the cache of a model that
  generates text), [gradients of gradients](how-it-works.md#gradients-of-gradients),
  param split for
  stacked per-layer params and step assembly. A program's own optimizer
  step is copied for every param. `.fgir` graphs, which have no optimizer,
  use the built-in SGD or AdamW.
- `frugl-train`: the training loop, in the interpreter or through the
  generated C step loaded as a shared library. It reads a train
  block's `.txt` data as one token per character and its `.bin` data as
  GPT-2 tokens in llm.c's format, draws random windows from a seed and
  evaluates on the source the `eval` clause names. Evaluation and
  sampling with the generated C step run in the step's arena, on its
  params, so they add no copy of them. It starts from the
  params of a `model ... from` file, a frugl checkpoint or an llm.c GPT-2
  model file. It saves and resumes checkpoints, and generates text with a
  temperature and a seed in either backend, from a prompt. Models trained
  on text read it as characters. Models trained on token files need a
  tokenizer, which turns tokens into text and a prompt into tokens:
  llm.c's GPT-2 tokenizer file or a Hugging Face `tokenizer.json` with a
  byte-level or SentencePiece BPE model. A safetensors file loads by the
  tensor names that the program's params give with `from`.
- `frugl-kit`: the test of a new backend. It takes the kernels of the
  training steps of seven programs, runs the backend's code on the chip or its
  simulator and compares every byte of the memory
  ([Add a backend](add-a-backend.md)).
- `frugl-sched` and `frugl-codegen-c`: a Kernel IR, a scheduler that turns
  views into strides instead of copies and a C99 emitter. The generated step
  runs in one caller-supplied arena (a single block of memory that holds
  every buffer) and uses Accelerate's `cblas_sgemm` on macOS, that of
  OpenBLAS on Linux when it is installed, or a portable GEMM (general
  matrix multiply) otherwise. The portable GEMM splits large
  products over the thread pool by tiles of the output, so its results do
  not depend on the thread count. With it a small GPT trains for 50 steps to
  the same bits as in the interpreter.
- `frugl-kernels`: runs a Kernel IR program on the CPU without a C compiler,
  with kernels that are compiled with frugl. It gives the same bits as the
  interpreter and as the C with the portable GEMM. It can also call the
  `cblas_sgemm` of a library, which adds in its own order.
- `frugl-codegen-metal`: the Metal backend for Apple silicon. It runs the
  kernels the GPU supports with Metal and the others with the C backend,
  on the same arena, so a model has the C backend's API and layout.
- `frugl-codegen-cuda`: the CUDA backend for NVIDIA GPUs. It emits one
  `.cu` file per model, which `nvcc` or NVRTC compiles. Every kernel runs on the
  GPU, on a copy of the arena in device memory. A GEMM is a cuBLAS
  call, or, when its output has at most 8 rows, a kernel that reads the
  weights once at the speed of memory. The same file also compiles as C
  that runs the kernels on the CPU, which is how the tests run without a
  GPU.
- `frugl-codegen-wgsl`: the WebGPU backend for web pages. It writes the
  kernels as WGSL and a table of what to run in order, and
  `frugl build --target webgpu` puts both in the `.wasm` file of the model.
  Its `spirv` module compiles the same WGSL to SPIR-V for `--backend vulkan`,
  where a kernel reaches the arena by its address. `frugl-train` opens the
  Vulkan driver when the program runs.
- `frugl build --target c` writes the model that predicts as one C file for a
  microcontroller, in `chip.rs` of `frugl-codegen-c`. It keeps the kernels of
  the C backend and leaves out the thread pool, the packing of GEMMs and the
  math library. The weights are constants and the planner places every other
  value at a multiple of 4 bytes.
- `frugl-plan`: a memory planner for the generated step. It packs buffers
  that are never live at the same time into the same memory, runs each
  optimizer update as soon as its gradient is complete and lets elementwise
  kernels write over inputs that die in them. A verifier checks every
  layout and that the kernels still compute what the scheduler's order
  does. Under a budget it also recomputes activations and, where the
  program allows it, stores activations in bf16 or f16 and optimizer state
  in int8. Tests check that each of these gives the same bits in the
  interpreter and in C, that recomputation does not change results and
  that lower precision ends close to the f32 losses. On CUDA it can also
  let frozen weights, optimizer states and gradients wait in host memory. See
  [memory-planning.md](memory-planning.md).
- `frugl-image`: reads the PNG and JPEG files that a model is asked about and
  resizes the pictures. It has no unsafe code. It checks sizes before it
  takes memory, and a damaged file gives an error. Its pixels are those of
  Pillow, and those of torchvision after a resize.
- `frugl`: a command-line tool that checks `.frugl` programs, lowers them to
  `.fgir`, checks, prints and runs `.fgir` files, derives a training step
  from a forward graph with `frugl grad`, plans its memory with
  `frugl plan`, compiles a step to C with `frugl build`, trains a program
  with `frugl train` and generates text from a checkpoint with
  `frugl sample`. `frugl help` lists the commands and options.
- `frugl-web`: the interpreter and the planner compiled to WebAssembly for
  the [browser demo](https://ambujone.github.io/frugl/) in `docs/`.
  `scripts/build-web.sh` rebuilds it.

## How it is checked

[What frugl checks, tests and trusts](trust.md) says in plain words what this
covers and what it does not.

- The backward rules are checked against central differences. A cast to bf16
  rounds, so the test of its rule only checks that the gradient is cast back.
- Every `frugl train` checks its own work first. `frugl_front::shrink` makes a
  small copy of the program and `frugl_train::check_program` compares its
  gradients, updates, plan and C with the interpreter. The same check runs on
  random programs in `crates/frugl-train/tests/selfcheck.rs`.
- With the portable GEMM the generated C trains a small GPT for 50 steps to the
  same bits as the interpreter. Some tests of single ops ask for the same bits
  and others allow a relative difference of 1e-5.
- A step on a CPU calls no math function of the system's C library, whose last
  bit differs between systems and processors. `exp`, `log`, `sin`, `cos`, `tanh`
  and `pow` are frugl's own, the same sums, products and quotients in C and in
  the interpreter, so the bits are [the same on every
  computer](train-here-finish-there.md). `exp` is within 1.03 ulp of the true
  value and a compiler turns its loops into vector code.
  A power of 2 is a multiply and one of -1 a division in C and in the
  interpreter, and a power of 1 is the value.
- Plans that reuse memory or recompute activations give the same bits as a
  plan with no reuse.
- Loaded with the GPT-2 124M weights, frugl matches llm.c's reference
  check (see [Checked against llm.c](llmc-check.md)).
- CI runs the tests on macOS, Linux and Windows. On macOS that includes the
  Metal tests: the tiny model and the 3.2M-param GPT train on the GPU with
  losses close to the interpreter's and the C step's. The CUDA tests run on all
  three with the step compiled as C. `scripts/kaggle-cuda.sh` runs them with
  `nvcc` on a Kaggle GPU. That is done by hand, not in CI.

## Built so far

The roadmap items that are done, in order:

1. Baseline: time llm.c's `train_gpt2` (GPT-2 124M, CPU) on an Apple M4.
   This is the speed reference for the generated C (see
   [Checked against llm.c](llmc-check.md)).
2. Kernel IR: fused loop nests and GEMM calls over flat buffers.
3. Front end for the `.frugl` language, producing Graph IR.
4. Reverse-mode autodiff on Graph IR, checked with the gradient checker.
5. Fusion and a first C backend, checked against llm.c's GPT-2 reference
   numbers.
6. The memory planner: liveness, buffer packing, in-place updates,
   recomputation and lower-precision storage under a byte budget.
7. A Metal GPU backend for Apple silicon that runs every example,
   GPT-2 124M included.
8. A CUDA backend for NVIDIA GPUs, checked on a Tesla T4 with the tiny
   model, the 3.2M-param GPT and a GPT-2 124M step.
9. A Vulkan backend, checked on an NVIDIA T4 and on Mesa's driver for the
   processor. AMD and Intel cards are untested.

## What is next

The aim is to become a language people pick to write and train LLMs.
Also planned: faster Metal kernels and larger models from Hugging Face.

An AI assistant needs no server to ask frugl if a training fits on your Mac: it
runs `frugl fit`, which plans the step from the model's config.json. `frugl
skill` prints a [page](skills/frugl/SKILL.md) that teaches a coding agent to
make, train and score a small model.
