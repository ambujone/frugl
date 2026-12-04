# frugl

frugl is meant to become a small language and compiler for training tiny
transformer language models on CPUs and small boards. The goal is that you
describe the model, the loss and the optimizer in about 80 lines, and the
compiler derives the backward pass, fuses kernels, plans every byte of memory
the training step needs and emits plain C99. The planned feature that sets it
apart is a memory budget: you state how much memory the step may use, and the
compiler either proves at compile time that it fits (using recomputation,
in-place updates and, where you allow it, lower-precision storage) or rejects
the program with an itemised report.

## Status

Pre-alpha. The language front end, the intermediate representation, a
reference interpreter, reverse-mode autodiff, a first C backend and a first
memory planner exist today. The C backend emits one kernel per op. There is
no fusion yet, and the planner only reuses memory. It does not recompute
values or change storage types. `frugl train` trains the tiny example in
the interpreter.

What works:

- `frugl-ir`: the Graph IR (static-shape SSA tensor ops with documented
  semantics for every op), a validator for its invariants, and the `.fgir`
  text format, which prints and parses back to an identical graph.
- `frugl-interp`: an interpreter that runs any valid graph in f32 or f64, and
  a central-difference gradient checker.
- `frugl-front`: the front end for `.frugl` programs. It checks names,
  shapes and dtypes, and lowers a program's loss to a forward graph by
  monomorphising and inlining every call and unrolling static loops.
  `examples/gpt2-124m/gpt2.frugl` is GPT-2 124M with AdamW, and
  `examples/tiny/tiny.frugl` the same model at toy size.
- `frugl-autodiff`: reverse-mode autodiff on Graph IR (VJP rules for every
  forward op, each checked against central differences), param split for
  stacked per-layer params, and step assembly. A program's own optimizer
  step is copied for every param. `.fgir` graphs, which have no optimizer,
  use the built-in SGD or AdamW.
- `frugl-train`: the training loop in the interpreter. It reads a train
  block's `.txt` data as one token per character, draws random windows from
  a seed, and evaluates on the source the `eval` clause names.
- `frugl-sched` and `frugl-codegen-c`: a Kernel IR, a scheduler that turns
  views into strides instead of copies, and a C99 emitter. The generated step
  runs in one caller-supplied arena and uses Accelerate's `cblas_sgemm` on
  macOS or a portable GEMM elsewhere. With the portable GEMM it matches the
  interpreter bit for bit on every test graph.
- `frugl-plan`: a memory planner for the generated step. It finds when each
  transient buffer is live in the kernel order and packs the buffers into
  one arena with greedy-by-size best fit, so buffers that are never live at
  the same time share memory. A verifier checks every layout for overlap,
  alignment and arena bounds. With the portable GEMM, the planned build
  gives bit-identical results to a build without reuse.
- `frugl`: a command-line tool that checks `.frugl` programs, lowers them to
  `.fgir`, checks, prints and runs `.fgir` files, derives a training step
  from a forward graph with `frugl grad`, plans its memory with
  `frugl plan`, compiles a step to C with `frugl build`, and trains a
  program in the interpreter with `frugl train`.

For the GPT-2 124M step at B=4, T=64 with AdamW, `frugl plan` reports
1.39 GiB of persistent memory (params and AdamW state) and 1.41 GiB of
transient memory, down from 10.05 GiB without reuse.

## Quickstart

Requires a Rust toolchain (edition 2024). `frugl build` output also needs a
C99 compiler. There are no other dependencies.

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
If the program sets a `budget` and the planned step does not fit, it fails
and lists what is live at the peak. `build` uses the planned layout, and
`--no-reuse` gives every buffer its own memory instead.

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
```

A uniform guess over 30 characters has a loss of ln 30 = 3.40. The held-out
rhymes reach 2.50. The time is for f64 in the interpreter on an Apple M4.
Options set the steps, the seed, another text file, f32 and greedy sampling
(`--sample N`).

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

1. Baseline: time llm.c's `train_gpt2` (GPT-2 124M, CPU) on an idle Apple M4.
   This is the speed reference for the generated C.
2. Kernel IR: fused loop nests and GEMM calls over flat buffers.
3. Front end for the `.frugl` language, producing Graph IR (forward pass
   done).
4. Reverse-mode autodiff on Graph IR, checked with the gradient checker.
5. Fusion and a first C backend, checked against llm.c's GPT-2 reference
   numbers.
6. The memory planner: liveness, buffer packing, in-place updates,
   recomputation and lower-precision storage under a byte budget (liveness,
   packing and the budget check done).

## License

Licensed under either the [MIT license](LICENSE-MIT) or the
[Apache License, Version 2.0](LICENSE-APACHE), at your option.
