# Write an AI compiler backend for a new chip

<a id="add-a-backend-for-a-new-chip"></a>
**Give your coding agent the manual of a chip and train a GPT on that chip in its simulator.** Try it on the T24, an
invented chip with a [manual](../examples/new-chip/t24/manual.md) and a
[simulator](../examples/new-chip/t24/chip.c) in one C file. An agent passed all 40 kernel tests in its simulator after
ten minutes and then a tiny GPT learned there for 100 steps.
Run `git clone --depth 1 https://github.com/ambujone/frugl && cd frugl` and give this to your agent there:

> Read docs/add-a-backend.md and examples/new-chip/t24/manual.md. Build the simulator with
> `cc -O2 -ffp-contract=off examples/new-chip/t24/chip.c -lm -o target/chipsim`. Write a backend in
> examples/new-chip/mychip until the kit passes every test, also with `--all`, and trains the tiny GPT.

A finished backend to read is the one for Google's [Coral NPU](../examples/new-chip/coral-npu). An agent wrote it in 22
minutes. It passes every kernel in the public simulator of the chip.

For your own chip you need Rust, the frugl repo, the manual of the chip and the chip or a simulator of it. This page
is for you and for your coding agent.

frugl breaks the training step of a model into two kinds of kernels, loops and matrix products. A backend turns
these two into code for the chip. The kit takes 39 kernels from the training steps of seven real programs, most of
them made smaller, runs your code and shows for each wrong kernel the first wrong number and how many there are. Then
it trains a tiny GPT. With `--all` it runs every kernel of the seven programs, about 3,100.

```sh
cp -r examples/new-chip/template examples/new-chip/mychip
cargo build --release --manifest-path examples/new-chip/mychip/Cargo.toml
cargo run --release -p frugl-kit -- examples/new-chip/mychip/target/release/backend CHIP
```

`CHIP` is the program that runs code on the chip, with its path. If yours takes other arguments, write a small script
around it that starts the simulator with `exec`. The kit runs several tests at once, each in its own process. For a
chip that takes one program at a time, start it with `exec flock /tmp/chip`. The kit gives each call ten minutes.

## What the kit calls

| call | what it has to do |
| --- | --- |
| `backend STEP.fgir KERNEL CODE` | write the code of kernel number `KERNEL` of the step to the file `CODE`, or of all kernels in order if `KERNEL` is `all` |
| `CHIP CODE MEMORY RESULT` | load the file `MEMORY` into the memory of the chip, from byte 0 on or from an address that your backend adds, run `CODE` and write as many bytes to the file `RESULT` |

Both end with exit code 0 and else write what went wrong to stderr. The step of the tiny GPT needs 1.8 MB of memory.
The backend never sees the numbers: it gets the step, and the weights and batches are in `MEMORY`. The template reads
the step, schedules it and plans its memory exactly as the kit does. Keep that part.

## What a kernel is

Read `crates/frugl-sched/src/kir.rs` first. It defines `KernelProgram`, `LoopNest`, `Pass`, `Inst`, `Access` and
`Gemm` and what each one means. A step for `Target::Gpu` has only `Loop` and `Gemm` kernels, so skip `Conv`, `Fetch`,
`Attention`, `factors`, `finite` and `checked`. You may ignore every limit.

`crates/frugl-ir/src/graph.rs` says what each operation does with NaN, signed zeros and rounding,
`crates/frugl-ir/src/math.rs` has the `exp`, `log`, `sin`, `cos`, `tanh` and `pow` of frugl as sums and products, and
`crates/frugl-ir/src/dropout.rs` the random bits.

- **A loop kernel** is a loop nest around one or more passes. A pass is a loop nest too. It loads, computes in
  registers, adds up reductions and stores. A later pass reads the reductions of the ones before it.
- **An access** is an offset plus one stride for each loop index, in elements. It can add an index that the
  kernel has just loaded, as the lookup of a token does.
- **A GEMM** is `C = alpha * A * B + beta * C` with a batch, transposed operands and a stride for each. In
  every training step of the kit `alpha` is 1 and `beta` is 0. End the program with an error for others or support them.
  With `pick` each batch loads an index that says which matrix `B` it reads.
- **Memory** is little endian. An f32 and an i32 take 4 bytes and a bool one byte, 0 or 1. Every buffer starts
  at a multiple of 64 bytes. The memory after the last byte of the step is free for you. The kit has no other
  types.
- **Buffers can share memory.** An update writes over the weight that it reads. Within a kernel a store
  happens after the loads of its own iteration, so keep that order where a load and a store meet.
- **An index can be out of range.** End the program with an error then. The kit tries it with wrong tokens. The
  kernel sometimes loads an index only for this check.
- **Math is in f32.** Only a `wide` sum adds in f64 and an agent passed every test without that. An i32 is only
  subtracted, compared, selected and cast.
- **`pow` needs more digits than an f32 inside.** AdamW computes `1 - 0.999^t`, so keep the logarithm in two f32
  and give both to `exp`.
- **Vectors.** `KernelProgram::splits` with `uniform` false says if the iterations of a loop nest may run side by side.
  Those of its last `ordered` outer loops still run in order. `overlap` says if the buffers of two accesses share
  memory and `affine` gives the address of an access and its strides in bytes.

## The order that works

1. Write an encoder for the instructions of the chip and run a first program of a few instructions by hand.
   A simulator can differ from the manual, so try the instructions that you need on NaN, infinity, zero and the
   smallest numbers, conversions out of range, the rounding and vector lanes that are off but have a wrong address.
2. Write a slow path that is right for every kernel: one element at a time, straight from the Kernel IR.
   Every test can pass on it.
3. Run the kit after every change. From the root of the repo `target/release/frugl-kit BACKEND CHIP 7 12` runs only
   tests 7 and 12. When the 39 pass, add `--all`: it names every wrong kernel and leaves out the right ones.
   If a sum that nearly cancels is off by a hair, add its elements in two f32.
4. Train: `target/release/frugl-kit BACKEND CHIP --steps 100`.
5. Make the kernels that take the most time fast, GEMMs first. The kit tells you if they stay right.
6. Compare your division, `exp`, `log`, `pow` and the others with `math.rs` on many numbers, NaN and infinity too.
   A training step reaches few of them.

## What passes

- An f32 that a kernel stores is within 1e-5 of the right one, relative to the largest value of its buffer.
  The tests of frugl's C backend ask for the same. An i32 and a bool are equal.
- An update in place changes each element by the right amount, within 0.1% of the largest change.
- Every element that the kernel stores is there. The kit fills it with a NaN before, unless the kernel reads it.
- Every byte that the kernel does not store stays as it was.
- The first loss of the tiny GPT is within 1e-5 of the interpreter's and each gradient within 1e-4 of its
  largest element. Later losses are within 1e-3. The first step changes every weight and every state by the right
  amount, within 1% of the largest change. It skips weights with a gradient below 1% of the largest.

`kit-out/7` has the files of test 7: the step, the kernel and its buffers as text in `kernel`, your code, the
memory before, your result and the right one in `right`. `--seed 2` runs everything with other weights and batches.

## Give your own chip to your coding agent

> Read docs/add-a-backend.md in the frugl repo and manual.md of my chip. `chipsim` runs its code. Write a backend
> in examples/new-chip/mychip until the kit passes every test, also with `--all`, and trains the tiny GPT.
