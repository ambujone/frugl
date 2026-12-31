# How frugl compiles a model

frugl is a compiler. A `.frugl` program names a model, a loss, an
optimizer and the data to train on. frugl turns it into one training step:
an ordered list of kernels that read and write one block of memory,
emitted as C, as Metal for Apple GPUs or as CUDA for NVIDIA GPUs. This
page is a map of that path. For each stage it names the crate and the
files that own it and the command that prints what it makes.
[How frugl compiles a training step](how-it-works.md) follows one line of
the tiny GPT through the same stages in more detail.

## The pipeline

```mermaid
flowchart TD
    src[".frugl source"] -->|"frugl-front: parse, check, lower"| fwd["forward graph (Graph IR)"]
    fwd -->|"frugl-autodiff: backward pass, optimizer update"| step["step graph (Graph IR)"]
    step -->|"frugl-plan: order, recompute, lower precision"| step2["rewritten step graph"]
    step2 -->|"frugl-sched: fusion, views as strides"| kir["Kernel IR"]
    kir -->|"frugl-plan: in-place updates, liveness, packing"| lay["Kernel IR and arena layout"]
    lay --> c["frugl-codegen-c: C99"]
    lay --> own["frugl-kernels: runs without a C compiler"]
    lay --> metal["frugl-codegen-metal: Metal and C"]
    lay --> cuda["frugl-codegen-cuda: CUDA"]
    lay --> wgsl["frugl-codegen-wgsl: WebGPU"]
    fwd -.-> interp["frugl-interp: runs any graph"]
    step -.-> interp
```

There are two IRs. The Graph IR holds tensor ops with static shapes. The
Kernel IR holds loop nests and matrix products over flat buffers. Each
code generator reads a Kernel IR program and the arena layout that the
planner made for it.

## The example

This is the character model from the
[language reference](language.md#a-complete-program) without its bias and
at toy sizes, so the output stays short. Save it as `bigram.frugl`:

```rust
// Each character predicts the next one through a small hidden layer.
const V = 8;  const C = 4;
const B = 2;  const T = 3;

model Bigram {
  param emb:   f32[V, C] = normal(0.1);
  param out_w: f32[V, C] = normal(0.1);
}

fn forward(m: Bigram, idx: i32[B, T]) -> f32[B, T, V] {
  return tanh(m.emb[idx]) @ m.out_w.T;
}

optimizer SGD(lr: f32) {
  step(p, g, t) {
    p = p - lr * g;
  }
}

train bigram {
  model     Bigram;
  data      train = tokens("chars.txt", B, T);
  loss      mean(cross_entropy(forward(model, batch.idx), batch.tgt));
  optimizer SGD(lr = 0.5);
  steps     100;
}
```

The forward graph from `frugl lower bigram.frugl` has 11 nodes:

```
param emb: f32[8,4] = normal(0.1)
param out_w: f32[8,4] = normal(0.1)
input idx: i32[2,3]
input tgt: i32[2,3]

%0 = input(idx) : i32[2,3] loc("fwd", span=0:428..472)
%1 = input(tgt) : i32[2,3] loc("fwd", span=0:428..472)
%2 = param(emb) : f32[8,4] loc("fwd", span=0:148..151)
%3 = gather(%2, %0, axis=0) : f32[2,3,4] loc("fwd/forward", span=0:293..303)
%4 = tanh(%3) : f32[2,3,4] loc("fwd/forward", span=0:288..304)
%5 = param(out_w) : f32[8,4] loc("fwd", span=0:188..193)
%6 = matmul(%4, %5, tb) : f32[2,3,8] loc("fwd/forward", span=0:288..316)
%7 = softmax_xent(%6, %1, classes=8) : f32[2,3] loc("fwd", span=0:490..541)
%8 = reduce_sum(%7, axes=[0,1]) : f32[] loc("fwd", span=0:485..542)
%9 = const(6.0) : f32[] loc("fwd", span=0:485..542)
%10 = div(%8, %9) : f32[] loc("fwd", span=0:485..542)

output loss = %10
```

`m.emb[idx]` became a `gather` and `.T` became the `tb` flag of the
matmul. `cross_entropy` became the fused `softmax_xent` op and `mean` a sum
divided by 6, the number of tokens in a batch. Each `loc` gives the scope
and the byte span in the source.

`frugl grad bigram.frugl` appends the backward pass and the update. Some
of its 34 nodes:

```
%19 = matmul(%18, %17, ta) : f32[8,4] loc("bwd/forward", phase=bwd, span=0:288..316)
...
%20 = const(1.0) : f32[2,3,4] loc("bwd/forward", phase=bwd, span=0:288..304)
%21 = mul(%4, %4) : f32[2,3,4] loc("bwd/forward", phase=bwd, span=0:288..304)
%22 = sub(%20, %21) : f32[2,3,4] loc("bwd/forward", phase=bwd, span=0:288..304)
%23 = mul(%16, %22) : f32[2,3,4] loc("bwd/forward", phase=bwd, span=0:288..304)
%24 = scatter_add(%23, %0, axis=0) : f32[8,4] loc("bwd/forward", phase=bwd, span=0:293..303)
...
%32 = mul(%31, %19) : f32[8,4] loc("update/out_w", phase=update, span=0:376..382)
%33 = sub(%30, %32) : f32[8,4] loc("update/out_w", phase=update, span=0:372..382)
...
update out_w = %33
```

`%19` is the gradient of `out_w`, with the 2x3 batch folded into 6 rows.
`%20` to `%23` are the backward rule of `tanh`: the incoming gradient
times `1 - y*y`, where `y` is the output `%4`. The rule for `gather` is `scatter_add`, which gives the gradient of
`emb`. `%32` and `%33` are the SGD template `p - lr * g` copied for
`out_w`.

`frugl build bigram.frugl -o out` plans the memory, schedules the step and
writes `out/bigram.c`. Each kernel has a comment:

```
/* k0 fwd/forward (fwd): gather f32[2,3,4] + tanh f32[2,3,4], node %8 %9 */
/* k1 fwd/forward (fwd): matmul f32[2,3,8], node %11 */
/* k2 fwd (fwd): softmax_xent f32[2,3], node %12 */
/* k3 fwd (fwd): reduce_sum f32[], node %13 */
/* k4 fwd (fwd): div f32[] + div f32[], node %15 %17 */
/* k5 bwd (bwd): softmax_xent_bwd f32[2,3,8], node %20 */
/* k6 bwd/forward (bwd): matmul f32[2,3,4], node %21 */
/* k7 bwd/forward (bwd): matmul f32[8,4], node %24 */
/* k8 update/out_w (update): mul+sub f32[8,4], node %25 %26 */
/* k11 update/emb (update): mul+sub f32[8,4], node %32 %33 */
/* k9 bwd/forward (bwd): mul+sub+mul f32[2,3,4], node %28 %29 %30 */
/* k10 bwd/forward (bwd): scatter_add f32[8,4], node %31 */
```

The 34 nodes became 12 kernels. Reshapes, broadcasts and constants turned
into strides and literals, and the backward rule of `tanh` is one loop,
k9. The planner rewrote the graph before scheduling, so node numbers
differ from `frugl grad`. It moved the update of `out_w` (k8) up to
just after k7, which computes its gradient, and k6, the last kernel that
reads the old weight:

```c
/* k8 update/out_w (update): mul+sub f32[8,4], node %25 %26 */
/* k11 update/emb (update): mul+sub f32[8,4], node %32 %33 */
FRUGL_KERNEL void k8_loops(float *restrict b0, const float *restrict b1, const float *restrict b2)
{
    for (ptrdiff_t i0 = 0; i0 < 8; i0++) {
        for (ptrdiff_t i1 = 0; i1 < 4; i1++) {
            float r0 = b0[i0 * 4 + i1];
            float r1 = b1[0];
            float r2 = b2[i0 * 4 + i1];
            float r3 = r1 * r2;
            float r4 = r0 - r3;
            b0[i0 * 4 + i1] = r4;
        }
    }
}

FRUGL_KERNEL void k8(uint8_t *A_, const ptrdiff_t *o_)
{
    k8_loops((float *)(A_ + o_[0]), (const float *)(A_ + o_[1]), (const float *)(A_ + o_[2]));
}
```

The update of `emb` (k11) runs the same loops on other buffers, so the two
kernels share this function. Each passes its own offsets in the arena,
which the table `at_` holds:

```c
    /* k8 */ 192, 960, 768,
    /* k11 */ 64, 960, 320,
```

k8 writes `out_w` in place, at offset 192 of the arena, and reads `lr`
with stride 0. `frugl plan bigram.frugl` reports both updates written in
place and 768 bytes of transient buffers instead of 1600, because buffers
that are never live at the same time share memory.

## Front end

`compile` in `crates/frugl-front/src/lib.rs` runs four steps:

- `lex.rs` makes tokens.
- `parse.rs` is a recursive descent parser that builds the AST of `ast.rs`.
- `check.rs` runs the checks that need no shapes: duplicate definitions,
  unknown names, the placement of `return` and the rules for shape
  variables in signatures.
- `lower.rs` evaluates the program with concrete shapes. Each call binds
  its shape variables from its arguments, gets its own copy for those
  shapes and is inlined. Static `for` loops are unrolled. Shape and dtype
  errors name real dims, with a note on the call that bound them.

`train.rs` lowers the `train` block to the forward graph and the
optimizer's `step(p, g, t)` to a template for one scalar param
(`frugl lower --step` prints it). Every node keeps its source span, a
scope path such as `fwd/forward/l1/gelu`, its layer and its phase. Later
stages use them to name kernels, report memory and group layers.

A step that declares the type of its param, as in
`step[M, N](p: f32[M, N], g, t)`, is lowered once for each type of param
it updates. `frugl grad` prints the step of every param.

## Graph IR

`crates/frugl-ir` holds tensor ops in SSA form (each value is assigned
once), in topological order, with static shapes. `graph.rs` documents
every op on `Op`. Elementwise ops never broadcast on their own and there
is no dtype promotion. `validate.rs` checks the invariants and `text.rs`
defines the `.fgir` text format, which prints and parses back to the same
graph.

You can write a graph by hand and run it.
[mlp.fgir](compiler/mlp.fgir) is a network of two layers with its backward pass
and one SGD step. [mlp_forward.fgir](compiler/mlp_forward.fgir) has only the
forward pass and `frugl grad` adds the rest. Get both with
`git clone --depth 1 https://github.com/ambujone/frugl && cd frugl`:

```
frugl run docs/compiler/mlp.fgir --set x=1,2,0,0,-1,1 --set y=7,1.5,1,2 --set lr=0.5
frugl grad docs/compiler/mlp_forward.fgir --opt sgd
```

[The commands](commands.md#look-inside-a-training-step) shows what they print.

## Autodiff

`crates/frugl-autodiff` is reverse mode and source to source: the backward
pass is ordinary graph nodes, so later stages see one graph. `build_step`
makes the training step. `split.rs` splits a stacked param, such as one
weight tensor for all layers, into per-layer views when each layer reads
just its own slice. `sweep.rs` walks the graph backwards and `rules.rs`
gives each op's backward rule (its vector-Jacobian product), each checked
against central differences in the tests. `template.rs` copies the
optimizer template for every param. `gather.rs` adds up the gradients of
`accumulate` batches, weighs each batch by its targets if the loss divides by
how many count and clips the sum by global norm when the train block asks.

## Kernels

`crates/frugl-sched` lowers a step graph to Kernel IR (`kir.rs`). A kernel
is a `LoopNest`, whose body runs passes of inner loops, or a `Gemm`, a
batched matrix product. Memory is addressed by an offset plus one stride
per loop index.

`schedule.rs` makes one kernel per computing op. An elementwise op read
once, by an elementwise op, a reduction, a softmax, a causal mask, a
dropout, a concat or a pad, is fused into its reader's loop. So is a pad
that an elementwise op reads: the reader's kernel gets a pass for each box
in which every pad is its argument or zeros. The gradient of the two
halves that RoPE turns is one such kernel. Views (reshape, permute,
broadcast and slice) become strides. `Target::Gpu` writes kernels whose outer iterations do not write the same
memory, so many threads can run them. Both targets give the same bits.
`Target::Cuda` is `Target::Gpu` with three exceptions. The first is in the
GEMMs. A matmul that only an add reads adds its products to the other
operand where an earlier GEMM stored it, and a constant that scales an
operand read only by matmuls scales the GEMM's products instead. A LoRA
step has both. The last bits of such a sum differ from the add's, as those
of cuBLAS already do.

The second keeps every bit and stores fewer values, most of them in
attention. The softmax computes the mask and the scale of its scores. The
gradient of a softmax is computed with its mask and scale in one kernel,
which sums over each row first. A sum over at most 8 stored elements, such
as that of the gradients of a key head that several query heads read, is
added up in the elementwise kernel that reads it. `copies.rs` then drops a
copy that an earlier kernel already made. It also drops one that only
changes the order in which a loop kernel could have stored its result. A
layer of grouped-query attention then runs 6 kernels besides its matmuls
and RoPE where it ran 11.

The third is for small products, which take an NVIDIA GPU less
time than starting their GEMM. `join.rs` finds the matmuls of one value
with several small matrices that the step trains, such as the LoRA layers
of a block that read the same value. Their products run as one GEMM over
a copy of the matrices one below the other. The params stay in their own
buffers, so saved files keep their form. The gradients of the matrices
run as one GEMM too and so do their parts of the gradient of the value.
That needs every reader of a gradient to come after the last of them, so
`remat.rs` places the updates of these matrices there. In a layer that a
budget makes the step compute again, only the first products are joined.

## Memory planning

`crates/frugl-plan` places every buffer in one arena. `fit.rs` runs the
passes in this order:

1. When the budget calls for it, `pieces.rs` computes the head and the loss
   for a few rows of tokens at a time and `cut.rs` picks which forward values
   to keep for the backward pass by a minimum cut. If no such plan fits,
   `stops` in `cut.rs` finds where to cut a layer into short stretches that
   the backward pass recomputes one at a time. If that does not fit either,
   `rows.rs` computes large attention for some rows of queries at a time and,
   on CUDA, `host.rs` keeps the values for the backward pass in host memory.
2. `remat.rs` rewrites the graph with those recomputations and moves each
   optimizer update up to just after its gradient is complete. For CUDA it
   waits for the gradients that one GEMM computes together with its own.
3. With an `allow` line, `lower.rs` stores forward values in bf16 or f16
   and `quant.rs` stores optimizer state in int8.
4. The scheduler runs on the result.
5. `inplace.rs` makes updates write params and optimizer state in place
   when no later kernel reads the old value.
6. `live.rs` gives each buffer a live interval. `pack.rs` packs buffers
   from largest to smallest, each into the smallest gap that fits.
   `verify.rs` shares no code with them. It replays the step on the final
   plan and fails if a kernel reads transient bytes that another value was
   written over.

Under a budget the search tries plans in order of extra work and keeps the
earliest one that fits. `frugl fit MODEL` runs the same planner on the
program that `frugl new` writes from a Hugging Face config.json, so it
can tell whether a fine-tune fits before any weights download.
[memory-planning.md](memory-planning.md) has the details.

## Code generation

`crates/frugl-codegen-c` writes the kernels as C functions (`emit.rs`,
`expr.rs`). Every buffer is a constant offset into the arena, after a
64-byte header. Kernels that run the same loops on other buffers, such as
those of the layers of a model, share one function and pass it their
offsets, so the C compiler has less to compile. The loops get the buffers
as `restrict` pointers, so the compiler knows that they are apart. `frugl_sgemm` in `frugl_rt.h` calls Accelerate on macOS
and OpenBLAS on Linux when it is installed. Otherwise it runs a portable
GEMM. Its threads share one packed block of the second matrix and take small
tiles of the output one after another. On x86-64 Linux it uses AVX2 or AVX-512
when the C is compiled for them.

Next to a library, a product with bf16 weights, as those of a frozen model, runs
in the tiles of AMX if the processor has them (`frugl_amx_run`). An AMX
instruction multiplies bf16 by bf16. The weights are exact in it. Each value of
the other matrix becomes the sum of three bf16 values, which hold all 24 bits of a
float. So the products are exact and the sums round as f32 does. A value under
2^-126 counts as 0.
The program asks the processor at the first such product, so the same file runs on
one without AMX. `-DFRUGL_NO_AMX` leaves the tiles out.

`conv2d` and its two gradients read the pixels where they lie. A small kernel
keeps the sums of 14 outputs in registers, or of 6 without AVX-512 on x86-64,
each for two vectors of channels. Each sum adds in the order of the
interpreter, so with the portable build its bits depend on neither the threads
nor the width of the vectors. A thread copies only a block of the gradient of
the output at a time, so a large image needs no large buffer. On macOS they run
as GEMMs of blocks of unfolded images (im2col). So they do with compilers other
than GCC and Clang and next to OpenBLAS if the C is compiled without FMA.

`frugl train` compiles the C with `cc -O2 -ffp-contract=off` and with flags
that let the compiler vectorize more loops and change no result, keeps
the library in `~/.cache/frugl` and loads it with `dlopen`
(`crates/frugl-train/src/native.rs`). Finding OpenBLAS runs `cc` a few
times, so the cache also remembers the library that was found. A step in
the cache that still loads with it starts at once, and a step that has
to compile looks for the library again. On Linux it compiles at the same
time with the library whose file `cc` finds, and once more if the search
gives another. After a run whose search gave another, the next one searches
first. Evaluation runs the functions of the step for all kernels that they
have in common, on the same threads (`emit_library`). The models that write
text are a library of their own. It compiles when a run first writes text,
before the first step with `--sample-every-eval` or, on an NVIDIA GPU, while
the step trains. A step compiles on every
performance core: its functions are split into files of at least 16 KB of
C on Linux, 64 KB on other systems or 512 KB for Metal and CUDA, and one
`cc` per core compiles them at the same time, at most 6 (`FRUGL_JOBS`
sets how many). With Accelerate or the portable GEMM one more file
defines the GEMMs of `frugl_rt.h` for all of them, so each part compiles
only its own functions. So it does with a library such as OpenBLAS if the
step has matmuls of bf16, q8 or q4 weights. A part with a matmul of few rows
keeps its own GEMMs there. Without such weights each part holds its own calls
of the library. One more `cc` links them into the library.

### Without a C compiler

`crates/frugl-kernels` runs the same Kernel IR in the same arena when there is
no `cc`. Each instruction of a loop has a piece of code that is compiled with
frugl. A loop runs its instructions one after the other on up to 1,024
elements at a time, so picking the piece is shared by all of them
(`loops.rs`). Several short rows go together if they do not depend on each
other. A matrix product packs B once for all threads and computes blocks of 6
rows and 16 columns in registers (`gemm.rs`). A convolution and its two
gradients keep the sums of 6 elements of 16 channels there and read one packed
copy of the filters (`conv.rs`). On x86-64 all of them use AVX2 if the
processor has it, and with AVX-512 a matrix product has blocks of 12 rows and
32 columns. No machine code is written at run time. Every sum adds in the
interpreter's order, so the bits are those of the interpreter and of the C with
the portable GEMM.

If the computer has Accelerate or OpenBLAS, frugl loads it (`own.rs` in
`crates/frugl-train`) and `blas.rs` hands it the matrix products in
blocks. Where dot products are faster, as for the next token of a sampler, it
computes these instead. The library adds in an order of its own, so the bits
are then those of the library. `--portable-gemm` keeps to frugl's own product.

### On a GPU

`crates/frugl-codegen-metal` is the Metal backend. It takes a program
scheduled for `Target::Gpu`. `order.rs` sorts kernels by dependency level,
`merge.rs` merges elementwise kernels over the same loops, such as those
that update a weight and its optimizer state, and joins kernels over the
same rows, such as the three of a norm and the four of its gradient, into
one kernel with a threadgroup per row. `group.rs` puts small kernels that
wait for each other into one threadgroup. `lib.rs` picks how each kernel maps to threads. A GEMM
runs as 64x64 tiles on the GPU's 8x8 matrix units, or as matrix-vector
products when C has at most 8 rows.
`metal.rs` writes the Metal source and an Objective-C host that compiles
it at run time. Kernels take buffer offsets as arguments, so the same op
in every layer shares one Metal function. Kernels the GPU does not run
stay C functions on the same arena.

`crates/frugl-codegen-cuda` writes one `.cu` file. It folds index buffers
into their readers (`iota.rs`) and merges kernels as the Metal backend
does. `rows.rs` then joins the kernels over the same rows, such as the
three of a norm and the four of its gradient, into one kernel with a
block per row. Small kernels are grouped as on Metal. `passes.rs` runs the
parts of such a kernel that go over the same elements as one loop, so a
value stays in a register from one to the next. A GEMM is a cuBLAS
call or a kernel from `gemv.rs` when C has few rows. cuBLAS gets bf16, q8
and q4 weights widened a slice at a time to f32. When the model reads a
prompt or trains it gets them and the other operand in f16, but for the q8
weights of a training step (`Widen`). `nvcc` builds it with
`--fmad=false` so the kernels round like the C backend's. The `.cu` files
of a step compile at the same time, like the parts of a C step. The library
NVRTC of the toolkit or of a Python package compiles the kernels in frugl's
own process (`crates/frugl-train/src/nvrtc.rs`), which takes less time than
`nvcc`, and `cc` the host code, which then calls the
NVIDIA driver through `frugl_driver.h`. `nvcc` of the toolkit compiles both
for GPUs of different kinds and if `NVCC_PREPEND_FLAGS`,
`NVCC_APPEND_FLAGS` or `NVCC_CCBIN` is set. A kernel is
named by a hash of its text, so a changed model finds the kernels it has
in common with earlier ones in the cache
(`crates/frugl-train/src/kernels.rs`) and compiles the new ones in batches
of at most about 128 KB of C, enough of them for all cores. One batch also
has the kernels of `frugl_cuda.h`. The same file compiles as plain C that runs
the threads on the CPU, which is how CI tests it without a GPU.

`crates/frugl-codegen-wgsl` writes WGSL for web pages from the same
program as the Metal backend. The arena is one array of 32-bit words, since
WGSL has no pointers, and each kernel reads from a small table where its
buffers start. `text.rs` writes the loop kernels and `gemm.rs` the matrix
products, where each invocation computes a 4x4 block of the result.
`frugl_rt.wgsl` has `exp`, `log`, `pow`, `tanh`, `sin` and `cos`, as those of a
browser may be many units off in the last place. The checks for NaN and
infinity there read the bits, but WGSL lets a browser assume that neither
occurs, so they are best effort. A scan runs on one invocation and softmax
adds in plain f32.
`crates/frugl-cli/src/web/open_gpu.js` runs the kernels. In a step that reads
frozen weights from the visitor's disk a copy of the plan becomes a read, which
`web/disk_gpu.js` runs in a worker while the chip computes. The plan is that of
CUDA with the weights in one file instead of host memory.

To generate text, `crates/frugl-train/src/kv.rs` derives graphs with a KV
cache from the forward graph, which go through the same scheduler, planner
and backends.

## The interpreter

`crates/frugl-interp` runs any valid graph in f32 or f64. It is the
numerical reference: with the portable GEMM the C backend matches it bit
for bit on the test graphs. `gradcheck.rs` uses it to check gradients.
`frugl run` and `frugl train --backend interp` use it, and `frugl-web`
compiles it to WebAssembly for the browser demo.
