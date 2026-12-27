# How frugl turns your model into a training step that fits

**You train GPT-2 124M in 3.13 GiB of memory where PyTorch tuned by hand takes 3.82.** You
write the model and name a limit. frugl works out the rest before the training starts. See
the plan for this model:

```
frugl plan examples/gpt2-124m/gpt2_16x256.frugl --budget 3.1GiB
```

<sub>Peak memory of the whole process on the CPU of an Apple M4 at batch 16x256. [How it
was measured](memory-planning.md#measured-against-pytorch).</sub>

```
 you write            frugl works out                         you run
 the model       ->   shapes      every size is checked  ->   one program in C, Metal or CUDA
 the loss             gradients   derived for you             in one block of memory
 the optimizer        memory      planned to your limit
 a limit              kernels     loops joined into one
```

You get your mistakes with the line and the column before anything runs. You get the
gradients of any loss that you write. You also get C that you can read, build and ship.
For what that means for your own training see [Hard problems, solved for
you](hard-problems.md).

## Follow one line down to C

This page follows one line of [examples/tiny/tiny.frugl](../examples/tiny/tiny.frugl)
through the compiler: the query, key and value projection in layer 0 of
the tiny GPT. It shows what each stage makes of that line, from the source
to the generated C. Every block below is real output of the command above
it, run from the repository root after `cargo build --release` and
trimmed with `...` where it is long. The stages and the crates that own
them are below. [What frugl checks, tests and trusts](trust.md) says how far you
can rely on them.

```
.frugl source  --frugl-front-->     forward graph (Graph IR, .fgir)
               --frugl-autodiff-->  training step graph: forward, backward, AdamW
               --frugl-plan-->      kernel order, recomputation, memory layout
               --frugl-sched-->     kernels: loop nests, GEMMs and convolutions
               --frugl-codegen-c--> C99: the step, its header and a runtime header
```

## 1. The source

The model stores the weights of both layers in one tensor per kind, with
the layer as the first axis. `linear` is a generic function: `..N`, `I` and
`O` are shape variables that each call binds. The layer loop picks layer
`l` with `m.qkv_w[l]`.

```rust
param qkv_w:  f32[L, 3*C, C]  = normal(0.02);
param qkv_b:  f32[L, 3*C]     = zeros;
...
fn linear[..N, I, O](x: f32[..N, I], w: f32[O, I], b: f32[O]) -> f32[..N, O] {
  return x @ w.T + b;                                  // .T swaps the last two axes
}
...
  for l in 0..L {                                      // static: unrolled, nodes tagged layer=l
    let h = layernorm(x, m.ln1_w[l], m.ln1_b[l]);
    x = x + linear(attention(linear(h, m.qkv_w[l], m.qkv_b[l])), m.attn_w[l], m.attn_b[l]);
```

With `B = 8`, `T = 16` and `C = 32`, `h` is `f32[8,16,32]` and the
projection gives `f32[8,16,96]`: q, k and v side by side.

## 2. The forward graph: `frugl lower`

```
./target/release/frugl lower examples/tiny/tiny.frugl
...
%30 = add(%28, %29) : f32[8,16,32] loc("fwd/forward/l0/layernorm", layer=0, span=0:1463..1493)
%31 = param(qkv_w) : f32[2,96,32] loc("fwd", span=0:586..591)
%32 = slice(%31, start=[0,0,0], end=[1,96,32]) : f32[1,96,32] loc("fwd/forward/l0", layer=0, span=0:2366..2376)
%33 = reshape(%32) : f32[96,32] loc("fwd/forward/l0", layer=0, span=0:2366..2376)
...
%36 = reshape(%35) : f32[96] loc("fwd/forward/l0", layer=0, span=0:2378..2388)
%37 = matmul(%30, %33, tb) : f32[8,16,96] loc("fwd/forward/l0/linear", layer=0, span=0:1211..1218)
%38 = broadcast(%36) : f32[8,16,96] loc("fwd/forward/l0/linear", layer=0, span=0:1211..1222)
%39 = add(%37, %38) : f32[8,16,96] loc("fwd/forward/l0/linear", layer=0, span=0:1211..1222)
...
```

The front end checks the program and evaluates it with concrete shapes.
Each call to a generic function gets its own copy for the shapes it is
called with (monomorphising) and is inlined, and the `for` loop is
unrolled, so the graph has no calls and no loops. `%30` is the layernorm output `h`.
`m.qkv_w[l]` becomes a slice and a reshape, `w.T` becomes the `tb` flag of
the matmul instead of a permute, and `+ b` becomes an explicit `broadcast`,
because elementwise ops in the IR never broadcast on their own. Every node
keeps where it came from: a scope path, the layer and the byte span in
the source (`1211..1218` is `x @ w.T`). Later stages use these to name
kernels, report memory and group layers for recomputation. The whole
forward graph has 252 nodes in SSA form (each value is assigned once),
with static shapes.

Source: [lower.rs](../crates/frugl-front/src/lower.rs) does the lowering, [graph.rs](../crates/frugl-ir/src/graph.rs) documents every op
and [text.rs](../crates/frugl-ir/src/text.rs) defines the `.fgir` format.

## 3. The backward pass and the update: `frugl grad`

`frugl grad` appends the backward pass and one AdamW update per param to
the forward graph, and prints the whole training step:

```
./target/release/frugl grad examples/tiny/tiny.frugl
...
param qkv_w.0: f32[96,32] = qkv_w[0]
param qkv_w.1: f32[96,32] = qkv_w[1]
...
%31 = param(qkv_w.0) : f32[96,32] loc("fwd/forward/l0", layer=0, span=0:2366..2376)
%32 = reshape(%31) : f32[1,96,32] loc("fwd/forward/l0", layer=0, span=0:2366..2376)
%33 = reshape(%32) : f32[96,32] loc("fwd/forward/l0", layer=0, span=0:2366..2376)
...
%516 = add(%512, %515) : f32[8,16,96] loc("bwd/forward/l0/linear", layer=0, phase=bwd, span=0:1211..1222)
...
%519 = pad(%518, start=[0,0,0]) : f32[8,16,96] loc("bwd/forward/l0/attention", layer=0, phase=bwd, span=0:1679..1697)
%520 = add(%516, %519) : f32[8,16,96] loc("bwd/forward/l0/linear", layer=0, phase=bwd, span=0:1211..1222)
%521 = reduce_sum(%520, axes=[0,1]) : f32[96] loc("bwd/forward/l0/linear", layer=0, phase=bwd, span=0:1211..1222)
%522 = matmul(%520, %33) : f32[8,16,32] loc("bwd/forward/l0/linear", layer=0, phase=bwd, span=0:1211..1218)
%523 = reshape(%30) : f32[128,32] loc("bwd/forward/l0/linear", layer=0, phase=bwd, span=0:1211..1218)
%524 = reshape(%520) : f32[128,96] loc("bwd/forward/l0/linear", layer=0, phase=bwd, span=0:1211..1218)
%525 = matmul(%524, %523, ta) : f32[96,32] loc("bwd/forward/l0/linear", layer=0, phase=bwd, span=0:1211..1218)
...
```

The pass is source to source: the backward pass is made of ordinary graph
nodes, so every later stage sees one graph. First, param split replaces each
stacked param that is only read one layer at a time with per-layer views
such as `qkv_w.0`. Each layer then gets its own gradient and no gradient
of the full `[2,96,32]` tensor is built. The sweep walks the graph
backwards and applies one rule per op. Attention sliced q, k and v out of
`%39`. The rule for a slice is a pad, so the gradient of `%39` is the
sum of three pads (`%516`, `%520`). The broadcast of the bias turns into a
`reduce_sum` over the batch axes (`%521`). The matmul gives two matmuls:
`%522` is the gradient of `h` and `%525` is the gradient of the weight,
with the 8x16 batch folded into 128 rows so it is one product. `%525`
reads `%30`, so `h` must survive until the backward pass reaches it.

The optimizer is the program's own `step(p, g, t)`, written for one
scalar. It is copied for every param at that param's shape:

```
...
%579 = sub(%575, %578) : f32[] loc("update", phase=update, span=0:3013..3028)
...
%796 = state(m.qkv_w.0) : f32[96,32] loc("update/qkv_w.0", phase=update, span=0:2731..2732)
...
%800 = const(0.09999999999999998) : f32[96,32] loc("update/qkv_w.0", phase=update, span=0:2943..2953)
%801 = mul(%800, %529) : f32[96,32] loc("update/qkv_w.0", phase=update, span=0:2943..2957)
%802 = add(%799, %801) : f32[96,32] loc("update/qkv_w.0", phase=update, span=0:2934..2957)
...
%809 = broadcast(%579) : f32[96,32] loc("update/qkv_w.0", phase=update, span=0:3013..3028)
%810 = div(%802, %809) : f32[96,32] loc("update/qkv_w.0", phase=update, span=0:3009..3028)
...
%822 = sub(%795, %821) : f32[96,32] loc("update/qkv_w.0", phase=update, span=0:3072..3113)
...
update qkv_w.0 = %822
update m.qkv_w.0 = %802
update v.qkv_w.0 = %808
```

`%529` is the weight gradient `%525` reshaped back to `[96,32]` and
`%802` is the new `m`. Values that depend only on runtime scalars and
constants, such as the bias correction `1 - b1 ** t` (`%579`), are
computed once per step and broadcast where an update reads them. The
front end folds compile-time numbers in f64, which is why `1.0 - b1`
prints as `0.09999999999999998`. The step graph has 1355 nodes. 794 of
them are the update, about 28 for each of the 28 params after the split,
and 297 are the backward pass.

Source: [split.rs](../crates/frugl-autodiff/src/split.rs),
[sweep.rs](../crates/frugl-autodiff/src/sweep.rs),
[rules.rs](../crates/frugl-autodiff/src/rules.rs) (one rule per op,
[checked](architecture.md#how-it-is-checked) against central differences) and
[template.rs](../crates/frugl-autodiff/src/template.rs) for the optimizer.

### Gradients of gradients

The backward pass is made of ordinary nodes, so it can be differentiated
again. This gives exact second derivatives of a whole GPT: matmul, softmax,
cross entropy, layer norm and RMS norm, GELU and SiLU and the AdamW step. They
are what you need to measure the sharpness of a loss, to trace what a training
row did to a model, to learn a learning rate and to penalize the size of a
gradient.

`hvp` in `frugl-autodiff` appends the product of the Hessian of a loss `L`
with a vector `v`: how the gradient changes along `v`. It builds no Hessian and
costs about as much as a few gradients. For the loss of
[examples/tiny](../examples/tiny/tiny.frugl), with the gradient as `v`:

```
cargo run --release -p frugl-autodiff --example hvp
params                          27008
loss                            3.421179
length of the gradient v        2.358791
length of H v                   43.145215
curvature along v, vHv / vv     1.440914
H v against two gradients       within 1e-6
```

A second example finds the sharpest direction of the loss while the model
trains. It multiplies a vector by the Hessian over and over, which turns it to
the direction of the largest eigenvalue. That number says how strongly the loss
curves there and how large a step plain gradient descent can take:

```
cargo run --release -p frugl-autodiff --example sharpness
step   loss    largest eigenvalue   products
   0   3.4047               19.224        381
  50   2.7244               17.084         28
 100   2.4660               15.190         33
 150   2.4054               17.524         16
 200   2.2756               15.792         29
```

A test checks the largest eigenvalue against PyTorch on two small GPTs.
Copy [sharpness.rs](../crates/frugl-autodiff/examples/sharpness.rs) to measure
a model of your own.

The fused backward ops have rules of their own. With `p = softmax(x)`,
`softmax_bwd(p, d)` is `p * (d - sum(p * d))`. For a cotangent `u` its
gradients are

- for `d`: `softmax_bwd(p, u)`, the same op, because the Jacobian of a softmax
  is symmetric
- for `p`: `u * (d - sum(p * d)) - d * sum(p * u)`

`softmax_xent_bwd(x, t, d)` is `(softmax(x) - onehot(t)) * d`. Its gradient for
`x` is `softmax_bwd(softmax(x), u) * d` and for `d` it is the sum of
`u * (softmax(x) - onehot(t))` over the classes.

A convolution is linear in the images and in the filters, so `conv2d_input_bwd`
and `conv2d_weight_bwd` need no new op. The gradients of each are `conv2d` and
the other one.

frugl takes the derivative of `sqrt` at 0 as 0. AdamW divides by `sqrt(v) + eps` and `v` is
0 for a value whose gradients were all 0, such as a padding row of an
embedding. The chain rule would multiply infinity by 0 there. With 0 the
gradient through the step is finite and exact: the first step is
`-lr * g / (|g| + eps)`, whose derivative at `g = 0` is `-lr / eps`, and that is
what frugl computes.

[The tests](../crates/frugl-autodiff/tests/hvp.rs) compare the products with
central differences of the gradients and to 10 digits with PyTorch
differentiated twice. The generated C gives the same bits as the interpreter. Source:
[the example](../crates/frugl-autodiff/examples/hvp.rs).

## 4. Memory: `frugl plan`

```
./target/release/frugl plan examples/tiny/tiny.frugl
examples/tiny/tiny.frugl: training step with AdamW
param and optimizer state updates: 84 of 84 written in place
280 kernels, 271 buffers
persistent           316.50 KiB  (324096 bytes)  params 105.50 KiB, optimizer state 211.00 KiB
transient no reuse     3.00 MiB  (3147712 bytes)
transient planned    936.88 KiB  (959360 bytes)
peak live            936.88 KiB  (959360 bytes)  at k108 (matmul f32[32,128], bwd/forward/l1/linear)
total planned          1.22 MiB  (1283456 bytes)
largest live at the peak:
     64.00 KiB  n529 f32[16384]  fwd/forward/l0/linear  live k34..k198
     64.00 KiB  n533 f32[16384]  fwd/forward/l0/gelu  live k35..k198
...
budget 64.00 MiB: fits, 62.78 MiB to spare
```

The planner first fixes the order of the step. Each optimizer update moves
up to just after its gradient is complete, so the gradient can be freed
right away, but after the last other node that reads the old param. Then
it schedules the graph into kernels (section 5). A kernel that computes a
new param or state writes it straight into its persistent buffer when no
later kernel needs the old value. Otherwise it writes a temporary buffer
that is copied over the old value at the end of the step. The first line
of the report counts both. The tiny model has 28 params, and AdamW keeps
two states for each, so the step has 84 updates and all of them are
written in place.
Every transient buffer gets a live interval, from the first kernel that
touches it to the last. The planner packs the buffers into one arena,
largest first, each into the smallest gap among the buffers whose
intervals overlap its own. Buffers that are never live at the same time
share memory, which takes the step from 3.00 MiB of temporary buffers to
936.88 KiB. A verifier then checks the layout for overlap, alignment and
bounds.

The buffer table at the top of the generated C shows this for our piece.
The projection's output and its gradient start at the same offset.
Several other values use that memory in between:

```
   b86     995904 temp   n460 f32[4096] fwd/forward/l0/layernorm (fwd) layer 0
   b87     324160 temp   n467 f32[12288] fwd/forward/l0/linear (fwd) layer 0
   b88     324160 temp   n469 f32[12288] fwd/forward/l0/linear (fwd) layer 0
...
   b110     324160 temp   n529 f32[16384] fwd/forward/l0/linear (fwd) layer 0
...
   b244     324160 temp   n1229 f32[8192] bwd/forward/l0/attention (bwd) layer 0
...
   b257     324160 temp   n1246 f32[12288] bwd/forward/l0/linear (bwd) layer 0
```

`b86` is `h`. It is written by kernel k10 in the forward pass and read by
the weight-gradient GEMM k250 near the end of the backward pass, so it
holds its 16 KiB for almost the whole step. The planner rewrites the graph
before it schedules it, so its node numbers (`n460`, `%460` in the C) are
not the ones `frugl grad` prints (`%30`). The scope and layer stay the same.

`tiny.frugl` asks for `budget 64 MiB`, which is far more than the 1.22 MiB
the step needs, so nothing changes. A smaller budget makes the planner
recompute forward values in the backward pass instead of keeping them:

```
./target/release/frugl plan examples/tiny/tiny.frugl --budget 1.2MiB
...
total planned          1.07 MiB  (1117568 bytes)
...
budget 1.20 MiB: fits, 137.42 KiB to spare
recomputed in the backward pass: cheap ops in layer 0
  69 values, 124.93 kFLOP more per step (+0.53%), 1.22 MiB planned without recomputation
```

Which values to keep is a minimum cut between the forward and the
backward pass: the set of kept values with the fewest bytes from which
the backward pass can recompute the rest. The search tries plans in order
of extra work: cheap ops (everything but matmuls, softmax, the
cross-entropy and ops like `exp` and `tanh`) in layer 0, then in layers 0
and 1, then outside the layers, then every op in layer 0 and so on. If
none of them fits, it recomputes a short stretch of a layer at a time, such
as one sublayer. The first plan whose real packed size fits wins.
Recomputation gives the same bits, so it is always allowed.

For our piece, the backward pass now keeps the centered input `xc` of
the layernorm and recomputes the variance, `rsqrt` and `h` right before
the weight gradient needs them. `frugl build` takes the same budget and
the kernel list of the generated C shows the recomputation right before
the GEMM:

```
./target/release/frugl build examples/tiny/tiny.frugl -o build/tiny_1.2 --budget 1.2MiB
...
build/tiny_1.2: 288 kernels, persistent 324096 bytes, transient 793472 bytes
```

```
/* k255 recompute/forward/l0/layernorm (recompute) layer 0: reduce_sum f32[8,16,1], node %1294 */
/* k256 recompute/forward/l0/layernorm (recompute) layer 0: div+add+rsqrt f32[8,16,1], node %1295 %1296 %1297 */
/* k257 recompute/forward/l0/layernorm (recompute) layer 0: mul+mul+add f32[8,16,32], node %1299 %1303 %1307 */
/* k258 bwd/forward/l0/linear (bwd) layer 0: matmul f32[96,32], node %1310 */
```

The backward pass no longer reads the forward `rsqrt` or the variance under
it, so in this build the forward layernorm fuses into six kernels instead of
seven.

The `allow` line of `tiny.frugl` (`store bf16 for activations, store int8
for optimizer`) lets the planner also trade precision for memory. Those
plans change results a little, so the planner uses them only when the
program allows it and no plan with as little extra work fits. From
`frugl plan` at each budget:

| `--budget` | planned | what the plan does |
|---|---|---|
| 64 MiB (the program's) | 1.22 MiB | nothing |
| `1.2MiB` | 1.07 MiB | recomputes cheap ops in layer 0 (+0.53% FLOPs) |
| `1MiB` | 993.38 KiB | recomputes cheap ops in layers 0-1 (+1.06%) |
| `900KiB` | 882.38 KiB | recomputes cheap ops in layer 1 and outside the layers and the ops of layer 0 that cost up to 16 FLOPs for each byte they free (+2.96%) |
| `700KiB` | 681.88 KiB | the same and 15 values in bf16 (+2.98% for conversions) |
| `560KiB` | 528.12 KiB | the same and AdamW's 56 states in int8 (+15.83% to read and store them) |
| `500KiB` | 497.12 KiB | recomputes layer 0 a sublayer at a time, with 11 values in bf16 and the 56 states in int8 (+12.93%, +2.07% and +15.83%) |
| `490KiB` | does not fit | smallest plan 497.12 KiB |

At 490 KiB, `plan` fails with an itemised report of the smallest plan.
[memory-planning.md](memory-planning.md) explains the budget search, bf16
storage and int8 state in more detail. Source:
[remat.rs](../crates/frugl-plan/src/remat.rs) (order and recomputation),
[live.rs](../crates/frugl-plan/src/live.rs), [pack.rs](../crates/frugl-plan/src/pack.rs),
[inplace.rs](../crates/frugl-plan/src/inplace.rs),
[pieces.rs](../crates/frugl-plan/src/pieces.rs) (logits in pieces), [cut.rs](../crates/frugl-plan/src/cut.rs),
[fit.rs](../crates/frugl-plan/src/fit.rs) (the budget search),
[lower.rs](../crates/frugl-plan/src/lower.rs) (bf16), [quant.rs](../crates/frugl-plan/src/quant.rs)
(int8) and [verify.rs](../crates/frugl-plan/src/verify.rs).

## 5. Kernels and C: `frugl build`

`frugl build` compiles the training step of a program, within the train
block's budget, to C:

```
./target/release/frugl build examples/tiny/tiny.frugl -o build/tiny
build/tiny: 280 kernels, persistent 324096 bytes, transient 959360 bytes
```

The scheduler makes one kernel per computing op, with two exceptions. An
elementwise op whose readers are elementwise ops, reductions or causal
masks that all end up in one kernel is computed in that kernel's loop. Views (reshape,
permute, broadcast and slice) cost nothing: they become strides in the
kernel that reads them. Each kernel has a comment with its scope and the
ops it runs. These are some of the kernels of our piece in
`build/tiny/tiny.c`:

```
/* k10 fwd/forward/l0/layernorm (fwd) layer 0: mul+mul+add f32[8,16,32], node %456 %458 %460 */
/* k11 fwd/forward/l0/linear (fwd) layer 0: matmul f32[8,16,96], node %467 */
/* k12 fwd/forward/l0/linear (fwd) layer 0: add f32[8,16,96], node %469 */
...
/* k247 bwd/forward/l0/linear (bwd) layer 0: pad+pad+add+pad+add f32[8,16,96], node %1238 %1241 %1242 %1245 %1246 */
/* k248 bwd/forward/l0/linear (bwd) layer 0: reduce_sum f32[96], node %1247 */
/* k249 bwd/forward/l0/linear (bwd) layer 0: matmul f32[8,16,32], node %1248 */
/* k250 bwd/forward/l0/linear (bwd) layer 0: matmul f32[96,32], node %1251 */
...
/* k256 update/qkv_w.0 (update): div+div+sqrt+add+div+mul+add+mul+sub f32[96,32], node %1274 %1275 %1276 %1277 %1278 %143 %1279 %1280 %1281 */
```

The forward pass of the projection is a GEMM and a loop:

```c
/* k11 fwd/forward/l0/linear (fwd) layer 0: matmul f32[8,16,96], node %467 */
/* k47 fwd/forward/l1/linear (fwd) layer 1: matmul f32[8,16,96], node %583 */
FRUGL_KERNEL void k11(uint8_t *A_, const ptrdiff_t *o_)
{
    const float *a = (const float *)(A_ + o_[0]);
    const float *b = (const float *)(A_ + o_[1]);
    float *c = (float *)(A_ + o_[2]);
    frugl_sgemm(0, 1, 128, 96, 32, 1.0f, a, 32, b, 32, 0.0f, c, 96);
}

/* k12 fwd/forward/l0/linear (fwd) layer 0: add f32[8,16,96], node %469 */
/* k48 fwd/forward/l1/linear (fwd) layer 1: add f32[8,16,96], node %585 */
FRUGL_KERNEL void k12_loops(uint8_t *g0, const float *restrict b1)
{
    const float *b0 = (const float *)g0;
    float *b2 = (float *)g0;
    for (ptrdiff_t i0 = 0; i0 < 8; i0++) {
        for (ptrdiff_t i1 = 0; i1 < 16; i1++) {
            for (ptrdiff_t i2 = 0; i2 < 96; i2++) {
                float r0 = b0[i0 * 1536 + i1 * 96 + i2];
                float r1 = b1[i2];
                float r2 = r0 + r1;
                b2[i0 * 1536 + i1 * 96 + i2] = r2;
            }
        }
    }
}

FRUGL_KERNEL void k12(uint8_t *A_, const ptrdiff_t *o_)
{
    k12_loops(A_ + o_[0], (const float *)(A_ + o_[1]));
}
```

The second layer runs the same GEMM and the same loops on other buffers,
so its kernels k47 and k48 share these functions. That is why each has two
comments. A kernel passes its function where its buffers are in the arena,
from the table `at_`, and the step calls them in order:

```c
static const ptrdiff_t at_[] = {
    ...
    /* k11 */ 995904, 6720, 324160,
    /* k12 */ 324160, 31296,
    ...
    /* k47 */ 1126976, 19008, 586304,
    /* k48 */ 586304, 31680,
    ...
};
...
    k11(A_, at_ + 25);
    k12(A_, at_ + 28);
    ...
    k11(A_, at_ + 109); /* k47 */
    k12(A_, at_ + 112); /* k48 */
```

Every buffer is a constant offset into one arena that the caller
allocates: a 64-byte header, then params and optimizer state, then the
transient buffers from offset 324160. For k11, offset 995904 is `h` and
6720 is the start of `qkv_w`, which is also `qkv_w.0`: the slice
became an offset. For k47 it is 19008, where `qkv_w.1` starts. The GEMM folds the 8x16 batch into 128 rows, because
every row uses the same weight. The second argument, `1`, is the `tb`
flag. `frugl_sgemm` in [frugl_rt.h](../crates/frugl-codegen-c/src/frugl_rt.h)
calls Accelerate's `cblas_sgemm` on macOS, OpenBLAS's on Linux when it is
installed, and otherwise a portable blocked GEMM. In k12 the bias broadcast is `b1[i2]`, an access with stride 0
on the outer loops. The add writes over the GEMM's output, which dies in
it, so `b0` and `b2` are the same memory, at `g0`. The other buffers are
`restrict` parameters, which tells the C compiler that nothing else reaches
their memory, so it can vectorize the loop without checks.

Fusion shows in the other kernels. k10 is the layernorm's
`xc * rsqrt(...) * w + b` in one loop, but the `rsqrt` before it gets its own
kernel, because the backward pass reads that value too. k247 pads the three
gradients of q, k and v and adds them in one pass. The update of `qkv_w.0` takes three loops: new
`m`, new `v`, then the param. The new `m` and `v` are stored as well as
read, so they cannot fuse into the param update, but the nine ops of the
param update (k256) run in one loop that writes `A_ + 6720` in place.
k251 to k256 update the bias and the weight right after the two GEMMs,
and after k249, the last kernel that reads the old weight. The step
function copies the inputs and scalars into the arena and calls `k0` to
`k279` in order.

Source: [schedule.rs](../crates/frugl-sched/src/schedule.rs) (fusion,
strides and GEMM batch folding), [kir.rs](../crates/frugl-sched/src/kir.rs)
(the Kernel IR), [emit.rs](../crates/frugl-codegen-c/src/emit.rs) and
[expr.rs](../crates/frugl-codegen-c/src/expr.rs) (the C text).
`frugl train` runs the same path by default: it compiles the C with `cc`
and loads it as a shared library ([native.rs](../crates/frugl-train/src/native.rs)).
Without `cc` it runs the Kernel IR on [frugl's own kernels](compiler.md#without-a-c-compiler).

## The Graph IR in brief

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
`permute`, `broadcast` and `slice`, `pad` and `concat`, `reduce_sum` and
`reduce_max`, batched `matmul` with transpose flags, `matmul_add`, which goes on
from the sums of another `matmul`, the scans `decay_mul` and
`decay_solve`, `conv2d` with its two backward ops, `gather`,
`scatter_add` and `put_along_axis`, and the fused `softmax`, `causal_mask` and `softmax_xent`
with their backward ops.
Elementwise ops never broadcast implicitly and there is no dtype promotion.
The exact rules are documented on `Op` in [graph.rs](../crates/frugl-ir/src/graph.rs).
