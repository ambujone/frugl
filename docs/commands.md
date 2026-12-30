# The commands

You look up what each command prints and what its options change.
Run the commands in the folder that [holds `examples`](install.md#get-the-examples).

## Commands

`frugl build` writes C99 and `frugl train` compiles it with `cc`. Without `cc`,
every command that runs a model on the CPU uses frugl's own kernels. A model
trained there with `--portable-gemm` has the same bits as one that `cc` compiled
with `--portable-gemm`. There are no other dependencies.

```
frugl check docs/compiler/mlp.fgir
frugl check examples/gpt2-124m/gpt2.frugl
frugl fmt examples/tiny/tiny.frugl
frugl lower examples/tiny/tiny.frugl
frugl run docs/compiler/mlp.fgir --set x=1,2,0,0,-1,1 --set y=7,1.5,1,2 --set lr=0.5
frugl grad docs/compiler/mlp_forward.fgir --opt sgd
frugl plan examples/gpt2-124m/gpt2.frugl
frugl build docs/compiler/mlp.fgir -o build/mlp --emit-main
frugl build examples/tiny/tiny.frugl -o build/tiny --emit-main
frugl train examples/tiny/tiny.frugl --save tiny.bin
frugl train examples/tiny/tiny.frugl --backend interp
frugl sample examples/tiny/tiny.frugl --load tiny.bin --prompt "mary "
```

On Apple silicon, `--backend metal` runs the step's kernels on the GPU.
It is macOS only:

```
frugl train examples/tiny/tiny.frugl --backend metal
```

Metal runs every example. Tests cover the tiny model and the 3.2M-param
GPT. The llm.c GPT-2 check runs on Metal with
`FRUGL_LLMC_BACKEND=metal`. `--gemm mps` runs the step's matrix
multiplies in Metal Performance Shaders instead of frugl's own tiled
kernel. MPS adds the products in its own order, so the losses are close to
the tiled kernel's but not the same bits.

On a fanless MacBook Air (M4, 16 GB), the GPU is faster than the C backend
on the larger models and slower on the tiny one. A GPT-2 124M step takes
178 ms with the tiled kernel, 137 ms with `--gemm mps` and 268 ms with the
C backend. A tiny-model step takes 0.95 ms with the tiled kernel, 2.2 ms
with MPS and 0.47 ms with the C backend. The
[benchmarks](benchmarks.md#training-on-a-mac) have the 3.2M-param GPT too.

With an NVIDIA GPU, `--backend cuda`
runs the kernels on that GPU. See [CUDA](use-your-graphics-card.md#cuda). On Linux,
`--backend vulkan` runs them through a Vulkan driver. See [Vulkan](use-your-graphics-card.md#vulkan).

The tests take 7 to 10 minutes in CI, which runs `cargo test --workspace`
on macOS and Linux, and about 12 minutes on a busy laptop.

`docs/compiler/mlp.fgir` is a two-layer MLP with a hand-written backward pass and
one SGD step. `run` prints the loss, the predictions, the gradients and the
updated parameters:

```
loss : f32[] = 0.0390625
pred : f32[2,2] = [7.25, 1.625, 1.25, 2.125]
...
b2 <- [-0.125, 0.9375]
```

`docs/compiler/mlp_forward.fgir` is the same model with only the forward pass.
`grad` appends the backward pass and the update and prints the step graph,
which computes the same gradients and updates as the hand-written version.

`build` writes the step as C to `build/mlp`: `mlp.c`, `mlp.h` and
`frugl_rt.h`, and with `--emit-main` also `mlp_main.c`, a small program that
runs the step. It prints the command that compiles them. On macOS:

```
cd build/mlp
cc -std=c99 -O2 -ffp-contract=off -fno-math-errno -fno-trapping-math -fno-builtin-powf mlp.c mlp_main.c -o mlp -lm -pthread -framework Accelerate
./mlp
```

Elsewhere the command ends with
`-DFRUGL_GEMM_CBLAS -DFRUGL_CBLAS_OPENBLAS -lopenblas` if OpenBLAS is installed, and with `-DFRUGL_GEMM_PORTABLE` if not. `./mlp -n 3`
runs 3 steps
and the comment at the top of `mlp_main.c` lists its options. Without
`--feed`, the inputs are zero and `lr` is 0, and the driver says so.
With `./mlp -n 3 --scalar lr=0.5` the loss falls.
Add `-march=native` to the command to use the vector instructions of your
processor, such as AVX2 and AVX-512. With the portable GEMM the results stay
the same bits.

`plan` builds a program's training step with its optimizer, plans its
memory and prints the arena sizes and the largest buffers live at the peak.
It fits the step in the program's `budget`, or in the one `--budget` gives.
When the step needs recomputation to fit, `plan` says what it recomputes and
what that costs:

```
frugl plan examples/gpt2-124m/gpt2.frugl --budget 1.75GiB
...
total planned          1.75 GiB  (1875150080 bytes)
...
budget 1.75 GiB: fits, 3.72 MiB to spare
recomputed in the backward pass: cheap ops in layers 0-7
  552 values, 47.22 MFLOP more per step (+0.02%), 1.80 GiB planned without recomputation
```

If evaluation, the text at the end or the replies of GRPO take more memory
than the step, `plan` also prints what the whole run takes.

If no plan fits, `plan` fails with an itemised report. That search has to
rule out every plan. If it is still running after 2 seconds, frugl says
so on stderr. [memory-planning.md](memory-planning.md) shows the
report and more examples.

`plan --sample` plans generating text instead of a training step. It
counts the params, a KV cache of the program's T tokens and the transient
memory of the two models that sampling runs: the prefill, which reads the
prompt, and the model that adds one token at a time. With `--budget` it
says whether they fit and fails with the same report if not. The train
block's budget is for training, so it does not count here. Planning needs
no weights, and `frugl new --context` sets T. For Llama 3.2 1B:

```
frugl new config.json -o llama-3.2-1b.frugl --context 2048
frugl plan llama-3.2-1b.frugl --sample --budget 8GiB
llama-3.2-1b.frugl: sampling with bf16 weights and a KV cache of 2048 tokens, 64.00 KiB per token
persistent             2.43 GiB  (2605846528 bytes)  params 2.30 GiB, KV cache 128.00 MiB
prefill, 2048 tokens at once:
  transient planned    1.04 GiB
...
next token:
  transient planned  784.31 KiB
...
total planned          3.47 GiB  (3726266560 bytes)
budget 8.00 GiB: fits, 4.53 GiB to spare
```

A layer whose mask has a sliding window needs only its last keys and
values, so frugl keeps only those. At a context of 32,768 tokens that takes
the KV cache of Gemma 3 270M from 1.12 GiB to 216 MiB and that of Gemma 4 E2B
from 1.12 GiB to 404 MiB.
There is nothing to set. frugl finds the window in the program's
`causal_mask(x, window = W)`, so a design of your own gets it too. The plan
also names the copies of those keys and values that a chat may keep, so that it
can go back far:

```
frugl new unsloth/gemma-3-270m-it --context 32768 -o gemma.frugl
frugl plan gemma.frugl --sample
```

Sampling keeps the params in bf16, so they take half the memory of
f32, and each new token reads half the bytes. Every op still computes
in f32. Most Hugging Face models come as bf16, and their weights keep
their exact values. Weights from an f32 checkpoint are rounded to the
nearest bf16 value. `--weights f32` keeps them in f32, for both `plan
--sample` and `sample`. With f32 weights this plan is 5.77 GiB.

`--weights q8` and `--weights q4` quantize the weights as they load.
Each block of 32 values along the dim that a matmul sums over gets one
bf16 scale. A q8 value is a code from -127 to 127 times its scale, and a
q4 value a code from -8 to 7 times its scale. That is 8.5 and 4.5 bits
per value, against 16 for bf16. The matmuls read the codes as they are
stored and widen each value where they read it, so no weight is held in
f32. Every op still computes in f32. The weights of every matmul are
quantized, and so is the token embedding, which is also the output head
in these models. Norm weights are small and stay bf16. With a context of
2048 the plan above is 2.39 GiB with q8 and 1.82 GiB with q4. The CUDA
backend reads the codes as they are stored when it generates text, in
matmuls with at most 8 rows of output. On a Tesla T4, Qwen3-8B with q4
weights generates 28.5 tokens per second in 4,711 MiB of GPU memory, and
Llama 3.2 1B 145 to 150. A matmul of more rows, as when it reads a
prompt, widens the weights a slice at a time for cuBLAS. When it reads a
prompt, the weights become f16, which the tensor cores of the GPU
multiply faster, and so does the matmul's input, as in mixed precision.
Each product is then off by up to 2^-12 of its size. f16 holds every q4
and bf16 weight but rounds a q8 one, which doubles that.
While a run draws replies to train on, it keeps as many widened weights as fit
in the memory of the training step and uses them again for each token.

q8 keeps the model's quality and q4 costs some. On 40 held-out batches
of 256 tokens of tiny Shakespeare, Llama 3.2 1B has a loss of 3.320 with
bf16 weights, 3.320 with q8 and 3.494 with q4. SmolLM2-135M has 3.350,
3.354 and 3.720, so a small model loses more to q4. Keeping the
embedding at q8 under q4 brought Llama 3.2 1B only to 3.476, for 131 MB
more, so q4 quantizes it like the other weights.

On a fanless M4 MacBook Air with 16 GB, q8 and q4 make Metal faster and
leave the CPU about as fast. On Metal, SmolLM2-135M generates 429 tokens
per second with q8 and 539 with q4, against 280 with bf16. These are
medians of 5 rounds of 128 greedy tokens with no other build or test
running. mlx-lm took turns with frugl in the same rounds, since this laptop
slows down as it heats up, and generated 418, 565 and 289. On the CPU with
4 threads SmolLM2-135M and Llama 3.2 1B stay within 10% of bf16. Quantizing
takes time at load: a run of Llama 3.2 1B that generates one token on the
CPU takes 5.4 s with q8 and 8.7 s with q4, against 3.4 s with bf16. The
process still peaks near the size of the bf16 weight file, since the
weights are read whole before they are stored: 2.64 GiB with q8 and 2.51
GiB with q4, against 2.88 GiB with bf16.

A longer context is read in chunks. Each chunk attends to the KV cache
filled so far and to itself, so its attention scores are a chunk by T
instead of T by T. A chunk holds as many tokens as keep one head's scores
within 16 MiB, at least 256, so a context of up to 2048 tokens is read in
one. At 4096 tokens the same model plans 3.58 GiB, or 5.88 GiB with f32
weights, and at 32768 tokens 6.31 GiB. frugl 0.4.0, which read all T tokens
at once with f32 weights, planned 9.03 GiB at 4096 tokens and 264.05 GiB at
32768. `frugl sample` runs these models on their own, in the memory of this
plan and a 64-byte header. It keeps no optimizer state, and the weights
move into that memory one tensor at a time, so they are held once. For
Llama 3.2 1B with a context of 256 the plan is 2.34 GiB, or 4.64 GiB with
f32 weights.

SmolLM2-135M plans 264 MiB with bf16 weights and 521 MiB with f32. On a
fanless M4 MacBook Air, sampling it peaks at 372 MB on the CPU and 380 MB
on Metal, against 640 MB and 650 MB with f32. Each new token takes 5.7 ms
on the CPU, against 10.1 ms with f32. These are medians of 3 runs of 40
greedy tokens, and both give the same text.

## Where the time of a step goes

See which lines of your program to make faster. `--profile` prints the ten that
take the most of a training step:

```
frugl train examples/tiny/tiny.frugl --profile
```

On a Linux server with 4 threads this comes after the run:

```
where the 0.59 ms of a training step go:
 share   forward  backward    update  (ms)
 32.8%      0.09      0.11            line 29, linear: return x @ w.T + b;
 23.1%      0.11      0.03            line 47, attention: let p = softmax(causal_mask(q @ k.T * (1.0 / sqrt(HS))), -1);
  8.6%      0.05                      line 40, gelu: return 0.5 * x * (1.0 + tanh(0.7978845608 * (x + 0.044715 * x * x * x)));
  7.1%      0.01      0.03            line 48, attention: return (p @ v).permute(0, 2, 1, 3).reshape(B, T, C);
  6.6%      0.02      0.02            line 78, tiny: loss mean(cross_entropy(forward(model, batch.idx), batch.tgt, classes = V));
  4.0%                          0.02  lines 68-70, AdamW
  3.4%      0.00      0.02            line 36, layernorm: return xc * rsqrt(var + 1e-5) * w + b;
  2.2%                0.01            lines 29 and 40, linear and gelu
  1.8%      0.00      0.01            line 52, forward: var x = m.wte[idx] + m.wpe[0:T];
  1.6%      0.00      0.01            line 34, layernorm: let xc = x - mu;
  8.8%      0.02      0.02      0.01  everything else
  0.0%                                outside the program, 0.00 ms
```

A line has the time of its forward pass, of its backward pass and of the update
of the params. frugl often computes several lines in one loop. Such a loop has
one time, so its row names all of its lines. A function that comes with frugl,
such as `attention`, counts for the line that calls it. The times are the means
of all steps after the first. The model trains to the same bits as without
`--profile`.

`--profile` works with the C backend, which is the default, and needs a C
compiler.
