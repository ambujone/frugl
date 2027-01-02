# All frugl commands to train, chat and serve

<a id="the-commands"></a>
**You find the command for your job here and copy its line.** `frugl help` prints every command with all its options.

<a id="commands"></a>
## Find a command

| You want to | Command | Read more |
|---|---|---|
| train in the browser | `frugl app` | [frugl app](frugl-app.md) |
| see the biggest AI that your computer can teach | `frugl fit` | [Will it fit?](will-it-fit.md) |
| download a model | `frugl download` | [Chat](chat.md#where-the-files-go) |
| turn a table or a model into a program | `frugl new` | [Train on your spreadsheet](train-on-your-spreadsheet.md) |
| see what your model learns from a chat | `frugl check MODEL --chat FILE` | [See what it learns](see-what-it-learns.md) |
| find an error in a program | `frugl check` | [below](#check-a-program) |
| see how much memory a step takes | `frugl plan` | [below](#see-how-much-memory-a-step-takes) |
| train | `frugl train` | [Fine-tune on your chats](fine-tune-on-your-chats.md) |
| check a training that somebody else did | `frugl audit` | [Check a training](check-a-training.md) |
| see how a training goes | `frugl status` | [Stop and go on](stop-and-go-on.md) |
| train a PyTorch model in less memory | `import frugl` in your script | [Train a PyTorch model](pytorch.md) |
| find the slow lines of a program | `frugl train --profile` | [below](#where-the-time-of-a-step-goes) |
| test what it learned | `frugl score` | [Did it learn?](did-it-learn.md) |
| see if a new version is better | `frugl score NEW --last OLD` | [Keep your AI up to date](keep-your-ai-up-to-date.md) |
| label new texts | `frugl predict` | [Sort texts into labels](sort-into-labels.md) |
| talk to a model | `frugl chat` | [Chat](chat.md) |
| let a model write | `frugl sample` | [Train from nothing](train-from-scratch.md) |
| call a model from an app | `frugl serve` | [Serve a model](serve.md) |
| take a model to another tool | `frugl export` | [Export](export.md) |
| write a training step as C | `frugl build` | [below](#write-a-training-step-as-c) |
| look at the graph of a step | `frugl lower`, `print`, `run`, `grad` | [below](#look-inside-a-training-step) |
| see the functions that come with frugl | `frugl parts` | [Language reference](language.md) |
| write programs in one style | `frugl fmt` | [below](#check-a-program) |
| see errors in your editor as you type | `frugl lsp` | [Editors](https://github.com/ambujone/frugl/tree/main/editors) |
| turn a text into tokens | `frugl encode` | [Train from nothing](train-from-scratch.md) |
| let a coding agent do the work | `frugl skill` | [Teach your data](teach-your-data.md) |

Run the commands below in the folder that [holds `examples`](install.md#get-the-examples).

## Check a program

```
frugl check examples/gpt2-124m/gpt2.frugl
frugl fmt examples/tiny/tiny.frugl
```

The first prints a summary of the program or its error. The second writes the program in one style.

## Train and let it write

```
frugl train examples/tiny/tiny.frugl --save tiny.bin
frugl sample examples/tiny/tiny.frugl --load tiny.bin --prompt "mary "
```

`frugl build` writes C99 and `frugl train` compiles it with `cc`. Without `cc` every command that runs a model on the
processor uses frugl's own kernels. A model trained there with `--portable-gemm` has the same bits as one that `cc`
compiled with `--portable-gemm`. There are no other dependencies.

<a id="pick-where-it-runs"></a>
## Run on your CPU, graphics card or Mac

`--backend` picks where frugl runs a model. The default is the processor:

| `--backend` | Runs on |
|---|---|
| `c`, the default | the processor |
| `metal` | the graphics part of a Mac with Apple silicon |
| `cuda` | [an NVIDIA card](use-your-graphics-card.md#cuda) |
| `vulkan` | [a card with a Vulkan driver](use-your-graphics-card.md#vulkan), on Linux |
| `interp` | the interpreter, which the others are checked against |

```
frugl train examples/tiny/tiny.frugl --backend metal
frugl train examples/tiny/tiny.frugl --backend interp
```

**On a Mac** a larger model is faster on the GPU and a tiny one on the processor. Measured on a fanless MacBook Air (M4,
16 GB):

| A training step | Metal | Metal with `--gemm mps` | C backend |
|---|---|---|---|
| GPT-2 124M | 178 ms | 137 ms | 268 ms |
| the tiny model | 0.95 ms | 2.2 ms | 0.47 ms |

The [benchmarks](benchmarks.md#training-on-a-mac) have the 3.2M-param GPT too. `--gemm mps` runs the matrix products in
Metal Performance Shaders and not in frugl's own tiled kernel. MPS adds in its own order, so the losses are close to the
tiled kernel's but not the same bits. Metal runs every example.

## See how much memory a step takes

`plan` builds the training step with its optimizer and prints its memory and the largest buffers at the peak:

```
frugl plan examples/gpt2-124m/gpt2.frugl
```

Give it a size with `--budget` or with the `budget` of the program. It then computes some values twice in place of keeping
them. It says which ones and what that costs:

```
frugl plan examples/gpt2-124m/gpt2.frugl --budget 1.75GiB
...
total planned          1.75 GiB  (1875150080 bytes)
...
budget 1.75 GiB: fits, 3.72 MiB to spare
recomputed in the backward pass: cheap ops in layers 0-7
  552 values, 47.22 MFLOP more per step (+0.02%), 1.80 GiB planned without recomputation
```

- **The whole run takes more?** Evaluation, the text at the end or the replies of GRPO can take more memory than the step.
  Then `plan` also prints what the whole run takes.
- **No plan fits?** `plan` fails with a report of each item. That search has to rule out every plan. If it still runs
  after 2 seconds, frugl says so on stderr.

[Memory planning](memory-planning.md) shows the report and more examples.

## See how much memory a chat takes

`plan --sample` plans generating text. It needs no weights. `frugl new --context` sets how many tokens fit. For Llama 3.2
1B:

```
frugl new unsloth/Llama-3.2-1B -o llama-3.2-1b.frugl --context 2048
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

It counts the params, a KV cache of the program's T tokens and the working memory of two models. The prefill reads the
prompt and the other one adds one token at a time. With `--budget` it says whether they fit and fails with the same report
if not. The budget in the train block is for training, so it does not count here.

`--weights q8` and `--weights q4` make this plan smaller. [Run a model in 8 or 4 bits](run-in-4-bits.md) has the memory,
the speed and what it costs in quality.

**A sliding window.** A layer whose mask has one needs only its last keys and values, so frugl keeps only those. At a
context of 32,768 tokens that takes the KV cache of Gemma 3 270M from 1.12 GiB to 216 MiB and that of Gemma 4 E2B from 1.12
GiB to 404 MiB. There is nothing to set. frugl finds the window in the program's `causal_mask(x, window = W)`, so a design
of your own gets it too. The plan also names the copies of those keys and values that a chat may keep to go back far:

```
frugl new unsloth/gemma-3-270m-it --context 32768 -o gemma.frugl
frugl plan gemma.frugl --sample
```

<a id="where-the-time-of-a-step-goes"></a>
## Find the slow lines of your program

`frugl train --profile` prints the ten lines of your program that take the most of a training step:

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

- **The columns.** A line has the time of its forward pass, of its backward pass and of the update of the params. The
  times are the means of all steps after the first.
- **Several lines in a row.** frugl often computes several lines in one loop. Such a loop has one time, so its row names
  all of its lines.
- **A function that comes with frugl**, such as `attention`, counts for the line that calls it.

The model trains to the same bits as without `--profile`. It works with the C backend, which is the default, and needs a C
compiler.

## Look inside a training step

`docs/compiler/mlp.fgir` is a two-layer MLP with a hand-written backward pass and one SGD step. A `.fgir` file is a graph.
`run` computes one step in the interpreter and prints the loss, the predictions, the gradients and the updated parameters.
Get the file with `git clone --depth 1 https://github.com/ambujone/frugl && cd frugl`:

```
frugl check docs/compiler/mlp.fgir
frugl run docs/compiler/mlp.fgir --set x=1,2,0,0,-1,1 --set y=7,1.5,1,2 --set lr=0.5
```

```
loss : f32[] = 0.0390625
pred : f32[2,2] = [7.25, 1.625, 1.25, 2.125]
...
b2 <- [-0.125, 0.9375]
```

`docs/compiler/mlp_forward.fgir` is the same model with only the forward pass. `grad` appends the backward pass and the
update and prints the step. It computes the same gradients and updates as the hand-written version. `lower` prints the
graph of a program:

```
frugl grad docs/compiler/mlp_forward.fgir --opt sgd
frugl lower examples/tiny/tiny.frugl
```

[How frugl compiles a model](compiler.md) explains what happens between the two.

## Write a training step as C

`build` writes the step to a folder and prints the command that compiles it:

```
frugl build docs/compiler/mlp.fgir -o build/mlp --emit-main
frugl build examples/tiny/tiny.frugl -o build/tiny --emit-main
```

`build/mlp` then holds `mlp.c`, `mlp.h` and `frugl_rt.h`. With `--emit-main` there is also `mlp_main.c`, a small program
that runs the step. On macOS compile and run it like this:

```
cd build/mlp
cc -std=c99 -O2 -ffp-contract=off -fno-math-errno -fno-trapping-math mlp.c mlp_main.c -o mlp -lm -pthread -framework Accelerate
./mlp
```

Elsewhere the command ends with `-DFRUGL_GEMM_CBLAS -DFRUGL_CBLAS_OPENBLAS -lopenblas` if OpenBLAS is installed. If not it
ends with `-DFRUGL_GEMM_PORTABLE`.

- **Run more steps.** `./mlp -n 3` runs 3. The comment at the top of `mlp_main.c` lists its options.
- **See the loss fall.** Without `--feed` the inputs are zero and `lr` is 0. The driver says so. With `./mlp -n 3 --scalar
  lr=0.5` the loss falls.
- **Make it faster.** Add `-march=native` to use the vector instructions of your processor, such as AVX2 and AVX-512. With
  the portable GEMM the results stay the same bits.

## Test frugl itself

`cargo test --workspace` in the [source of frugl](install.md#from-source) takes about 12 minutes on a busy laptop. In CI it
takes 7 to 10 minutes on macOS and Linux. The tests on Metal cover the tiny model and the 3.2M-param GPT. The llm.c GPT-2
check runs on Metal with `FRUGL_LLMC_BACKEND=metal`.
