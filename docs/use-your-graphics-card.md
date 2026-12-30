# Use your graphics card

You train and chat on NVIDIA cards, on two computers, on a Mac or through Vulkan.
Run the commands in the folder that [holds `examples`](install.md#get-the-examples).

## CUDA

On a machine with an NVIDIA GPU, `--backend cuda` runs the step's kernels
on the GPU and its matrix products in cuBLAS:

```
frugl train examples/tiny/tiny.frugl --backend cuda
```

It needs the NVIDIA driver, version 525.60.13 or newer, a C++ compiler and
NVIDIA's compiler for the GPU with cuBLAS. These commands install all but the
driver on Ubuntu and Debian:

```
sudo apt install build-essential python3-venv
python3 -m venv ~/.frugl-cuda
~/.frugl-cuda/bin/python3 -m pip install nvidia-cublas-cu12
```

The last one downloads 671 MB, which take 1.1 GB on the disk. On other Linux
systems install a C++ compiler such as `g++` and run the last two commands.
frugl looks for the packages in the `python3` next to the `frugl` command, as in
a virtual environment, then in `~/.frugl-cuda` and then in the `python3` on the
`PATH`. PyTorch for CUDA installs the same packages, so an environment that has
it needs no other one. With `nvcc` from the CUDA toolkit on the `PATH` frugl
uses the toolkit, whose NVRTC compiles the kernels, and needs no Python. If
something is missing or damaged the command stops and says what to install.

frugl supports the CUDA toolkit from version 13.0 and NVIDIA GPUs from the Turing
generation, such as the Tesla T4. A patch for older ones is welcome.

The step's kernels and the code that starts them compile in several parts.
They run one per CPU and at most 6 at once, or as many as
`FRUGL_JOBS` says. After an edit of the program only the kernels that the
edit changed compile again. The others come from `~/.cache/frugl`, which
keeps the ones used last. The models that write text compile while the step
trains, and not at all with `--sample 0`. `frugl sample --backend cuda` runs
the forward model the same way.
`--portable-gemm` and `--threads` do not apply.

Before it compiles the step, `frugl train --backend cuda` compares the
plan with the memory that is free on the GPU, after what other programs
hold. A step that fits runs as planned. If it leaves CUDA less than 512 MiB,
a note names a `--budget` that leaves more. Without a `budget` in the program
and without `--budget`, a step that does not fit is planned for what is free
and the run prints the budget it took. With a budget, such a step stops the
run and the error names a `--budget` that fits in what is free, or the
smallest plan if none does.
With `--devices` the GPU with the least free memory counts.

A training step with frozen weights in bf16 or q4, such as a LoRA, runs
the matmuls that read them in f16 on the GPU's tensor cores and keeps
their sums in f32. That rounds the activations and their gradients to
f16 for these matmuls, as training with mixed precision does. On a Tesla
T4 a rank-16 LoRA step of Qwen3-0.6B at batch 4x128 took 217 ms this way
and 475 ms in f32, and the loss differed by at most 0.009 in 30 steps.
`--weights f32` keeps the frozen weights and these matmuls in f32. The
held-out loss is always computed in f32.

An activation that frozen weights in f16, bf16 or q4 multiply is kept in f16
too, if another matmul reads it and the backward pass reads it only in
matmuls, as with LoRA. Each has a scale of its own, so small and large
activations fit. With enough tokens in a step the queries, keys, values and
weights of attention are stored in f16 too. Its scores stay in f32.

A LoRA step also keeps its other large values in f16, those of 65,536 numbers or
more: the sums of the layers, the outputs of norms, MLPs and matmuls, and their
gradients. So the GPU moves fewer bytes for each step and the plan is smaller:
24.09 GiB for a rank-16 LoRA on Qwen3-0.6B at batch 2x2048, where frugl 0.5.15
planned 27.40 GiB. The logits, the loss, the LoRA itself and the sums of the
gradients stay in f32. The step multiplies the gradients by a scale and divides
the sums by it. If a gradient does not fit f16, the step runs again on the same
batch with half the scale. An activation above 65504 stops the step with an error
before the model changes. `--matmul f32` keeps all these values in f32.

To fine-tune on long texts, give a `--budget`. The planner then computes the
scores of attention again in the backward pass instead of keeping them, and
the kernels of attention run for some of the heads at a time. For a rank-16
LoRA on Qwen3-0.6B at batch 2x2048, `frugl plan --backend cuda --weights f16`
shows 24.09 GiB without a budget. With `--budget 13GiB` it plans 11.65 GiB
for 5.4% more work. On Qwen3-8B with q4 weights at batch 4x512, `--budget 7GiB`
plans a step of 7.26 GiB with what CUDA itself takes, for a GPU with 8 GB.

`frugl train --backend cuda` stores the frozen params in f16 unless
`--weights` or a `store` clause for frozen params says otherwise. cuBLAS
then reads the weights as they are stored. bf16 weights have to be
unpacked to f16 before every matmul. The same step took 194 ms with f16
weights and 222 ms with bf16 weights on a Tesla T4 (medians of 3 runs in
one session). The loss differed by at most 0.010 in 30 steps. f16 rounds
every weight to nearest even and holds magnitudes from 2^-24 to 65504: a
weight below 2^-17 keeps fewer bits than in bf16 and one above 65504
becomes infinity. `--weights bf16` keeps bf16. Give it to `frugl new` and the
program says so for every later command.

A model whose weights all train multiplies in f32. `--matmul f16` runs its
large matmuls in f16, those of 2^27 products or more. What these matmuls read
stays in f16 between kernels. The outputs of norms and gelu are stored only in
f16. A gradient gets one f16 copy with a scale of its own, so it needs no loss
scaling. The update of a weight writes its f16 copy for the next step. The
sums, the weights and the gradients of the weights stay in f32. On a Tesla T4
a GPT-2 124M step at batch 4x64 took 36.85 ms against 74.6 in f32 and 41.3
with PyTorch 2.16 (`torch.compile` with `reduce-overhead` and autocast to
f16). The GPU peaked at 2,083 MiB against 1,903 in f32 and 2,607 with PyTorch.
A 3.2M-param GPT at batch 16x64 took 5.1 ms against 8.8 in f32 and 3.1 with
PyTorch. These are medians of 3 rounds in turns in one session. The loss of
GPT-2 124M differed by at most 0.0002 in the first 30 steps. After 2,000 steps
the held-out loss of the 3.2M-param GPT was 0.5% higher than in f32 on average
over 24 seeds and from 2.3% lower to 4.3% higher for single seeds. With 8 of
these seeds two f32 runs that start one rounding apart ended between 0.4% lower
and 0.3% higher. The plan and `--budget` count the extra memory. A weight or a
forward value above 65504 stops the step with an error before the model
changes.

With `--matmul f16` on a CUDA GPU attention also skips what a mask hides, such as
the tokens of another text in the same row:

```frugl
let y = softmax(where(may_see, q @ k.T * (1.0 / sqrt(D)), -1e39)) @ v;
```

frugl cuts the scores in tiles of 64 by 64, computes the tiles where the mask leaves a
pair and stores none of them. It does so for attention without dropout on its weights
whose heads have 8, 16, 24 and so on up to 64 values, where the numbers of queries and of
keys are multiples of 64. `frugl plan` with the same options shows the memory. A model with
4 heads that trains on rows of 11,264 tokens, whose masks leave 7% of the tiles, peaked at
3,309 MiB on a Tesla T4. The scores of one of its blocks alone would take 3.8 GiB.

### Several GPUs

[Train an LLM on two GPUs](train-on-two-gpus.md) has the commands. This is every detail.

`--devices N` trains on N GPUs of one machine, such as the two T4s of a
Kaggle notebook:

```
frugl train examples/tiny/tiny.frugl --backend cuda --devices 2
```

Each GPU holds the whole model and takes one batch at a time. A step takes
N times the batches of the program's `accumulate` clause, or N batches
without one. The GPUs compute the gradients of their batches at once. While
a batch goes on, its GPU copies the sum of each gradient to host memory as
soon as the batch no longer changes it, and the other GPUs add it to theirs.
They add up the sums in the order of the batches, and then every GPU makes
the same update. So `--devices 2` trains to the bit as `accumulate 2` on one
GPU, with the same losses and the same checkpoint. The losses of a LoRA differ
in their last digits, since one GPU keeps its large gradients in f16 and
several keep them in f32. `--matmul f32` gives the same bits on both. With more
than 8 GPUs the host adds up the sums. `--save`, `--load`, frozen params and
LoRA work as on one GPU. A run that goes on from a checkpoint with `--load`
takes as many batches a step as it is given, so give it the same `--devices`
to keep the bits of a run that never stopped. To go on with one GPU leave
out `--devices 2` and set `accumulate 2;` in the train block, or twice the
number that is there. After a run that was split over two GPUs, which the end
of this section describes, leave the train block as it is. The budget and the GPU memory that `frugl train`
prints hold for each GPU. The line also names the host memory for the sums:
4 bytes for each trained param on each GPU, about 1 GB for GPT-2 124M on
two. A program with a `reward` clause and a run with `--sealed` train on one
GPU.

After the third step `frugl train` prints one line with the time of a step
on the GPUs: running the batches, adding up the gradients after them and the
update. From these times it estimates how long one GPU would take for the
same step. When one GPU would clearly be faster, the line says so and names
the `accumulate` that gives one GPU the same steps. It says nothing when it is
close. One GPU can be faster for a model with many params and small batches,
where adding up the gradients takes longer than a batch.
Longer rows or more of them in a batch give the GPUs more to compute while
they add up the sums.

A model that is too large for one GPU trains on two. If the step does not fit
in the budget on one GPU, or in the memory that is free, `--devices 2` does one
of two things:

- Each GPU trains a copy of the step and
  [frozen weights wait in host memory](memory-planning.md#frozen-weights-in-host-memory).
- A split puts the first layers on GPU 0 and the others on GPU 1. frugl picks
  the layer where it cuts so that both fit and recomputes on each GPU only
  what that GPU needs.

frugl takes the one that trains more rows a second and prints which and why
before the run. Two copies hold the weights in the memory of the computer
twice, so if they need more than 3/4 of it frugl splits the layers. It also
splits them if the weights that can wait are too few, as in a model whose
weights all train. A split writes no text, so leave out `--sample` and
`--prompt`, or frugl takes the copies if they fit and stops with an error if
they do not.

The two take different steps. Each step of the copies takes two times the
batches of the program's `accumulate` clause and a split takes those of the
program. `frugl train` prints a command that goes on with a run that ended
early. If the memory that is free made the choice, the command names it as the
budget, so that the run goes on with the same choice. Give the same `--budget`
if you write the command yourself.

Both GPUs get the same budget. It is at most what is free on the one that has
less free, minus what CUDA needs for itself. What the other has free on top
stays unused. `frugl plan` prints the same without a GPU if you give it a
budget:

```
frugl new Qwen/Qwen3-30B-A3B --lora 8 --weights q4 --batch 1 --context 1024 -o moe.frugl
frugl plan moe.frugl --backend cuda --devices 2 --budget 13.5GiB
frugl train moe.frugl --backend cuda --devices 2 --budget 13.5GiB --sample 0
```

The two copies of this step take 32.24 GiB of host memory. On a computer with
less than 42.99 GiB, such as a Kaggle notebook, `frugl train` splits the
layers and `frugl plan` prints that split below the copies:
13.78 GiB on GPU 0 with layers 0 to 24 and 13.95 GiB on GPU 1 with layers 25
to 47, with what CUDA keeps for itself. With `--matmul f32` such a split trains
to the bit as one GPU does, with the same losses and the same checkpoint. Without
it the losses of a LoRA differ in their last digits. The checkpoint of a split
loads on one GPU or on two. The losses can differ in their last digits with
`allow store bf16 for activations` or `--matmul f16`, since a split may store
other values in fewer bits than one GPU does. The same can happen if both GPUs
train one matrix, such as a token table that is also the head, or multiply a
value that no norm comes before. In a long run such differences grow.
`frugl plan` and `frugl train` print a note then. A split ignores
`allow store int8 for optimizer` and says so. The model needs a loop over its
layers, `for l in 0..L`. Write text from the checkpoint with `frugl sample`
after the run.

Two splits on two T4 cards with 16 GB each show the memory. LoRA on Qwen3-14B
with 9 GiB on each took 9,283 MiB on one card and 9,255 MiB on the other. On one
card it took 13,937 MiB with the same losses and the same checkpoint.
Qwen3-30B-A3B in q4 with LoRA of rank 8 on the attention and every expert, which
trains more weights than the program above, took this with one row of 1,024
tokens and `--budget 13.5GiB`:

| | Layers | Planned | Used |
|---|---|---|---|
| GPU 0 | 0 to 23 | 14,275 MiB | 13,887 MiB |
| GPU 1 | 24 to 47 | 14,295 MiB | 13,909 MiB |

A step took 8.23 s, over 8 steps after 2 to warm up. On one T4 with the same
budget and 10.12 GiB of the weights in host memory it took 9.83 s, with the same
losses. That run shows the memory and the time and not what the model learns.

Without an NVIDIA GPU of your own, you can run frugl on a free one in
[this Kaggle notebook](https://www.kaggle.com/code/adwee59412/frugl-quickstart).

`frugl serve --backend cuda` with Qwen3-0.6B wrote 239.4 tokens per second with q4 weights, 174.4 with q8 and
148.6 with bf16 on a Tesla T4. [Qwen3-0.6B on a Tesla T4](t4-2026-12-18.md) has a run next to Ollama, llama.cpp and
vLLM with the first token and long chats.

How soon a reply starts depends on how many new tokens the model reads. At
the default context of 1024 `frugl serve` gave its first token after about 0.10 s for 13 to 190 new tokens, 0.49 s for 790 and 0.50
s for 1,000. At a context of 4096 it took 1.2 s for 2,000 and 3.1 s for 3,900.
`frugl chat` started its reply after 0.15 s for a short message, 0.32 s for
about 100 new tokens and 0.34 s for about 200.

A training step also takes memory outside the
arena where its matmuls widen frozen weights or round an activation to f16.
`frugl train --backend cuda` and `frugl plan --backend cuda` count that
memory in the plan and in `--budget`, and the arena gets the rest. The
gradient of the logits is part of the arena: 2 bytes for each logit of a
batch when the LM head is frozen in bf16, f16 or q4.
The last line of the plan adds 512 MiB for CUDA itself (its context, cuBLAS and the
code of the kernels), which no budget counts. GPUs peaked 125 to 140 MiB
above the rest on a T4, 255 to 280 MiB on an A10 and about 420 MiB on an
L40S. Leave the memory for CUDA free when you set a budget. `frugl serve`
counts neither.

On a Kaggle machine with a Tesla T4 and 4 CPUs a GPT-2 124M step at batch 4x64 took 82.5 ms with CUDA and
1,839 ms with the C backend. The losses of 8 steps differed by at most 5.7e-7.

A later run timed llm.c on the same step. Each tool ran 5 times, in turns, for 100 steps after 10 warmup steps. The times are medians of the runs' median
steps, and the memory is the peak that the GPU reported:

| GPT-2 124M, batch 4x64, Tesla T4 | ms/step | peak GPU memory |
|---|---|---|
| frugl, CUDA backend, fp32 | 85.8 | 2,101 MiB |
| llm.c `train_gpt2_fp32.cu`, fp32 | 81.3 | 2,263 MiB |

To see where a step of your own program spends its time on an NVIDIA GPU, run
`cargo run --release -p frugl-codegen-cuda --example cuda_times -- FILE.frugl
--weights q4`. It prints the time of each kernel, the slowest first, and needs
no weights and no tokens. It needs the [source of frugl](install.md#from-source).

### Two computers

Two computers train one model together. Measured on CPUs, a step took 12.5 seconds in place of 22.2 on
[two machines with 4 cores each in one data centre](../bench/two-computers.md), 1.78 times as fast.
[Train one LLM on two computers](train-on-two-computers.md) has the commands. This is every detail.

```
frugl train examples/tiny/tiny.frugl --save tiny.ck --host
```

The computer with `--host` waits and prints the command for the other one, with `--join`, its address and
a code. Both need the same version of frugl and the same program, data and weights. frugl compares them
before the first step.

- **How a step is shared.** `accumulate N;` in the train block gives a step N batches. They are cut in two
  parts. Each computer sums the gradients of its part and sends them to the other in bf16. Both add
  the second part to the first and make the same update. A program without `accumulate`
  takes two batches a step.
- **How many each takes.** frugl times one batch on both and cuts the N batches by their speed. A larger
  N lets it cut closer. `--parts 3,1` sets the cut yourself: 3 for the computer with `--host`.
- **What is the same.** The weights depend on the cut and not on which computer took which part. So one
  computer with `--parts 3,1` writes the same file as two, if all have the same kind of processor or GPU
  and the same backend. A run without `--parts` sums the whole step in one go and rounds in other places. A Mac
  and an NVIDIA card, or two kinds of CPU, also round in other places. frugl compares the weights at
  every step and after the last one. If they part, the computer with `--host` goes on alone and the other one stops.
- **When one leaves.** The other one computes both parts from that step on. Nothing is lost and the
  file is the one that both would have written.
- **Who can take part.** The port opens with `--host` only and closes when the other computer is there. The code
  has 128 random bits and works for one run. Each side proves that it knows the code without sending it.
  Every message is encrypted and signed with keys made from the code, with the SHA-256 that is
  part of frugl. Keep the code to yourself: whoever has it and a recording of the network can read the
  gradients.

To use a link that you already trust, go through ssh. Start the first computer with `--host`, open the way on
the second one with `ssh -N -L 50123:127.0.0.1:50123 you@first`, with the port that the first one printed, and
write `--join 127.0.0.1:50123/CODE` there.

## Vulkan

Train and chat with nothing to install but a Vulkan driver. Add `--backend vulkan`:

```
frugl train examples/tiny/tiny.frugl --backend vulkan
frugl chat Qwen/Qwen3-0.6B --backend vulkan --weights q4
```

It needs Linux and a driver that knows Vulkan 1.2. If a computer has two graphics
cards, frugl takes the one that is not part of the processor. It names what it
runs on before it starts.

- `train`, `sample`, `score`, `predict`, `chat` and `serve` take it, with weights in f32,
  bf16, f16, q8 and q4. LoRA works with each of them.
- The memory is one block of the size that `frugl plan --backend vulkan` prints and
  16 MiB for the way in and out.
- Before a run frugl trains a small copy of your program on your card and compares
  its loss, its weights and the state of its optimizer with the interpreter's.
- A saved model is the same file as with every other backend.

An NVIDIA T4 and Mesa's Vulkan driver for the processor have run it. On both the losses
of 50 steps of `examples/tiny` were within 1.1e-6 of the interpreter's, relative to them.
AMD and Intel cards are untested. Be the first to check yours: run this in a clone
of the repo, which takes five minutes after the build, and send what it prints as an
[issue](https://github.com/ambujone/frugl/issues):

```
scripts/check-card.sh
```

## On a Mac

Measured on a fanless MacBook Air (M4, 16 GB) on one thread:

| Model | frugl, C backend |
|---|---|
| GPT, 3.2M params, batch 16x64 | 56 ms/step, 231 MB |
| tiny GPT, 27k params, batch 8x16 | 0.47 ms/step, 23 MB |

With 4 threads the 3.2M-param GPT takes 31 ms/step.

frugl runs large kernels on a thread pool. With the portable GEMM
the results are the same bits for any thread count. Accelerate's GEMM, the
default on macOS, does not promise that, and neither does OpenBLAS's, the
default on Linux when OpenBLAS is installed (`libopenblas-dev` on Debian
and Ubuntu). The environment variable `FRUGL_BLAS` picks the GEMM: `auto`,
`portable`, `accelerate`, or the name of a CBLAS library to link, such as
`openblas`. frugl sets OpenBLAS to one thread and splits large matrix
products over its own pool, so `--threads` and `FRUGL_THREADS` apply and
`OPENBLAS_NUM_THREADS` has no effect.
On x86-64 Linux with OpenBLAS and a processor with AMX, such as an Intel Xeon of the
4th generation or later, frugl multiplies by bf16 weights in the tiles of AMX.
That needs no flag: the program asks the processor itself. It needs GCC 11 or Clang 12.
A matrix product of at most 8 rows whose second matrix is transposed and
whose first is not, such as a linear layer on the one token of a
generation step, does not go to OpenBLAS if you have a C compiler: frugl computes it as dot products
and splits its columns over the pool. Other products of few rows, such as
attention over the cached values, go to OpenBLAS.
Without a C compiler frugl loads
Accelerate or OpenBLAS itself, so there `FRUGL_BLAS` is `auto`, `portable`,
`accelerate` on macOS or `openblas` on Linux.

The times are in float32 and the median of 5 runs after 10
warmup steps, or 7 runs of 2,000 steps for the tiny model. Memory is the
max RSS (resident set size: the most memory the process held) that
`/usr/bin/time -l` reports. To rerun:
`frugl train <program> --backend c --warmup 10 --threads 1` under
`VECLIB_MAXIMUM_THREADS=1 /usr/bin/time -l` and with `--steps 2000` for
the tiny model. The programs are
`examples/tiny/tiny.frugl` and `bench/gpt_3m.frugl`.

For GPT-2 124M at batch 16x256, [memory-planning.md](memory-planning.md#measured-against-pytorch)
compares the peak memory of real runs with frugl's plans and with PyTorch.

## Against Ollama on a Mac

`frugl serve` and Ollama 0.40.21 took turns on a fanless M4 MacBook Air
on AC power, with SmolLM2-135M-Instruct at a context of 4096. Each reply
was 256 greedy tokens and each number is a median of 5 warm runs. The
prompt had 47 tokens (short) or 588 (long):

| SmolLM2-135M on an M4 | frugl | Ollama |
|---|---|---|
| q4 against Q4_0, tokens per second, short / long | 513 / 455 | 344 / 408 |
| q8 against Q8_0, tokens per second, short / long | 243 / 358 | 187 / 305 |
| bf16 against F16, tokens per second, short / long | 275 / 253 | 233 / 216 |
| q4, first token, short / long | 0.055 s / 0.186 s | 0.038 s / 0.099 s |
| q4, peak memory | 378 MB | 337 MB |

frugl generates faster in every format. Ollama gives the first token
sooner and uses less memory. The first token row is from a later run of
the same setup. Both engines varied a lot in the q8 rows of
the short prompt. With Qwen3-1.7B, frugl 0.5.4 generated 73.9 tokens per
second with q4 weights after a prompt of 51 tokens, against 66.3 for
Ollama's Q4_K_M and 73.3 for its Q4_0. It was behind with q8 weights,
45.3 against 48.4, and its first token came 3.6 to 10 times later. In a
later run, frugl's first token came after 0.17 s for a prompt of 51
tokens and 0.93 s for 595 with q4 weights, against 0.10 s and 0.63 s for
Ollama's Q4_0.
