# Using frugl

This page walks through every command, the example programs, the data
formats and checkpoints. The [README](../README.md) has the short version,
and the [language reference](language.md) covers the syntax and the
builtins. Run the commands from the repository root.

## Commands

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
./target/release/frugl sample examples/tiny/tiny.frugl --load tiny.bin --prompt "mary "
cargo test --release
```

On Apple silicon, `--backend metal` runs the step's kernels on the GPU.
It is macOS only:

```
./target/release/frugl train examples/tiny/tiny.frugl --backend metal
```

Metal runs every example. Tests cover the tiny model and the 3.2M-param
GPT, and the llm.c GPT-2 check runs on Metal with
`FRUGL_LLMC_BACKEND=metal`. It is not fast yet: in one check on a busy M4,
a Metal step of the tiny model took about 3 times as long as a C step.
`--gemm mps` runs the step's matrix multiplies in Metal Performance
Shaders instead of frugl's own tiled kernel. MPS adds the products in its
own order, so the losses are close to the tiled kernel's but not the same
bits.

With an NVIDIA GPU and `nvcc` from the CUDA toolkit, `--backend cuda`
runs the kernels on that GPU. See [CUDA](#cuda).

The tests take 7 to 10 minutes in CI, which runs `cargo test --workspace`
on macOS and Linux, and about 12 minutes on a busy laptop.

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

Elsewhere the command ends with `-DFRUGL_GEMM_CBLAS -lopenblas` if
OpenBLAS is installed, and with `-DFRUGL_GEMM_PORTABLE` if not. `./mlp -n 3`
runs 3 steps,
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
seconds. [memory-planning.md](memory-planning.md) shows the
report and more examples.

## The tiny example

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
rhymes reach 2.50. The time is for the C backend on an Apple M4, from one
run with the default threads, and it counts the first steps: 0.85 ms per
step. The 0.47 ms per step in the README's table is the median of 3 runs
on one thread after 10 warmup steps. The first run also compiles the step
with `cc`, which takes about 7 seconds on an idle M4 and longer on a busy
one. The compiled step is kept in `~/.cache/frugl` (or
`$XDG_CACHE_HOME/frugl`), and later runs load it.
At the end, `train` prints 100 characters the model generates after the
first character of the text.
Options set the steps, the seed, another text file, f32 and the sample
(`--sample N`, `--prompt`, `--temperature` and `--sample-every-eval`).

## Checkpoints and sampling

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

## Shakespeare

The Shakespeare example (0.8M params) trains in just under 2 minutes on
one M4 core and learns the shape of a play, with speaker names such as
`GLOUCESTER:` before each speech.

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
and 1.72 on the held-out text. The losses reproduce. The sample text can
differ between runs and machines after a few lines. One run wrote:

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

## Token files and the tokenizer

Data files ending in `.bin` hold GPT-2 tokens in the format of llm.c's
`dev/data` scripts: a header of 256 little-endian int32 values (the magic
number 20240520, the version 1 and the number of tokens), then the tokens as
uint16. Every token must be below the `classes` of the loss. frugl maps
the file from disk instead of reading it into memory. It was checked on the
tinyshakespeare files that llm.c's `dev/data/tinyshakespeare.py` writes:
a small GPT trains on them in both backends.

To turn tokens into text, `train` and `sample` take `--tokenizer` with the
`gpt2_tokenizer.bin` that llm.c's `train_gpt2.py` writes. Like llm.c,
sampling starts after the end-of-text token 50256, which also separates the
stories in TinyStories.

With the tokenizer, `--prompt` gives the text to continue. frugl splits it
into GPT-2 tokens with GPT-2's byte-pair encoding and puts them after the
end-of-text token. The tokenizer file lists no merges and frugl needs none:
GPT-2 numbers its tokens in merge order, so the pair of neighbors that
forms the token with the lowest id is the next merge.

The tokens are the ones tiktoken's `gpt2` encoding gives. That was checked
on 1.28 million strings: every Unicode character in several contexts, every
token of the vocabulary, random token sequences and mixed text with
contractions, numbers, whitespace runs and several scripts. All of them
matched tiktoken 0.14 and OpenAI's `encoder.py`, except strings with a
character newer than the Unicode version of the reference (16 for tiktoken,
17 for `encoder.py` with the `regex` module). Whether such a character
counts as a letter or a number follows the Unicode version of the Rust
toolchain that built frugl, so it can split words differently there.
GPT-2's byte-pair encoding is the only one: frugl has no SentencePiece or
other tokenizer.

## TinyStories

On a MacBook's CPU (Apple M4, 4 threads), frugl trained a 7.6M-param GPT on
TinyStories in 85 minutes: 12,000 steps of 16x128 tokens, with other jobs
running on the machine. The loss fell from 10.85 at the first step to 2.13
on held-out stories (2.10 on the last training batch), and the model writes
stories like this one (temperature 0.8, as generated, cut after two
paragraphs):

> Once upon a time, there was a little boy named Timmy. Timmy loved to play
> with his toys and run around outside. One day, Timmy's mom gave him a new
> toy to play with, but Timmy accidentally knocked over the toy box. It broke
> and soon he got a toy car that he was really sad.
>
> Timmy's mom saw that he was sad and asked him what was wrong. Timmy told
> him that his toy car was broken and couldn't play with his toy car. His mom
> explained, "Don't worry, we can fix it fix it together."

The program is
[examples/tinystories/stories.frugl](../examples/tinystories/stories.frugl),
and [examples/tinystories/train.log](../examples/tinystories/train.log) is the
log of that run.

To reproduce it, make the data with [llm.c](https://github.com/karpathy/llm.c).
In an llm.c checkout, `python dev/data/tinystories.py` writes
`TinyStories_train.bin` and `TinyStories_val.bin` to `dev/data/tinystories/`,
and `python train_gpt2.py` writes `gpt2_tokenizer.bin`. Copy the three files
to `examples/tinystories/` and run:

```
./target/release/frugl train examples/tinystories/stories.frugl --backend c --warmup 10 --tokenizer examples/tinystories/gpt2_tokenizer.bin --save stories.ck
./target/release/frugl sample examples/tinystories/stories.frugl --load stories.ck --tokenizer examples/tinystories/gpt2_tokenizer.bin
./target/release/frugl sample examples/tinystories/stories.frugl --load stories.ck --tokenizer examples/tinystories/gpt2_tokenizer.bin --prompt "The little dragon didn't want to"
```

The last command continues the prompt. The model of that run wrote, with
`--seed 1`:

> The little dragon didn't want to stop playing inside. He felt scared and
> didn't know what to do. He knew he had to be inside the house.

frugl maps the token files from disk instead of reading them into memory.
That run predates the change and peaked at 3.8 GB. The same program now
peaks at a 1.21 GB memory footprint, with evaluation, sampling and
`--save`. Its step plans 1.10 GiB, which is 1.18 GB.

## A small Llama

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

## GPT-2 124M

For GPT-2 124M at batch 4x64 with AdamW, `frugl plan` fits one training step
in 1.93 GiB of planned memory. Planned memory counts the params, the
optimizer state and the temporary buffers of the step, not the whole
process. Here that is 1.39 GiB of params and optimizer state and 551 MiB of
temporary buffers, which would need 1.54 GiB without reuse. Loaded with the
GPT-2 124M weights, frugl's GPT-2 matches the logits, loss, gradients and 10
training losses that llm.c checks its own CPU trainer against, as closely
as llm.c does. See [Checked against llm.c](llmc-check.md).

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

## Against PyTorch

Measured on an Apple M4 against PyTorch 2.15 in eager mode (no
`torch.compile`), one thread each:

| Model | frugl, C backend | PyTorch 2.15, eager |
|---|---|---|
| GPT, 3.2M params, batch 16x64 | 61 ms/step, 233 MB | 58 ms/step, 451 MB |
| tiny GPT, 27k params, batch 8x16 | 0.47 ms/step, 21 MB | 0.94 ms/step, 332 MB |

The 3.2M-param GPT is the fair comparison. There PyTorch is about 5% faster
on one thread. With 4 threads each, frugl is about 5% faster: 38 against 40
ms/step. On the tiny example frugl is about 2x faster, which mostly
measures PyTorch's overhead per op. At 27k params most of PyTorch's memory
is its own runtime, not the model, so the 233 MB against 451 MB at 3.2M
params shows a smaller footprint, not a better plan. frugl runs large
kernels on a thread pool. With the portable GEMM the results are the same
bits for any thread count. Accelerate's GEMM, the default on macOS, does
not promise that, and neither does OpenBLAS's, the default on Linux when
OpenBLAS is installed (`libopenblas-dev` on Debian and Ubuntu). The
environment variable `FRUGL_BLAS` picks the GEMM: `auto`, `portable`,
`accelerate`, or the name of a CBLAS library to link, such as `openblas`.
frugl sets OpenBLAS to one thread and splits large matrix products over
its own pool, so `--threads` and `FRUGL_THREADS` apply and
`OPENBLAS_NUM_THREADS` has no effect.

Both use float32 and the same data, with the median of 3 runs after 10
warmup steps. Memory is the max RSS (resident set size: the most memory the
process held) that `/usr/bin/time -l` reports. To rerun:
`frugl train <program> --backend c --warmup 10 --threads 1` and
`python bench/torch_gpt.py --config <tiny|3m> --threads 1`, both under
`VECLIB_MAXIMUM_THREADS=1 /usr/bin/time -l`. The programs are
`examples/tiny/tiny.frugl` and `bench/gpt_3m.frugl`.

## CUDA

On a machine with an NVIDIA GPU, `--backend cuda` runs the step's kernels
on the GPU and its matrix products in cuBLAS:

```
./target/release/frugl train examples/tiny/tiny.frugl --backend cuda
```

It needs `nvcc` from the CUDA toolkit on the `PATH`, which compiles the
step, and the NVIDIA driver. Without them the command stops and says what
is missing. `frugl sample --backend cuda` runs the forward model the same
way. `--portable-gemm` and `--threads` do not apply.

Measured once on a Kaggle machine with a Tesla T4, CUDA 13.0 and 4 CPUs,
against the C backend on the same machine:

| Model | CUDA | C backend | Largest loss difference |
|---|---|---|---|
| tiny GPT, 27k params, batch 8x16, 200 steps | 1.18 ms/step | 5.08 ms/step | 4.9e-7 |
| GPT, 3.2M params, batch 16x64, 200 steps | 11.0 ms/step | 239 ms/step | 1.6e-2 |
| GPT-2 124M, batch 4x64, 8 steps | 81 ms/step | 1,932 ms/step | 5.7e-7 |

The times are the median step after 2 warmup steps. The loss difference is
relative to the C backend's loss, over every training and evaluation loss
of the run. The losses of the 3.2M-param GPT are sensitive to rounding:
the two backends agree to 5.4e-7 for the first 6 steps and then drift apart.
The GPT-2 run starts from random params and reads the nursery rhymes as
characters, so it measures the step, not training.

The same tests run in two ways. In CI the generated CUDA file is compiled
as C, which runs the threads of every kernel one after another on the
CPU, so no GPU is needed. `scripts/kaggle-cuda.sh` builds them with `nvcc`
and runs them on a Kaggle GPU, then trains the three models above with
`cargo run --release -p frugl-codegen-cuda --example cuda_train`.
