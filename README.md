# frugl

[![test](https://github.com/ambujone/frugl/actions/workflows/test.yml/badge.svg)](https://github.com/ambujone/frugl/actions/workflows/test.yml)

A small language and compiler for training and running LLMs, with the
memory checked before you run.

- **Trains GPT-2 124M in 3.13 GiB** for 16% more FLOPs, against 6.90 GiB for
  eager PyTorch and 5.32 GiB with checkpointing. These are process peaks at
  batch 16x256 on an Apple M4 CPU. ([details](#the-memory-planner))
- **A step that cannot fit is a compile error** that says what would make it
  fit. ([example](#the-memory-planner))
- **Trains all the weights of Llama 3.2 1B on a fanless 16 GB MacBook Air**,
  in an 8.25 GiB plan with bf16 activations and int8 optimizer state. A step
  of 128 tokens takes 2.9 s. ([details](#a-llama-family-model-from-hugging-face))
- **Runs a GPT-2 124M step in 81 ms on a Tesla T4**, in fp32 at batch 4x64,
  against 86 ms for torch.compile with fused AdamW and 77 ms for llm.c.
  ([details](docs/guide.md#cuda))
- **Chats with SmolLM2 and Qwen3 and serves them to OpenAI clients**, from
  their Hugging Face files. ([details](docs/guide.md#chat))

**[Try it in your browser](https://ambujone.github.io/frugl/)**: type the
Hugging Face id of a Llama, Mistral, Qwen or text-only Gemma 3 model and see
whether training or running it fits your memory, with nothing to install. Or
[chat with a model on your computer in 5 minutes](#try-it-in-5-minutes).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/memory-budget-dark.svg">
  <img src="docs/img/memory-budget-light.svg" width="830" alt="As the budget falls from 8.87 GiB to 3.08 GiB, the planned memory of a GPT-2 124M step follows it down and the extra FLOPs rise to 16.1%. Below 3.08 GiB the program is refused. Measured peaks: PyTorch eager 6.90 GiB, PyTorch with checkpointing 5.32 GiB, frugl 3.13 GiB.">
</picture>

*GPT-2 124M at batch 16x256: planned memory and extra FLOPs from `frugl plan` at each budget, beside process peaks measured on an Apple M4 CPU.*

<img src="assets/frugl-demo.svg" width="830" alt="A terminal: frugl plan refuses GPT-2 124M at a 1.5 GiB budget and suggests int8 optimizer state, fits it at 1.75 GiB, then samples a short story from the TinyStories example.">

*The planner refusing GPT-2 124M at 1.5 GiB and fitting it at 1.75 GiB, then a sample from the TinyStories example. The plan search is sped up and seed 7 was picked from 12 tries.*

You write the model, the loss and the optimizer, in 84 lines for a tiny
GPT. The compiler derives the backward pass, plans every buffer of the
training step ahead of time and emits plain C, Metal on Apple silicon or
CUDA for NVIDIA GPUs.

Give the step a memory budget and the compiler recomputes activations in
the backward pass to fit it, or rejects the program and says why. The
budget covers the step itself: the params, the optimizer state and the
temporary buffers. Recomputing activations to fit memory is not a new
idea. See [Prior art](#prior-art) for how frugl relates to torch.compile,
XLA and Checkmate.

Why a language and not a Python library? A frugl program is the whole
training step with static shapes, so the compiler sees every value before
anything runs. That is what lets it turn a step that cannot fit into a
compile error instead of an out-of-memory error at run time.

Today frugl trains and runs small models on a laptop. The aim is to become
a language people pick to write and train LLMs. It is pre-alpha: about
32,000 lines of Rust (not counting tests, comments and blank lines) with no
third-party crates. It calls the system C compiler, plus Accelerate on
macOS. It runs on macOS and Linux. The
[language reference](docs/language.md) covers the syntax and the builtins.

## The language

The forward pass and the train block of the tiny example:

```
fn forward(m: GPT2, idx: i32[B, T]) -> f32[B, T, Vp] {
  var x = m.wte[idx] + m.wpe[0:T];                     // gather + broadcast
  for l in 0..L {                                      // static: unrolled, nodes tagged layer=l
    let h = layernorm(x, m.ln1_w[l], m.ln1_b[l]);
    x = x + linear(attention(linear(h, m.qkv_w[l], m.qkv_b[l])), m.attn_w[l], m.attn_b[l]);
    let h = layernorm(x, m.ln2_w[l], m.ln2_b[l]);
    x = x + linear(gelu(linear(h, m.fc_w[l], m.fc_b[l])), m.proj_w[l], m.proj_b[l]);
  }
  return layernorm(x, m.lnf_w, m.lnf_b) @ m.wte.T;     // tied LM head
}

train tiny {
  model     GPT2;
  data      train = tokens("rhymes.txt", B, T),
            val   = tokens("rhymes_val.txt", B, T);
  loss      mean(cross_entropy(forward(model, batch.idx), batch.tgt, classes = V));
  optimizer AdamW(lr = 3e-3, wd = 0.1);
  steps     200;
  eval      every 50 on val batches 4;
  budget    64 MiB;
  allow     store bf16 for activations, store int8 for optimizer;
}
```

The whole program, with the params, `layernorm`, `attention` and AdamW, is
[examples/tiny/tiny.frugl](examples/tiny/tiny.frugl): 84 lines, or 72
without comments and blank lines.
[docs/language.md](docs/language.md) explains each construct.

## The memory planner

`frugl plan` plans one training step without running it. Nothing is
trained or downloaded. With frugl installed (see
[Try it](#try-it-in-5-minutes)), this fits a GPT-2 124M step (batch 4x64, AdamW) in 1.75 GiB:

```
$ frugl plan examples/gpt2-124m/gpt2.frugl --budget 1.75GiB
persistent             1.39 GiB  (1493710848 bytes)  params 474.84 MiB, optimizer state 949.68 MiB
transient planned    352.51 MiB  (369630464 bytes)
total planned          1.74 GiB  (1863341312 bytes)
...
budget 1.75 GiB: fits, 14.98 MiB to spare
recomputed in the backward pass: cheap ops in layers 0-10
  759 values, 95.20 MFLOP more per step (+0.05%), 1.93 GiB planned without recomputation
```

At 1.5 GiB no plan fits. The compiler reports the smallest plan it found
and which allowance would make the step fit:

```
$ frugl plan examples/gpt2-124m/gpt2.frugl --budget 1.5GiB
error: examples/gpt2-124m/gpt2.frugl: training step does not fit: budget 1.50 GiB, smallest plan 1.59 GiB, over by 96.27 MiB
  recomputing cheap ops outside the layers, every op in layers 0-11
  persistent           1.39 GiB  params 474.84 MiB, optimizer state 949.68 MiB
  ...
  with `allow store bf16 for activations` the smallest plan is 1.59 GiB, still over by 91.39 MiB
  with `allow store int8 for optimizer` it fits: 1.24 GiB, recomputing nothing
```

A failing search has to rule out every plan. It skips the plans that a
lower bound on their size already rules out. Recomputation gives the same
losses and params, bit for bit. bf16 activations and int8 optimizer state
change results a little, so the planner uses them only where the train
block has an `allow` line. Each row below is one command, at batch 16x256:
`frugl plan examples/gpt2-124m/gpt2_16x256.frugl --budget SIZE`

| GPT-2 124M, batch 16x256 | planned | extra FLOPs | `--budget` |
|---|---|---|---|
| no recomputation | 8.87 GiB | 0 | `none` |
| cheap ops in every layer | 5.47 GiB | 0.05% | `5.48GiB` |
| also every op in every layer | 3.08 GiB | 16% | `3.1GiB` |
| also activations in bf16 | 2.62 GiB | 16% | `2GiB` (fails) |
| also optimizer state in int8 | 1.93 GiB | 17% | `2GiB` (fails) |

The file has no `allow` line, so the last two rows come from the failure
report at `2GiB`. FLOPs are not time: on
a 3.2M-param GPT, 17.5% more FLOPs made a step 35% slower (56 to 76 ms).
[docs/memory-planning.md](docs/memory-planning.md) explains the planner.
`frugl plan --sample` plans generating text instead: the params, the KV cache and the memory of the models that sample.

Training the `3.1GiB` row on the CPU of the M4, the whole frugl process
peaks at 3.13 GiB. PyTorch 2.15 in eager mode peaks at 6.90 GiB. With
activation checkpointing in every layer it peaks at 5.32 GiB. Without a budget
frugl peaks at 8.91 GiB, more than PyTorch, because it keeps values that
PyTorch's fused kernels do not. The
[method and commands](docs/memory-planning.md#measured-against-pytorch)
are in the planner's docs.

## Try it in 5 minutes

Download the latest release, check it and unpack it. On macOS with Apple
silicon:

```
curl -fLO https://github.com/ambujone/frugl/releases/latest/download/frugl-macos-arm64.tar.gz
curl -fLO https://github.com/ambujone/frugl/releases/latest/download/SHA256SUMS
shasum -a 256 -c --ignore-missing SHA256SUMS
tar -xzf frugl-macos-arm64.tar.gz && cd frugl-macos-arm64
```

On Linux x86_64 with glibc 2.34 or newer (Ubuntu 22.04, Debian 12 or later):

```
curl -fLO https://github.com/ambujone/frugl/releases/latest/download/frugl-linux-x86_64.tar.gz
curl -fLO https://github.com/ambujone/frugl/releases/latest/download/SHA256SUMS
sha256sum -c --ignore-missing SHA256SUMS
tar -xzf frugl-linux-x86_64.tar.gz && cd frugl-linux-x86_64
```

frugl compiles each model with `cc`, so you need a C compiler:
`xcode-select --install` on macOS, or
`sudo apt install build-essential libopenblas-dev` on Ubuntu and Debian.
Put `frugl` on your `PATH` and stay in this folder, which has the examples:

```
export PATH="$PWD:$PATH"
```

Download SmolLM2-135M-Instruct (271 MB) and talk to it:

```
mkdir smol
for f in config.json model.safetensors tokenizer.json tokenizer_config.json; do
  curl -fL -o smol/$f https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/resolve/main/$f
done
frugl chat smol
```

Type `What is the capital of France?` and press Enter. The first run
compiles the model, which took 8 seconds on an M4 and under 30 on a 4-CPU
Linux machine. A model this small gets many facts wrong. Ctrl-D ends the
chat, and `frugl serve smol` serves the same model to OpenAI clients.

Now train a 27k-param GPT on nursery rhymes for 200 steps and write text
with it:

```
frugl train examples/tiny/tiny.frugl --save tiny.bin
frugl sample examples/tiny/tiny.frugl --load tiny.bin --prompt "mary "
```

The first run compiles the step with `cc`, which takes about 7 seconds on
an idle M4 and longer on a busy one. frugl keeps the compiled step in
`~/.cache/frugl`. After that the 200 steps take well under a second.
`sample` compiles its own step the first time, which takes as long.
The loss falls from 3.42 to 2.44, with 2.50 on the held-out rhymes. The
text is shaped like the rhymes but is not real words. For real text, try
the [TinyStories model](#tinystories) below. Now give the step a
budget below the 1.66 MiB it plans by default:

```
$ frugl train examples/tiny/tiny.frugl --budget 900KiB
budget 900.00 KiB: planned 737.38 KiB
recomputed in the backward pass: cheap ops in layers 0-1
  138 values, 364.54 kFLOP more per step (+1.56%), 1.66 MiB planned without recomputation
stored in bf16 for the backward pass: 20 values in layers 0-1 and outside the layers
  256.00 KiB less than in f32, 766.46 kFLOP of conversions per step (+3.27%)
...
 200  2.4415  val 2.5013
```

`tiny.frugl` allows bf16, so the loss at step 200 moves from 2.4419 to
2.4415. With `--budget 100KB` nothing fits and the same command fails
with a report like the one above: the smallest plan is 580.38 KiB.

To build frugl from source instead, install Rust 1.88 or newer from
[rustup.rs](https://rustup.rs), then run:

```
git clone https://github.com/ambujone/frugl && cd frugl
cargo install --path crates/frugl-cli
```

The macOS binary is not notarized. If you downloaded it with a browser,
clear the quarantine flag with `xattr -d com.apple.quarantine frugl`.
`curl` does not set that flag. Older versions are on the
[releases page](https://github.com/ambujone/frugl/releases).
[docs/guide.md](docs/guide.md) covers every command, the other examples,
checkpoints and the data formats.

## Limits

- Pre-alpha, with one author.
- Static shapes, GPT-style models (the examples are GPT-2, a small Llama,
  SmolLM2-135M and 360M, Qwen2.5-0.5B, Llama 3.2 1B, TinyLlama 1.1B,
  Qwen3-0.6B and Gemma 3 270M)
  and next-token data only, from text or from conversations. Chat knows
  three templates: ChatML (SmolLM2, Qwen2.5), Qwen3's with thinking off
  and Llama 3. Only Qwen3's writes tool calls.
- Weights split across several files, as Qwen2.5-3B and Llama 3.2 3B
  come, load through their `model.safetensors.index.json`. That was
  checked on SmolLM2-135M split into two files and on Qwen2.5-3B on a
  Kaggle CPU machine. No other split model has been loaded yet.
- Three tokenizers for text input and no others: one token per character,
  GPT-2's byte-pair encoding from llm.c's tokenizer file and a Hugging
  Face `tokenizer.json` with a BPE model. The BPE model can be byte-level,
  as in GPT-2, SmolLM2, Qwen2.5, Qwen3 and Llama 3, or SentencePiece's, as
  in Llama 2, Mistral and Gemma 3. Unigram models, such as T5's, do not
  load.
- The budget covers the training step: its params, optimizer state and
  temporary buffers. It does not cover the rest of the process, which is
  the data, the runtime and the compiled step. With the C backend,
  evaluation and sampling run on the step's params and in its memory. The
  TinyStories step plans 1.10 GiB (1.18 GB) and the process peaks at 1.21
  GB. The GPT-2 124M step at batch 4x64 plans 1.93 GiB (2.07 GB) and the
  process peaks at 2.12 GB as the example runs it, starting from
  `gpt2_124M.bin` with evaluation. Both are peak memory footprints on
  macOS.
- On Linux install OpenBLAS (`libopenblas-dev`): without it frugl uses
  its own GEMM, which is about 10x slower than Accelerate at GPT-2 size.
- The Metal backend (`--backend metal`, macOS only) runs every example.
  With `--gemm mps` it is about 2x faster than the C backend at GPT-2
  size, but on the tiny model it is slower. Its training step has not been
  compared with a GPU framework. Generating text is slower than with
  mlx-lm ([Speed](#speed)).
- The CUDA backend (`--backend cuda`, needs `nvcc` and an NVIDIA GPU) is
  new and has only been measured on one Tesla T4. There a GPT-2 124M step
  at batch 4x64 took 81 ms, against 107 ms for torch.compile (86 ms with
  fused AdamW), 154 ms for eager PyTorch 2.11.0 and 77 ms for llm.c's fp32
  CUDA trainer. The C backend took 1,839 ms on that machine's 4 CPUs. On a
  3.2M-param GPT eager PyTorch was a little faster: 9.7 ms against 10.9 ms
  (see [the guide](docs/guide.md#cuda)).
- LoRA on CUDA is behind Unsloth. On Qwen3-0.6B at batch 4x128 and rank 16,
  on a T4, frugl took 511 to 562 ms a step and 3.75 GiB of GPU memory. In
  another run Unsloth with fp16 weights took 154 ms and 2.32 GiB.
- The CUDA backend does not run q8 or q4 weights yet.

## TinyStories

<img src="assets/frugl-tinystories.svg" width="860" alt="frugl training a 7.6M-parameter GPT on TinyStories: the training loss falls from 10.85 to 2.10 over 12,000 steps (2.13 on held-out stories) and the model writes a short story. Real log of an 85-minute run, sped up.">

On a MacBook's CPU (Apple M4, 4 threads), frugl trained a 7.6M-param GPT on
TinyStories in 85 minutes: 12,000 steps of 16x128 tokens. The training loss
fell from 10.85 to 2.10, with 2.13 on held-out stories. The program is
[examples/tinystories/stories.frugl](examples/tinystories/stories.frugl)
and the log is [examples/tinystories/train.log](examples/tinystories/train.log).
The log ends with a 3.8 GB peak from before frugl mapped the token files
from disk. The same run now peaks at 1.21 GB.
The [guide](docs/guide.md#tinystories) has a story the model wrote and
shows how to reproduce the run.

The trained model is on the
[v0.1.1 release](https://github.com/ambujone/frugl/releases/tag/v0.1.1). To
read its stories without training, download it (92 MB) with the tokenizer
and sample, starting from the folder of the tarball or the clone. The first
run compiles the model in about 10 seconds and after that a story takes
under a second:

```
cd examples/tinystories
curl -LO https://github.com/ambujone/frugl/releases/download/v0.1.1/stories.ck
curl -LO https://github.com/ambujone/frugl/releases/download/v0.1.1/gpt2_tokenizer.bin
frugl sample stories.frugl --load stories.ck --tokenizer gpt2_tokenizer.bin
```

Add `--prompt` to start the story yourself:

```
frugl sample stories.frugl --load stories.ck --tokenizer gpt2_tokenizer.bin --prompt "The little dragon didn't want to"
```

## A Llama-family model from Hugging Face

[examples/smollm2/smollm2.frugl](examples/smollm2/smollm2.frugl) is
[SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M): 30
layers, grouped-query attention, RMSNorm, SwiGLU and RoPE, in about 110
lines. It reads the model's own `model.safetensors` (269 MB) and
`tokenizer.json`. Start from the folder of the tarball or the clone again:

```
cd examples/smollm2
curl -LO https://huggingface.co/HuggingFaceTB/SmolLM2-135M/resolve/main/model.safetensors
curl -LO https://huggingface.co/HuggingFaceTB/SmolLM2-135M/resolve/main/tokenizer.json
frugl sample smollm2.frugl --load model.safetensors --tokenizer tokenizer.json --prompt "The largest planet in the solar system is" --temperature 0 --tokens 12
```

```
The largest planet in the solar system is Jupiter. It is the largest planet in the solar system and
```

The first run compiles the model, which takes a minute or more.

On a batch of 4x128 tokens, frugl's logits are within 1.4e-4 of Hugging
Face transformers' (the largest logit is 36.4) and its gradients within
7.6e-4. The tokenizer gives the same tokens as Hugging Face's on 728,368
of 728,386 test strings. frugl reports an error for the other 18, which
hold a control character that SmolLM2 has no token for. Hugging Face's
tokenizer drops that character. Fine-tuned for 200 steps on tiny
Shakespeare under a 2.25 GiB budget, the held-out loss fell from 3.57 to
3.27, the process peaked at 2.52 GB and transformers loaded the exported
result. The
[guide](docs/guide.md#smollm2-135m-from-hugging-face) has the details.

[examples/lora](examples/lora/lora.frugl) adds rank-8 LoRA to the same
model in a few lines. Its step plans 1.10 GiB against 2.59 GiB for a full
fine-tune, since the frozen weights stay in bf16, and the process peaked
at 1.26 GB. `frugl new --lora 16` writes LoRA on all seven linear layers
of each layer for any model that `frugl new` takes. The
[guide](docs/guide.md#lora) compares them.

`frugl chat` talks to an instruct model from its Hugging Face directory.
[examples/chat](examples/chat/chat.frugl) fine-tunes SmolLM2-360M-Instruct
with LoRA on 207 short conversations, so that it answers like a pirate:
"A dog has four legs, matey." The 100 steps took 1.7 minutes on a
fanless M4 MacBook Air and the process peaked at 2.58 GB. The
[guide](docs/guide.md#chat) shows the model before and after.

`frugl serve` answers OpenAI's chat completions API on 127.0.0.1, so a
coding agent or the openai Python client can use a model or a fine-tune
on your computer. It checks that the model and its KV cache fit in memory
before it loads them, and a request that continues the conversation
before it reads only the new tokens. The
[guide](docs/guide.md#serving) shows how.

For another Llama, Mistral, Qwen2, Qwen3 or Gemma 3 model, `frugl new`
writes a program from the model's `config.json`. `frugl plan --budget` then says whether a
full fine-tune fits, with no weights to download. The
[guide](docs/guide.md#other-llama-family-models) shows SmolLM2-1.7B.

Qwen2.5-0.5B loads straight from Hugging Face and matches transformers'
logits and greedy tokens. It fine-tunes in a 4.5 GiB plan on a 16 GB
MacBook Air ([guide](docs/guide.md#qwen25-05b-from-hugging-face)).
Qwen2.5-3B loads from its two weight files through the index. On a Kaggle
CPU machine its logits were within 1.6e-4 of transformers', its greedy
text matched on 3 prompts and 5 steps of a full fine-tune ran in a 20.04
GiB plan with bf16 activations and int8 optimizer state. Qwen2.5-7B has not
been run.

Llama 3.2 1B needs no example file. `frugl new` writes its program from
`config.json`, with Llama 3's RoPE scaling. Its logits are within 1.1e-4 of
transformers' and its greedy tokens are the same. A full fine-tune with
bf16 activations and int8 optimizer state fits in an 8.25 GiB plan and
takes 2.9 s per step of 128 tokens on the same MacBook Air. The longest
run so far is 50 steps on tiny Shakespeare, which took the held-out loss
from 3.777 to 3.678 ([guide](docs/guide.md#llama-32-1b-from-hugging-face)).

TinyLlama 1.1B, a Llama 2 model, loads the same way. frugl reads its
SentencePiece `tokenizer.json`, with byte fallback for characters that
have no token. Its logits are within 5.3e-5 of transformers' and its
greedy text is the same for 6 prompts. A full fine-tune with int8
optimizer state fits in a 7 GiB plan
([guide](docs/guide.md#tinyllama-11b-from-hugging-face)).

Qwen3-0.6B also needs no example file. Its program puts RMSNorm on each
query and key head and takes its 128-channel heads from `head_dim`. Its
logits are within 1.6e-4 of transformers' and its greedy tokens are the
same. A full fine-tune fits in a 4.5 GiB plan on the same MacBook Air
([guide](docs/guide.md#qwen3-06b-from-hugging-face)).

Gemma 3 270M loads the same way. Its logits are within 1.1e-4 of
transformers' and greedy decoding writes the same text for 4 prompts. A
full fine-tune at batch 4x128 fits in a 4.5 GiB plan. A context longer than
its sliding window of 512 tokens is refused
([guide](docs/guide.md#gemma-3-270m-from-hugging-face)).

## Speed

Measured on a fanless MacBook Air (M4, 16 GB) against PyTorch 2.15 in
eager mode, without `torch.compile`. A Mac with fans or a bigger M-series
chip should be faster. The fair comparison is the 3.2M-param GPT
(`bench/gpt_3m.frugl`, batch 16x64): frugl takes 56 ms/step and PyTorch 53
on one thread, and 31 against 30 on four. On the 27k-param tiny model
frugl takes 0.47 ms/step and PyTorch 0.91, but that mostly measures
PyTorch's overhead per op. Max RSS at 3.2M params is 231 MB against 437
MB. PyTorch holds about 315 MB even for the tiny model, so this shows a
smaller footprint, not a better plan. The [guide](docs/guide.md#against-pytorch)
has the method and the commands.

On the same Mac's GPU (`--backend metal`), a GPT-2 124M step at batch
4x64 takes 178 ms with frugl's tiled GEMM kernel, the default, and 137 ms
with `--gemm mps`, against 268 ms for the C backend. The 3.2M-param GPT
takes 23 and 18 ms/step on the GPU, against 31 on the CPU. On the tiny
model the GPU is slower: 0.95 ms/step with the tiled kernel and 2.2 with
MPS, against 0.47 for the C backend.

Generating text, in tokens per second:

| | frugl | other |
|---|---|---|
| SmolLM2-135M, bf16, M4 GPU | 246 | mlx-lm 302 |
| SmolLM2-135M, q8, M4 GPU | 371 | mlx-lm 438 |
| SmolLM2-135M, q4, M4 GPU | 399 | mlx-lm 581 |
| Qwen3-0.6B, 16-bit, Tesla T4 | 124 to 126 | Ollama 120 |
| Qwen3-1.7B, 16-bit, Tesla T4 | 52 to 59 | Ollama 66 |

Each tool was timed in its own run, so small gaps may be noise. Ollama's
default 4-bit Qwen3-0.6B generated 226 on a T4. Ollama also starts sooner:
its first token after a 26-token prompt came in 0.03 s, against about 0.2 s
for frugl.

## How it is checked

Each op's backward rule is checked against central differences. With
frugl's own GEMM, the generated C matches the interpreter bit for bit on
every test graph. Plans that reuse memory or recompute activations give
the same bits as a plan with no reuse. CI runs the tests on macOS and
Linux. Loaded with the GPT-2 124M weights, frugl matches the values that
llm.c's `test_gpt2.c` checks llm.c against. Largest differences from
PyTorch's values:

| | frugl, C backend | llm.c `test_gpt2` |
|---|---|---|
| logits | 7.2e-4 | 1.3e-3 |
| loss at step 0 | 1.9e-6 | 6.0e-6 |
| gradients | 3.2e-4 | 3.4e-4 |
| losses of the 10 steps | 1.2e-4 | 1.5e-4 |

[docs/llmc-check.md](docs/llmc-check.md) has the details and the speed
runs.

## Prior art

nanoGPT and llm.c are hand-written trainers for one model. PyTorch, MLX and
tinygrad are frameworks that run on GPUs. Recomputing activations to save
memory is an old idea. PyTorch's activation checkpointing and
`jax.checkpoint` let you mark what to recompute. torch.compile's
AOTAutograd picks what to recompute with a min cut and has an activation
memory budget, XLA rematerializes values to meet a memory limit, and
Checkmate finds the best plan under a budget with an integer program.

frugl's search is simpler. It tries a fixed list of plans in order of extra
FLOPs and takes the first that fits, so its plan is not an optimum. What it
adds is one budget for the params, the optimizer state and the packed
buffers together, and a compile error with a report when the step cannot
fit.

## Docs and roadmap

Every stage prints its output (`frugl lower`, `grad`, `plan` and `build`).
[docs/how-it-works.md](docs/how-it-works.md) follows one line of the tiny
model from source to the generated C.
[docs/architecture.md](docs/architecture.md) says what each crate does.
Next on the roadmap: faster Metal kernels, then larger Llama-family models
from Hugging Face.

Bug reports, examples and fixes are welcome. See
[CONTRIBUTING.md](CONTRIBUTING.md) for how to build, test and send a pull
request.

## License

Licensed under either the [MIT license](LICENSE-MIT) or the
[Apache License, Version 2.0](LICENSE-APACHE), at your option.
