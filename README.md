# <img src="docs/favicon.svg" height="48" align="absmiddle" alt=""> frugl

### Fine-tune all 1.2 billion weights of Llama 3.2 1B on a 16 GB MacBook Air

frugl is a small language and compiler for training and running LLMs in the
memory you have. **[Try it in your browser](https://ambujone.github.io/frugl/)**
with the Hugging Face id of a Llama, Mistral, Qwen or text-only Gemma 3 model,
or **[on your computer in 5 minutes](#try-it-in-5-minutes)**.

Here a small chat model gets a new trainable part. frugl refuses the training
step at 450 MiB and names the fix, and after training the model talks like a
pirate:

<picture>
  <source media="(max-width: 600px)" srcset="assets/frugl-demo-phone.svg">
  <img src="assets/frugl-demo.svg" width="830" alt="A terminal: frugl new writes SmolLM2-135M-Instruct as a program and a small edit adds a trainable gain to each MLP neuron. frugl plan refuses the training step at 450 MiB, 34 MiB over, and names the allow line that makes it fit. With that line it plans 447 MiB instead of 1.13 GiB. After a short fine-tune on 207 pirate chats, the model answers 'Where should I go on holiday?' with 'Arr, I recommend the island of Tortuga, matey, where the gold doubloons are worth a king's ransom.'">
</picture>

*Training and the two compile waits are sped up, and the question was picked from 10. The 447 MiB plan is for the training step, and the whole process peaked at 623 MB. The edit is the feed-forward part of [(IA)³](https://arxiv.org/abs/2205.05638), which Hugging Face PEFT also has.*

- **Llama 3.2 1B:** a step that trains every weight takes 15.40 GiB as
  written. frugl plans it in 8.25 GiB
  ([the run](docs/guide.md#llama-32-1b-from-hugging-face)).
- **GPT-2 124M:** trains in 3.13 GiB. Eager PyTorch takes 6.90 GiB
  ([how it was measured](docs/memory-planning.md#measured-against-pytorch)).
- **Text generation:** 539 tokens per second with SmolLM2-135M in q4 on a
  MacBook Air ([speed](#speed)).

Before training starts, frugl tells you whether a step fits in memory and
what to change if it doesn't:

```
$ cd examples/gpt2-124m
$ frugl plan gpt2.frugl --budget 1.5GiB
...
error: gpt2.frugl: training step does not fit: budget 1.50 GiB, smallest plan 1.59 GiB, over by 96.27 MiB
  ...
  with `allow store int8 for optimizer` it fits: 1.24 GiB, recomputing nothing
```

Add that line to the train block and the same step fits in 1.24 GiB. int8
state changes results a little and takes 8.85% more FLOPs here, so frugl uses
it only where you allow it.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/memory-budget-dark.svg">
  <img src="docs/img/memory-budget-light.svg" width="830" alt="As the budget falls from 8.87 GiB to 3.08 GiB, the planned memory of a GPT-2 124M step follows it down and the extra FLOPs rise to 16.1%. Below 3.08 GiB the program is refused. Measured peaks: PyTorch eager 6.90 GiB, PyTorch with checkpointing 5.32 GiB, PyTorch tuned by hand 3.82 GiB, frugl 3.13 GiB.">
</picture>

*GPT-2 124M at batch 16x256: planned memory and extra FLOPs from `frugl plan` at each budget, beside process peaks measured on an Apple M4 CPU. In four runs, with and without a budget, frugl peaked at most 0.07 GiB above its plan.*

You write the model, the loss and the optimizer, in 84 lines for a tiny
GPT. The compiler derives the backward pass, plans every buffer of the step
and emits plain C, Metal or CUDA. Give it a budget and it recomputes
activations to fit, or rejects the program. The budget covers the params,
the optimizer state and the temporary buffers. frugl also runs models:
[`frugl chat`](docs/guide.md#chat) talks to SmolLM2 and Qwen3 from their
Hugging Face files, and [`frugl serve`](docs/guide.md#serving) serves them to
OpenAI clients.

frugl is pre-alpha. Today it suits training and running small models on a
laptop. The largest model it has trained is Qwen2.5-3B, for 5 steps on a
Kaggle CPU machine. The aim is to become a language people pick to write and
train LLMs. It is about 32,000 lines of Rust (not counting tests, comments
and blank lines) with no third-party crates. It calls the system C compiler,
plus Accelerate on macOS.

## Try it in 5 minutes

You need a C compiler: `xcode-select --install` on macOS, or
`sudo apt update && sudo apt install build-essential libopenblas-dev` on
Ubuntu and Debian.

**1. Get frugl.** On macOS with Apple silicon:

```
curl -fLO https://github.com/ambujone/frugl/releases/latest/download/frugl-macos-arm64.tar.gz
curl -fLO https://github.com/ambujone/frugl/releases/latest/download/SHA256SUMS
shasum -a 256 -c --ignore-missing SHA256SUMS
tar -xzf frugl-macos-arm64.tar.gz && cd frugl-macos-arm64
export PATH="$PWD:$PATH"
```

Or on Linux x86_64 with glibc 2.34 or newer (Ubuntu 22.04, Debian 12 or later):

```
curl -fLO https://github.com/ambujone/frugl/releases/latest/download/frugl-linux-x86_64.tar.gz
curl -fLO https://github.com/ambujone/frugl/releases/latest/download/SHA256SUMS
sha256sum -c --ignore-missing SHA256SUMS
tar -xzf frugl-linux-x86_64.tar.gz && cd frugl-linux-x86_64
export PATH="$PWD:$PATH"
```

**2. Ask a model a question.** This downloads SmolLM2-135M-Instruct (269 MB):

```
mkdir -p smol
for f in config.json model.safetensors tokenizer.json tokenizer_config.json; do
  curl -fL -C - -o smol/$f https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/resolve/main/$f
done
echo "What is the capital of France?" | frugl chat smol
```

If the download stops, run the loop again and it picks up where it stopped.

The first run compiles the model before it answers. That takes about 8
seconds on an idle M4 and longer on a busy one, and took under 30 on a 4-CPU
Linux machine. `frugl chat smol` alone keeps the chat open until Ctrl-D, and
`frugl serve smol` serves the model to OpenAI clients.

**3. Train a 27k-param GPT** on nursery rhymes and write text with it:

```
frugl train examples/tiny/tiny.frugl --save tiny.bin
frugl sample examples/tiny/tiny.frugl --load tiny.bin --prompt "mary "
```

**4. Give the step a budget** below the 1.66 MiB it plans by default:

```
frugl train examples/tiny/tiny.frugl --budget 900KiB
```

```
budget 900.00 KiB: planned 737.38 KiB
recomputed in the backward pass: cheap ops in layers 0-1
  138 values, 364.54 kFLOP more per step (+1.56%), 1.66 MiB planned without recomputation
stored in bf16 for the backward pass: 20 values in layers 0-1 and outside the layers
  256.00 KiB less than in f32, 766.46 kFLOP of conversions per step (+3.27%)
...
 200  2.4415  val 2.5013
```

With `--budget 100KB` nothing fits and the same command fails with a report
like the one at the top: the smallest plan is 580.38 KiB.

Good to know:

- frugl compiles with `cc` and keeps the result in `~/.cache/frugl`. The tiny
  GPT takes about 7 seconds to compile on an idle M4, for `train` and again
  for `sample`, and then its 200 steps take well under a second.
- A model as small as SmolLM2-135M gets many facts wrong.
- The tiny GPT's loss falls from 3.42 to 2.44, with about 2.50 on the held-out
  rhymes. Its text is shaped like the rhymes but is not real words. For real
  text, try the [TinyStories model](#tinystories).
- `tiny.frugl` allows bf16, so with the budget the loss at step 200 moves
  from 2.4419 to 2.4415.
- The macOS binary is not notarized. If you downloaded it with a browser,
  clear the quarantine flag with `xattr -d com.apple.quarantine frugl`.
  `curl` does not set that flag.
- Older versions are on the
  [releases page](https://github.com/ambujone/frugl/releases).

To build from source instead, install Rust 1.88 or newer from
[rustup.rs](https://rustup.rs), then run:

```
git clone https://github.com/ambujone/frugl && cd frugl
cargo install --path crates/frugl-cli
```

[docs/guide.md](docs/guide.md) covers every command, the other examples,
checkpoints and the data formats.

## Questions

**Why a language, when JAX also sees the whole step?** It is not the only way
to plan memory, and JAX can report what a compiled step needs. In frugl the
budget and what may be stored in lower precision are part of the program, so
the compiler can refuse a step and name the line that would make it fit.

**Doesn't PyTorch have a memory budget?** Yes, torch.compile has one for
activations, a fraction from full checkpointing (0) to its default (1). Tuned
by hand with it, PyTorch trains the GPT-2 above in 3.82 GiB, against 3.13 GiB
for frugl: each layer is compiled on its own at 0, and each param is updated
as soon as its gradient is ready. It is also faster than frugl at the 3.1 GiB
budget, 3.25 s a step against 3.61 s. That setup was found by trying settings
and measuring each run. With frugl you state the budget in bytes, for the
params and the optimizer state too, and get a plan or a refusal before the
run. [Prior art](#prior-art) has more.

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
trained or downloaded. This fits a GPT-2 124M step (batch 4x64, AdamW) in
1.75 GiB:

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

At 1.5 GiB no plan fits, and the report at the top of this page names the
allowance that would make it fit. The
[planner's docs](docs/memory-planning.md) have the whole report.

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

The 3.13 GiB at the top of this page is the process peak of training the
`3.1GiB` row on an Apple M4 CPU. The plan was 3.08 GiB, and frugl does 16%
more FLOPs to get there. PyTorch 2.15 peaked at 6.90 GiB in eager mode, at
5.32 GiB with checkpointing in every layer and at 3.82 GiB in the best setup
found by tuning it by hand ([method and commands](docs/memory-planning.md#measured-against-pytorch)).
Without a budget frugl peaks at 8.91 GiB, more than eager PyTorch, because it
keeps values that PyTorch's fused kernels do not.

## Limits

- Pre-alpha, with one author.
- Static shapes, GPT-style models (run so far: GPT-2, a small Llama,
  SmolLM2-135M and 360M, Qwen2.5-0.5B, Llama 3.2 1B, TinyLlama 1.1B,
  Qwen3-0.6B and Gemma 3 270M)
  and next-token data only, from text or from conversations. Chat knows
  three templates: ChatML (SmolLM2, Qwen2.5), Qwen3's with thinking off
  and Llama 3. Only Qwen3's writes tool calls.
- Weights split across several files, as Qwen2.5-3B and Llama 3.2 3B
  come, load through their `model.safetensors.index.json`. That was
  checked on SmolLM2-135M split into two files and on Qwen2.5-3B on a
  Kaggle CPU machine. Qwen3-1.7B has also been loaded from its two files to
  generate text on a T4, but not compared with transformers.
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
- The 8.25 GiB plan of Llama 3.2 1B stores activations in bf16 and optimizer
  state in int8, which changes results a little. Most of the saving comes
  from the int8 state. It is at batch 1x128 on a fanless M4 MacBook Air, where
  a step takes 2.9 s, and the longest run so far is 50 steps.
- On Linux install OpenBLAS (`libopenblas-dev`): without it frugl uses
  its own GEMM, which is about 10x slower than Accelerate at GPT-2 size.
- The Metal backend (`--backend metal`, macOS only) runs every example.
  With `--gemm mps` it is about 2x faster than the C backend at GPT-2
  size, but on the tiny model it is slower. Its training step has not been
  compared with a GPU framework. Generating text is a little slower
  than with mlx-lm in q4 and bf16, and level in q8 ([Speed](#speed)).
- The CUDA backend (`--backend cuda`, needs `nvcc` and an NVIDIA GPU) is
  new and has only been measured on the Tesla T4. llm.c's GPT-2 step is faster
  there, and so is PyTorch's in fp16 ([Speed](#speed)).
- LoRA on CUDA is behind Unsloth. On Qwen3-0.6B at batch 4x128 and rank 16,
  on a T4, a step takes frugl 582 ms and 3,845 MiB of GPU memory, or 751 ms
  and 2,155 MiB with `--budget 2GiB`. Unsloth with 16-bit weights took 158
  ms and 2,375 MiB in the same run, and its other settings use less memory
  still, 1,163 MiB at the lowest ([guide](docs/guide.md#lora)).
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

The first run compiles the model, which took about 15 seconds on an M4 with
other jobs running.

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

SmolLM2, Qwen2.5, Qwen3, Llama 3.2, TinyLlama and Gemma 3 models were
checked against transformers, with logits within 2.8e-4
([results for each model](docs/guide.md#models-checked-against-transformers)).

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

A GPT-2 124M step at batch 4x64 on a Tesla T4 (`--backend cuda`):

| | ms/step | peak GPU memory |
|---|---|---|
| frugl, fp32 | 85.8 | 2,101 MiB |
| PyTorch 2.11.0, torch.compile with fused AdamW, fp16 | 52.6 | 2,755 MiB |
| PyTorch 2.11.0, torch.compile with fused AdamW, fp32 | 90.8 | 2,765 MiB |
| llm.c, fp32 | 81.3 | 2,263 MiB |

In fp32 llm.c is a little faster than frugl, and PyTorch in fp16 is much
faster. frugl computes only in fp32. It has the lowest peak GPU memory of the
four, 24% below PyTorch and 7% below llm.c. All of them took turns in the
same run. On a 3.2M-param GPT in fp32, eager PyTorch was a little faster in an
earlier run, 9.7 ms against 10.9 ms ([guide](docs/guide.md#cuda)).

Generating text, in tokens per second:

| | frugl | other |
|---|---|---|
| SmolLM2-135M, bf16, M4 GPU | 280 | mlx-lm 289 |
| SmolLM2-135M, q8, M4 GPU | 429 | mlx-lm 418 |
| SmolLM2-135M, q4, M4 GPU | 539 | mlx-lm 565 |
| Qwen3-0.6B, 16-bit, Tesla T4 | 125 | Ollama 117 |

On the M4, frugl and mlx-lm took turns in the same rounds. frugl reaches
about 95% of mlx-lm's speed in q4 and 97% in bf16, and is level in q8.

On the T4, `frugl serve` and Ollama took turns in the same run, both at a
context of 4096. frugl decodes about 7% faster at 16-bit. Ollama starts
sooner: its first token came after 0.02 s for a new prompt of about 30
tokens and 0.10 s for one of about 950, against 0.11 s and 0.52 s for
frugl. It also uses less GPU memory, 1,753 MiB at its peak against 2,295.
With its default 4-bit weights Ollama generates 217 tokens per second in
1,035 MiB. Qwen3-1.7B was only timed in earlier, separate runs: frugl
generated 52 to 59 tokens per second and Ollama 66. The
[guide](docs/guide.md#cuda) has the full table.

## How it is checked

[![test](https://github.com/ambujone/frugl/actions/workflows/test.yml/badge.svg)](https://github.com/ambujone/frugl/actions/workflows/test.yml)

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
Later, if people ask for it: a small MCP server, so you can ask your AI
assistant "will this model fit on my Mac?" and it checks with frugl's planner.

Bug reports, examples and fixes are welcome. See
[CONTRIBUTING.md](CONTRIBUTING.md) for how to build, test and send a pull
request.

## License

Licensed under either the [MIT license](LICENSE-MIT) or the
[Apache License, Version 2.0](LICENSE-APACHE), at your option.
