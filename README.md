# <img src="docs/favicon.svg" height="48" align="absmiddle" alt=""> frugl

frugl is a programming language and compiler for building LLMs. It compiles
the whole model and its training program, so it plans the memory a training
step needs before the run starts. It also generates the step's GPU kernels for
Metal and CUDA itself.

### Train a small model on your own machine with your private data and check it with real tools

**For teams:** frugl can train a small model for your team's task on hardware
you own and score it with your own tests or tools. Early pilots are free
([details](#for-teams)).

If a training step does not fit your memory limit, frugl refuses before it
runs and names the line that would make it fit ([demo](#will-training-fit)).

Today frugl fine-tunes small dense text models such as SmolLM2, Qwen3,
Llama 3.2 and Gemma 3 on a Mac, on Linux or on an NVIDIA GPU. frugl checks
with real tools by training with GRPO on scores from a command you write,
such as a compiler or a test suite. A [small example](docs/guide.md#training-with-a-reward-grpo)
teaches SmolLM2-135M-Instruct to add two-digit numbers in about 6 minutes on a
fanless MacBook Air after the download.

Here `frugl new --grpo` writes the program of that example and frugl trains
it. `reward.py` scores each reply 1 if its last number is the sum and 0 if
not:

<picture>
  <source media="(max-width: 600px)" srcset="assets/frugl-grpo-phone.svg">
  <img src="assets/frugl-grpo.svg" width="830" alt="A terminal: frugl new --grpo --lora 16 writes a GRPO training program for SmolLM2-135M-Instruct, with a reward line that runs python3 reward.py. A small diff sets 50 steps and an evaluation on the 20 test prompts every 25. Training, sped up 60x, prints the mean reward of each step, and the mean reward on the test prompts goes from 0.0563 before training to 0.1812 after 25 steps and 0.4688 after 50. Asked 'What is 41 + 56?', the downloaded model writes 41 + 56 = 97 and keeps going to 97 + 56 = 143. The trained model answers '41 + 56 = 97.'">
</picture>

*Training is sped up 60x and the waits for compiling are cut short. The question was picked from the 10 test prompts that the trained model answers right at temperature 0. Before training it answered none of the 20 right.*

**[Check if training fits](https://ambujone.github.io/frugl/)** in your browser
with the Hugging Face id of a Llama, Mistral, Qwen2.5, Qwen3 or text-only Gemma 3
model of up to about 8B. Or **[try frugl on your computer in 5 minutes](#try-it-in-5-minutes)**.

[![Open in Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://www.kaggle.com/code/adwee59412/frugl-quickstart)

Training repeats one step many times: read some text and update the weights.
Before it runs frugl estimates the memory a step takes. That is its plan.

- **Llama 3.2 1B:** a fine-tune of all 1.2 billion weights runs on a 16 GB
  MacBook Air. With all values in 32 bits a step would need 15.40 GiB.
  frugl plans it in 8.25 GiB mostly by storing some values in 8 bits. The
  whole process peaked at 9.0 GB
  ([the run](docs/guide.md#llama-32-1b-from-hugging-face)).
- **Qwen3-8B:** a LoRA fine-tune runs on a free 16 GB T4 GPU on Kaggle.
  With the frozen weights stored in 4 bits (QLoRA) the plan for a step is
  12.90 GiB and the GPU peaked at 13,363 MiB ([the run](docs/guide.md#qlora)).
- **GPT-2 124M:** training peaked at 3.13 GiB. Eager PyTorch (its default mode)
  took 6.90 GiB
  ([how it was measured](docs/memory-planning.md#measured-against-pytorch)).

You write the model, the loss (the error to reduce) and the optimizer (how the
weights are updated). A tiny GPT takes 84 lines. frugl works out the rest of the
training step. To save memory it can drop some values and compute them again
when they are needed. That takes more computing but gives the same results.

frugl is pre-alpha. Today it suits training and running small models on a
laptop. The largest full fine-tune so far is Qwen2.5-3B for 5 steps on a Kaggle
CPU machine. The largest LoRA fine-tune is Qwen3-8B for 30 steps on a
Kaggle GPU. See [what it can't do yet](#limits).

## Try it in 5 minutes

You need a C compiler: `xcode-select --install` on macOS or
`sudo apt update && sudo apt install build-essential libopenblas-dev` on
Ubuntu and Debian.

**1. Get frugl.** With Homebrew on an Apple silicon Mac or on Linux x86_64:

```
brew install ambujone/tap/frugl
mkdir frugl-try && cd frugl-try
cp -R "$(brew --prefix)/share/frugl/examples" .
```

The last line copies the examples that the next steps use. Without Homebrew,
see [other ways to install](#other-ways-to-install).

**2. Check that training fits.** `frugl fit` reads just the model's
config.json and downloads no weights. This plans a LoRA fine-tune of
Qwen3-0.6B. LoRA trains a small add-on while the model's own weights stay
frozen:

```
frugl fit Qwen/Qwen3-0.6B --task lora
```

```
Qwen/Qwen3-0.6B: a rank-16 LoRA fine-tune at batch 1 x 1024 tokens fits in 12.00 GiB (3/4 of this computer's 16.00 GiB): planned 7.54 GiB, 4.46 GiB to spare
```

With less memory frugl refuses and names what would make it fit:

```
frugl fit Qwen/Qwen3-0.6B --task lora --budget 2GiB
```

```
error: Qwen/Qwen3-0.6B: a rank-16 LoRA fine-tune at batch 1 x 1024 tokens does not fit in 2.00 GiB: the smallest plan is 2.50 GiB, over by 507.88 MiB
  with `allow store bf16 for activations` the smallest plan is 2.15 GiB, still over by 152.88 MiB
  with `allow store int8 for optimizer` the smallest plan is 2.44 GiB, still over by 450.43 MiB
  with `allow store bf16 for activations, store int8 for optimizer` the smallest plan is 2.09 GiB, still over by 95.43 MiB
  with --weights q8 it fits: 1.98 GiB
```

`--weights q8` stores the frozen weights in 8 bits. An `allow` line goes in
the train block of the program that `frugl new` writes.

**3. Teach a model to talk like a pirate** in under a minute of training on an
M4 Mac. This downloads the small chat model SmolLM2-135M-Instruct (269 MB).
`frugl new` writes it as a program with LoRA and `--chat` makes it learn from
the replies in 207 pirate chats that come with frugl:

```
curl -fL --retry 5 --retry-all-errors --fail-early -C - --create-dirs -o "smol/#1" \
  "https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/resolve/main/{config.json,model.safetensors,tokenizer.json,tokenizer_config.json}" &&
frugl new smol/config.json --lora 16 --chat -o smol/pirate.frugl
cp examples/chat/train.jsonl examples/chat/val.jsonl smol/
frugl train smol/pirate.frugl --tokenizer smol/tokenizer.json --steps 100 --save pirate.ck
echo "Where should I go on holiday?" |
  frugl chat smol/pirate.frugl --load pirate.ck --tokenizer smol/tokenizer.json --temperature 0
```

```
Arr, choose a port on the open sea, or a small island on the mainland.
```

Before, the same model said "Where to go on holiday can vary greatly depending
on your preferences, budget, and interests." The question is not in the chats
it learned from. On an M4 MacBook Air the 100 steps took 48 seconds plus 14
seconds of compiling the first time. On a free 4-CPU Kaggle machine without a
GPU they took 9 to 14 minutes plus 1.5 to 2.5 minutes of compiling. With an
NVIDIA GPU and `nvcc` from the CUDA toolkit, add `--backend cuda` to the
`train` and `chat` lines. If the download stops, run the command again and it
picks up where it stopped.

**4. Run it in Ollama.** `frugl export --gguf` writes the fine-tuned model
as one GGUF file that [Ollama](https://ollama.com/download) can run:

```
frugl export smol/pirate.frugl --load pirate.ck --merge-lora --gguf -o pirate.gguf
cat > Modelfile <<'EOF'
FROM ./pirate.gguf
SYSTEM You are a helpful AI assistant named SmolLM, trained by Hugging Face
PARAMETER temperature 0
EOF
ollama create pirate -f Modelfile
ollama run pirate "Where should I go on holiday?"
```

In Ollama 0.40.21 on an M4 MacBook Air it gave the same reply as `frugl chat`.
[Use your model in Ollama](docs/guide.md#use-your-model-in-ollama) explains
the Modelfile and which models export this way.

**5. Use your own data.** Put your conversations in `smol/train.jsonl`
one per line in the format of OpenAI's chat API. Put a few others in
`smol/val.jsonl`. frugl uses them to check the model on chats it does not
learn from:

```
{"messages": [{"role": "user", "content": "How do I reset my password?"}, {"role": "assistant", "content": "Open Settings, then Account, and choose Reset password."}]}
```

Then run the same `frugl train` line. Each conversation is cut at 128 tokens.
For longer ones add `--context 512` to the `frugl new` line. The
[guide](docs/guide.md#fine-tuning-on-conversations) covers system messages and
tool calls.

**6. Chat with it.** Leave out `echo` to keep talking and press Ctrl-D when
you are done:

```
frugl chat smol/pirate.frugl --load pirate.ck --tokenizer smol/tokenizer.json
```

`frugl serve` with the same options lets apps made for OpenAI's chat API use
the model on your computer. A model as small as SmolLM2-135M gets many facts
wrong. To try the pirate model without training it, run
`frugl chat ambuj1/SmolLM2-135M-Instruct-pirate-frugl`
([on Hugging Face](https://huggingface.co/ambuj1/SmolLM2-135M-Instruct-pirate-frugl)).

[docs/guide.md](docs/guide.md) covers every command, the other examples,
checkpoints and the data formats.

## For teams

frugl can train a small model for one of your team's tasks on hardware you
own. Your data stays on your machines. Your own checker scores the model's
answers: a test suite, a compiler or a sanitizer. You get a report that
compares the model before and after training. The pilot ends with your tuned
model answering on your own machine through `frugl serve` (an
OpenAI-compatible chat API) or in Ollama as one GGUF file for Llama and Qwen3
models, with the same checker's score before and after.

Early pilots are free. There are 3 slots in January. I help set up your checker and
guide the training run. In return I ask for a feedback call and a short case
study that you approve before anything is published. frugl trains small dense
text models only (see [Limits](#limits)).

[examples/grpo](examples/grpo) shows the idea at its smallest with a Python
script that checks sums. [examples/memsafe](examples/memsafe) is a checker built
on clang and AddressSanitizer for fixes to memory-safety bugs in C.
[examples/checkers](examples/checkers) has ready-made checkers for code that
must pass tests, JSON in a set format and SQL that must return the right rows.

To ask for a pilot, open a
[free pilot request](https://github.com/ambujone/frugl/issues/new?template=pilot_request.yml).
Issues are public, so message me on [LinkedIn](https://www.linkedin.com/in/ambujaa/)
if you'd rather talk privately.

## When to use something else

frugl is for training small models. For other jobs:

- Use Ollama, llama.cpp or LM Studio to run many different models.
- Use Unsloth for faster LoRA on NVIDIA GPUs and many more models.
- Use MLX and mlx-lm for Python work on a Mac.

## Other ways to install

On macOS with Apple silicon:

```
curl -fLO https://github.com/ambujone/frugl/releases/latest/download/frugl-macos-arm64.tar.gz
curl -fLO https://github.com/ambujone/frugl/releases/latest/download/SHA256SUMS
shasum -a 256 -c --ignore-missing SHA256SUMS
tar -xzf frugl-macos-arm64.tar.gz && cd frugl-macos-arm64
export PATH="$PWD:$PATH"
```

If you download it in your browser instead, macOS says it can't verify frugl
because Apple hasn't checked (notarized) it yet. Run
`xattr -d com.apple.quarantine frugl` in the unpacked folder and try again.

Or on Linux x86_64 with glibc 2.34 or newer (Ubuntu 22.04, Debian 12 or later):

```
curl -fLO https://github.com/ambujone/frugl/releases/latest/download/frugl-linux-x86_64.tar.gz
curl -fLO https://github.com/ambujone/frugl/releases/latest/download/SHA256SUMS
sha256sum -c --ignore-missing SHA256SUMS
tar -xzf frugl-linux-x86_64.tar.gz && cd frugl-linux-x86_64
export PATH="$PWD:$PATH"
```

To build from source instead, install Rust 1.88 or newer from
[rustup.rs](https://rustup.rs) and run:

```
git clone https://github.com/ambujone/frugl && cd frugl
cargo install --path crates/frugl-cli
```

Older versions are on the
[releases page](https://github.com/ambujone/frugl/releases).

## Will training fit?

In this demo a small chat model learns to talk like a pirate. Training
doesn't fit the 450 MiB limit at first, so frugl stops and names the line to
add. With that line it fits:

<picture>
  <source media="(max-width: 600px)" srcset="assets/frugl-demo-phone.svg">
  <img src="assets/frugl-demo.svg" width="830" alt="A terminal: frugl new writes SmolLM2-135M-Instruct as a program and a small edit adds a trainable gain to each MLP neuron. frugl plan refuses the training step at 450 MiB, 34 MiB over, and names the allow line that makes it fit. With that line it plans 447 MiB instead of 1.13 GiB. After a short fine-tune on 207 pirate chats, the model answers 'Where should I go on holiday?' with 'Arr, I recommend the island of Tortuga, matey, where the gold doubloons are worth a king's ransom.'">
</picture>

*Training and compiling are sped up and the question was picked from 10. Only a small part added to the model is trained. The 447 MiB is frugl's plan for a training step. The whole process peaked at 623 MB.*

`frugl fit` without `--task` plans a full fine-tune that updates every
weight:

```
frugl fit unsloth/Llama-3.2-1B --budget 8GiB
```

```
error: unsloth/Llama-3.2-1B: a full fine-tune at batch 1 x 1024 tokens does not fit in 8.00 GiB: the smallest plan is 15.43 GiB, over by 7.43 GiB
  with `allow store bf16 for activations` the smallest plan is 15.36 GiB, still over by 7.36 GiB
  with `allow store int8 for optimizer` the smallest plan is 8.56 GiB, still over by 571.48 MiB
  with `allow store bf16 for activations, store int8 for optimizer` the smallest plan is 8.49 GiB, still over by 503.36 MiB
  with --task lora it fits: 7.92 GiB
```

Without `--budget` it uses the same 3/4 of your computer's memory as `frugl serve`. `--task lora`, `train` and `infer` plan a LoRA fine-tune, training from
scratch and generating text. When nothing else fits it tries a smaller
`--batch` with an `accumulate` line. That reads as many rows for each optimizer
step and only takes longer. Last it tries a shorter `--context`, which changes what
the model trains on. An `allow` or `accumulate` line goes in the train block of
the program that `frugl new` writes. `frugl new` takes `--batch` and
`--context` as `frugl fit` does.

## Questions

**Why a language, when JAX also sees the whole step?** A language is not the
only way to plan memory. JAX can report what a compiled step needs. In a
frugl program you also write the budget and which values may be stored in fewer
bits. So the compiler can refuse a step and name the line that would make it
fit.

**Doesn't PyTorch have a memory budget?** Yes. torch.compile has one for
activations (the intermediate values kept for computing gradients). It is a
fraction from 0 (recompute as much as it can) to 1 (the default).

PyTorch tuned by hand with it trains the GPT-2 above in 3.82 GiB against 3.13
GiB for frugl. PyTorch is also faster there: 3.25 s a step against 3.61 s for
frugl at the 3.1 GiB budget. That setup compiles each layer on its own at 0 and
updates each param as soon as its gradient is ready. It was found by trying
settings and measuring each run.

frugl's budget is in bytes and also covers the params (the weights) and the
optimizer state. You get a plan or a refusal before the run.
[Prior art](#prior-art) has more.

## The language

Here are two parts of the tiny example. `forward` computes the model's output
and the `train` block says how to train it:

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

The whole program with the params, `layernorm`, `attention` and AdamW is
[examples/tiny/tiny.frugl](examples/tiny/tiny.frugl): 84 lines or 72
without comments and blank lines.
[docs/language.md](docs/language.md) explains each construct.

To train it from scratch on nursery rhymes and sample from it:

```
frugl train examples/tiny/tiny.frugl --save tiny.bin
frugl sample examples/tiny/tiny.frugl --load tiny.bin --prompt "mary "
```

Compiling takes a few seconds and the 200 steps well under a second. Its text
is shaped like the rhymes but is not real words yet.

## The memory planner

`frugl plan` works out the memory of one training step without running it.
Nothing is trained or downloaded. This fits a GPT-2 124M step with
the AdamW optimizer and a batch of 4x64 (4 texts of 64 tokens) in 1.75 GiB:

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

Persistent memory lasts for the whole run. It holds the params and the
optimizer state (what AdamW remembers from earlier steps). Transient
memory holds temporary values.

At 1.5 GiB nothing fits, so frugl refuses the step and says what would help:

```
$ cd examples/gpt2-124m
$ frugl plan gpt2.frugl --budget 1.5GiB
...
error: gpt2.frugl: training step does not fit: budget 1.50 GiB, smallest plan 1.59 GiB, over by 96.27 MiB
  ...
  with `allow store int8 for optimizer` it fits: 1.24 GiB, recomputing nothing
```

Add that line to the train block and the same step fits in 1.24 GiB. It lets
frugl store the optimizer state in 8 bits (int8) instead of 32. Here that takes
8.85% more FLOPs (arithmetic operations).

Recomputing values gives bit-for-bit the same losses and params. Storing
activations in bf16 or optimizer state in int8 changes results a little, so
frugl does it only where the train block has an `allow` line. The
[planner's docs](docs/memory-planning.md) have the whole report and explain how
frugl searches for a plan.

A smaller budget takes more computing:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/memory-budget-dark.svg">
  <img src="docs/img/memory-budget-light.svg" width="830" alt="As the budget falls from 8.87 GiB to 3.08 GiB, the planned memory of a GPT-2 124M step follows it down and the extra FLOPs rise to 16.1%. Below 3.08 GiB the program is refused. Measured peaks: PyTorch eager 6.90 GiB, PyTorch with checkpointing 5.32 GiB, PyTorch tuned by hand 3.82 GiB, frugl 3.13 GiB.">
</picture>

*GPT-2 124M at batch 16x256. The plans are from `frugl plan` at each budget. The measured peaks are for the whole process on an Apple M4 CPU. In four runs with and without a budget frugl peaked at most 0.07 GiB above its plan.*

Each row below is one command run from the folder you unpacked or cloned:
`frugl plan examples/gpt2-124m/gpt2_16x256.frugl --budget SIZE`

| GPT-2 124M, batch 16x256 | planned | extra FLOPs | `--budget` |
|---|---|---|---|
| no recomputation | 8.87 GiB | 0 | `none` |
| cheap ops in every layer | 5.47 GiB | 0.05% | `5.48GiB` |
| also every op in every layer | 3.08 GiB | 16% | `3.1GiB` |
| also activations in bf16 | 2.62 GiB | 16% | `2GiB` (fails) |
| also optimizer state in int8 | 1.93 GiB | 17% | `2GiB` (fails) |

The file has no `allow` line, so the last two rows come from the failure
report at `2GiB`. Extra FLOPs are not the same as extra time. On
a 3.2M-param GPT, 17.5% more FLOPs made a step 35% slower (56 to 76 ms).

`frugl plan --sample` plans generating text instead. It counts the params, the
temporary buffers and the KV cache (what the model keeps about the
text so far).

The 3.13 GiB at the top of this page is the measured peak of the whole process
for the `3.1GiB` row on an Apple M4 CPU. The plan was 3.08 GiB and frugl does
16% more FLOPs to get there. PyTorch 2.15 peaked at 6.90 GiB in eager mode and at
5.32 GiB with checkpointing (recomputing) in every layer. The best setup found by
tuning it by hand peaked at 3.82 GiB
([method and commands](docs/memory-planning.md#measured-against-pytorch)).
Without a budget frugl peaks at 8.91 GiB. That is more than eager PyTorch because it
keeps values that PyTorch's fused kernels do not.

## Limits

- Pre-alpha with one author.
- Only GPT-style models that predict the next token and have sizes fixed when the
  program is compiled. Run so far: GPT-2, a small Llama, SmolLM2-135M and 360M,
  Qwen2.5-0.5B and 3B, Llama 3.2 1B, TinyLlama 1.1B, Qwen3-0.6B and 8B, and
  Gemma 3 270M.
- Training data is text or conversations. Chat knows five formats (templates):
  ChatML (SmolLM2, Qwen2.5), Qwen3's with thinking off, Llama 3, Gemma 3 and
  Mistral 7B Instruct v0.3. Only Qwen3's writes tool calls.
- Weights split across several files (as Qwen2.5-3B and Llama 3.2 3B come) load
  through their `model.safetensors.index.json`. That was checked on SmolLM2-135M
  split into two files and on Qwen2.5-3B on a Kaggle CPU machine. Qwen3-1.7B has
  also been loaded from its two files to generate text on a T4 but not compared
  with transformers.
- Three kinds of tokenizer (which splits text into tokens): one token per
  character, GPT-2's from llm.c's tokenizer file and a Hugging Face
  `tokenizer.json` with a BPE model. The BPE model can be byte-level
  (GPT-2, SmolLM2, Qwen2.5, Qwen3 and Llama 3) or SentencePiece's (Llama 2,
  Mistral and Gemma 3). Unigram models such as T5's do not load.
- The budget covers the training step: its params, optimizer state and
  temporary buffers. It does not cover the rest of the process: the
  data, the runtime and the compiled step. With the C backend, evaluation and
  sampling run on the step's params and in its memory. Two peaks of the whole
  process on macOS: the TinyStories step plans 1.10 GiB (1.18 GB) and peaks at
  1.21 GB. The GPT-2 124M step at batch 4x64 plans 1.93 GiB (2.07 GB) and peaks
  at 2.12 GB as the example runs it, starting from `gpt2_124M.bin` with
  evaluation.
- The 8.25 GiB plan of Llama 3.2 1B stores activations in bf16 and optimizer
  state in int8, which changes results a little. Most of the saving comes
  from the int8 state. It is at batch 1x128 on a fanless M4 MacBook Air. There
  a step takes 2.9 s and the longest run so far is 50 steps.
- On Linux install OpenBLAS (`libopenblas-dev`): without it frugl uses
  its own matrix multiply (GEMM). That is about 10x slower than Apple's
  Accelerate at GPT-2 size.
- The Metal backend (`--backend metal`, macOS only) runs every example.
  With `--gemm mps` it is about 2x faster than the C backend at GPT-2
  size but slower on the tiny model. Its training step has not been
  compared with a GPU framework. The guide compares how it generates
  text with [Ollama](docs/guide.md#against-ollama-on-a-mac).
- The CUDA backend (`--backend cuda`, needs `nvcc` and an NVIDIA GPU) is
  new and has only been measured on the Tesla T4. llm.c's GPT-2 step is faster
  there and so is PyTorch's in fp16 ([Speed](#speed)).
- LoRA (which trains a small add-on instead of all the weights) is behind
  Unsloth on CUDA. On Qwen3-0.6B at batch 4x128 and rank 16 on a T4, a step takes frugl 582 ms and 3,845 MiB of GPU memory.
  With `--budget 2GiB` it takes 751 ms and 2,155 MiB. Unsloth with 16-bit weights took 158
  ms and 2,375 MiB in the same run. Its other settings use less memory
  still: 1,163 MiB at the lowest ([guide](docs/guide.md#lora)).
- q8 and q4 weights on CUDA are fast only when a model generates text.
  Reading a prompt still widens them a slice at a time for cuBLAS, to f16
  for q4 and f32 for q8. With Qwen3-8B in q4 on an L4, the first token of
  a 596-token prompt took 1.05 s against 0.21 s in llama.cpp. QLoRA
  training widens both to f32.

## TinyStories

<img src="assets/frugl-tinystories.svg" width="860" alt="frugl training a 7.6M-parameter GPT on TinyStories: the training loss falls from 10.85 to 2.10 over 12,000 steps (2.13 on held-out stories) and the model writes a short story. Real log of an 85-minute run, sped up.">

On a MacBook's CPU (Apple M4, 4 threads) frugl trained a 7.6M-param GPT on
TinyStories in 85 minutes: 12,000 steps of 16x128 tokens. The training loss
fell from 10.85 to 2.10 (2.13 on held-out stories). The program is
[examples/tinystories/stories.frugl](examples/tinystories/stories.frugl)
and the log is [examples/tinystories/train.log](examples/tinystories/train.log).
The log ends with a 3.8 GB peak from before frugl mapped the token files
from disk. The same run now peaks at 1.21 GB.
The [guide](docs/guide.md#tinystories) has a story the model wrote and
shows how to reproduce the run.

The trained model is on the
[v0.1.1 release](https://github.com/ambujone/frugl/releases/tag/v0.1.1).
Download it (92 MB) and read one:

```
curl -fL --retry 5 -O https://github.com/ambujone/frugl/releases/download/v0.1.1/stories.ck &&
curl -fL --retry 5 -O https://github.com/ambujone/frugl/releases/download/v0.1.1/gpt2_tokenizer.bin &&
frugl sample examples/tinystories/stories.frugl --load stories.ck --tokenizer gpt2_tokenizer.bin --prompt "The little dragon didn't want to"
```

```
The little dragon didn't want to eat the other fruits, but he wanted to eat them. He asked his mom for help, but she could not. ...
```

## A Llama-family model from Hugging Face

[examples/smollm2/smollm2.frugl](examples/smollm2/smollm2.frugl) is
[SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M): 30
layers in about 110 lines with the parts that Llama models use
(grouped-query attention, RMSNorm, SwiGLU and RoPE). It reads the model's own `model.safetensors` (269 MB) and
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

Compiling the model on the first run took about 15 seconds on an M4 with
other jobs running.

[examples/lora](examples/lora/lora.frugl) adds LoRA to the same model in a few
lines. LoRA trains small added matrices (rank 8 here) and leaves the model's own
weights frozen. The step plans 1.10 GiB against 2.59 GiB for a full fine-tune
since the frozen weights stay in bf16. The process peaked at 1.26 GB.
`frugl new --lora 16` writes a rank-16 LoRA program for any model that
`frugl new` takes. The [guide](docs/guide.md#lora) compares them.

`frugl chat` talks to an instruct model from its Hugging Face directory.
[examples/chat](examples/chat/chat.frugl) fine-tunes SmolLM2-360M-Instruct
with LoRA on 207 short conversations so that it answers like a pirate:
"A dog has four legs, matey." The 100 steps took 1.7 minutes on a
fanless M4 MacBook Air and the process peaked at 2.58 GB. The
[guide](docs/guide.md#chat) shows the model before and after.

`frugl serve` answers OpenAI's chat completions API on 127.0.0.1, so a coding
agent or the openai Python client can use a model or a fine-tune on your
computer. It picks a context that fits in memory before it loads the model.
When a conversation goes on, it reads only the new tokens. The
[guide](docs/guide.md#serving) shows how.

For another Llama, Mistral, Qwen2.5, Qwen3 or text-only Gemma 3 model, `frugl new`
writes a program from the model's `config.json`. `frugl plan --budget` then says whether a
full fine-tune fits without downloading weights. The
[guide](docs/guide.md#other-llama-family-models) shows SmolLM2-1.7B.

SmolLM2, Qwen2.5, Qwen3, Llama 3.2, TinyLlama and Gemma 3 models were
checked against Hugging Face transformers. Their raw outputs (logits) are
within 2.8e-4
([results for each model](docs/guide.md#models-checked-against-transformers)).

## Speed

Measured on a fanless MacBook Air (M4, 16 GB) against PyTorch 2.15 in
eager mode without `torch.compile`. A Mac with fans or a bigger M-series
chip should be faster. The fair comparison is the 3.2M-param GPT
(`bench/gpt_3m.frugl`, batch 16x64): frugl takes 56 ms/step and PyTorch 53
on one thread. On four it is 31 against 30. On the 27k-param tiny model
frugl takes 0.47 ms/step and PyTorch 0.91. That mostly measures
PyTorch's overhead per op. Peak memory (max RSS) at 3.2M params is 231 MB
against 437 MB. PyTorch holds about 315 MB even for the tiny model, so this shows a
smaller footprint rather than a better plan. The [guide](docs/guide.md#against-pytorch)
has the method and the commands.

On the same Mac's GPU (`--backend metal`) a GPT-2 124M step at batch
4x64 takes 178 ms with frugl's default tiled GEMM kernel and 137 ms
with `--gemm mps`. The C backend takes 268 ms. The 3.2M-param GPT
takes 23 and 18 ms/step on the GPU against 31 on the CPU. On the tiny
model the GPU is slower: 0.95 ms/step with the tiled kernel and 2.2 with
MPS, against 0.47 for the C backend.

A GPT-2 124M step at batch 4x64 on a Tesla T4 (`--backend cuda`):

| | ms/step | peak GPU memory |
|---|---|---|
| frugl, fp32 | 85.8 | 2,101 MiB |
| PyTorch 2.11.0, torch.compile with fused AdamW, fp16 | 52.6 | 2,755 MiB |
| PyTorch 2.11.0, torch.compile with fused AdamW, fp32 | 90.8 | 2,765 MiB |
| llm.c, fp32 | 81.3 | 2,263 MiB |

In fp32 llm.c is a little faster than frugl. PyTorch in fp16 is much
faster. frugl computes only in fp32. It has the lowest peak GPU memory of the
four: 24% below PyTorch and 7% below llm.c. All of them took turns in the
same run. On a 3.2M-param GPT in fp32, eager PyTorch was a little faster in an
earlier run: 9.7 ms against 10.9 ms ([guide](docs/guide.md#cuda)).

Generating text in tokens per second. bf16, q8 and q4 store each weight
in about 16, 8 and 4 bits:

| | frugl | Ollama |
|---|---|---|
| SmolLM2-135M, q4, M4 MacBook Air | 455 | 408 |
| SmolLM2-135M, q8, M4 MacBook Air | 358 | 305 |
| SmolLM2-135M, bf16, M4 MacBook Air | 253 | 216 |
| Qwen3-0.6B, q4, Tesla T4 | 239 | 225 |
| Qwen3-0.6B, bf16, Tesla T4 | 149 | 110 |

frugl and Ollama took turns in the same runs at a context of 4096 with
the same prompt and replies of the same length. The M4 rows read a prompt
of 588 tokens and the T4 rows ran with thinking off. The guide has the
full tables for [the M4](docs/guide.md#against-ollama-on-a-mac) and
[the T4](docs/guide.md#cuda).

## How it is checked

[![test](https://github.com/ambujone/frugl/actions/workflows/test.yml/badge.svg)](https://github.com/ambujone/frugl/actions/workflows/test.yml)

The gradient rule of each op is checked against a numerical estimate (central
differences). With frugl's own matrix multiply the generated C matches the interpreter bit for bit on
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
memory budget. XLA rematerializes values to meet a memory limit.
Checkmate finds the best plan under a budget with an integer program.

frugl's search is simpler. It tries a fixed list of plans in order of extra
FLOPs and takes the first that fits, so its plan is not an optimum. What it
adds is one budget for the params, the optimizer state and the packed
buffers together. It also gives a compile error with a report when the step
cannot fit.

The part that the [pirate demo](#will-training-fit) adds to the model is the
feed-forward part of [(IA)³](https://arxiv.org/abs/2205.05638). Hugging Face PEFT also has it.

## Docs and roadmap

Every stage prints its output (`frugl lower`, `grad`, `plan` and `build`).
[docs/how-it-works.md](docs/how-it-works.md) follows one line of the tiny
model from source to the generated C.
[docs/architecture.md](docs/architecture.md) says what each crate does. frugl
is about 32,000 lines of Rust (not counting tests, comments and blank lines)
with no third-party crates. It calls the system C compiler plus Accelerate on
macOS.

The aim is to become a language people pick to write and train LLMs.
Also planned: faster Metal kernels and larger Llama-family models from
Hugging Face. Later if people ask for it: a small MCP server so you can ask
your AI assistant "will training this model fit on my Mac?" and it checks with
frugl's planner.

Bug reports, examples and fixes are welcome. See
[CONTRIBUTING.md](CONTRIBUTING.md) for how to build, test and send a pull
request.

## Contact

frugl is made by Ambuj A. For questions or to work together, message me on
[LinkedIn](https://www.linkedin.com/in/ambujaa/). For bugs, open an
[issue](https://github.com/ambujone/frugl/issues).

<a href="https://www.producthunt.com/posts/frugl-3?utm_source=badge-featured&amp;utm_medium=badge"><picture><source media="(prefers-color-scheme: dark)" srcset="https://api.producthunt.com/widgets/embed-image/v1/featured.svg?post_id=1354313&amp;theme=dark"><img src="https://api.producthunt.com/widgets/embed-image/v1/featured.svg?post_id=1354313&amp;theme=light" alt="frugl on Product Hunt" width="250" height="54"></picture></a>

## License

Licensed under either the [MIT license](LICENSE-MIT) or the
[Apache License, Version 2.0](LICENSE-APACHE), at your option.
