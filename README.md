# <img src="docs/favicon.svg" height="48" align="absmiddle" alt=""> frugl

### Build an AI that you own

**Run Qwen4 with 35 billion parameters on one 16 GB GPU at 36 tokens a second.** frugl is a
programming language and compiler for training and running LLMs. It writes C, CUDA and Metal
and plans every buffer before the run. You know a model fits before you start. Then you teach
a model your work and it answers on your computer. No bill comes for a call.
[See the test](https://github.com/ambujone/frugl/blob/main/bench/expert-cache/MARKS.md#result-of-part-3-pass)
or [copy the command](docs/newest-models.md#talk-to-35-billion-parameters-on-one-16-gb-gpu).

**Teach your own AI in 4 to 6 minutes on a Mac.** It learns to sort customer reviews from 60
examples. Then it sorts your list with one text on each line of `new.txt`:

```
brew install ambujone/tap/frugl
curl -fLO https://ambujone.github.io/frugl/own-your-ai/reviews.csv
frugl new reviews.csv --job labels -o reviews
frugl train reviews
echo "The food was cold and nobody said sorry." > new.txt
frugl predict reviews new.txt
```

```
text,predicted
The food was cold and nobody said sorry.,unhappy
```

**467 of 500 new reviews right.** [Test yours](docs/own-your-ai.md) or talk to it with
`frugl chat reviews`. [Install it on Linux](docs/guide.md#install) or [on
Windows](docs/guide.md#windows), where you write `curl.exe` in PowerShell.

- **Read receipts.** Your LLM gets 154 of 187 new receipts fully right, up from 87 with the
  best prompt. [See every answer](https://ambujone.github.io/frugl/receipts.html).
- **It is yours.** Your LLM and your data stay on your computer. frugl is free and open source.
  You can read it, change it and keep it.
- **Try it in your browser.** [Press three buttons](https://ambujone.github.io/frugl/teach.html)
  and a tiny language model learns in front of you. Nothing gets installed.
- **Hand it to your coding agent.** Tell it: "Set up frugl from https://github.com/ambujone/frugl
  and read its skill."
- **Get one for your team.** An LLM for one task on your own computers. [Pilots are free](#for-teams).

Star the repo to find it again. [See what is new in 0.5.16](#new-in-0516).

<sub>The tests: [Qwen4-35B-A3B on a Tesla T4](https://github.com/ambujone/frugl/blob/main/bench/expert-cache/MARKS.md#result-of-part-3-pass),
[reviews](docs/own-your-ai.md) and [receipts](examples/jobs/README.md#receipt). The 4 to 6 minutes are two
runs with frugl 0.5.14, one on a MacBook Air.</sub>

## Quickstarts

Pick the work that you want to hand over. Each one starts with one command after you
[install frugl](docs/guide.md#install).

### See the biggest AI that your computer can teach

**The plan for teaching an AI with 14.8 billion parameters fits in 16 GB of memory.** One command makes
the plan for your computer and shows the biggest AI that fits. It reads your memory, your NVIDIA card
and your disk and downloads nothing:

```
frugl fit
```

```
This computer has 4 processor cores, 16.00 GiB of memory with 15.81 GiB free, no NVIDIA card that frugl can use and 429.50 GB of free disk.
The biggest AI that it can teach is Qwen/Qwen3-14B with 14.8 billion parameters.

  --model                               size  --weights  memory     download   longest text
  unsloth/Llama-3.3-70B-Instruct       70.6B             44.11 GiB  141.12 GB  does not fit, 29.59 GiB too much
  Qwen/Qwen4-35B-A3B-FP8               35.0B             20.67 GiB  60.18 GB   does not fit, 6.15 GiB too much
  Qwen/Qwen3.8-27B                     26.9B             17.96 GiB  55.58 GB   does not fit, 3.44 GiB too much
* Qwen/Qwen3-14B                       14.8B  q4         14.19 GiB  29.55 GB   2048 tokens
  Qwen/Qwen3.5-9B                       9.0B  q8         14.31 GiB  19.32 GB   2048 tokens
  Qwen/Qwen3-8B                         8.2B  q8         14.39 GiB  16.39 GB   2048 tokens
  Qwen/Qwen3.5-4B                       4.2B  bf16       14.18 GiB  9.33 GB    4096 tokens
  Qwen/Qwen3-1.7B                       1.7B  bf16       10.60 GiB  4.07 GB    4096 tokens
  Qwen/Qwen3-0.6B                      0.60B  bf16       6.64 GiB   1.51 GB    4096 tokens
  HuggingFaceTB/SmolLM2-135M-Instruct  0.13B  bf16       3.02 GiB   271 MB     4096 tokens

Teach it to sort 60 reviews, or put your own table in place of reviews.csv:
  curl -fLO https://ambujone.github.io/frugl/own-your-ai/reviews.csv
  frugl new reviews.csv --job labels --model Qwen/Qwen3-14B --weights q4 --budget 14569MiB -o my-ai
  frugl train my-ai
--budget is for the job alone and `memory` adds 300 MiB for frugl itself. `frugl new` trains on the length that your texts need, up to 1024 tokens without --context.
For another model change --model and --weights to those of its row. After its first steps `frugl train` says how long the rest takes.
```

Copy the three commands and your AI starts to learn. `bf16` keeps the model as it came, `q8` in
about half of that memory and `q4` in about a quarter. 1024 tokens are about 750 English words. **A
LoRA step of Qwen4 with 35 billion parameters plans 6.96 GiB and so fits a graphics card with 8
GB.** [See if another model fits your card](docs/will-it-fit.md) or [pick a
computer](https://ambujone.github.io/frugl/what-can-you-train.html) with 8 to 64 GB.

### Read receipts

**154 of 187 receipts fully right and 87 with the best prompt before the training.** That test
reads every item and price:

```
You give    6 TWIST DONUT 54,000  1 REDBEAN BREAD 9,000  TOTAL 63,000  CASH 70,000  CHANGE 7,000
You get     6 | TWIST DONUT | 54000
            1 | REDBEAN BREAD | 9000
            total | 63000
```

To pull out single fields such as company, date and total put the text of each
receipt in a CSV file with a column for each field:

```
frugl new receipts.csv --job fields --model Qwen/Qwen3-0.6B -o receipts
```

You get a folder that is ready to train and the commands to train, score and ask your
model. <sub>Test: [600 receipts for training, every item and price has to be
right](examples/jobs/README.md#receipt), Qwen3-0.6B, Tesla T4.</sub>

### Answer support tickets

**314 of 400 chats with the next step and every detail right and 190 with the
best prompt before the training.** With 250 old chats it already got 282. Save your chats with one
conversation on each line:

```
frugl new chats.jsonl --job answers --model Qwen/Qwen3-0.6B -o support
```

To sort tickets into kinds use `--job labels` with a text and its label in each
row. <sub>Test: [400 chats that it had never seen](examples/support/README.md),
Qwen3-0.6B, Tesla T4.</sub>

### Train on your spreadsheet with a few clicks

**0 of 31 new requests right before and 26 after 8 minutes.** Your CSV file needs a
question and the right answer in each row. The page that opens does the rest:

```
frugl app
```

You see the answers before and after the training and then you talk to your AI. The first
example on the page needs no graphics card: the download and the training took 8 minutes on 8
processor cores. <sub>Test: [254 requests in nine kinds](examples/requests/README.md).</sub>

Do you have a folder of sorted texts, such as mail? Give `frugl new` the folder and it prints
the line that makes the file. [Train on your spreadsheet](docs/train-on-your-spreadsheet.md)
shows it in the terminal. [The guide](docs/guide.md#from-a-data-file-to-a-model) says what
each kind of file needs.

**Do you come from Unsloth, TRL or PyTorch?** Bring [your chats and LoRA
settings](docs/guide.md#fine-tuning-on-conversations) or [a model of your
own](docs/guide.md#a-model-of-your-own-from-pytorch).

### Stop paying for each call

**About $9,000 for a million receipts with Claude Opus and no bill for a call with your
own AI.** See how the address works first. This puts a small model behind OpenAI's API at
`http://127.0.0.1:8080/v1`. It has not learned your work yet:

```
frugl serve HuggingFaceTB/SmolLM2-135M-Instruct
```

It downloads 269 MB. <sub>Test: [every answer of
both](https://ambujone.github.io/frugl/receipts.html). The bill is calculated at the list
price of December 20, 2026 without discounts.</sub>

For the model that you trained run the `frugl serve` line that `frugl new` prints and send the
text of its `system.txt` as the system message. It learned with that message. A program
that uses OpenAI's Python package needs no other change:

```
OPENAI_BASE_URL=http://127.0.0.1:8080/v1 OPENAI_API_KEY=none python app.py
```

[Use your LLM in your app](docs/use-your-llm-in-your-app.md) has the lines for it. You can also
[run it in Ollama](docs/run-your-model-in-ollama.md).

### Cut the bill of the AI that you use now

**The bill fell by 55% on receipts.** Hard calls still go to
the big AI. Calls that repeat go to a small AI that frugl trains.
[promptjit](https://github.com/ambujone/promptjit) finds them. See it on sample calls:

```
brew install ambujone/tap/promptjit && promptjit check --sample
```

Then give it your own calls with `promptjit check calls.jsonl` or [drop the file on a
page](https://ambujone.github.io/promptjit/check/). It stays in your browser.

<sub>Test: [187 receipts with 167 right against 169](examples/jobs/README.md#together-with-claude-opus)
for Claude Opus alone, at list price.</sub>

### Train on an air-gapped computer

**0 connections: teach, test and ask your AI with no network.** It fits work where data may not
leave the building, as in defence, banks and hospitals. On a computer with internet get
the model once:

```
frugl download HuggingFaceTB/SmolLM2-135M-Instruct
```

Copy `frugl` and the folder `~/.cache/frugl/hf` to the same places on the air-gapped
computer. Start from your own file with `frugl new tickets.csv --job labels -o tickets`. It
prints the commands to train, score and ask. [This page has every step to paste](docs/air-gapped.md)
and shows your security team how to check frugl before you bring it in.

Some texts must not go to a company outside, such as [medical papers before they are
published](examples/jobs/medical-papers.md). A private AI model is essential there.

### Let your coding agent do it

**One line and your agent trains, tests and shows you the wrong answers.** Put your
questions and answers in a file such as `questions.csv` and add the
[frugl skill](docs/skills/frugl/SKILL.md) to Claude Code, Codex, Cursor or another
coding agent. It needs Node.js:

```
npx skills add ambujone/frugl
```

Or put this line in the `AGENTS.md` or `CLAUDE.md` of your project:

```
To make a small AI model that sorts texts, pulls out fields or answers questions use frugl. Run `frugl skill` first and follow it.
```

Then ask your agent: "Teach a small open model to answer the questions in questions.csv."
It can also learn to sort your support tickets or pull the fields out of your receipts.

The training sends your data nowhere. The company behind your agent gets what the agent
reads.

### More ways to start

- **Talk to a model of December 2026** with 4 billion parameters in 4.45 GiB of memory:
  `frugl chat Nanbeige/Nanbeige4.3-3B --weights q4`. [Pick from the newest
  models](docs/newest-models.md).
- **You have a test and no examples?** [Train toward a higher
  score](docs/guide.md#training-with-a-reward-grpo) with your own test or a [ready-made
  one](examples/checkers) for code, JSON or SQL.
- **Start from nothing but a text.** `frugl new book.txt --job tiny -o book` prints the
  commands to train a tiny model on your book and let it write. It can also [learn your
  questions and answers](docs/from-questions-to-chat.md).
- **Teach it to write [short stories](docs/guide.md#tinystories)** in 85 minutes on a MacBook.

### Free notebooks

**Your AI reads 138 of 187 new receipts fully right after 6 minutes on a free graphics card.** Open a
notebook, click **Runtime > Run all** and keep the tab open. You need a Google account and nothing
to install:

| Your AI learns to | Start | Time | Before | After |
|---|---|---|---|---|
| Read receipts: each item with its count and price and the total | [Start on Colab](https://colab.research.google.com/github/ambujone/frugl/blob/main/notebooks/receipt.ipynb) | 6 minutes | 2 of 187 right | **138 of 187 right** |
| Write the next step in a support chat with every detail | [Start on Colab](https://colab.research.google.com/github/ambujone/frugl/blob/main/notebooks/support.ipynb) | 7 minutes | 43 of 400 right | **284 of 400 right** |
| Sort mail, tickets and requests, no graphics card needed | [Start on Colab](https://colab.research.google.com/github/ambujone/frugl/blob/main/examples/quickstart/frugl-quickstart.ipynb) | 8 minutes | 0 of 300 right | **275 of 300 right** |
| Turn a request to a home assistant into an action with every detail | [Start on Colab](https://colab.research.google.com/github/ambujone/frugl/blob/main/notebooks/assistant.ipynb) | 21 minutes | 17 of 400 right | **239 of 400 right** |
| Write shorter quantum circuits, no graphics card needed | [Start on Colab](https://colab.research.google.com/github/ambujone/frugl/blob/main/notebooks/circuits.ipynb) | 20 minutes | 56.5 gates with PyZX | **48.5 gates** |
| Resist 12 known tricks, no graphics card needed | [Start on Colab](https://colab.research.google.com/github/ambujone/frugl/blob/main/notebooks/trick.ipynb) | 30 minutes | fooled in 231 of 240 tries | **fooled in 3 of 240** |

**Bring your own table.** The first four have a cell for it. The [jobs
page](https://ambujone.github.io/frugl/jobs.html) has every answer for receipts and the home assistant.

<sub>Right means that every detail is right on test questions that are never in the training. Before is the
same model without the training and for circuits it is the Steiner-Gauss method of PyZX. The receipts and the
support chats ran on a free T4 at Kaggle with frugl 0.5.16. The home assistant ran on free Colab with frugl
0.5.7. The three that need no graphics card ran on 2 processor cores of a free computer at Kaggle with frugl
0.5.16.</sub>

## For teams

**Get an AI for one of your team's tasks on hardware you own.** Your data stays there too. You
choose the test that says if an answer is right, such as a list of right answers or a test
suite. You see the scores before and after the training.

Early pilots are free and there are 3 slots in January. I help set up your
test and guide the training run. In return I ask for a feedback call and a
short case study that you approve before anything is published.

There are ready-made checkers for [code, JSON and SQL](examples/checkers) and for
[memory-safety bugs in C](examples/memsafe). To ask for a pilot, open a
[free pilot request](https://github.com/ambujone/frugl/issues/new?template=pilot_request.yml).
Issues are public. Message me on
[LinkedIn](https://www.linkedin.com/in/ambujaa/) to talk privately.

## Train bigger models on the computer you have

**All 1.2 billion weights of Llama 3.2 1B on a laptop with no fan.** frugl cut this
training step from 15.40 GiB to 8.25 GiB:

<a href="https://ambujone.github.io/frugl/"><img src="assets/llama-memory.png" width="830" alt="Fine-tune all 1.2 billion weights of Llama 3.2 1B on a 16 GB MacBook Air. One training step of 128 tokens plans 15.40 GiB as written and 8.25 GiB with frugl."></a>

- **Llama 3.2 1B on a 16 GB MacBook Air.** It trained for 50 steps of 128 tokens and the
  process peaked at 9.0 GB. In 32 bits a step would need 15.40 GiB. frugl planned it in 8.25
  GiB mostly by storing some values in 8 bits ([the run](docs/guide.md#llama-32-1b-from-hugging-face)).
- **Qwen3-8B on a free 16 GB Kaggle GPU.** It learned to talk like a pirate. The 30-step LoRA
  fine-tune with the weights in 4 bits peaked at 13,363 MiB ([the run](docs/guide.md#qlora)).
- **Less memory than PyTorch.** The same GPT-2 training step took 26% less memory on a GPU
  and 18% less on a Mac. GPT-2 124M at batch 4x64 peaked at 1,904 MiB on a Tesla T4 and at
  2,564 MiB in PyTorch 2.16. That was in 32 bits with the same losses ([the
  test](docs/benchmarks.md#against-pytorch-on-a-tesla-t4)). On the CPU of an M4 Mac GPT-2 124M
  trained in 3.13 GiB at batch 16x256 with `--budget 3.1GiB`. The lowest we got PyTorch to with
  hand tuning was 3.82 GiB ([how it was measured](docs/memory-planning.md#measured-against-pytorch)).

  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/pytorch-memory-dark.svg">
    <img src="assets/pytorch-memory-light.svg" width="830" alt="Peak memory to train GPT-2 124M: frugl 3.13 GiB, PyTorch tuned by hand 3.82 GiB.">
  </picture>

- **Tiny models train more than twice as fast.** A tiny GPT took 0.5 ms a step and 1.2 ms in
  PyTorch at its fastest setting, on the same T4 in 32 bits.
- **Your loss turns NaN and you get the line.** `frugl train examples/nan/nan.frugl`
  breaks at step 25 and prints line 19 of the program, the text behind it and the
  fix `log(max(p, 1e-12))`. It found the right line in all 8 broken programs we
  tried ([what it finds](docs/guide.md#when-the-loss-turns-nan)).
- **No outside packages.** Every package in
  [Cargo.lock](https://github.com/ambujone/frugl/blob/main/Cargo.lock) is
  frugl's own. It compiles each step with your C compiler or runs it on its own
  kernels.

Here frugl refuses a training step that needs too much memory and names the
line that makes it fit:

<picture>
  <source media="(max-width: 600px)" srcset="assets/frugl-demo-phone.svg">
  <img src="assets/frugl-demo.svg" width="830" alt="A terminal: frugl new writes SmolLM2-135M-Instruct as a program and a small edit adds a trainable gain to each MLP neuron. frugl plan refuses the training step at 380 MiB, 9 MiB over, and names the allow line that makes it fit. With that line it plans 372 MiB instead of 891 MiB. After a short fine-tune on 207 pirate chats, the model answers 'How do I save money?' with 'Save a few pounds a week, matey, and you'll be rich in no time.'">
</picture>

*A recording with training and compiling sped up. The question was picked from 10. ([What it shows](docs/guide.md#the-recording-in-the-readme).)*

## Write the model yourself

**A whole GPT in 84 lines that you can read and change.** The model, the loss and the
optimizer are in one file. These lines are from [examples/tiny](examples/tiny/tiny.frugl):

```rust
fn attention(qkv: f32[B, T, 3*C]) -> f32[B, T, C] {
  // q, k and v are the three parts of qkv
  let p = softmax(causal_mask(q @ k.T * (1.0 / sqrt(HS))), -1);
  return (p @ v).permute(0, 2, 1, 3).reshape(B, T, C);
}

train tiny {
  loss      mean(cross_entropy(forward(model, batch.idx), batch.tgt, classes = V));
  optimizer AdamW(lr = 3e-3, wd = 0.1);
  budget    64 MiB;
  // and the model, the data and the number of steps
}
```

frugl is a programming language and compiler for training LLMs. It checks every shape,
works out the gradients and turns the file into C, Metal, CUDA or Vulkan code with every buffer
planned before the run. [Follow one line down to C](docs/how-it-works.md) or see [the hard
problems that frugl solves for you](docs/hard-problems.md).

[![test](https://github.com/ambujone/frugl/actions/workflows/test.yml/badge.svg)](https://github.com/ambujone/frugl/actions/workflows/test.yml)

- **Shapes while you type.** [Set up your editor](editors/README.md) and it shows the
  shape of every `let` and each error at its place.
- **Your own optimizer.** [Muon takes 13 lines](docs/language.md#optimizers-that-see-the-whole-param)
  of frugl: `frugl train examples/muon/muon.frugl`
- **Your own loss.** [You write 4 lines](docs/write-your-own-loss.md) and frugl works out every
  gradient. You can also [train on preference pairs with DPO](docs/guide.md#training-on-preferences-dpo).

More to run is in the [examples](examples/README.md), such as [a CNN that reads handwritten
digits](examples/cnn/cnn.frugl). You can also [score HellaSwag, ARC and
MMLU](docs/guide.md#multiple-choice-benchmarks).

## Try it in 5 minutes

**You teach a model to talk like a pirate and run it in Ollama.** Want to hear the pirate
first? This downloads one that frugl trained:

```
frugl chat ambuj1/SmolLM2-135M-Instruct-pirate-frugl
```

**1. Get the examples** that the next steps use. No Homebrew? The [unpacked
folder](docs/guide.md#install) has them. Stay in it and skip these lines:

```
mkdir frugl-try && cd frugl-try
cp -R "$(brew --prefix)/share/frugl/examples" .
```

**2. Teach a model to talk like a pirate.** This downloads the small chat
model SmolLM2-135M-Instruct (269 MB) and trains it on 207 pirate chats:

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
Arr, choose a port city or island, matey, where the sea be calmer.
```

After 48 seconds of training on a MacBook Air it talks like that. Compiling took another 14
seconds the first time. The holiday question is not in the 207 chats. This is a recording of
such a run:

<picture>
  <source media="(max-width: 600px)" srcset="assets/frugl-pirate-phone.svg">
  <img src="assets/frugl-pirate.svg" width="830" alt="A terminal: SmolLM2-135M-Instruct answers 'Where should I go on holiday?' in a general way. frugl trains it for 100 steps on 207 pirate chats in 45 seconds. Asked the same question again it answers 'Arr, choose a port on the open sea, or a small island on the mainland.'">
</picture>

*A recording on an M4 MacBook Air with the training at 20x speed. This run trained in 45 seconds.*

With an NVIDIA GPU add `--backend cuda` to the `train` and `chat` lines. [What to install for
it](docs/guide.md#cuda) is three lines on Ubuntu. On Linux you can also try `--backend
vulkan`, which needs [only a Vulkan driver](docs/guide.md#vulkan).

**3. Run it in Ollama.** This writes your model as one GGUF file and gives it to
[Ollama](https://ollama.com/download) if that runs:

```
frugl export smol/pirate.frugl --load pirate.ck --merge-lora --ollama -o pirate.gguf
ollama run pirate "Where should I go on holiday?"
```

The file is about a third of the size of f16. The guide says [which models export this
way](docs/guide.md#use-your-model-in-ollama) and how the scores compare.

**4. Use your own chats.** Put them in a file with [one on each
line](docs/fine-tune-on-your-chats.md). Then
`frugl new chats.jsonl --job answers -o my-model` prints the commands to train, score and ask.

A few hundred chats teach a style, such as the voice of a character. Do you want it to
know facts, such as those in a handbook? [Turn the text into
questions](docs/guide.md#teach-a-model-facts-from-your-own-text) and train for more steps.

## New in 0.5.16

- **Give 35 billion parameters a long document on one 16 GB NVIDIA GPU.** Qwen4-35B-A3B has
  room for 32,768 tokens there, where 2,051 was the most. [Copy the
  command](docs/guide.md#qwen4-35b-a3b).
- **Teach a 4B model documents of about 20 pages on one 16 GB NVIDIA GPU.** A step plans 14 GiB of
  its memory in place of 58. [Teach yours](docs/guide.md#dory-20).
- **Turn your spreadsheet into an AI that you own.** Run `frugl app`, drop in an Excel file and click
  the column you want filled in. [Show your boss what it saves](examples/score-page/README.md).
- **Teach it to read your receipts and forms from pictures.** [Put them in a
  folder](docs/guide.md#train-on-your-scanned-pages).
- **Use your coding agent with a model on your own computer.** [Copy one line for Claude Code, Codex or
  OpenCode](docs/coding-agents.md).
- **Start training on your laptop and finish on a server.** You get the same model, bit for bit.
  [Move a run](docs/train-here-finish-there.md).

<sub>The tests: [Qwen4](https://github.com/ambujone/frugl/blob/main/bench/coding-agent/MARKS.md#result-of-step-1-on-2026-12-28)
and [the long documents](https://github.com/ambujone/frugl/blob/main/bench/long-texts/MARKS.md) on a Tesla T4 each.
[Everything that is
new](https://github.com/ambujone/frugl/releases/tag/v0.5.16) and [what came
before](https://github.com/ambujone/frugl/blob/main/CHANGELOG.md).</sub>

## Built with frugl

- [promptjit](https://github.com/ambujone/promptjit): an add-on that cuts the AI
  bill ([see it](https://ambujone.github.io/promptjit/))
- [Build your own AI in your browser](https://ambujone.github.io/frugl/teach.html):
  press three buttons and it learns to talk, then teach it your dog and keep it
- [Erase an AI's brain](https://ambujone.github.io/frugl/memory.html): rub away the
  numbers of a tiny language model until it forgets that Earth is round, then make it
  believe a lie and rip that out
- [Change one number in an AI](https://ambujone.github.io/frugl/one-number/): drag it and
  2 + 2 is 6, then repair an AI that forgot how to carry
- [Spot the error in a real quantum computer](https://ambujone.github.io/frugl/quantum.html):
  look at measurements of Google's chip, guess if the bit was flipped and play against an AI
- [Untangle a quantum chip](https://ambujone.github.io/frugl/untangle/): tangle it, let a 1.9 MB AI
  find a short way out in your browser and try to beat it
- [Five jobs for a small model](https://ambujone.github.io/frugl/jobs.html):
  every test answer before and after training

Made something with frugl? [Show it here](https://github.com/ambujone/frugl/issues/new?template=show_what_you_built.yml)
or on [LinkedIn](https://www.linkedin.com/in/ambujaa/) and I will add it to this list.

## Where it runs

You need a Mac with Apple silicon, a Linux computer with or without an NVIDIA GPU or a
[Windows computer](docs/guide.md#windows), where it uses the processor. Bring Qwen, Llama,
Gemma, LFM or SmolLM: [every model checked against
Transformers](docs/guide.md#models-checked-against-transformers) and [what it does not do
yet](docs/guide.md#limits).

## Docs

- [Guide](docs/guide.md): every command and the data formats
- [Your coding agent on your own computer](docs/coding-agents.md): one line to copy for Claude
  Code, Codex, OpenCode and others, then [Claude Code and Anthropic's SDK](docs/claude-code.md) in
  detail
- [Language](docs/language.md): how to write a model and its training run
- [How it works](docs/how-it-works.md): one line followed from source to C, then [how the memory
  is planned](docs/memory-planning.md)
- [Benchmarks](docs/benchmarks.md): the speed and memory tests with the method for each
- [What frugl checks, tests and trusts](docs/trust.md): how far you can rely on it, with [one
  shortcut and its check](docs/checked-shortcuts.md)
- [Loss Zero, Wrong Model](https://www.alphaxiv.org/abs/2612.loss-zero-wrong-model): do you build
  a compiler too? This paper gives you five steps to find the bugs that your tests miss, with
  [77 bugs to try them on](https://github.com/ambujone/compiler-bug-checks)

Bug reports, examples and fixes are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md).

<a href="https://www.producthunt.com/posts/frugl-3?utm_source=badge-featured&amp;utm_medium=badge"><picture><source media="(prefers-color-scheme: dark)" srcset="https://api.producthunt.com/widgets/embed-image/v1/featured.svg?post_id=1354313&amp;theme=dark"><img src="https://api.producthunt.com/widgets/embed-image/v1/featured.svg?post_id=1354313&amp;theme=light" alt="frugl on Product Hunt" width="250" height="54"></picture></a>

---

Made by Ambuj A. Report bugs in an
[issue](https://github.com/ambujone/frugl/issues). Licensed under the
[MIT license](LICENSE). Notices of code and data from others are in
[NOTICE.md](NOTICE.md).
