# <img src="docs/favicon.svg" height="48" align="absmiddle" alt=""> frugl

### Build an AI that you own

**You teach it on a free GPU and it sorts medical papers by kind of study as well as Claude
Opus: 473 of 500 new ones right for both.** Before the training it got 221. Ask it yourself:

```
brew install ambujone/tap/frugl
echo "Title: Evening walks and blood pressure in older adults. Abstract: We assigned 240 adults over 65 by chance to a 30 minute walk each evening or to their usual routine. After 12 weeks systolic blood pressure had fallen by 6 mmHg in the walking group and by 1 mmHg in the control group." |
  frugl chat ambuj1/medical-paper-sorter-0.6b-frugl --temperature 0 --system "Sort the medical paper by kind of study. Answer with one of: randomized trial, systematic review, case report, observational study, review."
```

```
randomized trial
```

On Ubuntu run `sudo apt install libopenblas-dev` first for an answer in 7.3 seconds on 4
processor cores.

<sub>Claude Opus 5.5 had only a prompt. Qwen3-0.6B (a 1.2 GB download) learned from 5,051
papers with PubMed's labels in 3 hours and 11 minutes on one Kaggle T4. On the GPU of a
MacBook Air a paper took 0.27 seconds. [The test](https://huggingface.co/ambuj1/medical-paper-sorter-0.6b-frugl).</sub>

**Then teach one your own work.** `frugl app` opens a page that takes a CSV file with a
question and the right answer in each row. Its first example needs no graphics card: the
download and the training took 8 minutes on 8 processor cores.

It can also read receipts. After 600 examples it got every item and price right on 154 of
187 new ones, up from 87 ([the test](examples/jobs/README.md#receipt)):

```
You give    6 TWIST DONUT 54,000  1 REDBEAN BREAD 9,000  TOTAL 63,000  CASH 70,000  CHANGE 7,000
You get     6 | TWIST DONUT | 54000
            1 | REDBEAN BREAD | 9000
            total | 63000
```

Your model and your data stay on your computer and no bill comes for a call. Do you use a
coding agent? Tell it: "Set up frugl from https://github.com/ambujone/frugl and read its
skill."

**Under it is a compiler.** You can write the model, the loss and the optimizer in one
file. These lines are from [a whole GPT](examples/tiny/tiny.frugl):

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

frugl checks every shape, works out the gradients and turns the file into C, Metal or CUDA
code with every buffer planned before the run. A GPT-2 124M step at batch 4x64 takes 2,083
MiB and 36.85 ms on a Tesla T4 against 2,607 MiB and 41.3 ms with PyTorch 2.16 and
`torch.compile`, both with f16 matmuls ([the test](docs/guide.md#cuda)). [Follow one line down to C](docs/how-it-works.md) or see [the
hard problems that frugl solves for you](docs/hard-problems.md). MIT license, no outside
packages.

## Quickstarts

Pick the work that you want to hand over. Each one starts with one command after
`brew install ambujone/tap/frugl`. For Windows see [other ways to
install](docs/guide.md#install).

### Read receipts

**154 of 187 receipts fully right and 87 before the training.** Put the text of each one in a CSV file
with a column for every field that you want, such as company, date and total:

```
frugl new receipts.csv --job fields -o receipts
```

You get a folder that is ready to train and the commands to train, score and ask your
model. <sub>Test: [600 receipts for training, every item and price has to be
right](examples/jobs/README.md#receipt), Qwen3-0.6B, Tesla T4. Before is with finished
examples in its prompt.</sub>

### Answer support tickets

**314 of 400 chats with the next step and every detail right and 190 before the
training.** With 250 old chats it already got 282. Save your chats with one conversation on each line:

```
frugl new chats.jsonl --job answers -o support
```

To sort tickets into kinds use `--job labels` with a text and its label in each
row. <sub>Test: [400 chats that it had never seen](examples/support/README.md),
Qwen3-0.6B, Tesla T4. Before is with the right page of the rulebook and 3 finished chats in its
prompt.</sub>

### Train on your spreadsheet with a few clicks

**0 of 31 new requests right before and 26 after 8 minutes.** Your CSV file needs a
question and the right answer in each row. The page that opens does the rest:

```
frugl app
```

You see the answers before and after the training and then you talk to your AI.
<sub>Test: [254 requests in nine kinds](examples/requests/README.md), 8 processor
cores.</sub>

In the terminal the same file takes one command. It checks your rows and prints the
commands to train, score and ask:

```
frugl new tickets.csv --job labels -o tickets
```

`labels` sorts each text into one of your categories. `fields` pulls the fields out of
texts such as invoices and `answers` learns questions with answers, chats or a voice.
[The guide](docs/guide.md#from-a-data-file-to-a-model) says what each file needs. If you
have a folder of sorted texts, such as mail, give `frugl new` the folder. It prints the
line that makes the file.

**Do you come from Unsloth, TRL or PyTorch?** Bring [your chats and LoRA
settings](docs/guide.md#fine-tuning-on-conversations) or [a model of your
own](docs/guide.md#a-model-of-your-own-from-pytorch).

### Stop paying for each call

**About $9,000 for a million receipts with Claude Opus and no bill for a call with your
own AI.** Claude Opus got 169 of the 187 receipts right and the small model 154. This
runs a small model on your computer behind OpenAI's API at `http://127.0.0.1:8080/v1`:

```
frugl serve HuggingFaceTB/SmolLM2-135M-Instruct
```

It downloads 269 MB. <sub>Test: [every answer of
both](https://ambujone.github.io/frugl/receipts.html). The bill is calculated at the list
price of December 20, 2026 without discounts.</sub>

To serve a model that you trained, run the `frugl serve` line that `frugl new` prints.
If its folder has a `system.txt`, make that text the system message of your program. With
another one the model answers wrong. A program that uses OpenAI's Python package needs no
other change:

```
OPENAI_BASE_URL=http://127.0.0.1:8080/v1 OPENAI_API_KEY=none python app.py
```

The guide has [more on serving](docs/guide.md#serving). You can also
[run it in Ollama](docs/guide.md#use-your-model-in-ollama).

### Cut the bill of the AI that you use now

**The bill fell by 55% on receipts and by 79% on medical papers.** Hard calls still go to
the big AI and the ones that repeat go to a small one that frugl trains.
[promptjit](https://github.com/ambujone/promptjit) is an add-on that finds them:

```
brew install ambujone/tap/promptjit && promptjit check calls.jsonl
```

<sub>Tests: [187 receipts with 167 right against 169](examples/jobs/README.md#together-with-claude-opus)
and [500 papers with 480 right against
473](https://github.com/ambujone/promptjit/blob/main/docs/research-lab.md) for Claude Opus
alone, at list price.</sub>

### Train on an air-gapped computer

**0 connections: teach, test and ask your AI with no network.** It fits work where data may not
leave the building, as in defence, banks and hospitals. On a computer with internet get
the model once:

```
frugl download HuggingFaceTB/SmolLM2-135M-Instruct
```

Copy `frugl` and the folder `~/.cache/frugl/hf` to the same places on the air-gapped
computer. With a C compiler there it trains faster. Then start from your own file:

```
frugl new tickets.csv --job labels -o tickets
```

It prints the commands to train, score and ask. Your security team can
[check frugl before you bring it in](docs/air-gapped.md).

### See if a model fits before you train it

**6.31 GiB for Qwen3-0.6B, before you download it.** frugl says how much memory the
training needs and what to change if you have less:

```
frugl fit Qwen/Qwen3-0.6B --task lora
```

[See what you can train on your computer](https://ambujone.github.io/frugl/what-can-you-train.html)
with 8 to 64 GB and copy the command. <sub>The plan for batch 1x1024. CI plans the
numbers of that page again.</sub>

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

Then ask your agent: "Make me a small AI that answers the questions in questions.csv."
That tiny AI answers the questions in your file. For questions in other words ask your
agent to teach a small open model. It can also learn to sort your support tickets or
pull the fields out of your receipts and your agent [tests it on rows that it never
saw](docs/guide.md#from-a-data-file-to-a-model).

The training sends your data nowhere, but the company behind your agent gets what the
agent reads.

### Train toward a score

**You have a test and no examples?** frugl can [train toward a higher
score](docs/guide.md#training-with-a-reward-grpo) with your own test or a
[ready-made one](examples/checkers) for code, JSON or SQL.

### Start from your own text

**A tiny model learns to go on with a text, such as a book.** You need no model to start
from. This prints the commands to train it and let it write:

```
frugl new book.txt --job tiny -o book
```

It can also [learn your questions and answers](docs/from-questions-to-chat.md) from a file.

### Change the model itself

**A whole GPT in 84 lines that you can read and edit.** The model and its training are in
[one file](docs/language.md#a-gpt-in-84-lines). One small model learned to
write [short stories](docs/guide.md#tinystories) in 85 minutes on a MacBook.

### Free notebooks

**Receipts: 2 of 187 right before and 131 after 25 minutes on a free GPU.** Each notebook
teaches Qwen3-0.6B one job on Colab. Open it and click **Runtime > Run all**. You need a
Google account.

| Job | Start | What comes out | Before | After |
|---|---|---|---|---|
| Support chats | [Start on Colab](https://colab.research.google.com/github/ambujone/frugl/blob/main/notebooks/support.ipynb) (24 minutes) | The agent's next step with every detail | 42 of 400 right | **274 of 400 right** |
| Receipts | [Start on Colab](https://colab.research.google.com/github/ambujone/frugl/blob/main/notebooks/receipt.ipynb) (25 minutes) | Each item with its count and price and the total | 2 of 187 right | **131 of 187 right** |
| SQL | [Start on Colab](https://colab.research.google.com/github/ambujone/frugl/blob/main/notebooks/sql.ipynb) (27 minutes) | The query that answers a question about a table | 271 of 400 right | **317 of 400 right** |
| Home assistant | [Start on Colab](https://colab.research.google.com/github/ambujone/frugl/blob/main/notebooks/assistant.ipynb) (21 minutes) | The action for a request with every detail | 17 of 400 right | **239 of 400 right** |
<!-- Add a row only after a full pass on Colab with the scores of that pass. Next: report. The 8B notebook goes last. -->

The test questions are not in the training. The scores are from our own run of
each notebook. Before means the same model with the task explained in its prompt.
The [jobs page](https://ambujone.github.io/frugl/jobs.html) has its scores with a longer
prompt too. Each notebook has a cell for your own data too.

**Big models need a lot of memory to train. frugl makes them fit.** It cut this
training step from 15.40 GiB to 8.25 GiB and then ran it on a laptop with no fan:

<a href="https://ambujone.github.io/frugl/"><img src="assets/llama-memory.png" width="830" alt="Fine-tune all 1.2 billion weights of Llama 3.2 1B on a 16 GB MacBook Air. One training step of 128 tokens plans 15.40 GiB as written and 8.25 GiB with frugl."></a>

- **Less memory than PyTorch.** The same GPT-2 training step took 26% less memory
  on a GPU and 18% less on a Mac. [See the test](docs/benchmarks.md#against-pytorch-on-a-tesla-t4).
- **Tiny models train more than twice as fast** as in PyTorch on the same GPU in 32 bit.
- **A bigger model on a free GPU.** frugl taught Qwen3-8B to talk like a pirate on
  a free 16 GB cloud GPU. [How it fits](docs/guide.md#qlora).
- **It checks before it starts.** Training can need more memory than you have.
  frugl works that out first and tells you what to change.
  [Check your model](https://ambujone.github.io/frugl/) in your browser.
- **No outside packages.** You install frugl and can train on the CPU. A C compiler
  makes it faster.

frugl is a programming language and compiler for training LLMs. You describe the
model and the compiler plans the memory and writes the code.
[The evidence](#the-evidence) has the numbers behind each line above.

[![test](https://github.com/ambujone/frugl/actions/workflows/test.yml/badge.svg)](https://github.com/ambujone/frugl/actions/workflows/test.yml)

## For LLM researchers

**Write the model, the loss and the optimizer in one file.** frugl works out the
gradients and compiles the training step.

- **Shapes while you type.** [Set up your editor](editors/README.md) and it shows the
  shape of every `let` and each error at its place.
- **Your own optimizer.** [Muon takes 13 lines](docs/language.md#optimizers-that-see-the-whole-param)
  of frugl: `frugl train examples/muon/muon.frugl`
- **Your own loss.** [Train on preference pairs with DPO](docs/guide.md#training-on-preferences-dpo).
  The loss is a few lines in your program.
- **Benchmarks.** [Score HellaSwag, ARC and MMLU](docs/guide.md#multiple-choice-benchmarks)
  the way lm-evaluation-harness does:
  `frugl score HuggingFaceTB/SmolLM2-135M --choices arc_easy.jsonl`
- **Sharpness.** [See how sharp the loss is](docs/how-it-works.md#gradients-of-gradients)
  while a GPT trains. PyTorch gives the same largest eigenvalue on two small GPTs.
- **Images.** [`conv2d`](docs/language.md#convolutions-with-conv2d) has the gradients of
  PyTorch and you can take gradients of them again. [A small CNN](examples/cnn/cnn.frugl)
  reads handwritten digits.
- **Quick reruns.** frugl keeps the [compiled step](docs/guide.md#the-tiny-example), so the
  next run of the same program starts without compiling.

More to run is in the [examples](examples/README.md).

## Try it in 5 minutes

These steps teach a model that can already chat. You can also start from nothing
and go [from a file of questions to a chat with your own tiny
AI](docs/from-questions-to-chat.md).

Install a C compiler for the fastest training: `xcode-select --install` on macOS or
`sudo apt update && sudo apt install build-essential libopenblas-dev` on
Ubuntu and Debian.

**1. Get frugl** and the examples that the next steps use:

```
brew install ambujone/tap/frugl
mkdir frugl-try && cd frugl-try
cp -R "$(brew --prefix)/share/frugl/examples" .
```

No Homebrew? See [other ways to install](docs/guide.md#install). The unpacked folder has
the examples in it, so skip the last two lines and stay in that folder.

**2. Check that training fits.** This checks Qwen3-0.6B without downloading the
model. LoRA means that frugl trains a small add-on and leaves the model itself as
it is:

```
frugl fit Qwen/Qwen3-0.6B --task lora
```

```
Qwen/Qwen3-0.6B: a rank-16 LoRA fine-tune at batch 1 x 1024 tokens fits in 12.00 GiB (3/4 of this computer's 16.00 GiB): planned 6.31 GiB, 5.69 GiB to spare
```

With `--budget 1.5GiB` frugl refuses and says that it fits in 1.40 GiB with
`--weights q8` ([the report](docs/guide.md#the-quick-start-in-detail)).

**3. Teach a model to talk like a pirate.** This downloads the small chat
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

After 48 seconds of training on a MacBook Air it talks like that. This is a recording of such
a run:

<picture>
  <source media="(max-width: 600px)" srcset="assets/frugl-pirate-phone.svg">
  <img src="assets/frugl-pirate.svg" width="830" alt="A terminal: SmolLM2-135M-Instruct answers 'Where should I go on holiday?' in a general way. frugl trains it for 100 steps on 207 pirate chats in 45 seconds. Asked the same question again it answers 'Arr, choose a port on the open sea, or a small island on the mainland.'">
</picture>

*A recording on an M4 MacBook Air with the training at 20x speed. This run trained in 45 seconds.*

With an NVIDIA GPU add `--backend cuda` to the `train` and `chat` lines. It needs
the NVIDIA driver, a C++ compiler and a download of 671 MB. On Ubuntu and Debian
run this once:

```
sudo apt install build-essential python3-venv
python3 -m venv ~/.frugl-cuda
~/.frugl-cuda/bin/python3 -m pip install nvidia-cublas-cu12
```

The guide has [the times](docs/guide.md#the-quick-start-in-detail).

**4. Run it in Ollama.** This writes your model as one GGUF file for
[Ollama](https://ollama.com/download) and prints the command that loads it, which
is the second line here:

```
frugl export smol/pirate.frugl --load pirate.ck --merge-lora --ollama -o pirate.gguf
ollama create pirate -f pirate.Modelfile
ollama run pirate "Where should I go on holiday?"
```

Ollama then writes the chat format that the model learned. The file is about a
third of the size of f16 and keeps what the model learned. The guide says
[which models export this way](docs/guide.md#use-your-model-in-ollama) and how
the scores compare.

**5. Use your own data.** Put your chats in a file such as `chats.jsonl` with one on
each line:

```
{"messages": [{"role": "user", "content": "How do I reset my password?"}, {"role": "assistant", "content": "Open Settings, then Account, and choose Reset password."}]}
```

This gets the model, keeps some chats back for the score and prints the commands to
train, score and ask:

```
frugl new chats.jsonl --job answers -o my-model
```

A few hundred chats teach a style, such as the voice of a character. Do you want it to
know facts, such as those in a handbook? [Turn the text into
questions](docs/guide.md#teach-a-model-facts-from-your-own-text) and train for more steps.

The guide has [longer chats and timings](docs/guide.md#the-quick-start-in-detail)
and [tool calls](docs/guide.md#fine-tuning-on-conversations).

## The evidence

The holiday question is not in the 207 chats that the model learned from. The
model is SmolLM2-135M-Instruct on an M4 MacBook Air. Compiling took another 14
seconds the first time.

- **Llama 3.2 1B on a 16 GB MacBook Air.** All 1.2 billion weights trained for
  50 steps of 128 tokens and the process peaked at 9.0 GB. In 32 bits a step
  would need 15.40 GiB. frugl planned it in 8.25 GiB mostly by storing some
  values in 8 bits ([the run](docs/guide.md#llama-32-1b-from-hugging-face)).
- **Qwen3-8B on a free 16 GB Kaggle GPU.** A 30-step LoRA fine-tune with the
  model's weights in 4 bits peaked at 13,363 MiB ([the run](docs/guide.md#qlora)).
- **Less memory than PyTorch tuned by hand.** GPT-2 124M trained in 3.13 GiB at
  batch 16x256 on the CPU of an M4 Mac. You write `--budget 3.1GiB` and frugl does
  the rest. The lowest we got PyTorch to with hand tuning was 3.82 GiB
  ([how it was measured](docs/memory-planning.md#measured-against-pytorch)).

  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/pytorch-memory-dark.svg">
    <img src="assets/pytorch-memory-light.svg" width="830" alt="Peak memory to train GPT-2 124M: frugl 3.13 GiB, PyTorch tuned by hand 3.82 GiB.">
  </picture>

- **Less GPU memory than PyTorch too.** GPT-2 124M at batch 4x64 peaked at 1,904 MiB
  on a Tesla T4 and at 2,564 MiB in PyTorch 2.16. A tiny GPT took 0.5 ms a step and
  1.2 ms in PyTorch at its fastest setting. All of it in 32 bits with the same losses
  ([the test](docs/benchmarks.md#against-pytorch-on-a-tesla-t4)).
- **Your loss turns NaN and you get the line.** `frugl train examples/nan/nan.frugl`
  breaks at step 25 and prints line 19 of the program, the text behind it and the
  fix `log(max(p, 1e-12))`. It found the right line in all 8 broken programs we
  tried ([what it finds](docs/guide.md#when-the-loss-turns-nan)).
- **No outside packages.** All 14 packages in
  [Cargo.lock](https://github.com/ambujone/frugl/blob/main/Cargo.lock) are
  frugl's own. It compiles each step with your C compiler or runs it on its own
  kernels.

Here frugl refuses a training step that needs too much memory and names the
line that makes it fit:

<picture>
  <source media="(max-width: 600px)" srcset="assets/frugl-demo-phone.svg">
  <img src="assets/frugl-demo.svg" width="830" alt="A terminal: frugl new writes SmolLM2-135M-Instruct as a program and a small edit adds a trainable gain to each MLP neuron. frugl plan refuses the training step at 380 MiB, 9 MiB over, and names the allow line that makes it fit. With that line it plans 372 MiB instead of 891 MiB. After a short fine-tune on 207 pirate chats, the model answers 'How do I save money?' with 'Save a few pounds a week, matey, and you'll be rich in no time.'">
</picture>

*A recording with training and compiling sped up. The question was picked from 10. Only a small part added to the model is trained. 372 MiB is the plan for a training step and the whole process peaked at 427 MB ([what it shows](docs/guide.md#the-recording-in-the-readme)).*

A training run is one file that frugl writes for you and you can change. frugl
runs on Macs with Apple silicon and on Linux x86_64 with or without an NVIDIA
GPU. It also runs on Linux arm64, where we have not tried an NVIDIA GPU yet. On
Windows x86_64 it runs [on the CPU](docs/guide.md#windows). It is pre-alpha with
one author.

## Built with frugl

These are all our own so far:

- [promptjit](https://github.com/ambujone/promptjit): an add-on that cuts the AI
  bill. It moves the calls that repeat from a big AI to a tiny one that frugl trains
  and you own. In a live run on 187 receipts the bill fell by 55% with 167 right
  against 169 ([see it](https://ambujone.github.io/promptjit/))
- [Build your own AI in your browser](https://ambujone.github.io/frugl/teach.html):
  press three buttons and it learns to talk, then teach it your dog and keep it
- [Erase an AI's brain](https://ambujone.github.io/frugl/memory.html): rub away the
  numbers of a tiny language model until it forgets that Earth is round, then make it
  believe a lie and rip that out
- [Five jobs for a small model](https://ambujone.github.io/frugl/jobs.html):
  every test answer before and after training
- [A support desk's rules](examples/support): a small model that writes the next
  step for a support agent

Made something with frugl? [Show it here](https://github.com/ambujone/frugl/issues/new?template=show_what_you_built.yml)
and I will add it to this list.

## Limits

- frugl trains small text models such as SmolLM2, SmolLM3, Qwen3, Llama 3.2, Gemma 3,
  Gemma 4, Qwen 4, LFM3, Dory 2.0, Granite 3.3 and 4.2, OLMo 2 and GPT-2.
  The guide lists the [models checked so far](docs/guide.md#models-checked-against-transformers).
- A model as small as the pirate gets many facts wrong.
- The big runs were short. The largest full one is Qwen2.5-3B for 5 steps and the
  largest with an add-on is Qwen3-30B-A3B for 30 steps.
- In a mixture-of-experts model train an add-on on the attention. Training the
  experts themselves takes [far more memory](docs/guide.md#training-the-experts).
- The memory check covers a training step. Your data and the program itself come
  on top.
- If you allow it, frugl stores some numbers less exactly to save memory. That
  changes results a little.
- [All limits](docs/guide.md#limits) has the full list.

## Docs

- [Guide](docs/guide.md): every command, the data formats and the examples
- [Benchmarks](docs/benchmarks.md): the speed and memory tests with the method
  for each
- [Memory planning](docs/memory-planning.md): how frugl makes a step fit and
  how that compares with PyTorch and JAX
- [Language](docs/language.md): how to write a model and its training run
- [How it works](docs/how-it-works.md): one line followed from source to C
- [What frugl checks, tests and trusts](docs/trust.md): how far you can rely on it
- [Claude Code on your own model](docs/claude-code.md): or any app with Anthropic's SDK
- [Check frugl before you bring it in](docs/air-gapped.md): where it comes from,
  what is inside and what it connects to
- [Sealed runs](docs/sealed.md): let a program improve your model overnight
  while frugl refuses a run that breaks your rules
- [How it is checked](docs/architecture.md#how-it-is-checked),
  [what is next](docs/architecture.md#what-is-next) and the
  [examples](examples/README.md)

Bug reports, examples and fixes are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md).

## For teams

**Get a small model for one of your team's tasks on hardware you own.** Your
data stays on your machines. Your own checker scores the answers, such as a
test suite. You get the scores before and after training and a model that runs on
your own machine.

Early pilots are free and there are 3 slots in January. I help set up your
checker and guide the training run. In return I ask for a feedback call and a
short case study that you approve before anything is published.

There are ready-made checkers for [code, JSON and SQL](examples/checkers) and for
[memory-safety bugs in C](examples/memsafe). To ask for a pilot, open a
[free pilot request](https://github.com/ambujone/frugl/issues/new?template=pilot_request.yml).
Issues are public, so message me on
[LinkedIn](https://www.linkedin.com/in/ambujaa/) to talk privately.

## Talk to a trained model now

This downloads a pirate that frugl trained and starts a chat:

```
frugl chat ambuj1/SmolLM2-135M-Instruct-pirate-frugl
```

Then [teach one to talk like you](#try-it-in-5-minutes). If you make something
with frugl, show it to me on [LinkedIn](https://www.linkedin.com/in/ambujaa/).
A star helps other people find frugl.

<a href="https://www.producthunt.com/posts/frugl-3?utm_source=badge-featured&amp;utm_medium=badge"><picture><source media="(prefers-color-scheme: dark)" srcset="https://api.producthunt.com/widgets/embed-image/v1/featured.svg?post_id=1354313&amp;theme=dark"><img src="https://api.producthunt.com/widgets/embed-image/v1/featured.svg?post_id=1354313&amp;theme=light" alt="frugl on Product Hunt" width="250" height="54"></picture></a>

---

Made by Ambuj A. Report bugs in an
[issue](https://github.com/ambujone/frugl/issues). Licensed under the
[MIT license](LICENSE). Notices of code and data from others are in
[NOTICE.md](NOTICE.md).
