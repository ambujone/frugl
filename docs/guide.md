# Using frugl

**From your own examples to an AI that you own, on your computer.** Pick your job:

| You want to | Go to |
|---|---|
| install frugl | [Install](#install) |
| fine-tune an LLM on your chats | [Fine-tune an LLM on your chats](fine-tune-on-your-chats.md) |
| see what your model will learn from a chat | [See what it learns](see-what-it-learns.md) |
| train on a spreadsheet, CSV or sorted texts | [Train an LLM on your spreadsheet](train-on-your-spreadsheet.md) |
| know if a model fits, or make it fit | [Will it fit on your GPU?](will-it-fit.md) |
| run or fine-tune a model of this month | [The newest LLMs](newest-models.md) |
| ask about long texts | [Long texts](#long-texts) |
| call your model from your app | [Use your own LLM in your app](use-your-llm-in-your-app.md) |
| run your model on a microcontroller | [Fit your own AI in 324 bytes of RAM](your-ai-on-a-chip.md) |
| use your model in Ollama | [Run your fine-tuned model in Ollama](run-your-model-in-ollama.md) |
| train on two GPUs | [Train an LLM on two GPUs](train-on-two-gpus.md) |
| train on two computers | [Train one LLM on two computers](train-on-two-computers.md) |
| train a model that came out today | [Add a model in an evening](add-a-model.md) |
| write your own loss | [Write your own loss function](write-your-own-loss.md) |
| teach a model the facts in a handbook | [Teach a model facts](#teach-a-model-facts-from-your-own-text) |
| know if your model learned something | [Did it learn?](#did-it-learn) |
| find out why the loss is NaN | [When the loss turns NaN](#when-the-loss-turns-nan) |
| use your OpenAI fine-tuning file | [You have an OpenAI fine-tuning file](#you-have-an-openai-fine-tuning-file) |
| train without internet | [Without internet](#without-internet) |
| use an NVIDIA card on Linux | [CUDA](#cuda) |
| use an NVIDIA card on Windows | [Windows with WSL 2](#windows-with-wsl-2) |
| train toward a score with a reward | [Training with a reward](#training-with-a-reward-grpo) |
| run Claude Code, Codex or another coding agent on your own model | [Your coding agent on your own computer](coding-agents.md) |
| use Anthropic's SDK with your own model | [Claude Code on your own model](claude-code.md) |

The rest of this page is the reference: every command, the example programs, the data formats and the
checkpoints. The [language reference](language.md) covers the syntax and the builtins. [How frugl
compiles a model](compiler.md) explains what happens between a program and its kernels. Run the
commands from the folder that holds `examples`: the one you copied them to with Homebrew, the release
you unpacked or the root of the repository.

## Install

frugl trains, answers and opens its page on the CPU with nothing else
installed. It uses the matrix library of macOS or, if it is there, OpenBLAS on
Linux. With a C compiler frugl compiles each step for your computer, which trains
faster:
`xcode-select --install` on macOS or
`sudo apt update && sudo apt install build-essential libopenblas-dev` on
Ubuntu and Debian. The GPUs need the compiler.

With Homebrew on an Apple silicon Mac or on Linux x86_64 or arm64:

```
brew install ambujone/tap/frugl
cp -R "$(brew --prefix)/share/frugl/examples" .
```

The last line copies the examples to the folder you are in.

Without Homebrew on macOS with Apple silicon:

```
curl -fLO https://github.com/ambujone/frugl/releases/latest/download/frugl-macos-arm64.tar.gz
curl -fLO https://github.com/ambujone/frugl/releases/latest/download/SHA256SUMS
shasum -a 256 -c --ignore-missing SHA256SUMS
tar -xzf frugl-macos-arm64.tar.gz && cd frugl-macos-arm64
export PATH="$PWD:$PATH"
```

If you download it in your browser instead, macOS says it cannot verify frugl
because Apple has not checked (notarized) it yet. Run
`xattr -d com.apple.quarantine frugl` in the unpacked folder and try again.

Or on Linux x86_64 with glibc 2.34 or newer (Ubuntu 22.04, Debian 12 or later):

```
curl -fLO https://github.com/ambujone/frugl/releases/latest/download/frugl-linux-x86_64.tar.gz
curl -fLO https://github.com/ambujone/frugl/releases/latest/download/SHA256SUMS
sha256sum -c --ignore-missing SHA256SUMS
tar -xzf frugl-linux-x86_64.tar.gz && cd frugl-linux-x86_64
export PATH="$PWD:$PATH"
```

On Linux arm64, such as AWS Graviton, NVIDIA DGX Spark or a Jetson with Ubuntu
22.04, write `frugl-linux-arm64` in place of `frugl-linux-x86_64` in these lines.
`uname -m` prints `aarch64` there. Every test of frugl runs on a 64-bit ARM server
without an NVIDIA card. The CUDA steps compile with `nvcc` for arm64 but we have
not run them on an NVIDIA card in an ARM computer yet.

### Windows

frugl runs on 64-bit Windows with an Intel or AMD processor. It uses the CPU
only. Training on an NVIDIA card needs [WSL 2](#windows-with-wsl-2).

A C compiler makes training faster. To install it open PowerShell and run:

```
winget install MartinStorsjo.LLVM-MinGW.UCRT
```

It takes about 720 MB on the disk. Then close PowerShell and open it again so
that Windows finds the compiler. Download frugl and start its page:

```
curl.exe -fLO https://github.com/ambujone/frugl/releases/latest/download/frugl-windows-x86_64.zip
tar -xf frugl-windows-x86_64.zip
cd frugl-windows-x86_64
$env:Path = "$PWD;$env:Path"
frugl app
```

The `$env:Path` line lasts until you close the window. To check the download,
compare the output of `Get-FileHash frugl-windows-x86_64.zip` with the line in
[SHA256SUMS](https://github.com/ambujone/frugl/releases/latest/download/SHA256SUMS).

To build frugl [from source](#from-source) on Windows, Rust also needs
Microsoft's C++ Build Tools. Its installer offers them.

The frugl commands in this guide are the same on Windows. They are written for
the shells of macOS and Linux, so the easiest way is to run them in Git Bash,
which comes with [Git for Windows](https://gitforwindows.org). In PowerShell
write a command that has `\` at the end of a line as one line. Python is often
called `python` on Windows and not `python3`, also in the `reward` line of a
program.

We tested this on Windows Server 2025 (build 26100). The tiny example trained,
saved, loaded and sampled. A LoRA fine-tune of SmolLM2-135M-Instruct ran 3 steps
and answered in `frugl chat`. `frugl serve` answered two requests. `frugl app`
trained the same model for 3 steps from the zip and kept what it had learned when
we stopped it. The losses of these runs were the same as on Linux in every digit
that frugl prints.

### Windows with WSL 2

WSL 2 is the Linux that Microsoft makes for Windows. The Linux download of frugl
runs in it. WSL 2 needs Windows 11 or Windows 10 version 2004 or newer. Open
PowerShell as administrator and run:

```
wsl --install -d Ubuntu-24.04
```

Restart the computer if it asks for that. Then open Ubuntu from the Start menu
and run these lines in its window. They are the [Linux steps](#install) for an
Intel or AMD processor. Keep your files in the Linux home folder.

```
sudo apt update && sudo apt install build-essential libopenblas-dev
curl -fLO https://github.com/ambujone/frugl/releases/latest/download/frugl-linux-x86_64.tar.gz
curl -fLO https://github.com/ambujone/frugl/releases/latest/download/SHA256SUMS
sha256sum -c --ignore-missing SHA256SUMS
tar -xzf frugl-linux-x86_64.tar.gz && cd frugl-linux-x86_64
export PATH="$PWD:$PATH"
```

WSL gives Linux half of the computer's memory, so `frugl fit` plans for that
half. To change it, see `memory` in
[Microsoft's page on .wslconfig](https://learn.microsoft.com/en-us/windows/wsl/wsl-config).

We tested these Linux steps with frugl 0.5.7 on Windows Server 2025 (build
26100) in Ubuntu 24.04. The tiny example trained, saved and sampled. A LoRA
fine-tune of SmolLM2-135M-Instruct ran 3 steps and answered in `frugl chat`.
`frugl serve` answered two requests.

With an NVIDIA card these lines in the Ubuntu window come next. Then add
`--backend cuda` to `frugl train`, `frugl chat` and `frugl serve`:

```
sudo apt install build-essential python3-venv
python3 -m venv ~/.frugl-cuda
~/.frugl-cuda/bin/python3 -m pip install nvidia-cublas-cu12
```

NVIDIA says that CUDA works in WSL 2 with GeForce and RTX cards. Install the
NVIDIA driver in Windows only, as
[its guide](https://docs.nvidia.com/cuda/wsl-user-guide/index.html) shows, and
the [CUDA](#cuda) compiler in Ubuntu. We
have not tested frugl on an NVIDIA card in WSL yet.

### From source

Install Rust 1.88 or newer from
[rustup.rs](https://rustup.rs) and run:

```
git clone https://github.com/ambujone/frugl && cd frugl
cargo install --path crates/frugl-cli
```

To try a change without installing it, run `cargo build --release` and
`export PATH="$PWD/target/release:$PATH"`. `cargo test --release` runs the
tests. To install only the `frugl` binary, without the examples, run
`cargo install --git https://github.com/ambujone/frugl frugl-cli`.

Older versions are on the
[releases page](https://github.com/ambujone/frugl/releases).

### Without internet

[Train and use your own AI on a computer without internet](air-gapped.md) has every step to
paste. These are the details.

- **The model.** `frugl download MODEL` prints the folder of the model. Copy all its
  files to `~/.cache/frugl/hf/MODEL` on the other computer. Then every command finds
  the model by its id and `frugl app` can train it. If you use Hugging Face's Python
  library the folder can be in its cache, where the files are links, so copy with
  `cp -RL`. A copy at any other place works too if you give its path instead of the id,
  as in `frugl new tickets.csv --job labels --model ./model -o tickets`.
- **The C compiler.** On Ubuntu the packages are `build-essential` and
  `libopenblas-dev`. Get them and all that they need on a computer with the same Ubuntu
  version and the same kind of processor:

  ```
  mkdir -p debs/partial
  sudo apt-get install --download-only -o Dir::State::status=/dev/null -o Dir::Cache::archives="$PWD/debs" build-essential libopenblas-dev
  ```

  Copy the folder `debs` and run `sudo dpkg -iGE debs/*.deb` on the other computer. It
  keeps the packages that are there in the same or a newer version. If it ends with
  errors run it once more, as some packages need others first.

If frugl does not find a model by its id, the error names what is missing and the
folder to copy it to. [Check frugl before you bring it in](air-gapped.md#does-it-call-home)
says when frugl goes online and how to turn that off.

## The quick start in detail

The [README](../README.md#try-it-in-5-minutes) teaches SmolLM2-135M-Instruct
to talk like a pirate and runs it in Ollama. This section has what it leaves
out.

**The fit check.** `frugl fit` reads just the model's config.json and
downloads no weights. LoRA trains a small add-on while the model's own
weights stay frozen. With a budget of 1.5 GiB the whole report is:

```
error: Qwen/Qwen3-0.6B: a rank-16 LoRA fine-tune at batch 1 x 1024 tokens does not fit in 1.50 GiB: the smallest plan is 1.54 GiB, over by 37.70 MiB
  with `allow store bf16 for activations` it fits: 1.48 GiB, recomputing cheap ops in layer 27 and outside the layers, every op in layers 0-26
  with `allow store int8 for optimizer` it fits: 1.49 GiB, recomputing cheap ops in layer 27 and outside the layers, every op in layers 0-26
  with --weights q8 it fits: 1.40 GiB
```

`--weights q8` stores the frozen weights in 8 bits. An `allow` line goes in
the train block of the program that `frugl new` writes.

**The fine-tune.** `frugl new` writes the model as a program with LoRA and
`--chat` makes it learn from the replies in the 207 pirate chats that come
with frugl. The question about the holiday is not in the chats it learned
from. Before training the model said "Where to go on holiday can vary
greatly depending on your preferences, budget, and interests."

On an M4 MacBook Air the 100 steps took 48 seconds plus 14 seconds of
compiling the first time. On a free 4-CPU Kaggle machine without a GPU they
took 9 to 14 minutes plus 1.5 to 2.5 minutes of compiling. With an NVIDIA GPU
add `--backend cuda` to the `train` and `chat` lines. [CUDA](#cuda) shows what
to install for it. If the download stops, run the command again and it picks up
where it stopped.

**Your own data.** frugl uses the chats in `val.jsonl` to check the model on
chats it does not learn from. Each conversation is cut at 128 tokens. For
longer ones add `--context 512` to the `frugl new` line.
[Fine-tuning on conversations](#fine-tuning-on-conversations) covers system
messages and tool calls.

**Chat.** Leave out `echo` to keep talking and press Ctrl-D when you are done:

```
frugl chat smol/pirate.frugl --load pirate.ck --tokenizer smol/tokenizer.json
```

`frugl serve` with the same options lets apps made for OpenAI's chat API use
the model on your computer.
A model as small as SmolLM2-135M gets many facts wrong. To try the pirate
model without training it, run
`frugl chat ambuj1/SmolLM2-135M-Instruct-pirate-frugl`
([on Hugging Face](https://huggingface.co/ambuj1/SmolLM2-135M-Instruct-pirate-frugl)).

## From a data file to a model

[Train an LLM on your spreadsheet](train-on-your-spreadsheet.md) has the commands and the rules for your
file. `frugl new` takes a CSV or JSONL file and writes a folder that is ready to train:

```
frugl new tickets.csv --job labels -o tickets
```

**With a coding agent.** `frugl skill` prints a page that takes Claude Code, Codex,
Cursor or another agent through these steps up to the score. Agents often do not
look for it, so put this line in the `AGENTS.md` or `CLAUDE.md` of your project:

```
To make a small AI model that sorts texts, pulls out fields or answers questions use frugl. Run `frugl skill` first and follow it.
```

## You have an OpenAI fine-tuning file

OpenAI ended self-serve fine-tuning on 15 December 2026 and its fine-tuned GPT-4o
and GPT-4.1 models stop on 14 January 2027
([OpenAI's list of deprecations](https://developers.openai.com/api/docs/deprecations.md)).
The JSONL file that you trained with also trains a small model of your own. It runs
on your computer and your app can call it as it calls OpenAI:

```
frugl new training.jsonl --job answers -o my-model
frugl train my-model --detach
frugl status my-model --wait 60
frugl score my-model
frugl serve my-model
```

Run `frugl status` again as long as it says `running`. If each reply is one label of
a short list take `--job labels` in the first command. Then `frugl new` also counts
your labels. The last command answers at `http://127.0.0.1:8080/v1` until you stop
it. Give your app that base URL and send the same system message as in your file.
[Serving](#serving) shows it with the OpenAI SDK.

**Score it before you switch.** A small model does one narrow job and may do it
worse than the model you had. `frugl new` keeps rows back that the model never
learns and `frugl score` counts its right answers on them.
[Did it learn?](#did-it-learn) explains the count.

**What works.** Conversations with the roles `system`, `user` and `assistant` whose
`content` is a text. A reply with `"weight": 0` is only context: the model reads it
but does not learn it and it is never scored. A reply with `"weight": 1` or no
weight is learned. `parallel_tool_calls` changes nothing.

**What does not work.** The error names the line and the field. Add `--skip-bad` to
leave those lines out.

| In your file | What to do |
|---|---|
| `name` in a message | remove it |
| the role `developer` | write `system` |
| `content` as a list of text parts | write the text as one string |
| images | [train on them](#train-on-your-scanned-pages) with a Qwen 3.5 model |
| `tools`, `tool_calls` or the role `tool` | add `--model Qwen/Qwen3-0.6B` to learn [the calls](fine-tune-on-your-chats.md#chats-with-tools). `frugl score` cannot compare such replies, so leave the conversation out if you want a score |
| `preferred_output` (a preference file) | run the `jq` command in the error, which keeps the preferred replies, or [train on the pairs with DPO](#training-on-preferences-dpo) |

If an OpenAI model wrote replies in your file check
[OpenAI's terms](https://openai.com/policies/) first. They say what you may use its
output for.

## Training in the browser

```
frugl app
```

This opens a page at `http://127.0.0.1:8090` that trains a small chat model on
your own examples. Everything runs on your computer. The page works while the
command runs and Ctrl-C stops both.

1. **Pick a model.** Each one says whether a LoRA fine-tune fits in memory. The
   answer comes from the planner of `frugl fit`. If the weights do not fit in 16
   bits it tries 8 and then 4. Qwen3.5-0.8B stops at 8.
   You can also type a name or paste the link of a model on Hugging Face. Before
   its weights download the page says if it can train here. If not it says why:
   too large, a kind that frugl does not train, a license to accept, GGUF files
   or no chat format. A model you find this way should work but was not tested
   with the page.
2. **Give it examples.** Drop in your spreadsheet and click the column you want
   filled in, such as the category of each expense. It is an Excel file (.xlsx), a CSV
   or a TSV with as many columns as you like. The page shows the first rows and says
   what the model reads and what it fills in. Press Read on other columns to change
   what it reads. With several of them it reads each with its name. Titles above the
   names and empty rows are skipped. Rows that differ only in the other columns
   count once and the page says which. A JSONL file as in
   [Fine-tuning on conversations](#fine-tuning-on-conversations) works too.
   One example in eight is kept aside as a test, at most 50.
3. **Train.** The page shows the loss and the time left. You can close it and come
   back. Stop asks whether to keep what the model learned until then.
4. **See what changed.** The model answers questions that were kept aside as it
   was before the training and as it is now. If the answers of your examples are
   a few short ones that come again and again, such as the kinds of a request,
   it gets all the questions and the page counts the right answers. A model with
   a recurrent state such as Qwen 3.5 gets the first 16 because it answers one
   after another. Right means the same text. Capitals and a period at the end do
   not count. Fewer than 10 questions give no score. For other answers the page
   shows the first 5 questions and the error before and after.
5. **Use it.** Type a new row and the model fills in its column, or talk to a model
   that learned from chats. The page starts `frugl serve` with
   the first message and stops it when you train again or end `frugl app`.
   Then save the model under a name you pick. The page shows its folder and the
   line for a terminal that talks to it.

Two examples come with the page. One has requests to a home assistant to sort by
kind and the other has chats with a pirate.

**See which answers need a person to check.** Give `frugl app` a finished table and those rows are
at the top:

```
frugl app SORTED.csv
```

It takes the table of [`frugl score --sort`](#how-many-texts-can-it-answer-alone) and each other CSV
or Excel file with a column `goes to` that says `a person` in the rows to check and `nobody` in the others. A
column `why` can give the reason. The page stays on your computer.

Each run has its own folder in `~/frugl-runs` with the examples, the model it
started from, what it learned (`learned.safetensors`) and all that the commands
printed. `job.frugl` is the program that trained and `model.frugl` is the one for
`frugl chat` and `frugl serve`. The learned file works only with the model next to
it, so keep the folder together. `--dir` picks another folder.

The folder of a run goes on in the terminal. The first line writes [one page to show your
boss](#did-it-learn) and the others make the next version from the same spreadsheet with new or
corrected rows and say which mistakes it fixed, if the model reads one column:

```
frugl score ~/frugl-runs/run-1 --page report.html
frugl new mail.xlsx --job labels --last ~/frugl-runs/run-1 -o mail2
frugl train mail2
frugl score mail2 --last ~/frugl-runs/run-1
```

If you picked another model than the first one on the page, add `--model` with its id to the second
line. If your columns have other names frugl prints that line with them.

A model that you save goes to `~/frugl-runs/models/NAME`. This is what
`frugl export --merge-lora --weights bf16` writes, so the folder has the whole
model and works without the run. A name that is taken is refused and nothing is
written over. If your examples share a system message it is in `system.txt` and
the line for the terminal passes it on. On Windows the lines are for PowerShell.

**Use it in Ollama** writes a GGUF file and its Modelfile to
`~/frugl-runs/models/NAME-ollama`, as
[`frugl export --gguf --modelfile`](#use-your-model-in-ollama) does. If Ollama runs
on this computer it also gets the model under that name. Ollama keeps a copy of its
own. If Ollama is missing or not running the page says so and shows the lines to run
later. frugl does not install Ollama and sends the model nowhere. This works for Llama,
Qwen2.5, Qwen3, Qwen3 MoE, Qwen 3.5 and Gemma 3 text models. For the others the page says
before you train that they cannot go to Ollama.

A run reads twice as many examples as it learns from, picked at random, in at
least 60 and at most 1,500 steps of 4. `--steps` sets another number.

A search sends only the words you type to Hugging Face. To use a model with a
license accept it on the page of the model and start the app with
`HF_TOKEN=YOUR_TOKEN frugl app`. In PowerShell that is
`$env:HF_TOKEN = "YOUR_TOKEN"; frugl app`. The page never shows the token.
`HF_ENDPOINT` picks another address for Hugging Face.

The page trains on the CPU. Only programs on this computer
can reach it and it refuses requests from other websites.

## A model that learns in your web page

`frugl build --target web` makes a model that goes on learning from its user
inside the browser. Nothing leaves the computer. Try the example first:

```
frugl build examples/web/words.frugl --target web -o examples/web
python3 -m http.server -d examples/web
```

Open `http://localhost:8000` and type a few sentences. The model in the page
learns from them and suggests the next word. Save keeps it in the browser's
storage and Load brings it back. The page is
[index.html](../examples/web/index.html) and
[page.js](../examples/web/page.js), less than 100 lines in all.

The command needs a compiler that makes WebAssembly: zig, or clang 18 or newer
with `wasm-ld`. Get one with `brew install zig` on macOS,
`sudo apt install clang lld` on Linux or `winget install zig.zig` on Windows.

It writes two files that belong next to each other:

```
examples/web/words.wasm: 172202 bytes
examples/web/words.js: 7092 bytes
```

`words.js` is an ES module. This is all there is to it:

```js
import { create } from "./words.js";

const rows = [[1, 2, 3, 4, 5, 6, 7, 8, 9], [9, 3, 5]];
const model = await create();
console.log(model.train(rows), model.train(rows, 50));
const scores = model.predict([1, 2, 3]);
console.log(scores.indexOf(Math.max(...scores)));

const later = await create();
later.load(model.save());
console.log(later.train(rows, 50) === model.train(rows, 50));
```

Saved as `examples/web/learn.mjs`, `node examples/web/learn.mjs` prints:

```
6.931471347808838 0.07876191288232803
4
true
```

- `create(seed)` loads the model. The same seed gives the same numbers. The
  default is 0.
- `train(rows, steps)` runs that many steps, or 1, and gives the loss of the
  last one. A row is an array of `T + 1` tokens and a token is a whole number
  below `model.vocab`. What a token stands for is up to your page. If the loss
  of the program reads `batch.mask`, as that of the example does, a row can be
  shorter and then has at least 2 tokens. Each step reads the next `B` rows and
  after the last row comes the first again.
- `predict(tokens)` gives a score for each token that can come next, from the
  last `T` tokens. `T` is `model.context`. The highest score is the most likely
  token. A softmax turns the scores into probabilities.
- `save()` gives a `Uint8Array` with the params that learn, the state of the
  optimizer, the seed and the number of steps. Keep it in IndexedDB or in a file.
- `load(bytes)` goes on from there as if the model had never stopped, bit for bit
  on the same computer and browser. It refuses a file of another program and
  one that is cut. A change of the model, of `B` or of `T` makes another program.
  A new learning rate or a comment does not. A newer frugl may lower your program
  to another graph, so check that it loads an old file before you update a page.

`train` and `predict` run until they are done. For a model that takes long, call
them in a Web Worker so that the page does not freeze. `words.js` works there as
it is. It loads `words.wasm` from its own folder and asks no other server for
anything.

A page with a Content Security Policy needs `'wasm-unsafe-eval'` in its
`script-src`. A browser extension with Manifest V3 needs this line in its
manifest:

```json
"content_security_policy": {"extension_pages": "script-src 'self' 'wasm-unsafe-eval'; object-src 'self'"}
```

The example ran in Chromium as a page with such a policy, in a Web Worker and in
a page and the service worker of an extension. Other browsers were not tried.

**Start from a trained model.** With `model NAME from "file";` the page
fine-tunes a model that you trained before. `freeze` keeps some params as they
are, so only the others learn in the browser. Train a model first:

```
frugl train examples/tiny/tiny.frugl --save examples/tiny/tiny.ck
```

Copy `tiny.frugl` to `examples/tiny/tune.frugl` and change its `model` line to
these two:

```rust
  model     GPT2 from "tiny.ck";
  freeze    wte, wpe, ln*, qkv_*;
```

Then build it:

```
frugl build examples/tiny/tune.frugl --target web -o build/tune
```

The params of the file go into the `.wasm`, so the page needs nothing else. It
has 260,481 bytes here. The frozen params are stored in bf16 or as
`store q8 for frozen;` says. `save()` leaves them out, since the `.wasm` has them,
so with [LoRA](#lora) a saved model is small. `load` refuses a file that was saved
over other frozen values. A param that the file does not have starts from its
initializer, as in `frugl train`, and the command names it. `create(seed)` draws
it. The file can be a frugl checkpoint, a safetensors file or an llm.c model.

The page has to use the tokens that the model was trained with. For a model
trained on `.txt` files, token 0 is the first character of the sorted set of
characters in all the files of its `data` clause.

**What it cannot do yet.** `accumulate`, `lines` data, `reward` and pictures get
an error.

**How close it is to the native step.** One build in the file adds in the same
order as the C step of `frugl build` with the portable GEMM and has the same
`tanh`, which is frugl's own. After 5 steps of `examples/tiny` its losses were
within 3.4e-9 of the native ones on Linux on x86-64 and no param or optimizer
state was more than 4.5e-6 apart. A small model that starts from a file and has
frozen params was closer: 617 of its 1980 numbers differed, by at most 3e-8.
What differs comes from functions such as `exp` and `log`, where each system has
its own. The browser's `exp` computes in floats, so that SIMD does four at a
time. It is within 0.66 units in the last place of the exact result, which the
test `exp_of_the_browser_is_close` checks against the C library. The tests
`the_browser_and_the_native_step_agree` and
`the_browser_and_the_native_step_agree_on_a_fine_tune` in
`crates/frugl-cli/tests/web.rs` print these numbers. The other build in the file
uses relaxed SIMD and `create` picks it where the browser runs it. It may round
a multiply and an add once instead of twice, so its last bits depend on the
processor.

`node scripts/web-speed.mjs build/tune/tune.js` prints how long the first step
and each later step take in Node. With `--chromium` it runs them in headless
Chromium.

The sizes of the `.wasm` for some programs, with both builds in it:

| Program | Params | Bytes |
| --- | --- | --- |
| `docs/teach/count.frugl` | 20,512 | 60,778 |
| `examples/web/words.frugl` | 78,176 | 171,634 |
| `examples/names/names.frugl` | 108,864 | 156,410 |
| `examples/tiny/tiny.frugl` | 27,008 | 163,601 |

They are from clang 18. The size follows the number of layers and params tables,
not how large they are. A server that compresses files sends about a third.

## A web page that trains on the graphics chip

A GPT with 3.2 million params trains on the graphics chip of whoever opens your
page, from a file of 322 KB and with nothing to install. The page needs a browser
with WebGPU. Build a model for it from the program you have:

```
frugl build examples/shakespeare/shakespeare.frugl --target webgpu -o build/web
node scripts/webgpu-page.mjs build/web/shakespeare.js > speed.html
```

Open `speed.html`. It trains the model on the processor and on the graphics chip,
side by side, and shows the steps per second of both.

`--target webgpu` writes the two files of
[`--target web`](#a-model-that-learns-in-your-web-page) and all of that section
holds for them. The model has one more function:

```js
import { create } from "./shakespeare.js";

const model = await create();
const loss = await model.trainOnGpu(rows, 100);
```

- `trainOnGpu(rows, steps)` does what `train` does and gives a promise of the last
  loss. The page stays usable while it runs. Ask for many steps in one call,
  since the model moves to the graphics chip and back once per call.
- Then `predict`, `save` and `load` work as always, and `train` goes on from there on
  the processor. A model saved by either loads in the other.
- Until the promise is done, `predict` gives the scores from before the call, and
  `train`, `save`, `load` and a second `trainOnGpu` fail with an error that says so.
- If the browser has no WebGPU, or its memory is too small, the promise fails and
  the model is as it was. So a page for everybody turns its button off, trains on
  the graphics chip or else on the processor and turns it on again. If the loss
  breaks, the error is called `LossError` and the processor would break it too:

```js
button.onclick = async () => {
  button.disabled = true;
  try {
    const loss = await model.trainOnGpu(rows, 100).catch((error) => {
      if (error.name === "LossError") throw error;
      return model.train(rows, 100);
    });
    button.textContent = `Train more, the loss is ${loss.toFixed(3)}`;
  } finally {
    button.disabled = false;
  }
};
```

The losses of both are close. Over 50 steps of `examples/shakespeare` they were within
1.1e-6 of those of the C step with the portable GEMM, relative to them, in
Chromium with the software driver SwiftShader. Two runs gave the same bits. The
kernels use no extension of WebGPU. If a program needs something that they
lack, `frugl build` names the line and what to write instead.

## Will training fit?

Training repeats one step many times: read some text and update the weights.
Before it runs frugl estimates the memory a step takes. That is its plan. To
save memory it can drop some values and compute them again when they are
needed. That takes more computing but gives the same results.

### The recording in the README

A small chat model learns to talk like a pirate. Training does not fit the
380 MiB limit at first, so frugl stops and names the line to add. With that
line it fits. The small edit adds a trainable gain to each MLP neuron and
only that part is trained. It is the feed-forward part of
[(IA)³](https://arxiv.org/abs/2205.05638), which Hugging Face PEFT also has.
Training and compiling are sped up and the question was picked from 10. The
372 MiB is frugl's plan for a training step. The whole process peaked at
427 MB. Many answers of a model this small are wrong.

### `frugl fit`

[Will it fit on your GPU?](will-it-fit.md) has the budget for each card and what to do if a model does
not fit.

`frugl fit` without `--task` plans a full fine-tune that updates every
weight:

```
frugl fit unsloth/Llama-3.2-1B --budget 8GiB
```

```
error: unsloth/Llama-3.2-1B: a full fine-tune at batch 1 x 1024 tokens does not fit in 8.00 GiB: the smallest plan is 15.31 GiB, over by 7.31 GiB
  with `allow store bf16 for activations` the smallest plan is 15.24 GiB, still over by 7.24 GiB
  with `allow store int8 for optimizer` the smallest plan is 8.44 GiB, still over by 451.29 MiB
  with `allow store bf16 for activations, store int8 for optimizer` the smallest plan is 8.38 GiB, still over by 387.04 MiB
  with --task lora it fits: 7.74 GiB
```

Without `--budget` it uses the same 3/4 of your computer's memory as `frugl serve`.
`--task lora`, `train` and `infer` plan a LoRA fine-tune, training from
scratch and generating text. When nothing else fits it tries a smaller
`--batch` with an `accumulate` line. That reads as many rows for each optimizer
step and only takes longer. Last it tries a shorter `--context`, which changes what
the model trains on. An `allow` or `accumulate` line goes in the train block of
the program that `frugl new` writes. `frugl new` takes `--batch` and
`--context` as `frugl fit` does.

You can also [check a model in your browser](https://ambujone.github.io/frugl/)
with the Hugging Face id of a Llama, Mistral, Qwen2.5, Qwen3, Qwen 3.5
or Gemma 3 model of up to about 8B. Gemma 4 E2B and E4B have a table that is
too large for the browser, so use `frugl fit` for them.

## Commands

`frugl build` writes C99 and `frugl train` compiles it with `cc`. Without `cc`,
every command that runs a model on the CPU uses frugl's own kernels. A model
trained there with `--portable-gemm` has the same bits as one that `cc` compiled
with `--portable-gemm`. There are no other dependencies.

```
frugl check docs/compiler/mlp.fgir
frugl check examples/gpt2-124m/gpt2.frugl
frugl check Nanbeige/Nanbeige4.3-3B --chat chats.jsonl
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
runs the kernels on that GPU. See [CUDA](#cuda). On Linux,
`--backend vulkan` runs them through a Vulkan driver. See [Vulkan](#vulkan).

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

The text is shaped like the rhymes but is not real words yet. A uniform
guess over 30 characters has a loss of ln 30 = 3.40. The held-out
rhymes reach 2.50. The time is for the C backend on an Apple M4, from one
run with the default threads. It counts the first steps: 0.85 ms per
step. The 0.47 ms per step in the [benchmarks](benchmarks.md) is the median of 7 runs of
2,000 steps on one thread after 10 warmup steps. The first run also
compiles the step with `cc`, which takes about 7 seconds on an idle M4 and
longer on a busy one. The compiled step is kept in `~/.cache/frugl` (or
`$XDG_CACHE_HOME/frugl`) and later runs load it. Where no file can be
written there, set `XDG_CACHE_HOME` to a folder that can hold the cache.
A large step, such as that
of a language model, compiles in parts at the same time, one `cc` per
performance core and at most 6. `FRUGL_JOBS=2` runs only 2 at once.
At the end, `train` prints 100 characters the model generates after the
first character of the text. The first run compiles the part of the model that
writes them just before.
Options set the steps, the seed, another text file, f32 and the sample
(`--sample N`, `--prompt`, `--temperature` and `--sample-every-eval`).

To change the model edit the program. Its layers can
[differ with `if`](language.md#layers-that-differ-with-if), `%` and `floor`.

## Your own columns

A model can train on numbers of any shape. The wine example guesses the grade
that tasters gave a wine from twelve numbers about it:

```
pip install numpy safetensors
python3 examples/wine/wine.py
frugl train examples/wine/wine.frugl --save wine.ck
frugl export examples/wine/wine.frugl --load wine.ck -o wine.safetensors
```

On Ubuntu and Debian run this once before `pip`. The last line is for each new
terminal:

```
sudo apt install python3-venv
python3 -m venv ~/.frugl-py
. ~/.frugl-py/bin/activate
```

`wine.py` downloads the wines and writes two arrays to a file, `x` and `y`. The
program names them in its `batch` clause:

```frugl
  data      train = columns("train.safetensors"), test = columns("test.safetensors");
  batch     x: f32[B, F], y: f32[B];
  loss      mean((forward(model, batch.x) - batch.y) ** 2);
```

`val` in what `frugl train` prints is the loss on the test wines. `frugl export`
writes the trained params by name for PyTorch or NumPy.

`frugl predict` gives the grade of each wine in a file. The file needs only `x`:

```
frugl predict examples/wine/wine.frugl --load wine.ck examples/wine/test.safetensors -o grades.safetensors
```

In Python `load_file("grades.safetensors")["predicted"]` is then an array with a grade
for each row. [Data in columns](language.md#data-in-columns) says what counts as the
prediction.

Other tasks need other columns and another loss. `B` is the batch, `T` the tokens
of a text, `F` the features, `K` the classes, `W` the steps of the past and `H`
those to guess. `z` is what your model gives for the batch, such as
`forward(model, batch.x)`:

| Task | `batch` | `loss` |
|---|---|---|
| Sort texts into classes | `text: i32[B, T], label: i32[B]` | `mean(cross_entropy(z, batch.label))` |
| Guess a number from a table | `x: f32[B, F], y: f32[B]` | `mean((z - batch.y) ** 2)` |
| Classes with a weight for each row | `x: f32[B, F], label: i32[B], weight: f32[B]` | `sum(cross_entropy(z, batch.label) * batch.weight) / max(sum(batch.weight), 1e-6)` |
| Several labels for each row | `text: i32[B, T], tags: f32[B, K]` | `mean(max(z, 0.0) - z * batch.tags + log(1.0 + exp(-abs(z))))` |
| How alike two texts are | `left: i32[B, T], right: i32[B, T], score: f32[B]` | `mean((z - batch.score) ** 2)` with `z` the product of two unit vectors |
| Find the text that fits a question | `query: i32[B, T], doc: i32[B, T]` | `mean(cross_entropy(q @ d.T * 20.0, arange(B) as i32))` with unit vectors `q` and `d` |
| Reward model | `chosen: i32[B, T], rejected: i32[B, T]` | `mean(log(1.0 + exp(bad - good)))` with a number for each reply |
| Learn from the logits of a larger model | `x: f32[B, F], teacher: f32[B, K]` | `mean(sum(p * (log(p + 1e-9) - log(softmax(z) + 1e-9)), 1))` with `p = softmax(batch.teacher)` |
| Time series | `past: f32[B, W], next: f32[B, H]` | `mean((z - batch.next) ** 2)` |
| Ratings of users for items | `user: i32[B], item: i32[B], rating: f32[B]` | `mean((z - batch.rating) ** 2)` with `z` from two tables, `m.users[user]` and `m.items[item]` |

Texts go in as token ids of one length. Fill short ones up with an id that no
text uses, such as 0, and leave those places out with `where` or a mask column.
[Data in columns](language.md#data-in-columns) has all the rules.

### From a CSV table to a model

Say `customers.csv` has a customer in each row and you want to know who leaves:

```
customer_id,plan,region,months,tickets,monthly_fee,churned
C10000,basic,South,51,2,16.56,yes
C10001,pro,West,9,0,,no
```

A short Python script turns the table into columns of numbers. Later it asks the
trained model about new customers with `frugl predict`. Save it as `churn.py` next to the table:

```python
import csv, subprocess, sys
import numpy as np
from safetensors.numpy import load_file, save_file

NUMBERS = ["months", "tickets", "monthly_fee"]
WORDS = ["plan", "region"]
TEST = 256  # rows kept back for the score

def read(name):
    return list(csv.DictReader(open(name, newline="", encoding="utf-8-sig")))

rows = read("customers.csv")
np.random.RandomState(0).shuffle(rows)
words = [(c, w) for c in WORDS for w in sorted({r[c] for r in rows})]

def table(rows):  # a column for each number and a column of 0 and 1 for each word
    numbers = [[float(r[c] or "nan") for c in NUMBERS] for r in rows]
    return np.c_[numbers, [[r[c] == w for c, w in words] for r in rows]]

x = table(rows)
mean, spread = np.nanmean(x[TEST:], 0), np.nanstd(x[TEST:], 0) + 1e-9

def scale(x):  # an empty cell becomes the mean
    return np.nan_to_num((x - mean) / spread)

def answers(file):  # the class of each row that the trained model finds most likely
    subprocess.run(["frugl", "predict", "churn.frugl", "--load", "churn.safetensors",
                    file, "-o", "answers.safetensors"], check=True)
    return load_file("answers.safetensors")["predicted"].argmax(1)

label = np.array([r["churned"] == "yes" for r in rows]).astype("int32")
if len(sys.argv) == 1:
    save_file({"x": scale(x[TEST:]), "label": label[TEST:].copy()}, "train.safetensors")
    save_file({"x": scale(x[:TEST]), "label": label[:TEST].copy()}, "test.safetensors")
    print(f"const F = {x.shape[1]};")
else:
    right = (answers("test.safetensors") == label[:TEST]).sum()
    print(f"{right} of {TEST} right, the most common answer gets {np.bincount(label[:TEST]).max()}")
    new = read(sys.argv[1])
    save_file({"x": scale(table(new))}, "new.safetensors")
    for r, k in zip(new, answers("new.safetensors")):
        print(r["customer_id"], ["no", "yes"][k])
```

This is the model, `churn.frugl`:

```frugl
const B = 64;   // rows in a batch
const F = 10;   // numbers in a row
const H = 16;
const K = 2;    // classes: no and yes

model MLP {
  param in_w:  f32[H, F] = normal(sqrt(2.0 / F));
  param in_b:  f32[H]    = zeros;
  param out_w: f32[K, H] = zeros;
  param out_b: f32[K]    = zeros;
}

fn forward(m: MLP, x: f32[B, F]) -> f32[B, K] {
  let h = max(linear(x, m.in_w) + m.in_b, 0.0);
  return linear(h, m.out_w) + m.out_b;
}

train churn {
  model     MLP;
  data      train = columns("train.safetensors"), test = columns("test.safetensors");
  batch     x: f32[B, F], label: i32[B];
  loss      mean(cross_entropy(forward(model, batch.x), batch.label));
  optimizer AdamW(lr = 1e-3, wd = 0.1);
  steps     1000;
  eval      every 100 on test batches 4;   // 4 * B = all 256 test rows
}
```

Write the line that `churn.py` prints, such as `const F = 10;`, into the program
and train. `new.csv` has the customers to ask about, with the same names in its
first line. It needs no `churned`:

```
pip install numpy safetensors
python3 churn.py
frugl train churn.frugl --save churn.safetensors
python3 churn.py new.csv
```

For your own table change the names in the script:

- Leave out a column that only names the row, such as `customer_id`, and every
  column that you know only after the answer.
- `K` is the number of classes and a label is a whole number from 0 to `K - 1`.
- To guess a number use `y: f32[B]` and the loss `mean((z - batch.y) ** 2)`. The
  model ends with `out_w: f32[1, H]`, `out_b: f32[1]` and
  `reshape(linear(h, m.out_w) + m.out_b, B)` and `forward` returns `f32[B]`. Scale `y` like `x`. Leave out
  `.argmax(1)` in the script, since `predicted` then has the numbers, and undo the scale on them.

## Checkpoints and sampling

`--save FILE` writes the trained params and optimizer state to a
checkpoint and `--load FILE` resumes from one. To train in parts, load the
file that the last part saved:

```
frugl train my.frugl --steps 200 --save my.ck
frugl train my.frugl --steps 200 --load my.ck --save my.ck
```

`--steps` counts the steps of each part. Checkpoints hold f32, so in
f32 and with the C backend, training 200 steps and resuming for 200 more
gives the same model as training 400. That holds with int8 optimizer
state too and with `accumulate`, DPO and GRPO. Give each part the same
`--seed`, `--weights` and `--budget`.

A program with a [`freeze`](language.md#the-train-block) line and
`model ... from "FILE"` leaves the frozen weights of that file out of the
checkpoint, so a [LoRA fine-tune](#save-only-what-trained) saves a small file.
Any other program saves the whole model.

The format is a short text header
with the step, the vocabulary and each tensor's name and shape, then the
values as little-endian f32. It is documented in
`crates/frugl-train/src/checkpoint.rs`. A C program from `frugl build
--emit-main` saves and loads its own raw format instead. Each side
says so when given the other's file.

A run with `--save` saves to that file every 10 minutes while it trains and
once more at its end. `--save-every 2` saves every 2 minutes. The saves do not
change what the run learns. When something ends the run, such as a crash or a
power cut, `frugl status FILE` shows the command that goes on from the last
save:

```
died: process 28377 ended at step 5920 of 9000, loss 0.7256 and did not say why. tiny.ck has step 5690.
Somebody stopped it, the memory ran out, frugl crashed or the computer restarted.
go on from step 5690: frugl train tiny.frugl --save tiny.ck --load tiny.ck --steps 3310
```

There is always a whole model in the file, also in the middle of a save. If the
file has the model of another run, that model gets another name such as
`tiny-2.ck` before a run that is not done or has fewer steps writes to it. If
the disk is full at the end, frugl keeps the model in memory, says so and saves
it as soon as there is room.

Ctrl-C during a run with `--save` ends it after the step it is in and
saves what it learned until then. Press it again to quit without saving.
On macOS and Linux `kill` and a closed terminal do the same as Ctrl-C.
The run prints the command that goes on from there.

A name that ends in `.safetensors` saves only the params that trained,
without the optimizer state. [Save only what trained](#save-only-what-trained)
says when to use which.

`sample` generates text with a checkpoint. It runs the forward model in C
by default or in the interpreter with `--backend interp`. `--tokens`,
`--temperature` and `--seed` set the length, the variety and the draws.
The same seed gives the same text. At `--temperature 0` it always
takes the most likely character.

### Training that goes on without the shell

A coding agent's shell often ends a command after a few minutes. With
`--detach` the training runs in a process of its own and the command returns
at once. The run goes on when the shell ends or is killed. This works on
macOS and Linux and on Windows in WSL 2.

```
frugl train examples/tiny/tiny.frugl --steps 150000 --save tiny.bin --detach
training runs in process 94054 and goes on when this shell ends
status file: tiny.bin.status
all that it prints: tiny.bin.out
end it early and save what it learned: kill -INT 94054
check it: frugl status tiny.bin --wait 60
```

A missing file, a wrong option or a mistake in the program is shown at once
as without the flag. The losses and the saved file are the same too.

`frugl status tiny.bin` says how the run is doing and what to run next. With
`--wait 60` it waits until the run ends but at most 60 seconds, so it fits
in the time limit of the shell:

```
running: step 35750 of 150000, loss 0.7154, about 1 min 4 s left (process 94054)
check again: frugl status tiny.bin --wait 60
```

The first word is `running`, `done`, `failed` or `died`. A run that failed
shows its error. A run that was killed says `died`. For these two the exit
code is 1. `tiny.bin.status` holds the same as JSON.

Every run with `--save` writes this file, also without `--detach`. It is
written about once a second. While a run goes on no other run can save to
the same file.

## When the loss turns NaN

When the loss of a step turns NaN or infinite, `frugl train` names the line of
your program that did it, the row of data that set it off and what to write.
It named the right line in all 8 broken programs we tried, from a `log` of 0
to a learning rate that is too high. A run whose loss stays finite took the same
time as before: `examples/tiny` trains at 0.503 ms a step on a T4 with and
without it (medians of 5 runs of 40,000 steps, which spread by up to 3%). Try it:

```
frugl train examples/nan/nan.frugl
...
step  loss
   1  3.3657
  25  NaN
examples/nan/nan.frugl:19:24: error: step 25: `log` of 0 is -inf
 19 |   return mean(-sum(p * log(p), -1));
    |                        ^^^^^^
  = note: it comes from the tokens 1778 to 1794 of `train`, "the farmer's wif"
  = note: write `log(max(p, 1e-12))`
error: the params are NaN or infinite after step 25 and no later step can repair them. frugl ran steps 1 to 23 again and checked every value of steps 24 to 25
```

A step gives the same bits when it runs again, so the run keeps nothing for
this. When the loss breaks, frugl runs the steps before it again from where the
run started, on the same backend, and then runs the last two in its
interpreter with every value checked: the forward pass, the gradients and the
optimizer's update. From the loss or the param that broke, frugl goes back
through the values that are NaN or infinite to the first of them and names its
line and, for data in columns, the row of the file, counted from 0. An infinity
that reaches neither, such as one that a mask leaves out, is not to blame. A run
whose params stay finite goes on to its end and gets the same report as a warning.

You never wait long for an answer. If the search would take more than two
minutes, frugl says at once at which step the loss broke and what the losses
and the data show, such as a loss that grew a thousand times or a row a million
times larger than the others. It also prints the command that finds the line,
which starts from the last save if there is one. From a save frugl does not know
the losses before it, so a learning rate that is too high can then show up as the
line that overflowed:

```
frugl train my.frugl --load my.ck --check-step 5001
```

Some causes sit on another line than the first value that broke, and frugl
names that line:

| What broke | The line frugl names | What it says to write |
| --- | --- | --- |
| `log` of 0 | the `log` | `log(max(x, 1e-12))` |
| a division by a sum that is 0 | the `/` | `a / max(b, 1e-12)` |
| `rsqrt` or `sqrt` of 0 in a norm | the `rsqrt` | `rsqrt(var + 1e-5)` |
| a value too large for `as f16` | the `as f16` | keep it in f32 |
| a `softmax` over a row that is all -inf | the `softmax` | -1e9 in place of -inf |
| an overflow from one row of data a million times larger than the others | the line that overflowed, with the row | fix or drop the row |
| an overflow in step 1 behind a param that makes values over 4 times larger | the `param` | a smaller `normal(...)` |
| an overflow after the loss grew a thousand times | the `optimizer` clause | a learning rate 10 times smaller |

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
VECLIB_MAXIMUM_THREADS=1 frugl train examples/shakespeare/shakespeare.frugl --backend c --threads 1 --save shakespeare.bin
frugl sample examples/shakespeare/shakespeare.frugl --load shakespeare.bin --prompt "ROMEO:" --tokens 400 --seed 1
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

Data files ending in `.bin` hold tokens in the format of llm.c's
`dev/data` scripts: a header of 256 little-endian int32 values (the magic
number 20240520, the version 1 and the number of tokens), then the tokens as
uint16. For a vocabulary of more than 65,536 tokens, such as Qwen2.5's, the
header holds the magic number 20240801 and the version 7 and the tokens are
uint32, as llm.c writes them for Llama 3. Every token must be below the
`classes` of the loss. frugl maps the file from disk instead of reading it
into memory. It was checked on the
tinyshakespeare files that llm.c's `dev/data/tinyshakespeare.py` writes:
a small GPT trains on them in both backends.

To turn tokens into text, `train` and `sample` take `--tokenizer` with the
`gpt2_tokenizer.bin` that llm.c's `train_gpt2.py` writes. Like llm.c,
sampling starts after the end-of-text token 50256, which also separates the
stories in TinyStories. Sampling stops at the next end-of-text token, so a
sample is one story.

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

`--tokenizer` also takes a Hugging Face `tokenizer.json` with a BPE model,
which lists its merges. The model is byte-level, as in GPT-2 and Llama 3, or
SentencePiece's, as in Llama 2, Mistral, Gemma 3 and Gemma 4. The sections
on [SmolLM2](#smollm2-135m-from-hugging-face) and
[TinyLlama](#tinyllama-11b-from-hugging-face) say which files frugl reads.
There is no Unigram, WordPiece or other tokenizer.

`frugl encode` writes a token file from a text with either tokenizer: the
end-of-text token, then the tokens of the text. It writes uint16 tokens for
a vocabulary of at most 65,536 tokens and uint32 tokens for a larger one.

```
frugl encode examples/shakespeare/shakespeare.txt --tokenizer smollm2/tokenizer.json -o smollm2/train.bin
```

`smollm2` is the folder of the section on [SmolLM2](#smollm2-135m-from-hugging-face).

## TinyStories

<img src="../assets/frugl-tinystories.svg" width="860" alt="frugl training a 7.6M-parameter GPT on TinyStories: the training loss falls from 10.85 to 2.10 over 12,000 steps (2.13 on held-out stories) and the model writes a short story. Real log of an 85-minute run, sped up.">

On a MacBook's CPU (Apple M4, 4 threads), frugl trained a 7.6M-param GPT on
TinyStories in 85 minutes: 12,000 steps of 16x128 tokens, with other jobs
running on the machine. The loss fell from 10.85 at the first step to 2.13
on held-out stories (2.10 on the last training batch) and the model writes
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

The program is [stories.frugl](../crates/frugl-train/tests/models/stories.frugl)
and [tinystories-train.log](../bench/tinystories-train.log) is the log of that
run.

To reproduce it, make the data with [llm.c](https://github.com/karpathy/llm.c).
In an llm.c checkout, `python dev/data/tinystories.py` writes
`TinyStories_train.bin` and `TinyStories_val.bin` to `dev/data/tinystories/`.
`python train_gpt2.py` writes `gpt2_tokenizer.bin`. Copy the three files
to a new folder `stories`, get the program and run:

```
curl -fL -o stories/stories.frugl https://raw.githubusercontent.com/ambujone/frugl/main/crates/frugl-train/tests/models/stories.frugl
frugl train stories/stories.frugl --backend c --warmup 10 --tokenizer stories/gpt2_tokenizer.bin --save stories.ck
frugl sample stories/stories.frugl --load stories.ck --tokenizer stories/gpt2_tokenizer.bin
frugl sample stories/stories.frugl --load stories.ck --tokenizer stories/gpt2_tokenizer.bin --prompt "The little dragon didn't want to"
```

The last command continues the prompt. The model of that run wrote, with
`--seed 1`:

> The little dragon didn't want to stop playing inside. He felt scared and
> didn't know what to do. He decided to rest under a big tree to find a plan.

That text comes from bf16 weights, the default. With `--weights f32` the
third sentence is "He knew he had to be inside the house." Rounding the
weights moves the sampled tokens a little, so a seeded sample can take
another path after a few words.

frugl maps the token files from disk instead of reading them into memory.
That run predates the change and peaked at 3.8 GB. The same program now
peaks at a 1.21 GB memory footprint, with evaluation, sampling and
`--save`. That was before frugl 0.5.10 and the step planned 1.10 GiB, which
is 1.18 GB. It now plans 676 MiB.

The trained model is on the
[v0.1.1 release](https://github.com/ambujone/frugl/releases/tag/v0.1.1).
Download it (92 MB) and read one:

```
curl -fL --create-dirs -o stories/stories.frugl https://raw.githubusercontent.com/ambujone/frugl/main/crates/frugl-train/tests/models/stories.frugl &&
curl -fL --retry 5 -O https://github.com/ambujone/frugl/releases/download/v0.1.1/stories.ck &&
curl -fL --retry 5 -O https://github.com/ambujone/frugl/releases/download/v0.1.1/gpt2_tokenizer.bin &&
frugl sample stories/stories.frugl --load stories.ck --tokenizer gpt2_tokenizer.bin --prompt "The little dragon didn't want to"
```

```
The little dragon didn't want to eat the other fruits, but he wanted to eat them. He asked his mom for help, but she could not. ...
```

## A small Llama

[llama.frugl](../crates/frugl-train/tests/models/llama.frugl) is a small Llama
with the sizes of `stories.frugl`: RMSNorm, rotary position embeddings (RoPE),
a SwiGLU MLP and no biases, with 7,644,800 params to the GPT's 7,645,184. Its
LM head is tied to the token embedding like the GPT's, since the embedding
holds 6.4M of the params. RoPE needs no new op: `arange(n)` counts from 0 to
n-1, and `sin` and `cos` of positions times frequencies give the rotation,
once per step. It reads the same data files.
[gqa.frugl](../crates/frugl-train/tests/models/gqa.frugl) is this Llama with
grouped-query attention: 4 query heads share 2 key/value heads. In a short
check, `stories.frugl` and `llama.frugl` trained 300 steps with the same seed
and settings on an M4 with 2 threads, with other jobs running. Validation loss
on 20 batches:

| step | GPT, `stories.frugl` | Llama, `llama.frugl` |
|---|---|---|
| 100 | 5.18 | 4.86 |
| 200 | 4.08 | 3.68 |
| 300 | 3.77 | 3.35 |

Both took about 0.75 s per step. This only shows that the Llama learns. It
has not had a full run.

## GPT-2 124M

For GPT-2 124M at batch 4x64 with AdamW, `frugl plan` fits one training step
in 1.80 GiB of planned memory. Planned memory counts the params, the
optimizer state and the temporary buffers of the step, not the whole
process. Here that is 1.39 GiB of params and optimizer state and 424 MiB of
temporary buffers, which would need 1.27 GiB without reuse. Loaded with the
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
directly. The program declares its params in llm.c's order and frugl
checks every shape against the file. `--load` resumes a checkpoint
instead.

`frugl export gpt2.frugl --load ck.bin -o model.safetensors --hf-gpt2`
writes trained params as a Hugging Face GPT-2 model. Put GPT-2's
`config.json` next to it and `GPT2LMHeadModel.from_pretrained(dir)` loads
it. Without `--hf-gpt2` the file keeps frugl's names. On a batch of 4x64
tokens, frugl's GPT-2 logits from the Hugging Face weights match
transformers' to within 2.2e-4 (the largest logit is 128) and exporting
the downloaded file gives back every tensor bit for bit.

## SmolLM2-135M from Hugging Face

[SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M) is a
Llama-family model with 134,515,008 params: 30 layers, 576 channels, 9 query
heads over 3 key/value heads, RMSNorm, SwiGLU and RoPE. frugl reads the
model's own files, with no conversion step. Download the weights (269 MB), the
config and the tokenizer, let `frugl new` write the model as a program and
continue a prompt:

```
curl -fL --create-dirs -o "smollm2/#1" "https://huggingface.co/HuggingFaceTB/SmolLM2-135M/resolve/main/{config.json,model.safetensors,tokenizer.json}"
frugl new smollm2/config.json -o smollm2/smollm2.frugl
frugl sample smollm2/smollm2.frugl --load smollm2/model.safetensors --tokenizer smollm2/tokenizer.json --prompt "Once upon a time, there was a little dragon who" --tokens 60 --seed 1
```

One run wrote:

> Once upon a time, there was a little dragon who lived in the forest. One
> day, the dragon decided to build a massive tower out of mud to make it
> easier to carry. But first, she needed some special tools and materials.
> She carefully chose wood to make the tower stronger and more durable.

The first run compiles the model with `cc`, which took about 70 seconds
on an M4 with other jobs running, and up to 3.5 minutes when the machine
was busy. After that the 60 tokens take under a second and the process
peaks at 371 MB. `--backend interp` needs no compiler and no wait: it wrote 8
tokens in 32 seconds. The program is about 110 lines and sets the context to
128 tokens with `T`.

At temperature 0 you get the same text each time:

```
frugl sample smollm2/smollm2.frugl --load smollm2/model.safetensors --tokenizer smollm2/tokenizer.json --prompt "The largest planet in the solar system is" --temperature 0 --tokens 12
```

```
The largest planet in the solar system is Jupiter. It is the largest planet in the solar system and
```

In this run compiling took about 15 seconds on an M4 with other jobs running.

Give `--prompt` more than once to generate several texts at once:

```sh
frugl sample smollm2/smollm2.frugl --load smollm2/model.safetensors --tokenizer smollm2/tokenizer.json --temperature 0 --tokens 40 --prompt "The capital of France is" --prompt "Once upon a time, there was a little dragon who"
```

Each prompt gets a row of the model with its own KV cache, and every
step reads the weights once for all the rows. The prompts can have
different lengths, and a row that reaches an end token stops while the
others go on. The texts are printed in the order of the prompts with a
line `---` between them. Text `k` draws with seed `--seed + k`, so the
same prompt given 8 times gives 8 different samples at a temperature
above 0. With `--portable-gemm` each text has the same tokens as when it
is generated alone. `--rows N` sets how many rows run at once (default:
one for each prompt, at most 16), and the KV cache takes `N` times the
memory. A row ends when its context is full. A model with a recurrent state,
such as [Qwen 3.5](#qwen-35), and [Inkling-2-Mini](#inkling-2-mini) sample one text after another instead.

On a fanless M4 MacBook Air, SmolLM2-135M with bf16 weights and a context
of 256 generated this many tokens per second in all, greedy, 128 tokens
for each prompt after the prompts were read (median of 3 runs):

| rows | Metal | CPU |
|---|---|---|
| one text, as before | 257 | 183 |
| 4 | 675 | 284 |
| 8 | 517 | 295 |
| 16 | 739 | 612 |

The matmul kernels for a few rows are not tuned for rows yet, which is
why 8 rows gain less than 4 on Metal.

Each param of the program names its tensor in `model.safetensors`, as in
`from "model.layers.{}.self_attn.q_proj.weight"`. The
[language reference](language.md#models) describes these names. The file
holds bf16 values. Sampling keeps them in bf16, and training reads them
as f32.

Start from a ready-made small copy of a model: Gemma 4 26B-A4B is a download of
16.4 GB in NVFP4 and of 51.6 GB as Google publishes it.

```
frugl new RedHatAI/gemma-4-26B-A4B-it-NVFP4 --chat --lora 16 -o gemma.frugl
frugl new Qwen/Qwen3-0.6B-FP8 --chat --lora 16 -o qwen.frugl
frugl chat openbmb/MiniCPM5-2B-MLX --weights q4
```

frugl reads the NVFP4 and FP8 weights that ModelOpt and compressed-tensors write,
as in the copies of NVIDIA, Red Hat and Unsloth, the FP8 weights that Qwen
publishes and MLX's weights of 2 to 8 bits in groups of 64. It computes with the
numbers that they stand for, and `--weights q4` or `q8` packs those again. An
export writes floats and a `config.json` for them, so transformers loads it. For
a mixture of experts take the NVFP4 or FP8 copy and for pictures the original
model or its FP8 copy.

The tokenizer is the model's `tokenizer.json`. frugl reads a
`tokenizer.json` with a byte-level BPE model. Its normalizer must be none
or `NFC`. Its pre-tokenizer must be GPT-2's `ByteLevel`, alone or after
`Digits`, or one or more `Split`s at a `Regex` before a `ByteLevel` that does
not split. An error names what frugl does not read in a pattern, such as a
look-behind. That covers the files of GPT-2, SmolLM2, Qwen2.5 and Llama 3.
With the `tokenizer.json` of openai-community/gpt2, frugl gave the same
338,025 tokens for tiny Shakespeare as tokenizers. SentencePiece models such as Llama 2 are
described in [their own section](#tinyllama-11b-from-hugging-face). The
text of an added token in a prompt, such as `<|endoftext|>`, becomes that
token. A prompt gets the tokens of the post-processor in `tokenizer.json`,
as `tokenizer(prompt)` gives them in transformers. SmolLM2's and Qwen2.5's
add none, so sampling continues the prompt alone. Llama 3's puts
`<|begin_of_text|>` first. An empty prompt starts after the token that
starts a document: `<|endoftext|>`, `<|begin_of_text|>` for Llama 3,
`<|end_of_text|>` for Granite 3.3 or `<s>` for Llama 2.
For a post-processor that frugl does not know, such as `RobertaProcessing`,
frugl says so and puts that token first.

### Checked against transformers

`crates/frugl-train/tests/smollm2.rs` compares frugl with Hugging Face
transformers 4.57 and PyTorch 2.8 in float32, on a batch of 4x128 tokens of
tiny Shakespeare:

| | largest difference | largest value |
|---|---|---|
| logits | 1.4e-4 | 36.4 |
| loss | 3.5e-5 | 3.549 |
| gradients | 7.6e-4 | 0.54 |

The gradients are those of the embedding, the final norm and every tensor
of layers 0, 15 and 29. Most of the loss difference is PyTorch's float32
sum: computed in float64 from transformers' own logits, the loss is
3.549181 and frugl gives 3.549180. At temperature 0, frugl and `generate` in
transformers wrote the same 40 tokens after "The capital of France is".

The tokenizer was checked on 728,386 strings: every line and word of tiny
Shakespeare, every token of the vocabulary alone and after a space, random
token sequences, and every Unicode character below U+30000 in three
contexts. frugl gave the tokens of tokenizers 0.22 for 728,368 of them.
The other 18 hold one of 6 control characters that the vocabulary has no
token for. Hugging Face drops such a character and frugl reports it as an
error.

To rerun the check, put the model's `config.json`, `model.safetensors`,
`tokenizer.json` and `tokenizer_config.json` in a directory DIR and write the
reference values there with `crates/frugl-train/tests/smollm2_reference.py`,
which needs `torch` and `transformers`. The check takes about 2 minutes and
2.1 GB of memory:

```
curl -L -o DIR/input.txt https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
python crates/frugl-train/tests/smollm2_reference.py DIR DIR/input.txt DIR
FRUGL_SMOLLM2_DIR=DIR cargo test --release -p frugl-train --test smollm2 -- --ignored --nocapture --test-threads 1
```

### Fine-tuning

The train block of the program fine-tunes the model on token files of your own
text, at batch 4x128 with AdamW. Without a budget the step plans 2.34 GiB.
This run from before frugl 0.5.10 used tiny Shakespeare, split by
`examples/shakespeare/fetch.sh`, and a budget of 2.25 GiB:

```
examples/shakespeare/fetch.sh
frugl encode examples/shakespeare/shakespeare.txt --tokenizer smollm2/tokenizer.json -o smollm2/train.bin
frugl encode examples/shakespeare/shakespeare_val.txt --tokenizer smollm2/tokenizer.json -o smollm2/val.bin
frugl train smollm2/smollm2.frugl --backend c --threads 3 --budget 2.25GiB --tokenizer smollm2/tokenizer.json --prompt "ROMEO:" --sample 80 --seed 1 --save tuned.ck
```

```
budget 2.25 GiB: planned 2.24 GiB
recomputed in the backward pass: cheap ops in layers 0-25
  2028 values, 306.92 MFLOP more per step (+0.07%), 2.59 GiB planned without recomputation
starting from model.safetensors
134515008 params, token files, 305112 training tokens, batch 4x128
```

The loss on 10 held-out batches is 3.566 with the downloaded weights. It
fell to 3.364 after 50 steps, 3.322 after 100, 3.285 after 150 and 3.272
after 200. The step planned 2.24 GiB, which is 2.41 GB, and the process
peaked at a 2.52 GB memory footprint. The 200 steps took 12 minutes on an
M4 with 3 threads and other jobs running. Compiling the step first takes
about 1.5 minutes on a busy M4. After the 200 steps the model continued
"ROMEO:" like this at temperature 0.8:

```
ROMEO:
Why desire you to stay here?

JULIET:
Because you need them, and not to be
exchanged. Come, come, let us go:
Our purposes do come to pass; my love
Will yield to your love's request, and in love
You will meet your husband.
```

`frugl export` writes the tuned params under the names of the Hugging Face
file, so transformers loads the result. Put the model's `config.json` next
to it:

```
frugl export smollm2/smollm2.frugl --load tuned.ck -o tuned/model.safetensors
```

`AutoModelForCausalLM.from_pretrained("tuned")` loaded that file and at
temperature 0 its `generate` wrote the same 40 tokens after "ROMEO:" as
`frugl sample --load tuned.ck`.

Not checked yet: a longer run, other SmolLM2 sizes and a context longer
than the 128 tokens the program sets with `T`.

### LoRA

LoRA trains a small low-rank update to some weight matrices and keeps the
model's own weights as they are. `frugl new --lora RANK` writes a program
with LoRA, for any model that `frugl new` takes. By default it adapts all
seven linear layers of each layer: the q, k, v and o projections of
attention and the gate, up and down projections of the MLP. In a
[mixture of experts](#lora-on-the-attention) it adapts the four of the
attention.
`--lora-targets` picks fewer, such as `q,v`, and `--lora-alpha` sets
alpha, twice the rank by default.

[examples/lora/lora.frugl](../examples/lora/lora.frugl) is the program
that `frugl new` writes for SmolLM2-135M, with rank-8 LoRA on the query
and value projections. `--lora 8 --lora-targets q,v` writes the same
program, with the LoRA params named `q_lora_a`, `q_lora_b`, `v_lora_a`
and `v_lora_b`. These are the lines it adds:

```rust
const RANK = 8;  const SCALE = 2.0;   // LoRA rank, and alpha / rank with alpha = 16

  param q_a:       f32[L, RANK, C]  = normal(0.02);
  param q_b:       f32[L, C, RANK]  = zeros;
  param v_a:       f32[L, RANK, C]  = normal(0.02);
  param v_b:       f32[L, KC, RANK] = zeros;

fn lora[..N, I, K, O](x: f32[..N, I], a: f32[K, I], b: f32[O, K]) -> f32[..N, O] {
  return (x @ a.T) @ b.T * SCALE;
}

    let q = h @ m.q_w[l].T + lora(h, m.q_a[l], m.q_b[l]);
    let v = h @ m.v_w[l].T + lora(h, m.v_a[l], m.v_b[l]);
    x = x + attention(q, h @ m.k_w[l].T, v, ct, st) @ m.o_w[l].T;

  freeze    wte, *_norm, *_w;           // train only the LoRA params
```

The line with `attention` replaces the one `frugl new` writes, and the
learning rate is 1e-3 instead of 1e-5. `model.safetensors` has no tensors
for the four new params, so they start from their initializers and
`frugl train` names them:

```
starting from model.safetensors
new params on top of those in the file: q_a, q_b, v_a, v_b
```

`q_b` and `v_b` start at zero, so training starts from the downloaded
model. [`freeze`](language.md#the-train-block) keeps every param of the
model as it is. Those params get no gradient and no optimizer state.
Gradients still flow through them to the LoRA params of earlier layers.
LoRA adds 460,800 values to the model's 134,515,008.

Download the weights and the tokenizer to `examples/lora`, write the
token files as for the full fine-tune, then plan and train:

```
examples/shakespeare/fetch.sh
curl -L -o examples/lora/model.safetensors https://huggingface.co/HuggingFaceTB/SmolLM2-135M/resolve/main/model.safetensors
curl -L -o examples/lora/tokenizer.json https://huggingface.co/HuggingFaceTB/SmolLM2-135M/resolve/main/tokenizer.json
frugl encode examples/shakespeare/shakespeare.txt --tokenizer examples/lora/tokenizer.json -o examples/lora/train.bin
frugl encode examples/shakespeare/shakespeare_val.txt --tokenizer examples/lora/tokenizer.json -o examples/lora/val.bin
frugl plan examples/lora/lora.frugl
frugl train examples/lora/lora.frugl --backend c --threads 3 --tokenizer examples/lora/tokenizer.json --prompt "ROMEO:" --sample 80 --seed 1 --save lora.ck
```

These runs compared LoRA with a full fine-tune, the program `frugl new`
writes. Each ran 20 steps at batch 4x128 with `--seed 1`, 3 threads and
`eval every 10 on val batches 10`, on a fanless MacBook Air (M4, 16 GB)
with other jobs running. The runs are from before frugl 0.5.10. The two steps
now plan 2.34 GiB and 854 MiB. The held-out loss is 3.5663 before training:

| | full fine-tune | LoRA |
|---|---|---|
| `frugl plan` | 2.59 GiB (2776811520 bytes) | 1.10 GiB (1183759296 bytes) |
| params and optimizer state | 1.50 GiB | 261.84 MiB |
| held-out loss after 20 steps at lr 1e-4 | 3.3370 | 3.5425 |
| held-out loss after 20 steps at lr 1e-3 | see the note | 3.3985 |
| process peak at lr 1e-4 | 2.87 GB | 1.26 GB |

Keep a full fine-tune at lr 1e-4 and give LoRA the higher rate. At 1e-3
every weight of the full fine-tune moves that far at once and the run
diverged, ending at a held-out loss of 4.1939, above the 3.5663 it
started from. LoRA trains 0.3% of the values and takes 1e-3 well.

The peak is the peak memory footprint that `/usr/bin/time -l` reports.
LoRA keeps optimizer state for 0.3% of the values, computes no gradient
for the frozen weights and stores them in bf16, so its plan was 43% of
the full fine-tune's. Each op still reads the frozen weights as f32.
SmolLM2's weights come as bf16, so they keep their exact values and the
losses are the same as with the weights in f32. `--weights f32` on
`frugl plan` and `frugl train` keeps the frozen weights in f32. The plan
was then 1.35 GiB (1452789312 bytes) and the process peaked at 1.54 GB. The
plan is now 1.08 GiB.
In back-to-back runs on the CPU a step took about as long either way:
0.93 s with bf16 and 0.91 s with f32.

LoRA learns more slowly at the same learning rate, so it takes the higher
one: at 1e-3 it reached 3.3985, against 3.3370 for the full fine-tune at
1e-4. After the 20 steps at 1e-3, `frugl export` wrote the
model's 272 tensors with exactly the values in `model.safetensors`, as
f32 where the file has bf16.

LoRA on all seven linear layers reached a lower held-out loss in the same steps.
`frugl new config.json -o lora16.frugl --lora 16` adds 4,884,480 values
and its step planned 1.31 GiB (1409072064 bytes) before frugl 0.5.10 and
1.04 GiB since. In back-to-back runs of
20 steps at lr 1e-3 with `--seed 1`, as above, the held-out loss reached
3.3268 with it and 3.4011 with `--lora 8 --lora-targets q,v`. A step took
about as long, and the process peaked at 1.62 GB instead of 1.37 GB.

With `--backend cuda` frugl is behind Unsloth. Before frugl 0.5.9, frugl,
Unsloth and PEFT each trained rank-16 LoRA on all seven linear layers of
Qwen3-0.6B at batch 4x128 on a Tesla T4, in turns in one run. The times are
medians of 3 runs of 30 steps, without the first 5 steps of each, and the memory
is the peak that the GPU reported:

| LoRA on Qwen3-0.6B, Tesla T4 | ms/step | peak GPU memory |
|---|---|---|
| frugl | 582 | 3,845 MiB |
| frugl `--budget 3GiB` | 599 | 3,201 MiB |
| frugl `--budget 2.5GiB` | 659 | 2,697 MiB |
| frugl `--budget 2GiB` | 751 | 2,155 MiB |
| Unsloth 2026.12.6, 16-bit | 158 | 2,375 MiB |
| Unsloth, 4-bit | 223 | 1,797 MiB |
| Unsloth, 16-bit, low memory | 243 | 1,757 MiB |
| Unsloth, 4-bit, low memory | 343 | 1,163 MiB |
| PEFT 0.21.2, fp16 with gradient checkpointing | 438 | 2,595 MiB |

The low memory rows recompute every layer (`UNSLOTH_GC_KEEP_LAYERS=0`) and
use 8-bit AdamW. frugl's times varied more than the others', from 526 to
620 ms without a budget. In two earlier runs on a T4, frugl's step took 511
to 562 ms and 3.75 GiB with the frozen weights in bf16, and 464 to 518 ms
and 4.85 GiB with `--weights f32`.

frugl's step takes less time now. On 2026-12-18 frugl's main branch and Unsloth
ran again in one session on a Modal T4. The step without a budget took frugl
166.4 ms with a peak of 3,352 MiB. Unsloth with 16-bit weights took 141.7 ms and
2,376 MiB. These are medians of 3 runs of 30 steps too.

`frugl export` writes the params as they are: the model's tensors under
their Hugging Face names and the LoRA params under their own names.
`frugl sample` with `lora.frugl` reads the result.

`--merge-lora` adds each LoRA update to the weight it adapts and leaves
the LoRA params out, so the file holds only the model's own tensors and
loads as the plain model:

```
frugl export examples/lora/lora.frugl --load lora.ck --merge-lora -o tuned/model.safetensors
merged `q_a` and `q_b` into `q_w`, scale 2, 30 updates
merged `v_a` and `v_b` into `v_w`, scale 2, 30 updates
wrote tuned/model.safetensors
```

frugl finds the updates in the program, not by their names. Each sum
`x @ w.T + (x @ a.T) @ b.T * s` turns `w` into `w + s * b @ a`. Here `w`,
`a` and `b` are params, or one layer of a param such as `m.q_w[l]`, and
`s` is a constant. The sum may
also add a bias, and `s` may multiply either product or divide it. Export
refuses a program with no such sum, and one whose logits read `w`, `a` or
`b` anywhere else, since the merged model would then compute something else.
The reference model of a [DPO loss](#training-on-preferences-dpo) can read
`w` as it was before training.
The file is f32, as without `--merge-lora`. `--weights bf16` stores it in half
the space, as most models are published.

A separate run trained the LoRA params for 10 steps at 1e-3 with
`--seed 1` and exported them with `--merge-lora`. With SmolLM2's
`config.json` and tokenizer files next to it, transformers loaded the
file as `LlamaForCausalLM`. On 4x128 tokens of the held-out text its f32
logits were within 1.3e-4 of those of `lora.frugl` with the checkpoint,
and within 1.5e-4 of `smollm2.frugl` with the merged file. The largest
logit is 38.4, and the LoRA update moved the logits by up to 10.95 from
the downloaded model's. At temperature 0, transformers' `generate` wrote the
same 40 tokens after "ROMEO:" as `frugl sample` with either program. The export took 0.8 s on a fanless MacBook Air (M4, 16 GB).

The rank-16 LoRA on all seven linear layers was checked within frugl,
after its 20 steps above. `--merge-lora` merged 210 updates, 7 in each of
the 30 layers. On 128 tokens of the held-out text, the f32 logits of
`smollm2.frugl` with the merged file were within 3.3e-4 of those of
`lora16.frugl` with the checkpoint, where the largest logit is 39.2.
Greedy decoding wrote the same 40 tokens after "ROMEO:" with both. The
tests check the same for small Llama, Qwen2, Qwen3 and Gemma 3 models.

Not checked yet: LoRA on other models with their weights, a run longer
than 20 steps and the merged file of the seven-layer LoRA in
transformers. [Use your model in Ollama](#use-your-model-in-ollama) has
what was checked in Ollama.

### Save only what trained

LoRA changes only a small part of a model, so frugl saves only that part.
There are two kinds of files. A checkpoint lets the run go on later:

```
frugl train examples/lora/lora.frugl --tokenizer examples/lora/tokenizer.json --save lora.ck
frugl train examples/lora/lora.frugl --tokenizer examples/lora/tokenizer.json --load lora.ck --save lora.ck
```

The second command goes on after the step that the first one ended with, with
its optimizer state and the next batches of the data. Do this after Ctrl-C too,
or give `--steps` and run the second command as often as you like. For a free
GPU with a time limit pick `--steps` so that each part ends before it and copy
`lora.ck` to a place that stays.

When you are done training, or for other tools, give `--save` a name that ends
in `.safetensors`. That file has no optimizer state:

```
frugl train examples/lora/lora.frugl --tokenizer examples/lora/tokenizer.json --load lora.ck --save examples/lora/learned.safetensors
```

`frugl sample`, `frugl chat`, `frugl serve`, `frugl score` and `frugl export`
load either file with `--load`. This works for every program with a `freeze`
line and `model ... from`, not only for LoRA.

This is rank-16 LoRA on all seven linear layers with AdamW:

| | checkpoint `.ck` | `.safetensors` | the whole model in f32 |
| --- | --- | --- | --- |
| SmolLM2-135M | 59 MB | 20 MB | 538 MB |
| Qwen3-8B | 524 MB | 175 MB | 33 GB |

- Keep the model you started from. frugl reads the frozen weights from the
  file that the program names in `model ... from`. It stops with an error if
  that file is missing. It also compares 64 values at each of 16 places spread
  evenly over every tensor from its first value to its last. Tensors of up
  to 1,024 values are compared whole. If a value differs it stops. A small
  edit between those places is not noticed. Do not save another run to the
  name of that file, or what you trained on it no longer loads.
- Keep the program too. The files do not load with another rank and no run
  resumes with an optimizer that keeps other state. frugl does not notice a
  changed `ALPHA`.
- A checkpoint knows how its run stored the frozen weights, such as in q4, so
  the model you load is the one that trained. For a `.safetensors` file pass
  the same `--weights` as in training.
- To start a new program from a fine-tuned model write the whole model with
  `frugl export my.frugl --load my.ck -o whole.safetensors` and name that file
  in `model ... from`.

The LoRA params have the names that
[PEFT](https://huggingface.co/docs/peft) uses. PEFT reads a folder with two
files, so save to `adapter_model.safetensors` in a folder of its own and
frugl writes `adapter_config.json` next to it. A checkpoint becomes the same two
files:

```
frugl export examples/lora/lora.frugl --load lora.ck -o adapter/adapter_model.safetensors
```

The config names the model that the program starts from, so you can talk to the
adapter right away with `frugl chat adapter`.

PEFT 0.22.0 loaded a LoRA of
Qwen3-0.6B and gave frugl's logits to within 3e-5 in f32 for the last token
of 8 prompts. For tiny Llama, Qwen2, Qwen3 and Gemma 3 models with random
weights they were within 1e-7. Not checked yet: the files in vLLM.

llama.cpp takes the adapter as a GGUF file next to that of the model, so one model can have
several. `--gguf` without `--merge-lora` writes it, for the models that
[GGUF export](#which-models-it-takes) takes:

```
frugl export my.frugl --load my.ck --gguf --base model.gguf -o adapter.gguf
llama-server -m model.gguf --lora adapter.gguf
```

`--base` is the file that the adapter will run on, in any size such as Q4_K_M. frugl reads only the
names and shapes of its tensors and stops if the adapter does not fit. Most models work without
`--base`. A LoRA on the Gated DeltaNet of a Qwen 3.5 needs it, since newer files have one tensor
`attn_qkv_gate` where files from before November 2026 have `attn_qkv` and `attn_gate`. The adapter is f32.
frugl does not write one for the experts of a mixture.

For a tiny Llama and a tiny Qwen 3.5 with random weights llama.cpp gave the logits of the merged model to
within 3e-5 of their size, with both kinds of Qwen 3.5 file. The adapters moved the logits by 16% to 65%.

### Several adapters in one step

[adapters.frugl](../crates/frugl-train/tests/models/adapters.frugl) trains
four LoRA adapters of SmolLM2-135M at the same time, such as one for each
customer or four settings to compare. Each has its own text and its own
learning rate. It ends with the params that it gets when it trains alone from
the same start on the same rows in the same order. A
[test](../crates/frugl-train/tests/adapters.rs) checks this bit for bit with
the portable GEMM.

Make a new folder with one text for each adapter, `a.txt` to `d.txt`. Then in
that folder:

```
curl -fL -O "https://huggingface.co/HuggingFaceTB/SmolLM2-135M/resolve/main/{config.json,model.safetensors,tokenizer.json}"
curl -fL -O "https://raw.githubusercontent.com/ambujone/frugl/main/crates/frugl-train/tests/models/{adapters.frugl,adapters.py}"
pip install numpy safetensors
for k in a b c d; do frugl encode $k.txt --tokenizer tokenizer.json -o $k.bin; done
python3 adapters.py pack a.bin b.bin c.bin d.bin
frugl train adapters.frugl --save learned.safetensors
python3 adapters.py split learned.safetensors
```

`pack` writes `train.safetensors` and keeps the last tenth of each text for
the held-out loss in `val.safetensors`. Each text needs more than 1280 tokens.
The longest one sets the number of rows and the rows of a shorter one repeat,
so all adapters train to the end.

`split` writes `adapter-0.safetensors` for `a.txt`, `adapter-1.safetensors`
for `b.txt` and so on. The program that `frugl new` writes for one adapter
reads each of them:

```
frugl new config.json --lora 8 -o one.frugl
frugl sample one.frugl --load adapter-0.safetensors --tokenizer tokenizer.json --prompt "Hello"
```

To give a program of your own several adapters, change these lines of what
`frugl new config.json --lora 8` writes:

```rust
const K = 4;                           // adapters
const ROWS = 4;  const T = 128;        // rows for each adapter and tokens in a row
const B = K * ROWS;

  param q_lora_a:    f32[L, K, RANK, C]  = normal(0.02);
  param q_lora_b:    f32[L, K, QC, RANK] = zeros;

fn lora[I, O](x: f32[B, T, I], a: f32[K, RANK, I], b: f32[K, O, RANK]) -> f32[B, T, O] {
  return ((x.reshape(K, ROWS * T, I) @ a.T) @ b.T * (ALPHA / RANK)).reshape(B, T, O);
}

fn losses(m: Llama, idx: i32[ROWS, K, T], tgt: i32[ROWS, K, T]) -> f32 {
  let each = cross_entropy(forward(m, idx.permute(1, 0, 2).reshape(B, T)), tgt.permute(1, 0, 2).reshape(B, T));
  return sum(mean(each.reshape(K, ROWS * T), 1));
}

  step[M, N](p: f32[K, M, N], g, t) {
    let k = arange(K).reshape(K, 1, 1);
    let lr = where(k == 0.0, 1e-3, where(k == 1.0, 5e-4, where(k == 2.0, 2e-3, 1e-3)));

  data      train = columns("train.safetensors"), val = columns("val.safetensors");
  batch     idx: i32[ROWS, K, T], tgt: i32[ROWS, K, T];
  loss      losses(model, batch.idx, batch.tgt);
```

- `K` is the number of adapters and `ROWS` the rows of each in a batch. Every
  LoRA param has the axis `K` after `L`.
- `lora` multiplies the rows of each adapter by the params of that adapter.
- `losses` adds up the mean loss of each adapter, so the gradient of an adapter
  comes from its own rows. The loss that frugl prints is this sum.
- `step` of the optimizer picks the learning rate by adapter.

Leave `clip_grad_norm` out of such a program. It scales all gradients by one
number, so each adapter would depend on the others.

### QLoRA

QLoRA trains LoRA on a model whose frozen weights are stored in q8 or q4,
the formats that [`--weights`](#commands) gives sampling. With
`--weights q4`, `frugl new --lora` writes this line under `freeze`:

```
  store     q4 for frozen;              // keep the frozen params in 4 bits (QLoRA)
```

It writes such a line for each value that you give, also for bf16, f16 and f32.

`frugl sample`, `frugl chat` and `frugl serve` store the weights of the
program as the line says. `--weights` on these commands and on
`frugl train`, `frugl plan` and `frugl fit` overrides the line for one
run. As for sampling, the weights of matmuls and the token
embedding are quantized in blocks of 32 values with a bf16 scale each,
and the norm weights stay bf16. The backward pass reads each weight
again, with its rows and columns swapped, to compute the gradient of the
matmul's input. It reads the same codes as the forward pass, and the
frozen weights get no gradient of their own. The LoRA params, their
gradients and AdamW state stay f32. The CPU and Metal GEMMs read the codes
as they are stored. CUDA widens them 16 MiB at a time for cuBLAS, q4 to f16
and q8 to f32, since a training step's matmuls have many rows.

The tests train LoRA on the tiny model with q8 and q4 weights. The
interpreter and the C step give the same losses and params, bit for bit,
as a run with f32 weights that starts from the quantized values. Metal
and the CUDA step compiled as C stay within 1e-4 of them.

`frugl fit` plans rank-16 LoRA on all seven linear layers at batch
1x1024 from a model's config.json. These are the smallest plans it finds,
with `--budget 1GiB`:

| rank-16 LoRA, batch 1x1024 | bf16 | q8 | q4 |
|---|---|---|---|
| Llama 3.2 1B | 2.96 GiB | 1.89 GiB | 1.31 GiB |
| Llama 3.2 3B | 7.00 GiB | 4.19 GiB | 2.69 GiB |
| Qwen3 4B | 8.71 GiB | 5.20 GiB | 3.33 GiB |
| Llama 3.1 8B | 16.56 GiB | 9.55 GiB | 5.81 GiB |

On a 16 GB Mac, `frugl fit` fits in 12 GiB. Llama 3.1 8B does not fit
there with bf16 weights, and `frugl fit` says what q8 and q4 give:

```
frugl fit unsloth/Meta-Llama-3.1-8B --task lora
error: unsloth/Meta-Llama-3.1-8B: a rank-16 LoRA fine-tune at batch 1 x 1024 tokens does not fit in 12.00 GiB (3/4 of this computer's 16.00 GiB): the smallest plan is 16.56 GiB, over by 4.56 GiB
...
  with --weights q8 it fits: 11.85 GiB
frugl fit unsloth/Meta-Llama-3.1-8B --task lora --weights q4
unsloth/Meta-Llama-3.1-8B: a rank-16 LoRA fine-tune at batch 1 x 1024 tokens fits in 12.00 GiB (3/4 of this computer's 16.00 GiB): planned 11.59 GiB, 424.11 MiB to spare
  recomputed in the backward pass: ops that cost up to 16 FLOP a byte freed in layers 27-31 and outside the layers, ops that cost up to 256 FLOP a byte freed in layers 0-26
...
```

These are plans. Training Llama 3.1 8B with q4 weights has not been
run yet.

Qwen3-8B ran the README's pirate fine-tune with q4 weights on a free
Kaggle T4 (16 GB). The `qwen3-8b` directory holds the model's
config.json, tokenizer.json, model.safetensors.index.json and weight
files from Hugging Face:

```
frugl new qwen3-8b/config.json --lora 16 --chat --weights q4 -o qwen3-8b/pirate.frugl
cp examples/chat/train.jsonl examples/chat/val.jsonl qwen3-8b/
frugl train qwen3-8b/pirate.frugl --backend cuda --tokenizer qwen3-8b/tokenizer.json --budget 13GiB --steps 30
```

The step at batch 4x128 planned 12.90 GiB in that run and 10.93 GiB since
frugl 0.5.10. The GPU peaked at 13,363 MiB,
which also counts the CUDA runtime. The process peaked at 16,789 MiB of
host memory. The training loss fell from 5.01 at step 1 to 0.92 at step
30. In a second run with `eval every 10` in the program, the loss on
`val.jsonl` fell from 5.68 to 1.28. Asked "Where should I go on holiday?"
at temperature 0, the model answered "Arr, if you're looking for a beach,
the Maldives, Thailand, or the Caribbean. If you prefer mountains, the
Swiss Alps, the Rockies, or the Andes." With bf16 weights the same
fine-tune does not fit in 15 GiB:

```
frugl fit Qwen/Qwen3-8B --task lora --budget 15GiB
error: Qwen/Qwen3-8B: a rank-16 LoRA fine-tune at batch 1 x 1024 tokens does not fit in 15.00 GiB: the smallest plan is 16.91 GiB, over by 1.91 GiB
...
  with --weights q8 it fits: 14.82 GiB
```

A rank-16 LoRA of Qwen3-8B at batch 4x512 plans 6.22 GiB with q4 weights and
`--budget 6.5GiB`:

```
frugl new Qwen/Qwen3-8B --lora 16 --weights q4 --batch 4 --context 512 -o lora.frugl
frugl plan lora.frugl --backend cuda --budget 6.5GiB
```

Frozen weights wait in the memory of the computer when the budget needs it
and their copies to the GPU run while it computes. A program without a budget
gets one from `frugl train --backend cuda` if the step takes more than the
screen and other programs leave free on the card. That budget keeps 512 MiB for
CUDA itself. The run prints that `--budget`, so you can repeat it exactly. The
command that goes on after a stop names it too. If it no longer fits, the run
stops and says so.

Qwen3-14B at batch 1x512 plans 6.98 GiB in all, with 2.93 GiB of weights in
host memory:

```
frugl new qwen3-14b/config.json --lora 16 --weights q4 --batch 1 --context 512 -o qwen3-14b/lora.frugl
frugl plan qwen3-14b/lora.frugl --backend cuda --budget 6.5GiB
```

[Memory planning](memory-planning.md#frozen-weights-in-host-memory) says how
the planner picks them.

The README's pirate fine-tune of SmolLM2-135M-Instruct ran with each
format: `frugl new` with `--lora 16 --chat`, then 100 steps with the C
backend on a fanless MacBook Air (M4, 16 GB). The peak is the peak memory
footprint that `/usr/bin/time -l` reports, and the losses are on
`val.jsonl`. The runs are from before frugl 0.5.10 and the same steps now plan
1.04 GiB, 949 MiB and 885 MiB:

| pirate fine-tune, 100 steps | bf16 | q8 | q4 |
|---|---|---|---|
| step planned | 1.31 GiB | 1.19 GiB | 1.13 GiB |
| process peak | 1.63 GB | 1.50 GB | 1.43 GB |
| held-out loss before training | 3.7370 | 3.7510 | 3.6428 |
| after 50 steps | 1.6432 | 1.6497 | 1.7986 |
| after 100 steps | 1.6456 | 1.6429 | 1.7165 |

Asked "Where should I go on holiday?" at temperature 0, the bf16 run
answered "Arr, choose a port on the open sea, or a small island on the
mainland.", the q8 run "Arr, choose a port on the sea, or a small island
on the mainland." and the q4 run "Arr, choose a port or resort that suits
yer needs, matey." q8 trains like bf16 and q4 costs some, as it does
when sampling, where a small model loses more to q4. The weights are a
small part of this step, so q4 saved only 0.18 GiB of its plan. They are
most of the plan of a large model.

A [checkpoint](#save-only-what-trained) names the format of the frozen
weights. So `frugl chat --load` and `frugl export --merge-lora` use the
quantized model, which is the one the LoRA params learned on.

To answer in 4 bits with what a q4 run learned, keep the LoRA params apart:

```
frugl serve tune.frugl --load tuned.ck --tokenizer tokenizer.json --weights q4
```

The base stays in q4 and the update is added in f32, as in the training
step. Do not round the merged model of a q4 run to 4 bits. A LoRA update
is smaller than a step of the 4-bit grid, and the merged weights lie on
that grid plus the update, so rounding them again removes most of what
the run learned. llama.cpp's Q4_0 rounds by the same rule. If one small
merged file is what you need, `frugl export --ollama` rounds in a way that
[keeps the update](#how-good-the-model-is-there).

Measured on SmolLM2-135M-Instruct with rank-16 LoRA after 300 steps on
the chats of the [support](../examples/support) example, by the replies
to 400 chats kept back that are right as a whole:

| trained on | answers with | right |
|---|---|---|
| bf16 | merged, bf16 | 52.8% |
| bf16 | merged, q8 | 52.2% |
| bf16 | merged, q4 | 44.2% |
| bf16 | merged, Q4_0 in llama.cpp | 45.0% |
| bf16 | q4 base, LoRA apart | 46.8% |
| q4 | q4 base, LoRA apart | 53.0% |
| q4 | merged, bf16 | 52.5% |
| q4 | merged, q4 | 13.2% |
| q4 | merged, Q4_0 in llama.cpp | 12.5% |

A difference of 4 points between two rows is inside the noise of 400
chats.

## Chat

`frugl chat` talks to an instruct model. Give it the model's Hugging
Face id:

```
frugl chat HuggingFaceTB/SmolLM2-135M-Instruct
```

The first time, frugl downloads the files it reads with `curl` to
`~/.cache/frugl/hf/HuggingFaceTB/SmolLM2-135M-Instruct`, or under
`$XDG_CACHE_HOME/frugl/hf` if that is set. Later runs read them from there
without asking Hugging Face. If Hugging Face's own tools, such as
`hf download` or transformers, have already downloaded the whole model to
`~/.cache/huggingface/hub`, or where `HF_HOME` or `HF_HUB_CACHE` puts it, frugl
uses that copy instead. If the download stops, run the same command again and
it picks up where it stopped. Before the weights, frugl downloads the config
and the tokenizer and checks that it can run the model and knows its chat
template. It says how large the weights are and if the model is larger than
your memory, so you can stop there. `frugl serve` checks that the model fits.
frugl checks the downloaded weights against the SHA-256 that Hugging Face
lists for them.

A gated model, such as Llama 3.2, needs an access token. Accept the
model's license on its Hugging Face page, create a token at
https://huggingface.co/settings/tokens and set `HF_TOKEN` to it. If you
have logged in with `hf auth login`, frugl uses that token without
`HF_TOKEN`. frugl also reads `HF_ENDPOINT`, for a mirror of Hugging Face.

A directory with the model's `config.json`, `model.safetensors`,
`tokenizer.json` and `tokenizer_config.json` works too. A directory
comes first when its name is spelled like an id.

Type a message and press Enter. The reply appears as the model writes it.
`/reset` starts the conversation over, `/help` shows the commands and `/exit` or
Ctrl-D ends it. A model that learned labels or fields reads each message by itself.
frugl chat reads one message a line from stdin, so it also answers in a
pipe:

```
$ printf 'What is the capital of France?\nAnd of Italy?\n' | frugl chat HuggingFaceTB/SmolLM2-135M-Instruct --temperature 0
The capital of France is Paris.
The capital of Italy is Rome.
```

Put a text of several lines, such as a receipt, on one line first or each line is
a message of its own: `tr '\n' ' ' < receipt.txt | frugl chat ...`. A line with
`/reset` starts over before the next text.

In a pipe a message that gets no answer, such as one too long for the
model, gets an empty line and the error names its line. The messages after
it get their answers on their own lines. At the end `frugl chat` lists the
lines with no answer and exits with an error.

A model that you trained from nothing on a `.txt` file of questions and
answers needs no tokenizer: `frugl chat mine.frugl --load mine.ck`. It answers
each message on its own and does not read the ones before it. See [From a file
of questions to a chat](from-questions-to-chat.md).

The chat template comes from `chat_template.jinja` or
`tokenizer_config.json`. frugl knows these templates: ChatML, which
SmolLM2, Qwen2.5 Instruct and Qwen2.5-VL use, Qwen3-VL's, Qwen3's, Qwen 3.5's, Qwen 3.6's, Qwen
3.8's, Qwen 4's, that of Llama 3 and 3.2 Instruct, Gemma 3's, that of Gemma 4, that of Mistral 7B Instruct v0.3, Nanbeige 4.3's, MiniCPM5's, LFM3's, those of Granite 3.3 and Granite 4.2, Inkling 2's, ZAYA1.5's, SmolLM3's, that of OLMo 2 Instruct, Muse Glimmer 1.5's and Nemotron 3's, which Nemotron-3-Nano-4B, Nemotron Cascade 3 and Dory 2.0 use. Another template is an error.
frugl writes the template in Rust instead of running its Jinja code, and its
tokens are those of transformers' `apply_chat_template` on 10 conversations
for each of SmolLM2-135M, Qwen2.5-0.5B, Qwen2.5-VL-3B, Qwen3-VL-2B, Llama 3.2
1B and Llama 3 8B Instruct, on 27 for Qwen3-0.6B, on 26 for each of Qwen3.5-0.8B, Qwen3.6-27B
and Qwen3.8-27B, on 13 for gemma-3-270m-it, on 24 for each of gemma-4-E2B-it, gemma-4-12B-it and gemma-4-E4B-it-MLX-4bit, whose template is an earlier one, on 18 for each of Nanbeige4.3-3B and LFM3-1.7B, on
15 for Mistral-7B-Instruct-v0.3, on 14 for Muse-Glimmer-1.5-30B, on 34 for
each of NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16, NVIDIA-Nemotron-3-Nano-4B-BF16 and Nemotron-Labs-Cascade-3-30B-A3B, on 10 for each of granite-3.3-2b-instruct and OLMo-2-0425-1B-Instruct, on 35 for
granite-4.2-3b and on 16 for each of SmolLM3-3B and MiniCPM5-2B and on 21 for ZAYA1.5-8B-Diffusion. With a SentencePiece tokenizer, they were
checked on NeuralHermes-2.5-Mistral-7B, a ChatML fine-tune of Mistral: the
tokens and masks are those that transformers' `PreTrainedTokenizerFast`
gives. Llama 3.2's template writes today's date into the system message in
transformers. frugl writes the date the template falls back to, 26 Jul 2024,
so the tokens do not change from day to day. The check gave transformers
that date. The templates of Granite 3.3 and SmolLM3 write today's date too and
frugl writes the day of the model's release: April 16, 2025 for Granite 3.3 when
you give no system message and 08 July 2025 for SmolLM3.

Qwen3 can think before it answers. frugl turns thinking off, as
`enable_thinking=False` does in transformers: the start of a reply ends
with an empty think block, `<think>\n\n</think>\n\n`, and the replies
before the last user message are written without their think blocks. A
fine-tune learns the reply after the empty block, or the whole think block
when a reply in the data has reasoning in `<think>` tags. Templates whose
replies always start with `<think>`, as those of QwQ and Qwen3's Thinking
models do, are an error.

Qwen3's template also writes tools. The tools go in the system message,
each as the JSON text that transformers' `tojson` writes, which is
Python's `json.dumps`. A reply's tool calls follow its content, each a
`<tool_call>` block with the tool's name and its arguments. Arguments
given as a string, as OpenAI's API gives them, are written as they are.
The results of tools, messages with the role `tool`, become one user
message with each result in `<tool_response>` tags. For Qwen3-0.6B the
tokens and masks are those of transformers on 9 conversations with
tools.

Qwen 3.5's template writes tools too, but a call is a
`<function=get_weather>` block with one `<parameter=city>` block for each
argument. frugl turns thinking off for these models as well. Other templates
refuse tools, tool calls and their results.

Qwen 3.6's template is Qwen 3.5's except that arguments that are not text
are written as JSON, such as `true` in place of `True`.

Qwen 3.8's template writes arguments as Qwen 3.6's does. Every reply keeps
its empty think block, so `frugl chat` reads only the new message at each
turn. An empty system message is left out. A think block in a reply of your
data stays in the text after the empty one, as in transformers.

Qwen 4's template writes tools and their calls too, with thinking off. Its
tokens are those of the encoder that Qwen ships with the model, which splits
each message into tokens apart from the template around it. So text such as
`<|im_end|>` in a message stays text. The tokens and masks are those of
that encoder on 30 conversations.

Nemotron 3's template writes tools and calls as Qwen 3.5's does, with each
tool in tags such as `<name>` and `<parameter>` in place of JSON. frugl turns
thinking off, so a reply starts with `<think></think>`. The block stays in
every reply, so `frugl chat` reads only the new message at each turn. Granite
4.2's template is the same with each tool as a line of JSON.

Gemma 3's template has no system turn. It puts the system message at the
start of the first user message, followed by a blank line. After the
system message the roles must go user, assistant, user and so on: frugl
refuses other orders, as the template does in transformers. A reply ends
at `<end_of_turn>`.

```
frugl chat gemma-3-270m-it
```

Gemma 4's template writes the system message as a turn of its own and ends
each turn with `<turn|>`. frugl turns thinking off, as transformers does
unless you set `enable_thinking`, and leaves the thoughts in `<|channel>`
blocks out of the replies it writes. The templates of the larger Gemma 4
models start a reply with an empty thought and so does frugl.

Mistral 7B Instruct v0.3's template writes each user message between
`[INST]` and `[/INST]`, and nothing starts a reply, so the model writes
a space before the content of its reply. frugl leaves that space out of
the replies it shows and sends. The template puts the system message at
the start of the last user message, followed by a blank line. So in a
chat each turn moves it, and the model reads the conversation again from
the turn before. A conversation that ends with a reply, as those to
fine-tune on do, has no system message in the template's text. The roles
must alternate as with Gemma 3, and only the first message may be a
system message. The templates of Mistral 7B Instruct v0.1 and v0.2,
which write `[INST]` as text, and those of later Mistral models are an
error.

Muse Glimmer 1.5's template starts every conversation with a system message
of its own and puts yours in it. In transformers it also writes today's date
there. frugl leaves the date out, so the tokens do not change from day to day.
The model can write messages to itself before it answers. frugl
starts each reply as a message to the user, so it answers at once.

The model keeps a KV cache of the conversation, so each turn reads only
the new message. With a model directory the model reads at most 1024
tokens, or `--context`. A program reads its `T`. When the conversation no
longer fits, frugl leaves out the oldest exchanges and says so.
`--temperature` is 0.2 unless set, `--tokens` caps a reply at 512 tokens
and `--system` replaces the template's system message.

### An adapter that you trained in the cloud

PEFT and Unsloth save a LoRA adapter as a folder with
`adapter_model.safetensors` and `adapter_config.json`. Give frugl the folder:

```
echo "What is the capital of France?" | frugl chat my-adapter
frugl serve my-adapter
```

frugl reads the base model, the rank, the scale and the layers from
`adapter_config.json`. The base model downloads the first time, as any model
that you name by its id. If the folder has a `tokenizer.json`, frugl uses that
tokenizer and its chat template.

frugl runs LoRA and rsLoRA on the attention, the MLP and the LM head of the
Llama, Qwen, Mistral, Granite, SmolLM3 and OLMo 2 models that `frugl new` writes and on
those of [Nemotron 3](#nemotron-3-and-cascade-3). It runs an adapter
exactly or stops with the reason, such as DoRA or a trained embedding. Merge
such an adapter with the tool that trained it, such as PEFT's
`merge_and_unload()`, save the model with its tokenizer and give frugl that
folder. If the config names no base model or one ending in `-bnb-4bit`, the
error says what to write in its place.

To train the adapter further on your own conversations, write its program and
put `train.jsonl` and `val.jsonl` [next to it](#fine-tuning-on-conversations):

```
frugl new my-adapter --chat -o my.frugl
```

It prints the command that trains, with the paths of the adapter and the
tokenizer. Save to a folder of its own and the result is an adapter again, which
frugl and PEFT both load:

```
frugl train my.frugl --load my-adapter/adapter_model.safetensors --tokenizer ~/.cache/frugl/hf/HuggingFaceTB/SmolLM2-135M-Instruct/tokenizer.json --save better/adapter_model.safetensors
frugl chat better
```

### Questions about a picture

Qwen 3.5 models also read pictures. `--image` shows one with your first
message:

```
frugl chat Qwen/Qwen3.5-0.8B --image photo.jpg
```

You can ask more about the same picture and show another one with
`/image other.jpg`, which goes with your next message. On most terminals you
can drop the file on the window after `/image`. Give `--image` several times
to ask about several pictures at once.

frugl reads JPEG and PNG files of up to 50 million pixels. It turns a phone
photo the right way up as the file says. Like transformers it leaves out
transparency: a transparent pixel shows the colour it has without it, which
can be black. A PNG with 16 bits a sample keeps the high byte of each. Pillow
does the same but for grey, where it gives white for every value above 255.
frugl cannot read HEIC, WebP or GIF and says so. Save such a picture as a JPEG
first. An iPhone saves HEIC files unless you choose Most Compatible in Settings
under Camera, Formats.

A picture takes one token for every 32 x 32 pixels and at most 1,024 tokens,
which is about a million pixels. frugl makes a larger one smaller and says so.
`--image-tokens N` sets another limit, up to 16,384. A higher one helps with
small print and takes longer, since the model looks at the whole picture before
its first word. With `--image` the context is 4 times that limit unless you set
`--context`. A conversation that gets longer leaves out its oldest exchanges
with their pictures.

The part of the model that reads pictures is in memory only while it reads
one. Its weights are in bf16 with every `--weights`. It runs with the C, Metal
and CUDA backends. The interpreter refuses pictures. Only Qwen3.5-0.8B
[was checked](#pictures-with-qwen-35). The larger ones and Qwen3.8-27B have such
a part too, so frugl also takes pictures for them. Other models refuse a
picture.

### Train on your scanned pages

**A small model reads your receipts, forms and scans the way you want them.** One that learned
from 100 receipts got 125 of 143 fields right on 39 that it never saw. Before the
training it was 90. No page leaves your computer. Put your PNG and JPEG files in a folder
and add a table with the name of each file and a column for each field:

```
file,date,total
0001.jpg,2026-12-03,45.50
0002.jpg,2026-12-04,12.00
```

Save it as `answers.csv` in the same folder and give the folder to frugl:

```
frugl new receipts --job fields -o my-receipts
```

frugl looks at every picture first and names the line of each one that it cannot read. It
keeps some receipts back and prints the commands with your names:

```
frugl train my-receipts
frugl score my-receipts
frugl chat my-receipts --image new.jpg < my-receipts/question.txt
```

A column such as `accepted` with yes and no keeps the refused rows out. Name your fields then:
`--label date --label total`.

`frugl score` counts the fields that are right on the receipts it kept back, before and after
the training. With an NVIDIA GPU add `--backend cuda` to each line. The model is
inclusionAI/Uni-Merge-Qwen3.5-0.8B-DomainMix-16in1, created on December 24, 2026 under
the Apache 2.0 license. `--model` takes any other Qwen 3.5 model without experts.

**Your own questions and answers.** To ask about several pictures at once or to teach other
answers than fields write the program and the conversations yourself. Get the model with
`frugl download`, go to the folder that it prints and write a program with room for a whole
A4 page:

```
frugl new config.json --chat --images --lora 16 --batch 1 --context 2688 -o pages.frugl
frugl plan pages.frugl --backend cuda --budget 8GiB
```

A step on a whole A4 page at 150 dpi plans in 7.90 GiB of GPU memory. Write a line for each
page in `train.jsonl` and keep some for `val.jsonl`. A line shows the page and gives the
answer that you want:

```
{"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "pages/0001.png"}}, {"type": "text", "text": "Read the receipt."}]}, {"role": "assistant", "content": "{\"total\": \"45,500\"}"}]}
```

The path starts at the folder of the `.jsonl` file. The pages are JPEG or PNG files and a
message can hold several of them with text between them. Train and ask about a new
page:

```
frugl train pages.frugl --tokenizer tokenizer.json --save pages.ck --image-tokens 2304 --backend cuda --budget 8GiB
echo "Read the receipt." | frugl chat pages.frugl --load pages.ck --tokenizer tokenizer.json --image new.png --image-tokens 2304
```

`frugl serve` takes the same program with `--image-tokens`, so
[your app can send it pages](#pictures).

A page takes one token for every 32 x 32 pixels: A4 at 150 dpi is 39 by 55 tokens, 2,145
in all. `--image-tokens` is the most that a page may take, 1,024 unless you set it. A larger
page is made smaller and the run says how many were. Use the same number to train, to
score and to ask. Give the context `T` room for the page, the
question and the answer. frugl reads the pages before the first step and keeps
what the model saw in the memory of the computer, 4 KiB for each token of a page with the
0.8B. LoRA teaches the text model. The part that reads the picture stays as it is.

The gradients on receipts are those of PyTorch and transformers to 4.6e-5 of their norm. The
generated C trains with the same bits as the interpreter if both use the portable GEMM.

<sub>The 125 of 143: receipts of [CORD v2](https://huggingface.co/datasets/naver-clova-ix/cord-v2)
by Clova AI (CC BY 4.0) and a program of `frugl new --chat --images` with a question of its
own, as in the second part here. It took 100 steps on a processor with one receipt each and
at most 512 tokens for a picture,
[counted by a program](../bench/marks/learn-receipts.md).</sub>

### Fine-tuning on conversations

[Fine-tune an LLM on your chats](fine-tune-on-your-chats.md) has the commands. Here is what happens in
them.

[examples/chat](../examples/chat/chat.frugl) teaches SmolLM2-360M-Instruct
to answer like a pirate with LoRA. Its `train.jsonl` holds 207 short
conversations and `val.jsonl` 40 more with other questions, all written
for this example. Each line is one conversation in the format of OpenAI's
chat API:

```
{"messages": [{"role": "user", "content": "What is the capital of France?"}, {"role": "assistant", "content": "Arr, the capital of France be Paris, matey, a fine port on the River Seine."}]}
```

The [page on chats](fine-tune-on-your-chats.md) has the data format with tools and the table of
settings from TRL and PEFT. The loss counts a reply's tool calls but not the results of the tools. As in
transformers, the templates of Qwen3, Qwen 3.5 and Qwen 3.6 write a reply that calls tools and is not the
last message without the empty think block that the model read before it.

The program is the one `frugl new --chat` writes for the model, with the
LoRA lines of [examples/lora](#lora). `--chat` reads conversations as data
and writes a loss that counts only the replies:

```rust
  data      train = tokens("train.jsonl", B, T),
            val   = tokens("val.jsonl", B, T);
  loss      sum(cross_entropy(forward(model, batch.idx), batch.tgt) * batch.mask) / sum(batch.mask);
```

`frugl train` writes each conversation with the chat template, so it
needs `--tokenizer` and the `tokenizer_config.json` next to it. Each row
of a batch is one conversation. A longer one is cut at T + 1 tokens and a
shorter one is padded. Conversations are not packed into one row.
[`batch.mask`](language.md#the-train-block) is 1 for the targets in the
replies, including the token that ends each reply, and 0 for the rest:
the system and user messages, the template's own tokens and the padding.
So the model learns to answer, not to write the questions.

Start from an instruct model, such as Qwen/Qwen3-0.6B. A base model such as
Qwen/Qwen3-0.6B-Base may never have learned the token that ends a reply.
LoRA cannot teach it that token and `frugl train` says so before the first
step.

Each conversation is used once before any comes again. Then the next pass has
a new random order. If the last few do not fill a batch, others of the same
pass fill it.

Padding takes as long as real tokens, so a batch holds conversations of about
the same length and the step reads only as many tokens as they need. frugl
picks up to 3 lengths below T from your data. It compiles a step for each one
that saves more time than compiling it takes and prints the lengths. These
steps share the memory of the step for T, so the plan and the budget stay as
they are. `lines` data works the same way. For the replies of
[GRPO](#training-with-a-reward-grpo) frugl picks up to 5 lengths from your
prompts and the most tokens of a reply. With causal attention, evaluation reads
only as many tokens as your longest held-out row needs. A step with dropout or
without a causal mask reads rows of T tokens.

Download the model's files to `examples/chat`, then talk to the model,
fine-tune it and talk to the result:

```
curl -fL --retry 5 --retry-all-errors --fail-early -C - -o "examples/chat/#1" \
  "https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct/resolve/main/{model.safetensors,tokenizer.json,tokenizer_config.json}" &&
frugl chat examples/chat/chat.frugl --load examples/chat/model.safetensors --tokenizer examples/chat/tokenizer.json
frugl train examples/chat/chat.frugl --tokenizer examples/chat/tokenizer.json --save pirate.ck
frugl chat examples/chat/chat.frugl --load pirate.ck --tokenizer examples/chat/tokenizer.json
```

This run was on a fanless MacBook Air (M4, 16 GB) with other jobs
running. The loss on the 40 conversations of `val.jsonl` was 3.4223
before training, 1.5178 after 50 steps and 1.3014 after 100. Compiling
the step took 44 seconds, the 100 steps 1.7 minutes and the process
peaked at a 2.58 GB memory footprint, as `/usr/bin/time -l` reports it.
The step planned 2.04 GiB, since the frozen weights stay in bf16. It plans
1.64 GiB since frugl 0.5.10.

These questions are from `val.jsonl`, each asked on its own at
temperature 0. Before:

```
> How many legs does a dog have?
I'm sorry, but as a text-based AI, I don't have the ability to provide real-time information or answer questions about specific animals. I'm here to assist with text-based questions and provide general information.
> What is the largest country by area?
The largest country by area is Russia. It is the largest country in the world by land area, covering an area of approximately 17,075,400 square kilometers.
> What is the capital of England?
I'm sorry, but as a text-based AI, I don't have the ability to provide geographical information. I recommend using a map application or a search engine to find the capital of England.
```

After:

```
> How many legs does a dog have?
A dog has four legs, matey.
> What is the largest country by area?
Russia, matey, with an area of 17 million square kilometers.
> What is the capital of England?
London, matey, a fine city on the River Thames.
```

A small model also loses some facts this way. Before training it said
William Shakespeare wrote Hamlet. After, it answered "Hamlet's a tale
from the sea, matey, and not a pirate's matey." With SmolLM2-135M-Instruct
(change `C`, `L`, `NH`, `NKV` and `H` to its sizes), the 100 steps took
49 seconds and peaked at 1.37 GB, and the loss fell from 3.7370 to
1.5284. It learned the style too, but more of its answers were wrong:
"Six colors, matey" for the colors of a rainbow.

`frugl chat` with a program reads the conversation through its `T`
tokens, 128 here, so a chat with the tuned model holds a few short
exchanges before it leaves out the oldest. A larger `T` needs more memory
and makes the steps with long chats slower.

### Did it learn?

`frugl score` asks the trained model the questions of `val.jsonl`, which it
did not train on, and counts its right answers:

```
frugl score job.frugl --load learned.safetensors
```

```
49 of 54 right
always "play": 8 of 54
before training: 0 of 54. It had not learned your answers yet.
Most frequent mistakes, as right answer -> given answer:
  question -> news: 1
  news -> question: 1
  question -> calendar: 1
  email -> question: 1
  play -> home: 1
It learned: 41 more right than always answering "play" and 49 more right than the model before training.
It is still wrong on 5 of 54.
```

That is SmolLM2-135M-Instruct after 200 steps with `--lora 16` on 200 of the
[254 requests](../examples/requests) to a home assistant. The other 54 were its
test. It is one run with one seed.

- `always` is the count of a model that gives the most common answer of
  `train.jsonl` to everything. If yours is not clearly better it has not learned
  the job. `frugl score` says so.
- `counting words` is there if the answers are labels or a few that come again. It is
  the count of a plain method that learns only from the words and pairs of words in
  `train.jsonl`, next to the count of your model and its gain in points. If it gets as
  many right as your model, these questions do not show that the job needs a model.
  frugl leaves it out for a file so large that the count would take long.
- `before training` is the model as it was before it learned from your rows, so 0 is
  normal. `--no-untrained` leaves it out and takes about half the time.
- An answer is right if it is the same as in the file but for capitals, the
  spaces around it and a period at its end. JSON objects are compared by their
  values and each field also gets a count of its own.
- Questions that are also in the training file get a warning and a count without
  them. A question that is too long for the model counts as wrong and is named
  with its line.
- Questions that are nearly the same as one in the training file get a count without
  them too. Such a pair shares 7 of 10 of its words and has the same answer.
- `It is much worse on "refund" (0 of 7 right)` names a label that the model gets wrong
  far more often than the others.
- `The test has too few rows of 2 labels` names the labels with fewer than 5 questions. Add
  rows with them to your file and train again or give frugl a larger test with `--test FILE`.
- If most right answers are sentences you see the first five to read, as the same
  answer in other words counts as wrong.
- `--last FOLDER` asks the version before this one too and says which of its mistakes are gone, which are
  still there and which are new. Make the new version with `frugl new DATA --last FOLDER` and no version
  learns the test of the other.
  [The steps](train-on-your-spreadsheet.md#make-the-next-version-and-see-if-it-is-better)
- `--test FILE` takes other questions, also as a table (CSV) with a question and its
  answer in each row. Answers that a column `accepted` refuses are left out. `-o FILE` writes every question with its answers as JSON lines.

**Show it to your boss with one page.** Add `--page report.html` and frugl writes one small HTML
file: how many answers are right and how sure that is, next to the way you work today, what the
model can do alone and what goes to a person, every wrong answer, the time, the memory and what a
million cases cost at your prices. It loads nothing and sends nothing.

```
frugl score job.frugl --load learned.safetensors --page report.html --other today.csv
```

`--other` takes the answers of the tool that you use now, a file like that of `--test`.
[Make the page for tickets, orders and invoices](../examples/score-page).

#### How many texts can it answer alone?

`frugl score --wrong 5` tells you how many of 100 texts your model can sort without a person if at
most 5 of 100 of those answers may be wrong. It works for a model that sorts texts into labels:

```
frugl score mail --wrong 5
```

- The model gives each label a probability and picks the likeliest. How sure it is of that label is
  its share of the probability of all labels.
- frugl tries ten cut-offs on the rows kept back, from the surest 10 of 100 up to all. For each it
  counts the wrong answers and works out how many can be wrong at most on new texts, with the exact
  bound of Clopper and Pearson. Each cut-off gets a tenth of the risk (Bonferroni), so all ten lines
  hold together with 90% confidence and you can pick any of them after you saw the table.
- The promise is for new texts of the same kind as the rows that it was tested on. Give it your
  newest ones with `--test FILE`. Rows that are also in the training file, or nearly, do not count.
  A text that comes again counts once.
- If you trained several times and kept the model that did best on these rows, test it on others with
  `--test FILE`. The rows that chose the model make it look better than it is.
- The promise is about the share over many new texts. A short list can have a few more wrong answers
  by chance.
- With too few rows it says `Not enough data`, about how many rows it takes, and sends every text to
  a person. For 5 of 100 it takes 90 or more kept rows without a wrong answer, so a file of about 900
  rows, as frugl keeps a tenth back. With fewer give it more labelled rows with `--test FILE`.
- `Counting words` is the same promise for the plain method that needs no model.
- With `--page` the model writes its answers and is as sure of each as it was likely to write it. That
  works for fields too, and the counts can differ from those of `--wrong` without a page.
- `--sort NEW.csv -o SORTED.csv` sorts new texts by the cut-off. `frugl predict` gives every text its
  label, sure or not. `--text COLUMN` names the column with the texts. A text that is empty or too
  long for the model goes to a person. If your training texts all have the same words before or after
  them, put those around each new text too. frugl stops and names them if one is missing.
- `frugl app SORTED.csv` shows that table in your browser with the texts for a person first.
- `-o FILE` without `--sort` writes how `sure` the model is of each answer.

**A model that makes up values is caught in one line.** In a test with planted faults on
two public data sets frugl named it in 20 of 20 runs and raised no false alarm in 20 clean
ones. Score a model that you made with `--job fields`:

```
frugl score tables
```

```
50 of 69 right
before training: 0 of 69. It had not learned your answers yet.
1 test question is nearly the same as one in tables/train.jsonl (line 38 of tables/val.jsonl). On the 68 new ones it has 49 right.
Each field on its own:
  kind: 65 of 69 right, always "restaurant": 24
  people: 66 of 69 right, always "": 32
  city: 63 of 69 right, always "": 46
  cuisine: 64 of 69 right, always "": 63
  time: 66 of 69 right, always "": 45
Fields with no value: 203 of 209 left empty. With a value: 121 of 136 right
```

That is most of what it prints for SmolLM2-135M-Instruct after 150 steps on 629 requests for
a table from the [SNIPS data](https://github.com/sonos/nlu-benchmark) (CC0). `Fields with no
value` counts how often the model leaves a field empty when the text does not have it. If it
fills in far too many, the line ends in `It fills in fields that should be empty`.

A tiny model that learned from [`lines`](from-questions-to-chat.md) is scored
the same way with a `.txt` file. If its program keeps no lines back it is asked the
lines it trained on. That shows if it learned its file and says nothing on other
questions. A program that learned running text with `tokens` has no right answers.
For that `frugl score` prints the loss on its `val` text next to the loss of a
table that guesses each letter from the one before it.

### Teach a model facts from your own text

The pirate learns a style and 100 steps are enough for that. Facts need more. These
runs taught 100 invented facts about an island to SmolLM2-135M-Instruct, the model of
the [quick start](../README.md#try-it-in-5-minutes). The 20 test questions use other
words than the training does:

| What it learned from | Steps | Island questions right | Everyday questions right |
|---|---|---|---|
| nothing yet | 0 | 0 of 20 | 3 of 5 |
| 90 facts with one question each | 100 | 4 of 20 | 1 of 5 |
| 100 facts with one question each | 400 | 11 of 20 | 1 of 5 |
| 100 facts with three questions each | 400 | 16 of 20 | 1 of 5 |
| the same with 30 everyday questions | 400 | 12 of 20 | 3 of 5 |

Each row is one run with one seed.

1. **Turn each fact into three questions** with the same short answer. Each one is a
   line of `smol/train.jsonl`:

   ```
   {"messages": [{"role": "user", "content": "What is the inn called?"}, {"role": "assistant", "content": "The Sleepy Otter."}]}
   {"messages": [{"role": "user", "content": "Tell me the name of the inn."}, {"role": "assistant", "content": "The Sleepy Otter."}]}
   {"messages": [{"role": "user", "content": "Where can I sleep in Tarn Hollow?"}, {"role": "assistant", "content": "The Sleepy Otter."}]}
   ```

2. **Put every fact in `train.jsonl`.** The model does not learn a fact that is just in
   `val.jsonl`. Fill `val.jsonl` with about 10 of the same facts asked in yet other
   words.
3. **Add everyday questions** if the model has to keep what it knew. Without them it
   said that a dog has 16 legs. The runs above had 30 of them twice in the file. In the
   same number of steps it then learned fewer of the island facts.
4. **Train for more steps.** A step reads 4 chats, so 400 steps go about 5 times
   through a file of 300. That took 4 to 6 minutes on a busy M4 MacBook Air:

   ```
   frugl new smol/config.json --lora 16 --chat -o smol/my.frugl
   frugl train smol/my.frugl --tokenizer smol/tokenizer.json --steps 400 --save my.ck
   ```

5. **Ask it.** Put `/reset` between two questions so that each one starts a new chat:

   ```
   printf 'What is the name of the hotel?\n/reset\nWho steers the ferry?\n' |
     frugl chat smol/my.frugl --load my.ck --tokenizer smol/tokenizer.json --temperature 0
   ```

   ```
   The Sleepy Otter.
   Odda Merrin.
   ```

A wrong answer sounds as sure as a right one. The model with 16 of 20 said that the last
ferry leaves in the morning. Do not trust a model this small where a wrong answer does
harm.

To teach a model to go on with a text and not to answer questions, leave out `--chat`.
That program reads token files, which `frugl encode` writes from a `.txt` file.
[LoRA](#lora) shows the commands. The text in `val.bin` needs more tokens than `T`,
which is 128.

### Many replies to a file of prompts

`frugl sample --prompts` draws replies to the prompts of a JSONL file, so
that a checker can score them, for example before and after a
fine-tune. Each line holds `messages` that end with a user message, or a
`prompt` string, which becomes one user message, and maybe an `id`:

```
{"id": "dog", "prompt": "How many legs does a dog have?"}
{"id": "uk", "messages": [{"role": "system", "content": "Answer in one line."}, {"role": "user", "content": "What is the capital of England?"}]}
```

With the pirate checkpoint from above:

```
frugl sample examples/chat/chat.frugl --load pirate.ck --tokenizer examples/chat/tokenizer.json --prompts prompts.jsonl --samples 8 --temperature 1 --tokens 100 -o replies.jsonl
```

frugl writes each prompt with the chat template, draws 8 replies to it,
up to 16 at a time in rows of the model, and writes one JSON line for
each reply, in order:

```
{"line":1,"id":"dog","try":0,"seed":0,"end":"stop","text":"...","tokens":[...]}
```

Each group of rows is written as soon as it is done, and stderr says how
many replies are done, so a run that stops keeps the replies it finished.
`line` is the prompt's line in the file and `try` counts its replies
from 0. Reply `k` of the whole file draws with seed `--seed + k`, so the
same seed gives the same replies. `end` is `stop` when the reply ended at
the token that ends a message, which `text` and `tokens` leave out, and
`length` when it reached `--tokens` or the end of the context. At the end
stderr says how many replies were cut off like that. Prompts too long to
leave room for a reply are an error before the first one is asked, with
their lines.

If the folder that `frugl new --job` wrote has a `system.txt`, the model
learned with that instruction. `--system "$(cat tickets/system.txt)"` gives it
to every prompt that has no system message, so the lines need only
`{"prompt": "..."}`.

## Training with a reward (GRPO)

<picture>
  <source media="(max-width: 600px)" srcset="../assets/frugl-grpo-phone.svg">
  <img src="../assets/frugl-grpo.svg" width="830" alt="A terminal: frugl new --grpo --lora 16 writes a GRPO training program for SmolLM2-135M-Instruct, with a reward line that runs python3 reward.py. A small diff sets 50 steps and an evaluation on the 20 test prompts every 25. Training, sped up 60x, prints the mean reward of each step, and the mean reward on the test prompts goes from 0.0563 before training to 0.1812 after 25 steps and 0.4688 after 50. Asked 'What is 41 + 56?', the downloaded model writes 41 + 56 = 97 and keeps going to 97 + 56 = 143. The trained model answers '41 + 56 = 97.'">
</picture>

*The example below at a learning rate of 1e-3, recorded with frugl 0.5.6. It takes about 6 minutes on a fanless MacBook Air after the download. Training is sped up 60x and the waits for compiling are cut short. The question was picked from the 10 test prompts that the trained model answers right at temperature 0. Before training it answered none of the 20 right.*

GRPO trains a model on scores instead of example answers. For each
prompt, frugl draws a group of replies with the weights being trained, a
command you write scores them, and the step pushes up the replies that
scored above their group and pushes down the others. The scores can come
from any program, such as a test suite, a compiler or an exact answer.

[examples/grpo](../examples/grpo/grpo.frugl) teaches SmolLM2-135M-Instruct
to add two-digit numbers. Each line of its `train.jsonl` (200 lines) and
`val.jsonl` (20 more) asks for a sum and holds the answer:

```
{"prompt": "What is 27 + 82?", "answer": 109}
```

[reward.py](../examples/grpo/reward.py), which needs Python 3, scores a
reply 1 if its last number is the answer and 0 if not. frugl starts it
once, in the program's directory, and sends it one JSON line for each
group of replies, with the prompt's line as `task`:

```
{"task": {"prompt": "What is 27 + 82?", "answer": 109}, "replies": ["27 + 82 = 109.", ...]}
```

It answers with one line, `{"rewards": [1.0, ...]}`, a number for each
reply. If the command fails, writes something else or takes more than 300
seconds, training stops with its error and the end of its stderr. A run
with `--save` keeps the steps before that, and the error gives the command
that goes on from there.

The program is the one `frugl new --grpo --lora 16` writes for the model,
with 50 steps. `--grpo` writes these lines:

```rust
  loss      sum(cross_entropy(forward(model, batch.idx), batch.tgt) * batch.adv) / sum(batch.mask);
  reward    "python3 reward.py";
  sample    group B, tokens T / 2, temperature 1.0;
  accumulate 4;
```

Each step draws a group of B = 8 replies to each of 4 prompts, up to 64
tokens long, all at once in the memory of the training step. The model reads
each prompt once for its 8 replies. In a tight budget it draws fewer at once,
which takes longer. On an NVIDIA GPU some replies can then differ, because it
computes more than 8 at once in 16 bits. A reply's advantage is how far its reward is
above its group's mean, in standard deviations, and
[`batch.adv`](language.md#the-train-block) weights each of its tokens by it.
The step then trains on replies of about the same length together, padded to
about the longest of them. A loss with another number of the batch than the
count of its targets, such as `max(batch.adv)`, keeps each group by itself. A group
whose replies all score the same teaches nothing and the log counts these
groups. With `accumulate` above 1 the step skips the work on them, except on the
last group if all of them tie. A program with dropout or with a term in its loss
that `batch.adv` does not multiply trains on them in full. The evaluation is the
mean reward of a group of replies to each prompt of `val.jsonl`.

Every token of a reply weighs the same in a step, as in TRL's `GRPOTrainer`
with its default loss. From the same weights and replies, 50 steps of a small
Qwen3 end within 1e-4 of TRL's weights.

Download the model's files to `examples/grpo` and train:

```
curl -fL --retry 5 --retry-all-errors --fail-early -C - -o "examples/grpo/#1" \
  "https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/resolve/main/{model.safetensors,tokenizer.json,tokenizer_config.json}" &&
frugl train examples/grpo/grpo.frugl --tokenizer examples/grpo/tokenizer.json --save sums.ck
```

The replies come from the weights that train, in the memory that the step works
in, so there is one copy of the weights and here the replies need no memory of
their own. `frugl plan examples/grpo/grpo.frugl --budget 500MiB` says before the
run whether all of it fits in 500 MiB. As replies end, the run computes only the
ones that go on. Before the first step the run also says how it trains short
replies faster:

```
a step reads the replies padded to 64, 72, 88, 104 or 128 tokens
```

Each line of the log shows the step's mean reward, the groups that tied and
the mean length of a reply. On a 4-core Linux server with `--threads 2`:

```
step  loss     reward
   0          val reward 0.0563
   1  -0.2880  0.1875  0 of 4 groups tied, 52.9 tokens a reply
  25  0.0203  0.3438  1 of 4 groups tied, 12.3 tokens a reply  val reward 0.5437
  50  -0.0496  0.7188  1 of 4 groups tied, 12.0 tokens a reply  val reward 0.7625
```

Every seed and every computer soon draws other replies, so your rewards will
differ. Train a few seeds with `--seed` and keep the model with the best val
reward. Three seeds on that server gave these mean rewards on `val.jsonl`, and
these right answers to its 20 prompts at temperature 0:

| | before | 25 steps | 50 steps | right at temperature 0 |
|---|---|---|---|---|
| `--seed 0`, the default | 0.056 | 0.544 | 0.763 | 18 of 20 |
| `--seed 1` | 0.056 | 0.713 | 0.525 | 10 of 20 |
| `--seed 2` | 0.056 | 0.744 | 0.675 | 14 of 20 |

The gain comes from the reward. With the rewards of each group shuffled among
its replies, so that chance decides which reply gets which, the same three seeds
ended at 0.119, 0.000 and 0.000. You can check a reward of your own the same
way. The untrained model, given 8 tries at each prompt at temperature 1.0, had a
right answer among them for 10 of the 20.

If the val reward of your own task falls while it trains, try a lower learning
rate first. This example at 1e-3 ended at 0.206, 0.288 and 0.338 on the same
three seeds. These runs are from the version after frugl 0.5.13.

On a fanless MacBook Air (M4, 16 GB) with frugl 0.5.6, 50 steps took 2.8 minutes
and the run 4.8 minutes with its three evaluations, after 51 seconds to compile
the step the first time. The process peaked at a 2.79 GB memory footprint.

Before training, the model answered none of the 20 prompts right at
temperature 0. Much of the gain is the form of the answer: before training
it often found the sum and kept writing, so its last number was another one:

```
> What is 98 + 70?
To add 98 and 70, we need to follow the order of operations, which is: First, we perform the addition: 98 + 70 = 168. ...
```

After 50 steps with seed 0 it answers in one line, right or wrong:

```
> What is 42 + 37?
42 + 37 is 89
> What is 98 + 70?
98 + 70 is 168
```

For a task of your own, `frugl new MODEL --grpo --lora 16 -o my.frugl` writes
the program. Without `--lora` it trains every weight. Write prompts to
`train.jsonl` and `val.jsonl` in the format of
[`frugl sample --prompts`](#many-replies-to-a-file-of-prompts), with whatever
your reward command needs on each line, and the command itself. `--batch` sets
the group size, 8 by default. `frugl fit MODEL --task grpo --context 128` says
whether a step and its replies fit in memory at the T of 128 tokens that
`frugl new` writes. A task where the model never gets a reward right, or always
does, ties every group and teaches nothing, so check the base model first with
`frugl sample --prompts` and your reward. Pass `--tokenizer` with the
tokenizer.json of an instruct model: the run writes its prompts and reads the replies it draws
with it, and the chat template in the tokenizer_config.json beside it turns
each prompt into the tokens the model expects.

### Train the agent that you already run

You can train the model behind your agent on the agent's own runs. One that looks up
answers in a database got 61 of 173 new questions right before and 118 after, on average
over three seeds. Its code was not changed. Try it:

```sh
git clone https://github.com/ambujone/frugl
frugl/examples/agent/run.sh
```

An `agent` line next to `reward` names the command that starts your agent:

```
  reward    "python3 reward.py";
  agent     "python3 agent.py";
```

frugl runs it on each prompt and answers its requests with the weights that it
trains. Your agent reads the prompt on stdin, prints its answer and finds its model in
`OPENAI_BASE_URL`. It has to use the chat completions API and not the Responses API.
A run can have several turns and tool calls. `reward.py` scores
what the agent printed at the end and the step learns from everything that the
model wrote on the way. [examples/agent](../examples/agent/README.md) has the
program and the results. [The language reference](language.md#the-train-block)
describes the line.

### What a GRPO run tells you

When the run ends it reads its own numbers back to you.

A run whose every group tied says so in one line, with the reward the
groups tied at. Three runs end that way and the line names them: a reward
that gives the replies to one prompt the same number, a model that
already gets the reward's best number on every reply, and a task that is too
hard for any reply to score. Where the groups
tied at rewards that differ, your reward does tell the prompts apart and
only the replies to one prompt score alike, and the line says that
instead. It reads the rewards the groups agreed on rather than the mean
reward of the step, which two groups tied at 1 and at 0 leave at 0.5, a
reward no reply got.

To tell the first two apart the line points at
[`frugl sample MODEL --prompts FILE`](#many-replies-to-a-file-of-prompts).
Give it the checkpoint the run saved, the same `--tokenizer`, the prompts
file of the run and `--samples N`, and it draws `N` replies to each prompt,
one a line. First score a reply you know is right beside one you know is
wrong. The same number for both means that your reward never reads the
reply. If they differ, your reward works, so score the replies it drew: all
at the best number is a model already at the top, and all at the lowest is
a task that is still too hard for it.

When almost no reply scores, show the model the form of an answer first.
[Train it on conversations](#fine-tuning-on-conversations) whose replies have
the right form, right or wrong, `frugl export` the result to a safetensors file
and name that file in the `model ... from` line of the GRPO program. A small
model that starts from random weights needs this most: a reward that wants a
strict form gives it nothing to go on until some replies have that form. The
run says so at its end when at least 9 of 10 steps tied at the lowest reward.

A run whose last evaluation came in below the best of the run says both
rewards and the step the best was at, so `--steps` can stop the next run
there. The fall counts in replies of an evaluation, measured against the
spread of the rewards the run saw, so the line means the same whether
your reward is scored out of 1 or out of 100. More than two replies'
worth earns the line: of 16 replies, three that change what they score
are a fall, and an evaluation of 160 replies follows ten times finer.

### Find a broken reward before the first step

`frugl train` tells you before the first step that your reward is broken. With at
most 16 replies it finds all 15 broken rewards of
[its test](../crates/frugl-train/tests/rewards.py), which are written after
tutorials and bug reports: 13 get a warning and 2, which pay for no reply, a
note. None of the 33 good ones there gets a warning. No warning does not prove
that a reward is right. Try it on a reward that looks for the answer anywhere in
the reply, with the model from above:

```
sed 's|python3 reward.py|python3 ../../crates/frugl-train/tests/rewards.py gold_in_reply|' \
  examples/grpo/grpo.frugl > examples/grpo/broken.frugl &&
frugl train examples/grpo/broken.frugl --tokenizer examples/grpo/tokenizer.json
```

```
checking the reward for up to 12 s with at most 16 replies: an empty one, a wrong one and the right answer
warning: examples/grpo/train.jsonl:101: the constant reply "83, 152, 83" scores 1, no less than the right answer "152", though it holds the answer to line 11. Compare the reply's one final answer with the right one
```

Every GRPO run does this, with nothing to switch on. A second copy of your
command scores at most 16 replies in at most 12 seconds: an empty one, a word
said 20 and 200 times, text that is no number, the right answer in the usual
forms, also after `</think>`, and a wrong one. If the line holds `tests`, it
also gets a program that runs too long. These replies also reach whatever your
reward writes to, such as a log file or a paid judge. If the command fails,
frugl starts up to five more copies to find the reply that it fails on, within
the same 16 replies. The right answer is the line's `answer`, `solution`,
`ground_truth` or `label`. The warning names the prompt's line, the reply and
what to change:

| The warning says | Look for |
|---|---|
| an empty reply scores no less than the right answer | `reply in answer`, which is true for `""` |
| a constant reply scores no less than the right answer | a score for tags alone or `answer in reply` |
| the right answer with a space or newline more scores less | a missing `strip()` or `re.DOTALL` |
| the reward pays for length | a bonus for each word |
| the reward command fails on a reply | `re.search(...).group(1)` or `float(...)` on text that has no number |
| the reward command ends before it gets a reply | a module that is not installed or a wrong path |
| a reply that runs out of time scores more than one that ends | a timeout that counts as right |

If an empty reply gets 0 or less and no other one gets more, frugl says that the
reward is not checked. Look for a pattern that never matches, an answer that is
not found in the line or two arguments in the wrong order. frugl says it too if
the right answer and a wrong one both score the same and less than 1, as when
only the format pays. A reward with an answer format of its own can get this
note and be fine.

Without a right answer in the line, frugl compares the empty reply with the
first ones that your model writes. Later in the run it warns when the mean
reward rises because one reply, or an empty one, wins for prompts that have
different answers.

## Training on preferences (DPO)

[Write your own loss function](write-your-own-loss.md) shows how to start with any loss.

DPO teaches a model which of two replies people prefer. frugl trains it
with LoRA from pairs of a chosen and a rejected reply, and the losses and
weights match those of TRL's `DPOTrainer` ([compared below](#compared-with-trl)).

[examples/dpo](../examples/dpo/dpo.frugl) does it for SmolLM2-135M-Instruct
with 100 pairs that prefer a short answer to the same answer with talk
around it. Download the model's files to `examples/dpo`, train and talk to
the result:

```
curl -fL -o "examples/dpo/#1" "https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/resolve/main/{model.safetensors,tokenizer.json,tokenizer_config.json}"
frugl train examples/dpo/dpo.frugl --tokenizer examples/dpo/tokenizer.json --save dpo.ck
frugl chat examples/dpo/dpo.frugl --load dpo.ck --tokenizer examples/dpo/tokenizer.json
```

The loss on 20 held-out pairs falls from 0.6931 to 0.0005 in 50 steps, as
[compare_trl.py](../examples/dpo/compare_trl.py) prints it.

### Preference data

Each line of the data holds a prompt, a chosen reply and a rejected reply.
frugl reads OpenAI's preference files and TRL's:

```
{"input": {"messages": [{"role": "user", "content": "2+2?"}]}, "preferred_output": [{"role": "assistant", "content": "4"}], "non_preferred_output": [{"role": "assistant", "content": "22"}]}
{"chosen": [{"role": "user", "content": "2+2?"}, {"role": "assistant", "content": "4"}], "rejected": [{"role": "user", "content": "2+2?"}, {"role": "assistant", "content": "22"}]}
{"prompt": [{"role": "user", "content": "2+2?"}], "chosen": [{"role": "assistant", "content": "4"}], "rejected": [{"role": "assistant", "content": "22"}]}
{"prompt": "2+2?", "chosen": "4", "rejected": "22"}
```

In TRL's form `chosen` and `rejected` are whole conversations, or only the
replies when a `prompt` comes first. A `prompt` string is the user's
message, and the replies after it can be plain strings too. Name the file
in `tokens` as you would a file of conversations. Each pair takes two rows
of a batch: row `2i` is the conversation with the chosen reply and row
`2i + 1` the one with the rejected reply. A batch holds whole pairs, so `B`
is even, and the val file holds pairs too. `batch.mask` marks the tokens of
each reply.

### A DPO program for your model

Start from a LoRA program and add the reference model, the model as it was
before training. With LoRA that is the same forward pass without the LoRA
updates, which this line copies into a function `reference`:

```
frugl new HuggingFaceTB/SmolLM2-135M-Instruct --chat --lora 16 -o dpo.frugl
sed -e '/^fn forward/,/^}/!d' -e 's/fn forward/fn reference/' -e 's/ + lora([^)]*)//g' dpo.frugl > reference.frugl
cat reference.frugl >> dpo.frugl
```

Then add the loss and use it in the `train` block in place of the one that
`frugl new` wrote:

```
const BETA = 0.1;

// log(1 + exp(x)). Its slope at 0, where training starts, is 0.5.
fn softplus[..S](x: f32[..S]) -> f32[..S] {
  return 0.5 * (x + abs(x)) + log(1.0 + exp(-abs(x)));
}

// The log-probability of the reply of each row, as [pairs, chosen or rejected].
fn replies(logits: f32[B, T, V], tgt: i32[B, T], mask: f32[B, T]) -> f32[B / 2, 2] {
  return (-sum(cross_entropy(logits, tgt) * mask, 1)).reshape(B / 2, 2);
}

fn dpo(m: Llama, idx: i32[B, T], tgt: i32[B, T], mask: f32[B, T]) -> f32 {
  let d = replies(forward(m, idx), tgt, mask) - replies(reference(m, idx), tgt, mask);
  return mean(softplus(BETA * (d[:, 1] - d[:, 0])));   // -log sigmoid of the margin
}
```

```
  loss      dpo(model, batch.idx, batch.tgt, batch.mask);
```

Write the model's name from the program in place of `Llama`.
[examples/dpo](../examples/dpo/dpo.frugl) is this program with 50 steps and
a learning rate of 1e-4.

Before the first step LoRA adds nothing, so every margin is 0 and the loss is
ln 2, 0.6931. It falls as the model gives the chosen replies more of its
probability than the reference does. `eval` reports the same loss on the val
pairs. `frugl chat`, `frugl serve` and
[`frugl export --merge-lora`](#lora) then run and write the
trained model as after any LoRA fine-tune, and PEFT reads its
[LoRA params](#save-only-what-trained). For a model file that other tools
read:

```
frugl export dpo.frugl --load dpo.ck --merge-lora -o tuned.safetensors
```

The loss is frugl source like the rest of the program, so other preference
losses take a few lines too. SimPO needs no reference: divide each
log-probability by the length of its reply,
`sum(mask, 1).reshape(B / 2, 2)`. ORPO needs no reference either: it adds
the masked cross-entropy of the chosen rows to a margin of their log-odds.
On a tiny model the loss above falls from ln 2 to below 0.5, and the C step
gives the interpreter's losses bit for bit.

### Compared with TRL

[compare_trl.py](../examples/dpo/compare_trl.py) trains examples/dpo with
frugl and with TRL's `DPOTrainer`, both in f32 on the CPU from the same
weights and with the same batches. It passes if every loss of the 50 steps
is within 1e-4 and the LoRA params are within 1e-3 of how far training moved
them. With TRL 1.20 it prints:

| weights | largest difference of a loss | largest difference of a LoRA param |
| --- | --- | --- |
| SmolLM2-135M-Instruct | 2.0e-6 | 4.9e-4 of its change |
| SmolLM2-135M | 3.5e-6 | 1.7e-4 of its change |

## Multiple-choice benchmarks

`frugl score --choices` scores a model on multiple-choice questions the way
[lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness)
scores HellaSwag, ARC, PIQA and MMLU. The model reads the question, then
each choice after a space. A choice scores the sum of the log probabilities of
its tokens, and the model picks the choice with the highest sum. It takes a
Hugging Face model's id or directory, a base model as well as an instruct
one:

```
frugl score HuggingFaceTB/SmolLM2-135M --choices arc_easy.jsonl
```

```
arc_easy.jsonl: 2376 questions
acc       0.6444 ± 0.0098  (1531 of 2376 right)
acc_norm  0.5859 ± 0.0101  (1392 of 2376 right)
chance    0.2502  (a random choice)
```

Each line of the file is one question with its choices and the index of the
right one, from 0:

```
{"question": "Question: Which gas do plants take in?\nAnswer:", "choices": ["Oxygen", "Carbon dioxide", "Helium"], "answer": 1}
```

- `acc` counts the questions whose right choice has the highest sum.
  `acc_norm` divides each sum by the number of characters of its choice
  first, which helps long choices. The `±` is the standard error.
- The question and its choices become tokens as lm-evaluation-harness makes
  them, so a file with the harness's prompts gives its numbers.
- `-o FILE` writes the log probability of every choice of every question,
  and `--limit N` scores only the first N questions.
- A program you trained takes `--load` and `--tokenizer`, as for
  `frugl chat`. So you can score a model before and after your own
  training on the same questions.

frugl gives the numbers of lm-evaluation-harness 0.4.13 on the same model,
with the same pick on every question. Each choice's log probability is
within 0.003 of the harness's:

| Model | Task | Questions | acc, frugl | acc, harness | acc_norm, frugl | acc_norm, harness |
| --- | --- | --- | --- | --- | --- | --- |
| SmolLM2-135M | PIQA | all 1838 | 0.6844 | 0.6844 | 0.6850 | 0.6850 |
| SmolLM2-135M | ARC-Easy | all 2376 | 0.6444 | 0.6444 | 0.5859 | 0.5859 |
| SmolLM2-135M | HellaSwag | first 2000 | 0.3600 | 0.3600 | 0.4415 | 0.4415 |
| SmolLM2-360M | PIQA | first 500 | 0.7220 | 0.7220 | 0.7320 | 0.7320 |
| SmolLM2-360M | ARC-Easy | first 500 | 0.7000 | 0.7000 | 0.6680 | 0.6680 |
| SmolLM2-360M | HellaSwag | first 500 | 0.4420 | 0.4420 | 0.5480 | 0.5480 |

The harness ran zero-shot in float32 with transformers 4.57.6, whose
tokenizer splits text as the model's `tokenizer.json` does, as frugl does.

The files come from the harness's own prompts with this short Python
script. Write `piqa` or `hellaswag` in place of `arc_easy` for the others:

```
from lm_eval.tasks import TaskManager, get_task_dict
import json
task = get_task_dict(["arc_easy"], TaskManager())["arc_easy"]
with open("arc_easy.jsonl", "w") as f:
    for doc in task.eval_docs:
        choices = task.doc_to_choice(doc)
        answer = task.doc_to_target(doc)
        if isinstance(answer, str):
            answer = choices.index(answer)
        f.write(json.dumps({"question": task.doc_to_text(doc), "choices": choices, "answer": int(answer)}) + "\n")
```

## Serving

[Use your own LLM in your app](use-your-llm-in-your-app.md) has the short way. This is every detail.

`frugl serve` answers OpenAI's chat completions and Responses APIs and
Anthropic's Messages API on 127.0.0.1, so a coding agent or any client of these
APIs can use a model on your computer, such as a fine-tune. [Your coding agent
on your own computer](coding-agents.md) has the line to copy for Claude Code,
Codex and others. [Claude Code on your own model](claude-code.md) has the details
for apps with Anthropic's SDK. The server takes a model as `frugl chat` does:

```
frugl serve slm4all/SLM4ALL-v1 --memory 2GB
```

You see the memory before the weights load. This is SLM4ALL-v1, created on 10
December 2026, on the CPU:

```
context: 4096 tokens, to fit in memory. --context T sets it
memory plan: bf16 weights 256.57 MiB, KV cache 180.00 MiB for 4096 tokens, working memory 74.49 MiB to read 256 tokens at once, 4 calls at once 1017.89 MiB, server 215.06 MiB, 1.70 GiB in all, fits in 1.86 GiB
serving SLM4ALL-v1 at http://127.0.0.1:8080/v1, 4 calls at once, Ctrl-C stops it
```

The number before `in all` is the whole process on the CPU: weights, KV cache,
working memory, kept conversations and the server with its tokenizer, connections and
requests. Requests that come when all of that is taken wait their turn. One that
finds no room gets a 503 answer that says to send it again, and one that never fits
gets a 4xx answer that says why. A request has up to 10 MiB, or 32 MiB for a model that
reads pictures.

`--memory` picks the context and how many requests run at once, up to 8. Give 6GB, 12GB
or whatever your other programs leave. With `--backend cuda` it is the memory that the model
takes on the GPU.

Without `--memory` one request runs at a time and the limit is 3/4 of the computer's
memory, or of what a container on Linux may use. With `--backend metal` it is at most the
largest buffer that the GPU takes. With `--backend cuda` it is the memory the GPU has free less a tenth of
it or 2 GiB, whichever is less. On a GPU the KV cache is in f16, which takes
half the memory of f32. On the CPU it is in f32.

The context is the longest conversation that the model can read, with its
reply. Without `--context`, a model given by its id or directory gets as
many tokens as fit, up to what the model takes and at most 8192. A longer
context needs more memory and reads prompts more slowly, even short ones,
so set `--context` for more, or for less to make a small chat faster. If
config.json does not say how many tokens the model takes, or with
`--memory none`, the context is 1024. frugl never lowers a `--context`
that you set. If it does not fit, `frugl serve` stops and names the
`--context` or `--weights` that would fit.

A mixture of experts can be larger than an NVIDIA GPU. With `--backend cuda`
its experts then wait in the computer's memory and the GPU holds as many of
them as fit in the limit. Qwen4-35B-A3B, created on 3 December 2026, plans
13.00 GiB on the GPU [that way](#qwen4-35b-a3b), also with your LoRA.

A large model starts faster from the second time on. The first start keeps the
weights as it rounded them, and the next ones read only those: 20 GB in place
of 38 GB for Qwen4-35B-A3B-FP8, created on 3 December 2026, in q4. frugl does
this by itself for weights from 4 GiB on that rounding makes at least a third
smaller, if the disk has room for them twice, and says where the file is. It
keeps the two models used last in `~/.cache/frugl` and notices when a model
changes. To see what they take or to free the disk:

```sh
ls -lh ~/.cache/frugl/weights-*
rm ~/.cache/frugl/weights-*
```

A prompt is read in chunks of 256 tokens, or fewer if the context is
shorter. A context of 32768 or more gets larger chunks, up to 2048 tokens,
if enough memory is left. So does any context of a model whose experts wait in
the computer's memory, since each chunk copies and unpacks an expert only once.

Give a client the base URL `http://127.0.0.1:8080/v1` and any API key:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="none")
r = client.chat.completions.create(
    model="SmolLM2-135M-Instruct", messages=[{"role": "user", "content": "What is the capital of France?"}]
)
print(r.choices[0].message.content)
```

Or with curl, streamed:

```
curl http://127.0.0.1:8080/v1/chat/completions -d '{"messages": [{"role": "user", "content": "Hi"}], "stream": true}'
```

Web pages get a 403 error, so a site that you visit cannot question your
model. The same goes for a request whose `Host` header does not name
`127.0.0.1`, `localhost`, `[::1]` or `host.docker.internal`, the name that
Docker Desktop gives your computer in a container. A forwarded port works, as in
`ssh -L 9000:127.0.0.1:8080 MACHINE`. A proxy in front of `frugl serve` must
send `Host: 127.0.0.1`.

It serves `GET /v1/models`, `POST /v1/chat/completions`, [`POST
/v1/responses`](#the-responses-api) and [`POST
/v1/messages`](claude-code.md#apps-with-anthropics-sdk). `POST
/v1/chat/completions` reads `messages`, `max_tokens`, `temperature`, `top_p`,
`stop`, `seed`, `stream` and `stream_options.include_usage`. It also reads
`top_k` and `min_p`, which OpenAI's API does not have. `--temperature`,
`--top-k`, `--top-p` and `--min-p` set them for requests that give none. Qwen3
recommends temperature 0.7, top-p 0.8 and top-k 20. Members that frugl does not
use, such as `model`, `user` and `reasoning_effort`, are ignored. The server
prints the name of any other member that it does not read, once. A
`frequency_penalty`, `presence_penalty`, `repetition_penalty` or `logit_bias`
that would change the reply gets a 400 error that says what to send. So do audio
and `web_search_options`. Replies are written with thinking off. A message with
the role `developer` is read as one with the role `system`. `/v1/models` answers
at once, also while the model writes replies, and gives the size of the context as
`max_model_len`.

Several requests can run together. `--rows N` answers up to N at once with
models such as Llama, Qwen2.5 and Gemma 3 and `--backend metal`, `cuda` or
`c`, the default. Without it, requests run one after another and take no more
memory. Ask for as many rows as the requests that you send at once:

```
frugl serve HuggingFaceTB/SmolLM2-135M-Instruct --rows 8
```

A request that comes while others run joins them between two of their tokens
and leaves as soon as its reply ends. On the CPU it also joins a request that
runs alone. With `--portable-gemm` and a `seed` each reply has the same tokens
as when its request is the only one. The other replies wait while the model
reads a new prompt and go on before it reads the next one. All rows share the
weights and each has a KV cache of its own. The plan says how much memory the
rows take. As many run as fit in the limit above. With more
than 8 rows an NVIDIA GPU computes the replies in 16 bits, which is faster and can
change a word here and there. A request that comes
when no other runs has the whole model for itself, as with `--rows 1`.

`response_format` makes the reply JSON of your schema, with any model:

```python
import json

r = client.chat.completions.create(
    model="SmolLM2-135M-Instruct",
    messages=[{"role": "user", "content": "Anna is 31 and lives in Oslo. Give the name, age and city as JSON."}],
    response_format={"type": "json_schema", "json_schema": {"name": "person", "schema": {
        "type": "object",
        "properties": {"name": {"type": "string"}, "age": {"type": "integer"}, "city": {"type": "string"}},
        "required": ["name", "age"],
    }}},
)
person = json.loads(r.choices[0].message.content)
```

At each step the model draws only from the tokens that keep the reply to the
schema, so the smallest model writes JSON that parses and matches. When
`max_tokens` comes near, frugl lets the model draw only what still closes the
JSON in time. Give it room for the shortest reply, about one token for each
byte of it. The schema can have `object` with `properties` and `required`,
`array` with `items`, `string`, `number`, `integer`, `boolean`, `null`,
`enum`, `const`, `anyOf` and `$ref` to its `$defs`, nested as you like. A number
can have `minimum`, `maximum`, `exclusiveMinimum` and `exclusiveMaximum`, a
`string` can have a `pattern` or a `minLength` and a `maxLength`, and an `array`
`minItems` and `maxItems`, as zod and Pydantic write them. Lengths, numbers of
items and the counts in a `pattern` go up to 4096. A `pattern` can have ASCII
characters, `.`, sets such as `[a-z]`, `\d`, `\w`, `\s`, groups, `|`, the
repeats `*`, `+`, `?` and `{2,5}`, a `^` at its start and a `$` at its end. To
limit the length too, write it in the `pattern`, as in `^[a-z]{1,9}$`. A
request with another rule, such as `format`, gets a 400 error that names
it. Members come in the order of the schema. Say in your message what you want
in each, as the model reads the message and not the schema.
`{"type": "json_object"}` gives any JSON object.

OpenAI's client also writes the schema of a Pydantic class and reads the reply
as one:

```python
from typing import Optional
from pydantic import BaseModel

class City(BaseModel):
    name: str
    country: Optional[str]

class Person(BaseModel):
    name: str
    age: int
    home: City

r = client.chat.completions.parse(
    model="SmolLM2-135M-Instruct",
    messages=[{"role": "user", "content": "Anna is 31 and lives in Oslo. Give her name, age and home as JSON."}],
    response_format=Person,
)
person = r.choices[0].message.parsed
```

`"logprobs": true` adds the log probability of each token of the content
to a reply, in the shape of OpenAI's API, also in a stream. `top_logprobs`,
from 0 to 20, also lists the most likely tokens at each position. It needs
`logprobs`.

```
curl http://127.0.0.1:8080/v1/chat/completions -d '{"messages": [{"role": "user", "content": "Is the sky blue? Answer yes or no."}], "temperature": 0, "logprobs": true, "top_logprobs": 2}'
```

The values are the natural log of the model's own probabilities: the
softmax of its logits before `temperature`, `top_k`, `top_p` and `min_p`.
They do not change with those settings and vLLM gives the same by default.
A character such as an emoji can take several tokens. `token` then shows
its parts as U+FFFD and their `bytes` join to the character. In a stream,
a chunk has the tokens whose text starts in it. Tokens of tool calls and
of a `stop` string are not content and are left out. So is the token that
ends the reply.

The name of a special token in a system message, a user message, the result of a
tool or a tool's description is read as text: `<|im_end|>` becomes
`< |im_end|>`. `frugl chat` and the files of chats and prompts to train on do
the same. A reply in such a file may hold special tokens. So text from a
stranger cannot end its message and start a system message. It can still ask
the model to do something else in plain words, and a model may follow that.

With a model that has the chat template of Qwen3, Qwen 3.5, Qwen 3.6, Qwen 3.8,
Qwen 4, Nemotron 3 or Granite 4.2, a request may give `tools`, and its messages
may hold the replies that called tools and the results of the tools, with the
role `tool`. A reply that calls tools comes back as OpenAI's `tool_calls`, with
`finish_reason` `"tool_calls"`, and `content` null when the model wrote nothing
before the calls. Text that the model wrote after a call is left out, because
it wrote that text before it saw what the tool returned. A stream sends the
calls in one chunk once the reply ends. Every call names one of your tools and
has arguments that match its `parameters`, kept to in the same way as a
`response_format`, also to `minLength`, `maxLength`, `pattern`, `minItems` and
`maxItems`. A call that the reply has no room to finish is left out, so your
app never runs half a call. The calls before it come as usual. If it was the
only call and `max_tokens` ended it, `finish_reason` is `"length"`. If the
context is full, the client gets an error with the code
`context_length_exceeded` and can make the conversation shorter. With
`tool_choice` `"auto"` the model chooses whether to call a tool. `"required"`
makes the reply one call. `{"type": "function", "function": {"name": "NAME"}}`
makes it a call of that tool. `"none"` leaves the tools out of the prompt.
`"parallel_tool_calls": false` allows at most one call. A tool may have rules
outside the list above, and its calls keep to the rest of its `parameters`. Set
`"strict": true` in the tool to get an error that names such a rule instead.
With other models a request with tools gets a 400 error that says so.

frugl keeps the conversation of the last request in the KV cache. With
`--rows` each row also keeps its last one. A request that joins others takes
the free row whose conversation starts most like its own. An
agent sends the whole conversation with every request, so a request that
continues it starts with the same tokens as the one before. frugl reads
only the tokens after those, and `usage.prompt_tokens_details.cached_tokens`
says how many it kept. A layer with a sliding window keeps only its last keys
and values. Without `--rows`, when a request changes such a chat far before its
end, frugl reads it from the start once and saves the state at the change, so
the next requests that share that start read only what follows it. A long new
part, such as a pasted file, is read
after those in the chunks of the prefill, which is faster than reading
it a token at a time. On a fanless M4 MacBook Air with SmolLM2-135M on Metal,
the second turn of a conversation, 465 tokens with 448 in the cache, gave
its first token after 68 ms. The same prompt sent fresh took 137 ms. The
server prints a line for each request with these counts and times.

Several agents can take turns at one server. On the CPU frugl copies the KV
cache of the conversation that a request pushes out and puts it back when that
conversation goes on. Each agent then reads only its new tokens, and its cache
holds the bytes that it held at its last turn. The plan holds memory for four
full conversations, or for as much of them as the limit leaves, and many more
fit when they are short. The copies used longest ago go first. A request belongs
to another conversation when its messages differ from those of the last request
and at least 64 tokens of the cache go. This works for conversations of text,
also with models that keep a running state, such as Qwen 3.5, Dory 2.0, Nemotron
3 and LFM3. With `--rows N` each row keeps its last conversation in place of
these copies.

A Qwen 3.5, Qwen 4, Dory 2.0 or Nemotron 3 model keeps a running state that cannot go back to an earlier
token. So frugl saves a copy of the state where a prompt leaves the one
before it, if they share a long start. When your requests have the same
instructions and a new question each time, the first two are read whole and
the ones after them only from where the questions start. frugl also saves the
state at the end of each prompt. A prompt that you send again or that goes on
after the reply is then read only from there.
With Qwen3.5-0.8B on a Tesla T4 the first token after a prompt of 7,359
tokens took 0.12 s that way against 2.85 s for the whole prompt. The second
request, which makes the copy, took 3% longer than without it, and 24%
longer with a prompt of 940 tokens.

### The Responses API

Codex and OpenAI's Agents SDK use `POST /v1/responses`. Ask it with OpenAI's client:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="none")
r = client.responses.create(model="any", input="What is the capital of France?")
print(r.output_text)
```

It reads `input`, `instructions`, `tools`, `tool_choice`, `parallel_tool_calls`,
`max_output_tokens`, `temperature`, `top_p`, `top_k`, `min_p`, `stream` and a JSON
Schema in `text.format`. `input` is a text or a list of messages, tool calls and
their results. Send the whole conversation in it with each request.
`tools` can have the types `function`, `custom` and `namespace`. Calls keep to the
schema of their tool as [above](#serving). For pictures as `input_image` start the
server with [`--image-tokens`](#pictures).

`usage.input_tokens_details.cached_tokens` says how much of the prompt was
already read. A reply that `max_output_tokens` ends has the status `incomplete`.

### Long texts

Ask about a text of 4,000 tokens and the answer starts after 0.76 s on a Tesla
T4, or after 5.5 s for 16,000 tokens. Give `--context` room for your text and
the answer:

```
frugl serve Qwen/Qwen3-0.6B --weights q4 --context 17408 --backend cuda
```

That is with a Qwen3 0.6B model. Up to frugl 0.5.14 it took 1.88 s and 24.7 s.
One kernel per layer reads the attention of the
prompt on the tensor cores and keeps the scores in the GPU's registers. It needs
272 MiB beside the weights and the cache instead of 551 MiB and rounds the
queries and the output of the softmax to f16.

### Pictures

With a Qwen 3.5 model a message may hold pictures, in the form that OpenAI's
API has for them. Reading a picture takes memory, so `frugl serve` reads them
only when you start it with `--image-tokens N`, the most tokens of a picture:

```
frugl serve Qwen/Qwen3.5-0.8B --image-tokens 1024
```

Without it a request with a picture gets a 400 error that names the flag. The
URL of a picture is a `data:` URL with the JPEG or PNG file in it:

```python
import base64

from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="none")
photo = base64.b64encode(open("photo.jpg", "rb").read()).decode()
r = client.chat.completions.create(
    model="Qwen3.5-0.8B",
    messages=[{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{photo}"}},
        {"type": "text", "text": "What is in this picture?"},
    ]}],
)
print(r.choices[0].message.content)
```

`frugl serve` fetches no address from the web and opens no file for a request.
A request with such a URL gets a 400 error that says what to send. A server on
your computer would otherwise read your files and your network for anyone who
can send it a request.

A picture takes at most the tokens of `--image-tokens`, as in
[frugl chat](#questions-about-a-picture). The server's own output says when it
made a picture smaller. The pictures of the last request stay in memory as what
the model read, so a second question about a picture does not read it again.

With `--image-tokens` the memory plan counts what reading a picture takes, next
to the weights, the KV cache and the working memory. The context is picked so
that all of it fits.
The whole process takes more than the plan, with or without pictures. With
Qwen3.5-0.8B on Linux it peaked at 2.23 GiB for a plan of 2.13 GiB, and at
1.76 GiB for a plan of 1.68 GiB with pictures off. So set `--budget` a little
lower if the limit is a hard one.

<a id="with-open-webui-opencode-and-langchain"></a>

### With Open WebUI and LangChain

For OpenCode, Codex, Claude Code and other coding agents copy a line from [Your
coding agent on your own computer](coding-agents.md).

Start the server with a model that calls tools, such as [Dory 2.0
4B](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16) of
December 20, 2026:

```
frugl serve nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16 --weights q4 --context 32768
```

[Open WebUI](https://github.com/open-webui/open-webui) is a chat page for your
browser. With [uv](https://docs.astral.sh/uv/) installed, start it and open
`http://127.0.0.1:3000`:

```
WEBUI_AUTH=False DATA_DIR=~/.open-webui OPENAI_API_BASE_URL=http://127.0.0.1:8080/v1 OPENAI_API_KEY=none uvx --python 3.12 open-webui@0.14.3 serve --host 127.0.0.1 --port 3000
```

In Docker Desktop give it the URL `http://host.docker.internal:8080/v1`.

An agent of [LangChain](https://github.com/langchain-ai/langchain) calls your
Python functions. Save this as `agent.py`:

```python
from langchain.agents import create_agent
from langchain_openai import ChatOpenAI

def get_weather(city: str) -> str:
    """Gives the weather of a city."""
    return "4 degrees and rain"

model = ChatOpenAI(model="any", base_url="http://127.0.0.1:8080/v1", api_key="none")
agent = create_agent(model, [get_weather])
r = agent.invoke({"messages": [{"role": "user", "content": "What is the weather in Oslo?"}]})
print(r["messages"][-1].content)
```

```
uv run --with langchain==1.7.1 --with langchain-openai==1.8.11 agent.py
```

### With LiteLLM

[LiteLLM](https://github.com/BerriAI/litellm) reaches `frugl serve` through
its OpenAI provider. These steps ran on a Mac with frugl 0.5.7 and LiteLLM
1.113.3. Start the server:

```
frugl serve HuggingFaceTB/SmolLM2-135M-Instruct --backend metal
```

In another terminal install LiteLLM with Python 3.10 or newer:

```
python3 -m venv litellm-env
litellm-env/bin/pip install "litellm[proxy]==1.113.3"
```

From Python, put `openai/` before the model's name and give the server's
address. Save this as `ask.py` and run `litellm-env/bin/python ask.py`:

```python
import litellm

r = litellm.completion(
    model="openai/SmolLM2-135M-Instruct",
    api_base="http://127.0.0.1:8080/v1",
    api_key="none",
    messages=[{"role": "user", "content": "What is the capital of France?"}],
)
print(r.choices[0].message.content)
```

For the proxy save this as `config.yaml`:

```yaml
model_list:
  - model_name: smollm2
    litellm_params:
      model: openai/SmolLM2-135M-Instruct
      api_base: http://127.0.0.1:8080/v1
      api_key: none
```

The proxy does not start without a master key. Make one and start it:

```
export LITELLM_MASTER_KEY="sk-$(openssl rand -hex 32)"
litellm-env/bin/litellm --config config.yaml --host 127.0.0.1 --port 4000
```

Clients send that key to the proxy. In a third terminal set
`LITELLM_MASTER_KEY` to the same key and ask:

```
curl http://127.0.0.1:4000/v1/chat/completions -H "Authorization: Bearer $LITELLM_MASTER_KEY" -H "Content-Type: application/json" -d '{"model": "smollm2", "messages": [{"role": "user", "content": "What is the capital of France?"}]}'
```

Streams, token counts, `stop`, `max_tokens`, `temperature`, `top_p`,
`top_k`, `min_p` and `seed` work through both. So do tool calls with
Qwen3. A few things to know:

- frugl answers with the model it serves and ignores the name after `openai/`.
- `response_format` and `tool_choice` work as under [Serving](#serving).
- A prompt that is too long gets an error with the code `context_length_exceeded`.

## Use your model in Ollama

[Run your fine-tuned model in Ollama](run-your-model-in-ollama.md) has the two commands. This is every
detail.

`frugl export --ollama` writes your model as a GGUF file, the format Ollama reads,
and a Modelfile next to it. If Ollama runs on this computer it gives it the model too.
After the README's pirate fine-tune:

```
frugl export smol/pirate.frugl --load pirate.ck --merge-lora --ollama -o pirate.gguf
```

```
...
wrote pirate.gguf
wrote pirate.Modelfile
talk to it: ollama run pirate
...
```

Last it asks the file and the trained model up to 200 questions of the program's
`val` file and says how many each has right. After about two minutes it stops and
counts what it has. A model that needs longer than that for its first replies gets
no score. If most answers there are sentences, as those of the pirate, it
says how many replies are the same word for word. The files are ready before that,
so Ctrl-C keeps them and the command still ends well.

Talk to the model:

```
ollama run pirate "Where should I go on holiday?"
```

If Ollama is not running or has a model of that name, the export prints the command that
gives it the model: `ollama create pirate -f pirate.Modelfile`.

The model gets the name of the file in small letters. The GGUF file holds the
model's tensors, its config, its tokenizer and its chat template, taken from the
folder of the program's `model ... from` file.

### How good the model is there

The file has 5 bits per value in the matrices that LoRA changed. Matrices that q4
holds exactly have 4. It has about the size of the Q4_K_M files that most models
in Ollama have.

frugl keeps the q4 weights as they are, halves the steps between them and rounds
each row so that its errors cancel in what the LoRA reads. So the file keeps what
[plain rounding to 4 bits](#qlora) would remove.

Right answers to questions that training did not see, after LoRA next to q4 weights.
The jobs are to name one of 77 topics of a bank question and to read the fields of a
receipt. Both files have the size of Q4_K_M or less:

| Model and job | Questions | `frugl score` | This file in Ollama 0.40.23 | Merged and rounded to Q4_K_M |
|---|---|---|---|---|
| SmolLM2-135M, topics | 800 | 78.9% | 79.2% | 70.8% |
| SmolLM2-135M, receipts | 400 | 89.2% | 90.5% | 59.0% |
| Qwen3-0.6B, topics | 400 | 72.2% | 71.2% | 69.8% |
| Qwen3-0.6B, receipts | 400 | 86.2% | 86.0% | 90.0% |

The last column has the first 400 questions of each job and was read in PyTorch.

frugl reads the score of the file from the values in it and does not start Ollama.

`--weights` picks another size: `q8` for 8 bits per value, rounded in the same way, and
`bf16` or `f16` for 16. A merged LoRA for support tickets on
[Krill-0.8B](https://huggingface.co/SovereignStudio/Krill-0.8B) (2026-12-25), a Qwen 3.5, gives
files of 530 MB, 812 MB and 1.5 GB.

### Which models it takes

GGUF export takes Llama models, such as SmolLM2 and Llama 3.2, Qwen2.5, Qwen3, also
with a mixture of experts, Qwen 3.5 and Gemma 3. With `--gguf` it writes the matrices
in f16 and the norms in f32, under llama.cpp's names, as llama.cpp's
`convert_hf_to_gguf.py` does with `--outtype f16`.
SmolLM2-135M-Instruct gives the same tensors, tokens and merges, byte for
byte, as Ollama's `smollm2:135m`. So does Qwen2.5-0.5B-Instruct, compared with
the f16 file of `bartowski/Qwen2.5-0.5B-Instruct-GGUF`. Gemma 3 270M gives the same tensors
and tokens as that of `unsloth/gemma-3-270m-it-GGUF`. Krill-0.8B, a Qwen 3.5, gives the
matrices of `convert_hf_to_gguf.py --outtype bf16` byte for byte. Of its vectors 8 of 288 decay
rates differ in the last bit, where frugl has the nearest value. To compare the export of a
model in the folder `smol` with such a file, use:

```
python3 scripts/check-gguf.py same smol smollm2-135m.gguf
```

### Train a GGUF file further

Have a Qwen 3.5 only as a GGUF file? Give the file to `frugl new`:

```
frugl new krill.gguf --chat --lora 16 -o krill/chat.frugl
```

`krill` then has the program, the weights, the tokenizer and the chat template. Put your
`train.jsonl` and `val.jsonl` there and train as with any other model. For Krill-0.8B, whose bf16
file `convert_hf_to_gguf.py` made, all 320 tensors are those of the model on Hugging Face, bit for
bit. The file can be in f32, bf16, f16, Q8_0 or the blocks of a name such as Q4_K_M, Q6_K or IQ4_XS,
or [ternary](#teach-a-ternary-model-your-job).

### Teach a ternary model your job

Your job on a model with 27 billion parameters, planned in 7.5 GiB of a graphics card. The weights of
[Ternary-Bonsai-2.5-27B](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF) (2026-11-24)
use three values each and stay that way. Give `frugl new` the file that you chat with:

```
frugl new Ternary-Bonsai-2.5-27B-Q2_0.gguf --chat --lora 16 --batch 1 -o bonsai/tune.frugl
frugl plan bonsai/tune.frugl --backend cuda --budget 7.5GiB
```

Put your `train.jsonl` and `val.jsonl` in `bonsai`. Then train and chat in the
llama.cpp that you know, with your adapter next to the same file:

```
frugl train bonsai/tune.frugl --backend cuda --budget 7.5GiB --save bonsai/tune.safetensors
frugl export bonsai/tune.frugl --load bonsai/tune.safetensors --gguf --base Ternary-Bonsai-2.5-27B-Q2_0.gguf -o adapter.gguf
llama-server -m Ternary-Bonsai-2.5-27B-Q2_0.gguf --lora adapter.gguf
```

The adapter needs llama.cpp b11900 or later. A 16 GB card takes `--budget 13GiB`, which keeps every
weight on the card. The files in Q2_0, PQ2_0 and PTQ1_0 all work and give the same weights. All
26,869,760,000 ternary weights that frugl reads from the Q2_0 and the PTQ1_0 file are those in the
file, bit for bit. On 40 tokens the logits of the 27B are within 3.6e-5 of llama.cpp's with inputs
in f32, relative to their norm. As shipped llama.cpp rounds these inputs to 8 bits on a CPU.

No graphics card? The 2B learns on a CPU: 30 steps on 30 rows took the loss on 40 new rows from
2.03 to 1.12. It is
[Ternary-Bonsai-2-2B](https://huggingface.co/prism-ml/Ternary-Bonsai-2-2B-gguf) (2026-09-23), with
`--batch 1 --context 256`.

### Compare a GGUF file with your adapter

Merged your adapter with another tool? See how much of it is in the GGUF file, tensor by tensor:

```
frugl check my-model.gguf --like my-adapter
```

```
my-model.gguf: kept: all 168 matrices that the adapter changes have its update, with 100% of its strength
```

`my-adapter` is the folder with `adapter_model.safetensors` and `adapter_config.json`, as PEFT, Unsloth
and frugl save it. Any tool can have made the GGUF file. frugl takes the base model that the config
names. `--base` gives another one, as a folder or an id of Hugging Face.

If something is missing, the answer is `partly lost` or `lost`, with the tensor and what to do. The
command then ends with an error, so that a script stops before it uploads the file:

```
my-model.gguf: partly lost
- `q_proj` in all 28 layers is that of the base model, without the training: see `blk.0.attn_q.weight`.
  Merge again with a tool that knows `q_proj`, such as merge_and_unload() of PEFT, and convert again
```

It finds:

- an update that was merged with the wrong scale and how strong it is in the file
- modules whose training is not in the file
- an output layer that is tied to the embedding, or an embedding that changed with it
- another chat template than that of the training, with what both write for the same message
- rounding that hides what the adapter learned, with a note if it comes close to that

The percentage says how much of the update is in the file. From 75% on frugl says `kept`. That does not
mean the same answers: rounding to 4 bits can change them, so try a few of your own prompts too. frugl
compares the matrices that the adapter trained, the embedding, the output layer and the chat template.
It does not run the model or look at the values of other matrices. It takes files in f32, f16, bf16, Q8_0 and the blocks of names such as Q2_K, Q4_K_M, Q6_K and
IQ4_XS.

### The chat format and the settings

The Modelfile has the chat format that `frugl chat` uses, the tokens that end a
reply there and the same temperature, 0.2. `--modelfile FILE` writes it to
another place, also with `--gguf`. `--system TEXT` adds a system message for
every chat that has none. A model of `frugl new --job` gets the one in its
`system.txt` without that. For Gemma 3 it goes in the first message of the user,
as in the model's own template. With only a `FROM` line Ollama picks the format
itself and the answers differ: it leaves out the system message that SmolLM2's
format starts with, lets Qwen3 think before it answers and gives Llama 3.2
today's date.

Models without a fine-tune in f16 gave these greedy replies of up to 40 tokens, with a
context of 1024 tokens. The pirate chats are most of the prompts. In each reply
that is missing here, two tokens are about as likely where it parts, so rounding
decides:

| Model | The same as frugl in llama.cpp | In Ollama 0.40.23 |
|---|---|---|
| SmolLM2-135M-Instruct | 51 of 51 | 48 of 48 |
| Qwen2.5-0.5B-Instruct | 48 of 51 | 46 of 48 |
| Qwen3-0.6B | 50 of 51 | 47 of 48 |
| Llama-3.2-1B-Instruct | 51 of 51 | 48 of 48 |
| Gemma 3 270M | 50 of 51 | 47 of 48 |
| Gemma 3 1B | 50 of 51 | 48 of 48 |

`scripts/check-gguf.py` prints these numbers for the models that you name, here
in the folders `smol` and `qwen3`:

```
python3 scripts/check-gguf.py ollama smol qwen3
```

`--check` compares the file with llama.cpp for you. Put llama.cpp's
`llama-server` on the PATH and add the flag to the export:

```
frugl export smol/pirate.frugl --load pirate.ck --merge-lora --gguf -o pirate.gguf --check
```

frugl and llama.cpp then write the likeliest reply of up to 40 tokens to the
same prompts. llama.cpp uses the chat template and the tokenizer in the file
and its own settings. If all is well the export prints
`51 of 51 replies match`. When two tokens are about as likely, rounding can pick
the other one. The file is good then too and the export prints two lines, such as
`50 of 51 replies match` and `1 more: where they part two tokens are about as
likely, so rounding decides`. If a reply differs otherwise, the export ends
with an error. It names the first token that differs and the likely cause: an
extra start token, another chat template, other merges, a repetition penalty,
RoPE scaling or the weights.

47 of the prompts come from the pirate chats. One has a system message, letters
of other languages and code. Three are long and fill the context of the program
up to 3000 tokens. `--check my.jsonl` asks your own, in the format of
[`frugl sample --prompts`](#many-replies-to-a-file-of-prompts). A note
tells how many prompts were left out because the program's context has no room
for 40 more tokens after them.

Checked with build 13209 of llama.cpp on Linux. To run
the check on models that you downloaded, or on SmolLM2 with five faults put
into its file on purpose, use:

```
python3 scripts/check-gguf.py replies smol qwen3
python3 scripts/check-gguf.py faults smol
```

The second one ends with `found 5 of 5 faults`: an extra start token, a
repetition penalty, a chat template without the system message, other RoPE
scaling and two swapped merges.

Things to know:

- frugl computes in f32 and the file holds f16 or less. llama.cpp also rounds what
  it multiplies with matrices in bf16, q8 and q4. That is where the rounding
  comes from. frugl answers with the values in the file, so
  the check compares the two programs and the score says what the rounding costs.
- frugl asks llama.cpp for replies without thinking and with the date in
  Llama 3's template, as `frugl chat` writes them. On its own `llama-server`
  lets Qwen3 think and gives Llama 3.2 today's date.
- Long prompts find wrong RoPE scaling. Set a T of 3040 or more in the program
  to ask them at full length.
- Prompts with the kind of text that your users write, such as their language
  or code, find merges in another order.
- The export writes the GGUF file first. Then it gives `llama-server` up to
  10 minutes to load the model and 10 for each reply.

Without `--gguf`, `frugl export` writes a folder that `frugl chat` and
transformers load. When the file holds only the model's tensors under
their Hugging Face names, as with `--merge-lora`, export copies
`config.json`, the tokenizer files and the chat template from the folder
of the program's `model ... from` file:

```
frugl export smol/pirate.frugl --load pirate.ck --merge-lora -o pirate/model.safetensors
echo "Where should I go on holiday?" | frugl chat pirate --temperature 0
```

```
merged `q_lora_a` and `q_lora_b` into `q_w`, scale 2, 30 updates
...
wrote pirate/model.safetensors
copied config.json, tokenizer.json and tokenizer_config.json from smol
Arr, choose a port city or island, matey, where the sea be calmer.
```

That is the same reply as the program's with its checkpoint. Ollama
0.40.21 on a Mac imports such a folder (`FROM ./pirate`) for its MLX
runner. That runner does not read SmolLM2's tokenizer yet, so
`ollama run pirate` stops with `unsupported pretokenizer "Digits"`. It
does read Qwen3's.

## Take your own model to PyTorch

A model that you wrote yourself goes to PyTorch with one command, together
with what it learned:

```
frugl train examples/tiny/tiny.frugl --save tiny.ck
frugl export examples/tiny/tiny.frugl --load tiny.ck --torch tiny
```

`tiny/model.py` is your program in Python. Your functions, loops, names and
comments are still there, the `model` block is an `nn.Module` and the shapes
stand in comments. It needs only PyTorch, so you can read it, change it and go
on training there. `tiny/model.safetensors` holds the params. In the folder
`tiny`:

```python
import torch
from safetensors.torch import load_file
from model import GPT2

model = GPT2()
model.load_state_dict(load_file("model.safetensors"))
logits = model(torch.tensor([[1, 2, 3]]))
```

`model.loss(idx, tgt)` is the loss of the train block. For data in columns it
takes the columns that the loss reads, such as `model.loss(x, y)`. Params that
the program freezes have `requires_grad=False`.

The model also takes another batch size and shorter rows if the program gives
both a name, as `B` and `T` in `tokens("rhymes.txt", B, T)`, and uses those
names for its shapes. It reads them from the shape of `idx` and computes from
them what the program computes from the constants. A param with an axis of `T`,
such as `wpe: f32[T, C]`, is cut to the length of the rows. The logits and the
loss are the same as frugl's up to the rounding of f32.

The tokens are those of your training data. In a model that learned from a
`.txt` file each character is a token and its number is its place in
`sorted(set(text))`, where `text` is all the text of the `data` clause.

## Models checked against transformers

[The newest LLMs](newest-models.md) with their memory and commands have a page of their own.

The largest difference between frugl's logits and those of transformers in
float32, and a budget that a full fine-tune ran in. Greedy decoding gave the
same text for every prompt tried. Each section has the batch, the method and
what was not checked.

| | logits within | full fine-tune in |
|---|---|---|
| [SmolLM2-135M](#smollm2-135m-from-hugging-face) | 1.4e-4 | 2.25 GiB |
| [Qwen2.5-0.5B](#qwen25-05b-from-hugging-face) | 2.8e-4 | 4.5 GiB |
| [Qwen2.5-3B](#llama-32-1b-from-hugging-face), on a Kaggle CPU | 1.6e-4 | 20.04 GiB, 5 steps |
| [Qwen3-0.6B](#qwen3-06b-from-hugging-face) | 1.6e-4 | 4.5 GiB |
| [Llama 3.2 1B](#llama-32-1b-from-hugging-face) | 1.1e-4 | 8.25 GiB, 50 steps |
| [TinyLlama 1.1B](#tinyllama-11b-from-hugging-face) | 5.3e-5 | 7 GiB |
| [Gemma 3 270M](#gemma-3-270m-from-hugging-face) | 1.1e-4 | 4.5 GiB |
| [Gemma 3 4B](#gemma-3-4b-from-hugging-face), on a 16-core cloud CPU | 3.4e-4 | only LoRA was run |
| [Gemma 4 E2B](#gemma-4-e2b-from-hugging-face) | 4.0e-4 | only LoRA was run |
| [Gemma 4 E4B](#gemma-4-e4b), on a 16-core cloud CPU | 3.6e-4 | only LoRA was run |

Qwen2.5-7B has not been run.

## Other Llama-family models

`frugl new` writes a program for another model on Hugging Face as it does for
[SmolLM2](#smollm2-135m-from-hugging-face). It reads only the model's
`config.json`. `frugl plan` then says whether a full fine-tune fits in your
memory and what it takes. Planning needs no weights and no tokenizer, so given
the model's id, `frugl new` downloads only its `config.json`, to the cache
that [`frugl chat`](#chat) uses:

```
frugl new HuggingFaceTB/SmolLM2-1.7B -o smollm2-1.7b.frugl
frugl plan smollm2-1.7b.frugl --budget 12GiB
```

It also takes the path of a `config.json`.

The program trains at batch 4x128 with AdamW. `--batch` and `--context`
set other sizes, and `--lora 16` writes a program that trains
[LoRA](#lora) instead, which plans 5.93 GiB for the 1.7B model. `--chat`
writes one that learns from
[conversations](#fine-tuning-on-conversations). Without a budget, the
full fine-tune of the 1.7B model plans 22.04 GiB. The params and AdamW
state alone take 19.13 GiB, so nothing fits in 12 GiB.
The program has an `allow` line, commented out, that lets the planner
store activations in bf16 and the optimizer state in int8. Remove the `//`
in front of it and the same command fits:

```
persistent             9.61 GiB  (10321741952 bytes)  params 6.38 GiB, optimizer state 3.24 GiB, alignment padding 3.06 KiB
...
total planned         11.99 GiB  (12876120576 bytes)
...
budget 12.00 GiB: fits, 8.37 MiB to spare
recomputed in the backward pass: cheap ops in layers 0-22
  1725 values, 723.71 MFLOP more per step (+0.01%), 22.04 GiB planned without recomputation
optimizer state stored in int8: 436 states, with a scale per block of up to 256 values
  9.51 GiB less than in f32, 236.17 GFLOP more per step to read and store it (+4.43%)
```

The search took under a second on an M4 MacBook Air. It took 18 seconds before 0.2.0.

`frugl new` takes `LlamaForCausalLM`, `MistralForCausalLM`,
`Qwen2ForCausalLM` and `Qwen3ForCausalLM` configs, with tied or separate
LM heads, grouped-query attention and a `head_dim` of its own. It writes a
program only when the program computes what transformers computes.
Otherwise it stops and names the config field it cannot follow: a
`rope_scaling` other than Llama 3's and YaRN, a `sliding_window` shorter than the
context, an activation other than SiLU and extra biases. It also refuses
other architectures and sizes far above those of any model: more than 1,024
layers, heads, experts or numbers in a head (`head_dim`), a `hidden_size`
above 1,048,576, an `intermediate_size` above 4,194,304 or a `vocab_size`
above 4,294,967,296. `Gemma3ForCausalLM` gets a program of its own,
described in [Gemma 3 270M](#gemma-3-270m-from-hugging-face). So do Gemma 4
E2B, E4B and 12B, described in [Gemma 4 E2B](#gemma-4-e2b-from-hugging-face),
[Gemma 4 E4B](#gemma-4-e4b) and [Gemma 4 12B](#gemma-4-12b),
`Qwen3MoeForCausalLM` and `Qwen2MoeForCausalLM`, described in
[Mixture-of-experts models](#mixture-of-experts-models), and
`Qwen3_5ForConditionalGeneration` and `Qwen3_5MoeForConditionalGeneration`,
described in [Qwen 3.5](#qwen-35), `Qwen4MoeForConditionalGeneration`,
described in [Qwen4-35B-A3B](#qwen4-35b-a3b),
`Inkling2LoopForConditionalGeneration`, described in
[Inkling-2-Mini](#inkling-2-mini), `ZayaForCausalLM`, described in
[ZAYA1.5](#zaya15), and
`MuseGlimmerForConditionalGeneration`, described in
[Muse Glimmer 1.5](#muse-glimmer-15), `GPT2LMHeadModel`, described in
[GPT-2](#gpt-2-from-hugging-face), `NanbeigeForCausalLM`, described in
[Nanbeige 4.3](#nanbeige-43), `Lfm3ForCausalLM`, described in
[LFM3](#lfm3), `Dory2ForCausalLM`, described in [Dory 2.0](#dory-20),
`NemotronHForCausalLM`, described in [Nemotron 3 and Cascade 3](#nemotron-3-and-cascade-3),
`GraniteForCausalLM`, described in [Granite](#granite),
`SmolLM3ForCausalLM`, described in [SmolLM3](#smollm3), `Olmo2ForCausalLM`,
described in [OLMo 2](#olmo-2), and `Olmo3ForCausalLM`, `AionInstructForCausalLM` and
`MiniCPM5MoEForCausalLM`, described in
[OLMo 3, Aion and MiniCPM5-MoE](#olmo-3-aion-and-minicpm5-moe). For any other design
[write a page of text](add-a-model.md). The
larger Gemma 3 models also read images. frugl runs
[their text model](#gemma-3-4b-from-hugging-face). It does so for
[Qwen2-VL, Qwen2.5-VL and Qwen3-VL](#qwen-vl) too and for any
`ForConditionalGeneration` whose `text_config` is one of these models and whose
files name its tensors `model.language_model.` or `language_model.`, whoever
made it: MiniCPM-V 4.7 and MiniCPM-OCR have the text model of a Qwen 3.5 and
LFM3-VL and LFM3-Omni have an LFM3. If frugl's tests never ran the class around the
text model, `frugl new` and `frugl chat` say so and name
[the comparison](add-a-model.md#4-compare-with-the-original) to run first.

These checks use `crates/frugl-train/tests/smollm2.rs` and transformers
5.26 in float32:

- For SmolLM2-135M, the program builds the same graph as
  [smollm2.frugl](../crates/frugl-train/tests/models/smollm2.frugl), which was
  written by hand, and plans the same step. Both programs gave the same numbers
  in the check against transformers.
- For Qwen2.5-0.5B, with the biases of its query, key and value
  projections, on a batch of 1x128 tokens: logits within 1.5e-4 (the
  largest is 25.3), loss within 1.2e-6 of transformers' logits summed in
  float64 and gradients within 1.0e-3 (the largest is 3.8).
- For Mistral, only a small random `MistralForCausalLM` with a separate
  LM head was checked: logits within 3.1e-5. No real Mistral weights were
  checked, since the smallest are 14 GB.
- For Llama 3.2 1B, with Llama 3's RoPE scaling, see
  [its own section](#llama-32-1b-from-hugging-face).
- For Qwen3-0.6B, with RMSNorm on each query and key head, see
  [its own section](#qwen3-06b-from-hugging-face).

To check another model, run `smollm2_reference.py` as for
[SmolLM2](#checked-against-transformers). If a batch of 4x128 needs too
much memory, give a smaller one after the directory, as in `DIR 1 128`.
Then:

```
FRUGL_SMOLLM2_DIR=DIR cargo test --release -p frugl-train --test smollm2 generated -- --ignored --nocapture
```

Planning works for any model that `frugl new` takes. Training needs more:
the weights, in one `model.safetensors` or in several files with an index,
and a tokenizer frugl reads, a `tokenizer.json` with a byte-level or
SentencePiece BPE model. For TinyLlama, a Llama 2 model, see
[its own section](#tinyllama-11b-from-hugging-face).

For Qwen2.5-0.5B, `frugl new` writes the same model as
[qwen2.5.frugl](../crates/frugl-train/tests/models/qwen2.5.frugl), which was
written by hand. Its loss covers all 151,936 rows of the embedding, as
transformers' loss does. The one written by hand leaves out the 271 padding
rows past the tokenizer's 151,665 tokens with `classes = V`, as the GPT-2
examples do.

## Any other model from Hugging Face or PyTorch

frugl writes the language models [above](#other-llama-family-models) by itself. For
other models `frugl new` asks PyTorch for the graph of the model and writes that as a
program that you can read, change and train. It needs `pip install torch
transformers`, and for the models of timm also `pip install timm`:

```
pip install torch transformers
frugl new BAAI/bge-small-en-v1.5 -o bge.frugl
frugl plan bge.frugl --budget 1GiB
```

The first line that starts with `frugl` writes the program `bge.frugl` and the
weights `bge.safetensors`. `--batch` and `--context` set `B` and `T`. `T` is always 77
for CLIP. No code of the model's repository runs and no pickle is read. What you get
depends on the model:

| Model | The columns of a batch | It learns |
|---|---|---|
| Embeddings, such as BGE, E5 and all-MiniLM | `idx`, `mask` and `idx_2`, `mask_2` | that two texts of a row belong together |
| `ForSequenceClassification`, also rankers | `idx`, `mask`, often `kind`, and `label`, or `y` for numbers | the class or the numbers of a text. With several tags for a text `label` has a 1 for each that is right |
| `ForMaskedLM`, such as BERT and RoBERTa | `idx`, `mask`, `label` | the tokens that `label` has. -100 marks the other places |
| `ForTokenClassification` | `idx`, `mask`, `label` | a class for each token |
| T5 and translators such as OPUS-MT | `idx`, `mask`, `before`, `label` | the next token of the answer. `before` is the answer moved right by one |
| CLIP | `image`, `idx`, `mask` | which text belongs to which image |
| Image classifiers of transformers and timm | `image`, `label` | the class of an image |
| GPT-2, OPT and other language models | tokens in `train.bin` and `val.bin` | the next token |

`mask` is 1 at the tokens of a text and 0 where it is filled up. The tokenizer of the
model makes both. This writes 1,000 pairs of texts for the model above:

```python
import numpy as np
from safetensors.numpy import save_file
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("BAAI/bge-small-en-v1.5")

def columns(texts, end):
    t = tokenizer(texts, padding="max_length", truncation=True, max_length=128, return_tensors="np")
    return {"idx" + end: t["input_ids"].astype(np.int32), "mask" + end: t["attention_mask"].astype(np.int32)}

save_file({**columns(questions, ""), **columns(answers, "_2")}, "train.safetensors")
```

A model that reads two texts as one row, such as a ranker, gets both from
`tokenizer(questions, answers, ...)`. Its `token_type_ids` are the column `kind`, 0 in the
first text and 1 in the second. Some models want a word such as `query: ` in front of
each text. Their page says which.

Write `val.safetensors` the same way from other pairs. Then `frugl train bge.frugl
--save bge.ck` trains it and `frugl export bge.frugl --load bge.ck -o new.safetensors`
writes the params back under the names that they have in PyTorch, after `model.`.

### A model of your own from PyTorch

Export it with a batch and a context that are no size of the model, such as 97 and
127. This needs PyTorch 2.9 or newer:

```python
import torch

tokens = torch.zeros(97, 127, dtype=torch.long)
exported = torch.export.export(model.eval(), (tokens,))
torch.export.save(exported, "model.pt2")
```

```
frugl new model.pt2 -o mine.frugl
```

The program starts with `const B = 97;  const T = 127;`. Set `B` to the batch that you
want to train with and `T` to your context, up to the one that you exported. Set the
steps and the learning rate in the `train` block. Then plan and train:

```
frugl plan mine.frugl --budget 4GiB
```

A model that takes only tokens learns from `train.bin` and is tested on `val.bin`, both
next to the program. Write them from two text files with the tokenizer of your model:

```
frugl encode my_text.txt --tokenizer tokenizer.json -o train.bin
frugl encode my_other_text.txt --tokenizer tokenizer.json -o val.bin
frugl train mine.frugl --save mine.ck
```

Any other model learns from `train.safetensors` and `val.safetensors`. Its `batch` line
names the columns and [Your own columns](#your-own-columns) shows how to write them.

The model takes one or more tensors whose first axis is the batch and gives one tensor.
The shape of that says how it learns: logits `[B, T, V]` learn the next token if the
model takes only tokens `[B, T]`, and a label for each place otherwise. `[B, K]` learns
a class of each row, `[B, K, H, W]` a class of each pixel and `[B]` or `[B, 1]` a number.
A model that gives a single number gives its own loss. Change the `loss` line of the
program for anything else.

A param with `requires_grad = False` stays frozen, and so do buffers such as the mean and
the variance of a batch norm. An op that frugl does not know is an error with its name,
the module and the line of your model that calls it.

### Change the program

The layers are a loop, the params and most lines have the names of the model, and each
line shows its shape. So a change is a line or two:

- **Dropout.** Wrap a value in `dropout(x, 0.1)`, such as what a layer adds to `x`. It is
  on in training and off in evaluation. BERT has it after the embeddings and on the
  output of the attention and of the MLP.
- **Another norm.** `frugl parts` lists the functions that come with frugl, such as
  `norm(x, scale)`. Call one of these or write your own function above `forward`. Leave the
  param of a bias that nothing reads any more, since every tensor of the weights file needs
  a param. `frugl check` then says that it learns nothing.
- **LoRA.** Add two params for each matrix and add their product to it. Params without a
  tensor in the file start from what stands after `=`:

```frugl
  param query_a: f32[L, 8, C] = normal(0.02);
  param query_b: f32[L, C, 8] = zeros;
```

```frugl
    let query_layer = (x @ m.query[l].T + x @ m.query_a[l].T @ m.query_b[l].T * 2.0 + m.query_bias[l]).reshape(B, T, 12, 32).permute(0, 2, 1, 3);
```

A `freeze` line in the `train` block keeps the params of the model as they are and trains
only the new ones. It takes their names, where `*` stands for any letters:

```frugl
  freeze    *embeddings, *_LayerNorm, *_dense, *_bias, query, key, value;
  store     f32 for frozen;
```

Without the `store` line the frozen params round to bf16. If the program has a `freeze` line, add
the names to it. A higher rate suits LoRA, such as `lr = 1e-3`. [LoRA](#lora) has more.

## Qwen2.5-0.5B from Hugging Face

[Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B) has 494,032,768
params: 24 layers, 896 channels, 14 query heads over 2 key/value heads, biases
on the query, key and value projections, RoPE with base 1000000 and an LM head
tied to the embedding. Its tokenizer has 151,665 tokens, so its token files
hold uint32 tokens. The embedding has 151,936 rows and the model gives the
logits of all of them, as transformers does. Download the weights (988 MB),
the config and the tokenizer, let `frugl new` write the program and continue a
prompt:

```
curl -fL --create-dirs -o "qwen2.5/#1" "https://huggingface.co/Qwen/Qwen2.5-0.5B/resolve/main/{config.json,model.safetensors,tokenizer.json}"
frugl new qwen2.5/config.json -o qwen2.5/qwen2.5.frugl
frugl sample qwen2.5/qwen2.5.frugl --load qwen2.5/model.safetensors --tokenizer qwen2.5/tokenizer.json --prompt "The capital of France is" --tokens 40 --temperature 0
```

The 40 tokens are the ones transformers picks.

Qwen2's `tokenizer.json` puts text in Unicode normalization form C (NFC)
and splits words by its own pattern: every digit is a word, a word of
letters may start with any one character that is no letter, number or
line break, and line breaks join the characters before them. frugl uses
the NFC tables of Unicode 9.0, the version tokenizers normalizes by.

### Checked against transformers

`crates/frugl-train/tests/qwen2.rs` compares frugl with transformers 5.26,
tokenizers 0.23.3 and PyTorch 2.15 in float32. On a batch of 4x128 tokens
of tiny Shakespeare the logits differ by at most 2.8e-4, with logits up to
25.3. At temperature 0, frugl wrote the same 40 tokens as transformers
after 5 prompts: "The capital of France is", "ROMEO:", "Once upon a time,
there was a little dragon who", "The Eiffel Tower is in" and "The largest
planet in the solar system is". With `<|endoftext|>` put first on both
sides, it also matched after "def fibonacci(n):" and a Chinese prompt
whose continuation has tokens above 65,535.

The tokenizer was checked on 1,311,558 strings: every line and word of
tiny Shakespeare, every token of the vocabulary alone and after a space,
random token sequences, every Unicode character below U+30000 in five
contexts and Hangul letters that compose into syllables. frugl gave the
tokens of tokenizers for all of them. NFC changes 200,553 of them.

To rerun the check, put the model's `config.json`, `model.safetensors`,
`tokenizer.json` and `tokenizer_config.json` in a directory DIR. The check
takes about a minute and 5.5 GB of memory:

```
curl -L -o DIR/input.txt https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
python crates/frugl-train/tests/qwen2_reference.py DIR DIR/input.txt DIR
FRUGL_QWEN2_DIR=DIR cargo test --release -p frugl-train --test qwen2 -- --ignored --nocapture
```

### Fine-tuning

In float32 with AdamW the step plans 7.55 GiB. With int8 optimizer state and a
budget of 4.5 GiB it fits on a 16 GB Mac. This run took [a program written by
hand](../crates/frugl-train/tests/models/qwen2.5.frugl), which allows that and
whose loss leaves out the padding rows. It is from before frugl 0.5.10, which
planned 8.08 GiB without a budget:

```
curl -fL -o qwen2.5/qwen2.5.frugl https://raw.githubusercontent.com/ambujone/frugl/main/crates/frugl-train/tests/models/qwen2.5.frugl
examples/shakespeare/fetch.sh
frugl encode examples/shakespeare/shakespeare.txt --tokenizer qwen2.5/tokenizer.json -o qwen2.5/train.bin
frugl encode examples/shakespeare/shakespeare_val.txt --tokenizer qwen2.5/tokenizer.json -o qwen2.5/val.bin
frugl train qwen2.5/qwen2.5.frugl --backend c --threads 3 --budget 4.5GiB --tokenizer qwen2.5/tokenizer.json --steps 50 --prompt "ROMEO:" --sample 60 --seed 1 --save tuned.ck
```

```
budget 4.50 GiB: planned 4.47 GiB
recomputed in the backward pass: cheap ops in layers 1-23 and outside the layers, every op in layer 0
  1964 values, 11.78 GFLOP more per step (+0.76%), 8.08 GiB planned without recomputation
optimizer state stored in int8: 580 states, with a scale per block of up to 256 values
  2.75 GiB less than in f32, 68.18 GFLOP more per step to read and store it (+4.41%)
```

The loss on 10 held-out batches is 4.143 with the downloaded weights and
3.785 after 50 steps. The first is the loss of a run with `lr = 0.0` and
`eval every 1`. After the 50 steps the model continued "ROMEO:" like this at
temperature 0.8:

```
ROMEO: But what shall I do?

Coriolanus:
This is the way: I'll stay here till the time
The cover of night shall be sprung on me.
```

The gradients were checked with the program that `frugl new` writes, as
[Other Llama-family models](#other-llama-family-models) says. Not checked
yet: Qwen2.5 sizes other than 0.5B and 3B, and a context longer than the
128 tokens the program sets with `T`.

## Llama 3.2 1B from Hugging Face

[Llama 3.2 1B](https://huggingface.co/meta-llama/Llama-3.2-1B) has
1,235,814,400 params: 16 layers, 2048 channels, 32 query heads over 8
key/value heads, RoPE with base 500000 scaled as Llama 3 scales it and an
LM head tied to the embedding. Its tokenizer has 128,256 tokens. There is
no example program: `frugl new` writes one from the model's `config.json`.
Meta's repository asks you to accept its license first. The copy at
`unsloth/Llama-3.2-1B`, which these checks used, needs no sign-in.
Download the config, the weights (2.47 GB) and the tokenizer, then
continue a prompt:

```
curl -L -o config.json https://huggingface.co/unsloth/Llama-3.2-1B/resolve/main/config.json
curl -L -o model.safetensors https://huggingface.co/unsloth/Llama-3.2-1B/resolve/main/model.safetensors
curl -L -o tokenizer.json https://huggingface.co/unsloth/Llama-3.2-1B/resolve/main/tokenizer.json
frugl new config.json -o llama3.2-1b.frugl --batch 1 --context 128
frugl sample llama3.2-1b.frugl --load model.safetensors --tokenizer tokenizer.json --prompt "The capital of France is" --tokens 40 --temperature 0 --threads 2
```

```
The capital of France is Paris. It is the most populous city in France and the country’s capital and largest city. Paris is the most populous urban area in the European Union and the world’s 4th most populous urban
```

These are the 40 tokens that transformers picks. Sampling keeps the params
in bf16 and holds them once. A run that generates one token on the CPU
peaked at 2.88 GiB.

Llama 3 scales RoPE so that the model reads contexts longer than its
training. `frugl new` writes the scaling into the program as a function,
`rope_freq`, that computes the frequency of each pair of channels as
transformers does. Llama 3's `tokenizer.json` splits words by Qwen2's
pattern, except that a word of numbers holds up to three. A word that is a
token of the vocabulary becomes that token without merges. A document
starts with `<|begin_of_text|>`. Sampling stops at `<|end_of_text|>`,
`<|eot_id|>` or `<|eom_id|>`.

### Checked against transformers

`crates/frugl-train/tests/llama3.rs` compares the program that `frugl new`
writes with transformers 5.26, tokenizers 0.23.3 and PyTorch 2.15 in
float32. On a batch of 1x128 tokens of tiny Shakespeare the logits differ
by at most 1.1e-4, with logits up to 28.6. At temperature 0, frugl wrote
the same tokens as transformers for 4 prompts: "The capital of France
is", "def fibonacci(n):", "Once upon a time, there was a little dragon
who" and a Chinese prompt, whose continuation ends after 27 tokens.

The tokenizer was checked on 1,324,062 strings, made as for Qwen2.5 with
more slices of the text, more random token sequences and runs of digits.
frugl gave the tokens of tokenizers for all of them.

To rerun the check, put the model's `config.json`, `model.safetensors`,
`tokenizer.json` and `tokenizer_config.json` in a directory DIR. The
reference script peaked at 9.2 GB. The check took 37 seconds and peaked at
11.1 GB:

```
curl -L -o DIR/input.txt https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
python crates/frugl-train/tests/llama3_reference.py DIR DIR/input.txt DIR
FRUGL_LLAMA3_DIR=DIR cargo test --release -p frugl-train --test llama3 -- --ignored --nocapture --test-threads 1
```

### Fine-tuning

In float32 with AdamW the step at batch 1x128 plans 15.24 GiB. With bf16
activations and int8 optimizer state it fits in 8.25 GiB. This run is from
before frugl 0.5.10, when the step planned 15.40 GiB in float32. It used the
program above with its `allow` line on and `eval every 10 on val batches
10`:

```
examples/shakespeare/fetch.sh
frugl encode examples/shakespeare/shakespeare.txt --tokenizer tokenizer.json -o train.bin
frugl encode examples/shakespeare/shakespeare_val.txt --tokenizer tokenizer.json -o val.bin
frugl train llama3.2-1b.frugl --backend c --threads 2 --budget 8.25GiB --tokenizer tokenizer.json --steps 50 --seed 1
```

```
budget 8.25 GiB: planned 8.25 GiB
recomputed in the backward pass: cheap ops in layers 0-1
  156 values, 27.27 MFLOP more per step (+0.00%), 15.40 GiB planned without recomputation
stored in bf16 for the backward pass: 354 values in layers 0-15 and outside the layers
  256.03 MiB less than in f32, 401.23 MFLOP of conversions per step (+0.04%)
optimizer state stored in int8: 292 states, with a scale per block of up to 256 values
  6.87 GiB less than in f32, 170.54 GFLOP more per step to read and store it (+17.47%)
```

The loss on 10 held-out batches is 3.777 with the downloaded weights, the
loss of a run with `lr = 0.0`. It fell to 3.772 after 10 steps, 3.759
after 20, 3.749 after 30, 3.701 after 40 and 3.678 after 50. The steps
took 2.9 seconds each on an M4 with 2 threads and the process peaked at
9.0 GB. Not checked yet: a longer run, the gradients against transformers
and a context longer than 128 tokens.

The same program plans the larger Llama 3 models. At batch 1x256, these
are plans, not runs:

| | as written | smallest in f32 | with bf16 and int8 |
|---|---|---|---|
| Llama 3.2 1B | 15.75 GiB | 14.94 GiB | 8.07 GiB |
| Llama 3.2 3B | 39.09 GiB | 37.61 GiB | 19.75 GiB |
| Llama 3.1 8B | 94.65 GiB | 91.90 GiB | 47.30 GiB |

Their weights come in several safetensors files, with an index,
`model.safetensors.index.json`, that names the file of each tensor. frugl
reads them through the index, which can name only `.safetensors` files next
to it. Download `config.json` and the index to one
directory before `frugl new`, and the program it writes reads its weights
from the index. For Qwen2.5-3B, Qwen2.5-7B, Llama 3.2 3B and Llama 3.1 8B,
the tensor names of that program match the index exactly. Loading split
weights was checked on SmolLM2-135M split into two files: the params, the
losses and a greedy sample were the same as from its one file.

Qwen2.5-3B was loaded from its two files on a Kaggle CPU machine. Over 128
tokens its logits were within 1.6e-4 of transformers' in f32, and greedy
text matched for 3 prompts. Five steps of a full fine-tune ran in a
20.04 GiB plan, with bf16 activations and int8 optimizer state. Qwen3-1.7B
has also been loaded from its two files to generate text on a T4, but not
compared with transformers.

## TinyLlama 1.1B from Hugging Face

[TinyLlama-1.1B-Chat-v1.0](https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0)
is a Llama 2 model with 1,100,048,384 params: 22 layers, 2048 channels,
32 query heads over 4 key/value heads, RoPE with base 10000 and a
separate LM head. Its tokenizer is Llama 2's, SentencePiece's BPE with
32,000 tokens. There is no example program: `frugl new` writes one from
the model's `config.json`. Download the config, the weights (2.2 GB) and
the tokenizer, then continue a prompt:

```
curl -L -o config.json https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0/resolve/main/config.json
curl -L -o model.safetensors https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0/resolve/main/model.safetensors
curl -L -o tokenizer.json https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0/resolve/main/tokenizer.json
frugl new config.json -o tinyllama.frugl --batch 1 --context 128
frugl sample tinyllama.frugl --load model.safetensors --tokenizer tokenizer.json --prompt "Once upon a time, there was a little dragon who" --tokens 40 --temperature 0 --threads 2
```

```
Once upon a time, there was a little dragon who lived in a cave. He was very shy and didn't like to be seen. One day, he heard a beautiful voice singing in the distance. He followed the sound and found a beautiful
```

These are the 40 tokens that transformers picks. The run took about 21
seconds on an M4 with 2 threads while other jobs shared the machine,
compiling included, and peaked at 2.75 GB with the params in bf16.

Llama 2's `tokenizer.json` turns each space into `▁` and puts a `▁`
before the text. A word starts as one token per character. A character
with no token of its own becomes the tokens of its UTF-8 bytes, such as
`<0xF0>`, which is called byte fallback. Then the merges run on the whole
text, as for byte-level BPE. The text after an added token such as `</s>`
gets a `▁` of its own. A prompt starts with `<s>` and sampling stops at
`</s>`. Decoding turns `▁` back into spaces and drops the space before the
first word of a document. Mistral's `tokenizer.json` does the same with a
`Metaspace` pre-tokenizer. It puts a `▁` only at the start of the text.
It adds none after an added token or when the text already starts with a
space.

frugl follows `tokenizer.json`, as the tokenizers library and
transformers' `PreTrainedTokenizerFast` do. transformers 5 builds
`AutoTokenizer` for Llama 2 models from the vocabulary and the merges
alone and leaves out the file's normalizer. Its tokens differ for 293,321
of the test strings below, such as any that starts with a space or comes
after `</s>`. On the 1,208,971 test strings without the text of an added
token, the tokens of `tokenizer.json` are the ones SentencePiece 0.2.3
gives with TinyLlama's own `tokenizer.model`.

### Checked against transformers

`crates/frugl-train/tests/llama2.rs` compares the program that `frugl new`
writes with transformers 5.27, tokenizers 0.23.3 and PyTorch 2.15 in
float32. On a batch of 1x128 tokens of tiny Shakespeare the logits differ
by at most 5.3e-5, with logits up to 24.2. At temperature 0, frugl wrote
the same text as transformers for 6 prompts: "The capital of France is",
"def fibonacci(n):", "Once upon a time, there was a little dragon who", a
Chinese prompt, an empty prompt and a prompt in the model's chat format
with `</s>` inside it.

The tokenizer was checked on 1,209,305 strings, made as for
[Llama 3](#llama-32-1b-from-hugging-face) with runs of spaces, `▁` in the
text, added tokens in context and the whole of tiny Shakespeare as one
string. frugl gave the same tokens as `PreTrainedTokenizerFast` for all
of them and decoded them to the same text. The same check passed for the
`tokenizer.json` of Llama 2 7B (the copy at `NousResearch/Llama-2-7b-hf`,
1,209,305 strings) and of Mistral 7B v0.1 (1,208,519 strings). No Llama 2
7B or Mistral weights were loaded.

To rerun the check, put the model's `config.json`, `model.safetensors` and
`tokenizer.json` in a directory DIR. Without `model.safetensors`, the
script checks only the tokenizer. The reference script took 6 minutes. The
check took 96 seconds with `FRUGL_THREADS=2` and peaked at 9.0 GB:

```
curl -L -o DIR/input.txt https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
python crates/frugl-train/tests/llama2_reference.py DIR DIR/input.txt DIR
FRUGL_LLAMA2_DIR=DIR cargo test --release -p frugl-train --test llama2 -- --ignored --nocapture --test-threads 1
```

### Fine-tuning

In float32 with AdamW the step at batch 1x128 plans 12.97 GiB. With int8
optimizer state it fits in 7 GiB. This run is from before frugl 0.5.10, when
the step planned 13.13 GiB in float32. It used the program above with its
`allow` line on and `eval every 10 on val batches 10`:

```
examples/shakespeare/fetch.sh
frugl encode examples/shakespeare/shakespeare.txt --tokenizer tokenizer.json -o train.bin
frugl encode examples/shakespeare/shakespeare_val.txt --tokenizer tokenizer.json -o val.bin
frugl train tinyllama.frugl --backend c --threads 2 --budget 7GiB --tokenizer tokenizer.json --steps 20 --seed 1
```

```
budget 7.00 GiB: planned 6.99 GiB
recomputed in the backward pass: cheap ops in layers 0-1
  156 values, 21.37 MFLOP more per step (+0.00%), 13.13 GiB planned without recomputation
optimizer state stored in int8: 402 states, with a scale per block of up to 256 values
  6.11 GiB less than in f32, 151.81 GFLOP more per step to read and store it (+18.48%)
```

The token files hold the same tokens as the tokenizers library gives for
the text, with `<s>` first. The loss on 10 held-out batches is 3.360 with
the downloaded weights, the loss of a run with `lr = 0.0`. It fell to
3.199 after 10 steps and was 3.213 after 20. The process peaked at 7.6 GB.
The steps took 4.8 seconds each on an M4 with 2 threads, but other jobs
shared the machine, so an idle M4 is faster. Not checked yet: a longer
run, the gradients against transformers and a context longer than 128
tokens.

## Qwen3-0.6B from Hugging Face

[Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) has 596,049,920
params: 28 layers, 1024 channels, 16 query heads over 8 key/value heads,
RoPE with base 1000000, no biases and an LM head tied to the embedding.
There is no example program: `frugl new` writes one from the model's
`config.json`. Download the config, the weights (1.5 GB), the tokenizer
and the generation config, then continue a prompt:

```
curl -L -o config.json https://huggingface.co/Qwen/Qwen3-0.6B/resolve/main/config.json
curl -L -o model.safetensors https://huggingface.co/Qwen/Qwen3-0.6B/resolve/main/model.safetensors
curl -L -o tokenizer.json https://huggingface.co/Qwen/Qwen3-0.6B/resolve/main/tokenizer.json
curl -L -o generation_config.json https://huggingface.co/Qwen/Qwen3-0.6B/resolve/main/generation_config.json
frugl new config.json -o qwen3-0.6b.frugl --batch 1 --context 128
frugl sample qwen3-0.6b.frugl --load model.safetensors --tokenizer tokenizer.json --prompt "The capital of France is" --tokens 40 --temperature 0 --threads 2
```

```
The capital of France is Paris. The capital of Italy is Rome. The capital of Spain is Madrid. The capital of China is Beijing. The capital of Japan is Tokyo. The capital of India is New Delhi. The capital
```

These are the 40 tokens that transformers picks. The run took 28 seconds
on an M4 with 2 threads while other jobs ran, compiling included, and the
process peaked at 1.57 GB.

Qwen3 differs from Qwen2 in three ways that the program follows. Its
heads have 128 channels, as `head_dim` says, though 1024 channels over 16
heads would give 64. So the queries have 2048 channels and the program
sets `HS` and `QC`, the query channels, from `head_dim`. Each query and
key head goes through RMSNorm, with weights `q_norm` and `k_norm`, before
RoPE. And there are no biases. The weights file also holds
`lm_head.weight`, a copy of the embedding. frugl accepts a tensor that no
param reads only when it is a byte-for-byte copy of one that a param
reads, so the tied model loads as it does in transformers.

The tokenizer is Qwen2's with 4 more added tokens, `<think>`,
`</think>`, `<tool_response>` and `</tool_response>`, 151,669 in all.
Qwen3-0.6B is the chat model, and its `generation_config.json` ends a
reply at `<|im_end|>` too. When that file sits next to `tokenizer.json`,
frugl stops at every token its `eos_token_id` names, as transformers'
`generate` does. Without the file, frugl stops only at `<|endoftext|>`.

### Checked against transformers

`crates/frugl-train/tests/qwen3.rs` compares the program that `frugl new`
writes with transformers 5.27, tokenizers 0.23.3 and PyTorch 2.15 in
float32. On a batch of 4x128 tokens of tiny Shakespeare the logits differ
by at most 1.6e-4, with logits up to 27.0. At temperature 0, frugl wrote
the same 40 tokens as transformers after 4 prompts: "The capital of
France is", "def fibonacci(n):", "Once upon a time, there was a little
dragon who" and a Chinese prompt. After a question in the model's chat
format, it wrote the same 9 tokens and stopped before `<|im_end|>`, as
`generate` does.

The gradients were checked as for
[other models](#other-llama-family-models), with
`crates/frugl-train/tests/smollm2_reference.py` at 1x128. The loss was within 5.9e-7 of
transformers' logits summed in float64 and the gradients within 1.7e-3
(the largest is 2.0), those of `q_norm` and `k_norm` included.

The tokenizer was checked on 1,311,568 strings, made as for Qwen2.5 with
the added tokens. frugl gave the tokens of tokenizers for all of them.

To rerun the check, put the model's `config.json`,
`generation_config.json`, `model.safetensors`, `tokenizer.json` and
`tokenizer_config.json` in a directory DIR. The reference script peaked at
4.8 GB:

```
curl -L -o DIR/input.txt https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
python crates/frugl-train/tests/qwen3_reference.py DIR DIR/input.txt DIR 4 128
FRUGL_QWEN3_DIR=DIR cargo test --release -p frugl-train --test qwen3 -- --ignored --nocapture --test-threads 1
```

### Fine-tuning

`frugl new` writes a program at batch 4x128 by default. In float32 with
AdamW its step plans 9.02 GiB. With bf16 activations and int8 optimizer
state it fits in 4.5 GiB. This run is from before frugl 0.5.10, when the step
planned 9.62 GiB in float32. It used that program with its `allow` line on
and `eval every 10 on val batches 10`:

```
examples/shakespeare/fetch.sh
frugl new config.json -o qwen3-0.6b-train.frugl
frugl encode examples/shakespeare/shakespeare.txt --tokenizer tokenizer.json -o train.bin
frugl encode examples/shakespeare/shakespeare_val.txt --tokenizer tokenizer.json -o val.bin
frugl train qwen3-0.6b-train.frugl --backend c --threads 3 --budget 4.5GiB --tokenizer tokenizer.json --steps 50 --prompt "ROMEO:" --sample 60 --seed 1 --save tuned.ck
```

```
budget 4.50 GiB: planned 4.50 GiB
recomputed in the backward pass: cheap ops in layers 14-27 and outside the layers, every op in layers 0-13
  4509 values, 189.25 GFLOP more per step (+10.02%), 9.62 GiB planned without recomputation
stored in bf16 for the backward pass: 158 values in layers 0-27 and outside the layers
  281.03 MiB less than in f32, 888.29 MFLOP of conversions per step (+0.05%)
optimizer state stored in int8: 620 states, with a scale per block of up to 256 values
  3.31 GiB less than in f32, 82.25 GFLOP more per step to read and store it (+4.35%)
```

The loss on 10 held-out batches is 4.640 with the downloaded weights, the
loss of a run with `lr = 0.0`. It fell to 4.174 after 10 steps, 4.078
after 20, 4.039 after 30, 3.992 after 40 and 3.966 after 50. The 50 steps
took 469 seconds on an M4 with 3 threads while other jobs ran, and the
process peaked at 6.36 GB. After the 50 steps the model continued
"ROMEO:" like this at temperature 0.8:

```
ROMEO: But how rose you to meet my eyes?

ROMEO:
In the court of My lordship by a man's hand,
I must call to supper.
```

The same program plans the larger dense Qwen3 models from their
`config.json`. At batch 1, these are plans, not runs:

| | context | as written | smallest in f32 | with bf16 and int8 |
|---|---|---|---|---|
| Qwen3-1.7B | 512 | 23.37 GiB | 20.80 GiB | 11.18 GiB |
| Qwen3-1.7B | 2048 | 37.58 GiB | 22.03 GiB | 12.24 GiB |
| Qwen3-4B | 512 | 52.27 GiB | 46.88 GiB | 24.43 GiB |
| Qwen3-4B | 2048 | 83.36 GiB | 48.33 GiB | 25.60 GiB |

Qwen3-4B has 32 heads of 128 channels over 2560 channels, so its queries
are wider than its hidden size, as in Qwen3-0.6B. Qwen3-1.7B has only
generated text, on a T4. Qwen3-4B has not been loaded yet. Not checked yet:
the logits of other Qwen3 sizes and a context longer than 128 tokens.

## Mixture-of-experts models

`frugl new` writes a program from a `Qwen3MoeForCausalLM` config, such as
that of [Qwen3-30B-A3B](https://huggingface.co/Qwen/Qwen3-30B-A3B). The
model has 30,532,122,624 params: 48 layers of 2048 channels, and in each
layer 128 experts in place of the MLP, each an MLP of 768 channels. A
router picks 8 experts for each token, so a token reads about 3 billion of
the params.

In the program the router is a matmul and a softmax. `rank` counts for
each expert how many have a larger share, the 8 with the lowest ranks are
picked and their shares are divided by their sum, as `norm_topk_prob`
says. The weights of the experts are params with an axis for the layers
and one for the experts, such as `gate_w: f32[L, E, H, C]`, read from one
tensor for each layer and expert. `m.gate_w[l][idx]` gathers the 8 picked
matrices and a matmul multiplies each with the token. No kernel copies
them: each product reads its matrix where the param holds it, in bf16, q8
or q4.

`Qwen2MoeForCausalLM` models such as
[Qwen1.5-MoE-A2.7B](https://huggingface.co/Qwen/Qwen1.5-MoE-A2.7B) also have
a shared expert in each layer. Every token goes through it besides the
experts that the router picks. A gate of its own, one row of weights and a
sigmoid, scales its output before it is added to theirs. The program reads
its weights as an MLP of `SH` channels: `shared_gate_w`, `shared_up_w` and
`shared_down_w`, with the gate in `share_w`.

`frugl serve`, `frugl chat` and `frugl sample` run the model on the CPU and
on CUDA. On Metal the products of the experts run on the CPU. With q4
weights at a context of 4096 frugl plans 17.40 GiB for Qwen3-30B-A3B, which
fits a 24 GB GPU. On a smaller one its experts wait in the
[computer's memory](memory-planning.md#experts-in-host-memory):

```
frugl serve Qwen/Qwen3-30B-A3B --backend cuda --weights q4 --context 4096
```

On an NVIDIA L4 this took 17,643 MiB of GPU memory. It generated 76.5
tokens per second after a 52-token prompt and 68.7 after a 596-token one,
where llama.cpp v1.1.1 with the Q4_0 file generated 99.0 and 95.5 in
17,383 MiB. The first token came after 0.22 s and 1.77 s, against 0.09 s
and 0.25 s (medians of 3 warm runs of 256 tokens, greedy, thinking off).
Of 6 greedy replies of up to 96 tokens, 3 had the same text as
llama.cpp's and 3 left it at a word where both were right. The two 4-bit
formats round the weights differently. frugl was ready 203 s after its
start, most of it reading and quantizing the 61 GB of weights, and
llama.cpp after 34 s.

### Checked against transformers

`crates/frugl-train/tests/qwen3_moe.rs` compares the program with
transformers 5.27 and PyTorch 2.15 in float32 on a model with 2 layers
and 8 experts, 3 for each token, whose weights
`qwen3_moe_reference.py` makes. The logits differ by at most 1.5e-6 and
greedy decoding gives the same tokens for 3 prompts. The same check on a
`Qwen2MoeForCausalLM` with a shared expert of 64 channels, whose weights
`qwen2_moe_reference.py` makes, gives logits within 2.2e-6 and the same
tokens.

Qwen3-30B-A3B was checked on a CPU machine with its weights in bf16. At
temperature 0, `frugl sample --prompts` wrote the same tokens as
transformers in float32 for 4 questions in the model's chat format: 40
tokens for 3 of them and the whole reply of 9 tokens for the fourth.

Not checked yet: the logits of Qwen3-30B-A3B and a context longer than
4096.

### LoRA on the attention

`frugl new --lora RANK` adds LoRA to the q, k, v and o projections of the
attention of a mixture-of-experts model. The experts and the router stay
frozen. Start with this default. [LoRA on the experts](#lora-on-the-experts)
is there to try and takes longer. The gradient of an update goes back through
the experts that each token picked in the later layers and through the shares
that the routers gave them. Which experts a token picks has no gradient, as in
transformers. The step reads the picked experts where the params hold them, in
bf16, q8 or q4, forward and backward.

```
frugl new Qwen/Qwen3-30B-A3B --lora 16 --weights q4 -o moe.frugl
frugl plan moe.frugl
```

For Qwen3-30B-A3B with q4 weights a rank-16 update adds 13,369,344
params. `frugl plan` gives 21.95 GiB for 4 rows of 128 tokens, of which
16.04 GiB are the params. With `--budget 21.5GiB` it recomputes values in
the backward pass and plans 21.49 GiB and with `--budget 17GiB` 16.92 GiB.
`frugl fit Qwen/Qwen3-30B-A3B --task lora --weights q4 --budget 21.5GiB`
plans 21.34 GiB for one row of 1,024 tokens.

Qwen3-30B-A3B trained this way for 30 steps of 4 x 128 tokens on one NVIDIA
A10 with 24 GB, on conversations from databricks-dolly-15k. The plan was
21.43 GiB and the GPU peaked at 22,363 MiB (21.84 GiB). That plan did not
count [156 MiB](#cuda) that frugl counts now. A step took 4.94 s at the
median. The loss on held-out conversations went from 2.506 to 1.537.
`--save` wrote only the LoRA, a file of 53.5 MB, and `frugl sample` answered
with it. This was one short run and no test of how good the model is.

`crates/frugl-train/tests/moe_lora.rs` checks the step on a model
with 3 layers and 8 experts, 3 for each token. Every gradient of the 24
LoRA tensors is within 1.2e-10 of central differences in f64, and so are
those of the router and the experts when nothing is frozen. In 40 steps on
one batch the loss went from 3.950 to 3.399 with bf16 weights and from
4.039 to 3.434 with q4. The C step gave the interpreter's losses bit for
bit, moved only the LoRA params and ran in an arena of the planned size,
also with a budget that makes it recompute. The same model trains on
Metal and with the CUDA step compiled as C. The test runs the same checks
on a `Qwen2MoeForCausalLM` of the same size with a shared expert. Its
gradients are within 1.1e-10, also those of the shared expert and its
gate, and its loss went from 3.993 to 3.303 with bf16 weights.

Not run yet: a longer fine-tune of Qwen3-30B-A3B, `--merge-lora` on it and
a full fine-tune of a mixture.

### LoRA on the experts

Start with [LoRA on the attention](#lora-on-the-attention), the default. LoRA on
the experts too gave little more in the one test so far and a step took 1.4
times as long. The test trained wikimind-moe-3B-A0.9B in q4 on one T4 for 513
steps of 8 rows, one run each, to sort questions into 77 kinds:

| | Right of 500 test questions | Time of a step |
|---|---|---|
| Before training | 0 | |
| Rank 16 on the attention | 392 | 323 ms |
| Rank 4 on the attention and every expert | 401 | 467 ms |

To try it on your data:

```
frugl new Qwen/Qwen3-30B-A3B --lora 4 --lora-targets all --weights q4 --batch 1 --context 1024 -o experts.frugl
frugl plan experts.frugl --backend cuda --budget 21.5GiB
```

`--lora-targets all` gives each expert of a Qwen3Moe or Qwen2Moe model a LoRA
of its own, next to the one on the attention. `--lora-targets gate,up,down`
adapts only the experts. `frugl plan` says whether a step fits your GPU before
you download the model.

`frugl export --merge-lora` adds the LoRA of each expert to its weights, so
the tuned model loads as the plain model. `frugl sample`, `frugl chat` and
`frugl serve` also read the file that `--save` writes. Give it a name such as
`experts.safetensors`.

### Training the experts

Training the experts themselves takes far more memory than LoRA on the
attention. `frugl new` without `--lora` writes a program that trains every
param. These are the plans for Qwen3-30B-A3B with 4 rows of 128 tokens, AdamW
and no budget:

| | Params | Optimizer state | Activations and gradients | Total |
|---|---|---|---|---|
| LoRA of rank 16, q4 weights | 16.04 GiB | 0.10 GiB | 5.80 GiB | 21.95 GiB |
| LoRA of rank 16, bf16 weights | 56.92 GiB | 0.10 GiB | 5.80 GiB | 62.82 GiB |
| Every param | 113.74 GiB | 227.48 GiB | 30.98 GiB | 372.20 GiB |

Params that train are in f32 and AdamW keeps two more values for each. The
backward pass also makes one gradient matrix for each token and each expert that
the token picked, before it adds them up for each expert. For one weight of one
layer that is `f32[4, 128, 8, 768, 2048]`, 24 GiB. It grows with the rows and
the tokens: one row of 128 tokens takes 6 GiB. So a small mixture of your own can
need much more memory than its params suggest. Run `frugl plan` before you train
one.

## Qwen 3.5

`frugl new` writes a program from the config.json of
[Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B), of the 2B, 4B and 9B
models and of [Qwen3.8-27B](#qwen38-27b). The program is the text model, which
has 752,393,024 params in the 0.8B. `frugl chat` and `frugl serve` also run the
part that [reads pictures](#pictures-with-qwen-35). frugl skips the tensors of
the draft head.

18 of the 24 layers have a Gated DeltaNet in place of attention. Each of its
heads keeps a matrix of 128 x 128 values that every token changes, so its
memory does not grow with the context. The program writes it with
`decay_solve` and `decay_mul`, which the
[language reference](language.md#recurrences-with-decay_mul-and-decay_solve)
describes. Every fourth layer has full attention with a KV cache.

```
frugl new Qwen/Qwen3.5-0.8B -o qwen3.5.frugl --batch 1 --context 1024
```

`frugl sample`, `frugl chat` and `frugl serve` then run it, and
`frugl new --lora` and `frugl new --chat` write programs that fine-tune it.
What does not work yet:

- GGUF export.
- Pictures in `frugl sample` or `frugl app`.
- Videos.
- A faster method for long texts. The scans go through the tokens one after
  another, on the GPU too.

A recurrent state cannot go back to an earlier token. The template drops the
empty think block of earlier replies, so each turn of a chat reads the whole
conversation again.

`crates/frugl-train/tests/qwen3_5.rs` compares Qwen3.5-0.8B with transformers
in float32 on 6 prompts: English, code, German with Chinese, Hindi with
numbers and the first 1,200 tokens of [how frugl works](how-it-works.md). The
logits are within 1.3e-4 (the largest is 31.3) at every position of the short
prompts and at 19 positions of the long one, on the CPU and on a Tesla T4.
Reading a token at a time gives the logits of the whole text within 6.9e-5 at
every position. Reading the prompt in chunks of up to 256 tokens gives the
logits after its last token within 3.2e-5. Greedy decoding adds the same
24 tokens as transformers to each prompt with either.

Qwen3.5-2B and 4B were compared in the same way on the CPU, with a long prompt
of 320 tokens. Their logits are within 1.6e-4 and greedy decoding adds the same
24 tokens.

`frugl serve` gave the same greedy replies as transformers in float32 to 5
requests with f32 and bf16 weights, on the CPU and on the T4. They were a
question, a chat of two turns, a question that needs a tool, the result of the
tool and a text of 2,863 tokens. `frugl chat` gave the same replies in a chat
of two turns and one of three. On the T4 with q8 weights 3 of the 5 replies
were the same. With q4 weights none were the same: the model made up the
weather instead of calling the tool. So use bf16 or q8 for a model this small.

The loss and the gradients of a LoRA update of rank 16 were compared on one
text of 1,024 tokens with those that transformers computes in float64. The
largest difference of a tensor is 2.9e-5 of its norm on the CPU and 4.8e-4 on
the T4.

On the T4 a LoRA fine-tune on the chats of the [support](../examples/support)
example, as plain text, took the validation loss from 2.44 to 1.33 in 300
steps of 2 x 512 tokens. It planned 9,647 MiB and the most GPU memory in use
was 9,799 MiB. The same chats with `--chat` took it from 1.60 to 0.35 in 100
steps. `frugl export --merge-lora` wrote that model. `frugl chat` gave the same
reply with it as with the checkpoint.

The 4B and 2B were trained on a Tesla T4 with 16 GB with LoRA of rank 16 on
databricks-dolly-15k, 40 steps of 1 x 1,024 tokens:

| | weights | planned | most GPU memory in use | loss on held-out chats |
|---|---|---|---|---|
| Qwen3.5-4B | bf16 | 12.80 GiB | 13,247 MiB | 1.46 to 0.93 |
| Qwen3.5-4B | q4 | 4.98 GiB | 5,244 MiB | 1.47 to 1.02 |
| Qwen3.5-2B | bf16 | 6.99 GiB | 7,298 MiB | 1.56 to 1.06 |

To plan about as much, give a `--budget` of 13, 5 and 7 GiB. Without one the
three steps now plan 20.20, 14.58 and 10.53 GiB with what CUDA itself takes.

The same 40 steps with the 9B and q4 weights ran on an NVIDIA A10G with 24 GB.
They planned 8.94 GiB, the most GPU memory in use was 9,451 MiB and the loss
went from 1.47 to 0.97. That takes a budget too, such as `--budget 9GiB`.

`--save NAME.safetensors` writes only the LoRA. For the 4B that file is
112 MB, and `frugl serve --load` ran it with q4 weights on the T4. PEFT 0.22.0
loaded the `adapter_model.safetensors` of a short run of the 0.8B on the whole
model in transformers. The log probabilities of the 20 likeliest tokens were
within 2.9e-5 of frugl's at every token of 4 replies, in float32 on the CPU.

On Metal only a small random model with the same layers was run. Its logits
and gradients match those of transformers. Qwen3.5-27B has not been run.

### Pictures with Qwen 3.5

`frugl chat --image` and `frugl serve` [show pictures](#questions-about-a-picture)
to these models. In the 0.8B 12 layers turn each patch of 16 x 16 pixels
into a vector and make one token of every 2 x 2 patches. The text model reads
those vectors in the place of its image tokens, with a row and a column as
their position. frugl writes a program for each part.

`crates/frugl-train/tests/qwen3_5_images.rs` compares Qwen3.5-0.8B with
transformers in float32 on the CPU on 5 pictures that take 70 to 234 tokens. The
vectors of the pictures are within 2.4e-4 and the logits within 3.7e-4 at the
118 positions compared. Greedy decoding adds the same tokens, up to 32.

On 5 scanned receipts of 880 to 1,610 tokens
[a merge of it](https://huggingface.co/inclusionAI/Uni-Merge-Qwen3.5-0.8B-DomainMix-16in1),
created on December 24, 2026, gives vectors within 3.2e-4, logits within 1.2e-4 and the
same 24 greedy tokens.

The files are read with frugl's own code and no library. The pixels are those
of Pillow 13.0.0 for 5,166 JPEG and PNG files of every kind that frugl reads,
and the size and the resized pixels are those that transformers 5.27.1 gives
the model. 320,000 damaged files gave an error or a picture and never a crash.

`frugl chat --image` answered a question about each of 5 files: a 12 megapixel
JPEG stored on its side as phones do, a progressive JPEG and three kinds of PNG.
At temperature 0 with f32 and with bf16 weights every reply was the same as that
of transformers in float32 to its end, 40 to 322 tokens. With q8 and q4 weights
the words were different. Both still gave the right animal and eye color, the
right numbers from a bar chart and the whole text of a sign. In a chat with four
questions about two pictures the replies with f32 weights were those of
transformers. With bf16 weights one of the four was shorter, "Orange." in place
of "The cat’s nose is pinkish-orange."

Not checked: pictures with the larger Qwen 3.5 models and with Qwen3.8-27B, and
the weights of the 0.8B on Metal, where only a small random model with the same
layers was run.

### Qwen3.8-27B

[Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) has the layers of
Qwen 3.5. Its text model has 64 layers and 26,895,998,464 params. A LoRA
fine-tune with q4 weights ran on one GPU with 24 GB, an NVIDIA A10. The
`qwen3.8` directory holds the model's files and the conversations:

```
frugl new qwen3.8/config.json --lora 16 --chat --weights q4 --batch 1 --context 1024 -o qwen3.8/tune.frugl
frugl train qwen3.8/tune.frugl --backend cuda --budget 20GiB --tokenizer qwen3.8/tokenizer.json --steps 40 --save lora/adapter_model.safetensors
frugl serve qwen3.8/tune.frugl --load lora/adapter_model.safetensors --tokenizer qwen3.8/tokenizer.json --backend cuda --weights q4
```

The step at 1 x 1,024 tokens planned 19.97 GiB. The most GPU memory in use was
20,720 MiB of the card's 23,028 MiB, and the process peaked at 16.5 GiB of
host memory. In 40 steps on databricks-dolly-15k with `lr = 2e-4` the loss on
held-out chats went from 1.28 to 0.91. The LoRA file has 401 MB. `frugl serve` read it on the
same GPU and answered 5 held-out questions in the short style of the data.
With q8 weights the smallest plan is 29.97 GiB, so that needs a larger GPU.

The replies of `frugl serve` with bf16 weights on the CPU were compared with
those of transformers in float32, which starts from the same values. For 5
conversations of 19 to 982 tokens the first tokens of the greedy replies, up
to 16, were the same. The log probabilities of the 20 likeliest tokens were
within 3.4e-5 at every token for the 4 short conversations and within 7.6e-4
for the long one. The gradients of the 27B were not compared.


### Qwen 3.5 with a mixture of experts

[Qwen3.5-35B-A3B](https://huggingface.co/Qwen/Qwen3.5-35B-A3B) and
Qwen3.6-35B-A3B are Qwen 3.5 models whose layers have a mixture of experts in
place of the MLP. `frugl new` writes a program from their config.json. The text
model has 40 layers and 34,660,610,688 params. In each layer a router picks 8
of 256 experts for a token, as in [Qwen3-30B-A3B](#mixture-of-experts-models),
and a shared expert of 512 channels reads every token, as in
`Qwen2MoeForCausalLM`.

The files hold all the experts of a layer in two tensors.
`experts.gate_up_proj` has the gate projection of each expert above its up
projection and `experts.down_proj` has the down projections. The program reads
them as they are stored: `gate_up_w: f32[L, E, 2 * H, C]` gives the gate and
the up projection of the picked experts in one product, which the program then
splits. Nothing is copied or split when the weights load.

LoRA adapts the attention and the Gated DeltaNets. The experts, the shared
expert and the router stay frozen, so `gate`, `up`, `down` and `all` are
refused. frugl reads pictures only with the Qwen 3.5 models without experts.

`crates/frugl-train/tests/qwen3_moe.rs` compares the program with transformers
5.27 in float32 on the text model of a small
`Qwen3_5MoeForConditionalGeneration` whose weights `qwen3_5_moe_reference.py`
makes: 3 layers of 32 channels, 2 of them with a Gated DeltaNet, and 8 experts
of which a token goes through 3. The logits are within 1.3e-5 and greedy
decoding gives the same tokens for 3 prompts. `moe_lora.rs` runs the checks of
[LoRA on the attention](#lora-on-the-attention) on the same model.

Qwen4 gates the output of each Gated DeltaNet with a sigmoid where Qwen 3.5
has SiLU, as its `output_gate_type` says. The program writer can write that
gate, and the same checks pass with it against transformers with
`qwen3_5_moe_reference.py --sigmoid`.

No model of the Hub has been run.

### Qwen4-35B-A3B

Talk to 35 billion params on one 16 GB GPU. On a Tesla T4
[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) wrote 36 tokens a
second and 3.2 on the CPU next to it
([the test](../bench/expert-cache/MARKS.md#result-of-part-3-pass)):

```
frugl serve Qwen/Qwen4-35B-A3B-FP8 --weights q4 --backend cuda --budget 13GiB --context 1024
```

The computer needs about 20 GB of free memory for it.

Give it room for long documents with a larger `--context`. 32,768 tokens plan
13.00 GiB too:

```
frugl serve Qwen/Qwen4-35B-A3B-FP8 --weights q4 --backend cuda --budget 13GiB --context 32768
```

On a T4 the answer to a first prompt of 13,563 tokens began after 95 s. The next
request of that conversation had 325 new tokens and began after 3.7 s.

The model has the layers of
Qwen 3.5 with a mixture of experts. Its layers read and write 4 streams in
place of one. The second layer also reads n-gram embeddings: the last two and
three tokens pick rows of a table of 20 billion values. frugl runs the text
model, which has 35,024,497,280 params next to that table. On a computer with
enough memory for all of it, download it, chat with it or serve it:

```
frugl download Qwen/Qwen4-35B-A3B
frugl chat Qwen/Qwen4-35B-A3B --weights q4
frugl serve Qwen/Qwen4-35B-A3B --weights q4
```

The table stays in the model's files. frugl reads from them only the rows
that the tokens pick, so the table takes no GPU memory. With q4 weights the
plan for a conversation of 2,051 tokens is 18.92 GiB, of which the KV cache
has 143 MiB. Up to there the model's sparse attention reads every token, so the
program writes it as a full attention. In a longer context each token picks the
blocks of the text that its attention reads, and the program has the 13,109,760
params of the indexer that scores them too. The program was compared with
transformers on a small model with random weights, described below.

A LoRA fine-tune starts from the model's config. The `qwen4` directory holds
the model's files and the conversations:

```
frugl new qwen4/config.json --lora 16 --chat --weights q4 --batch 1 --context 1024 -o qwen4/tune.frugl
frugl plan qwen4/tune.frugl --backend cuda --budget 21GiB
frugl train qwen4/tune.frugl --backend cuda --budget 21GiB --tokenizer qwen4/tokenizer.json --save lora.safetensors
frugl serve qwen4/tune.frugl --load lora.safetensors --tokenizer qwen4/tokenizer.json --backend cuda --weights q4
```

`tokenizer.json` and `chat_template.jinja` are in the `tokenizer-compat`
directory of the repository. Put both next to `config.json`.
The last command also answers on a GPU with 16 GB. Give it the memory that it
may take there:

```
frugl serve qwen4/tune.frugl --load lora.safetensors --tokenizer qwen4/tokenizer.json --backend cuda --weights q4 --budget 13GiB
memory plan: q4 weights 1.49 GiB, 6834 of 10240 experts 11.26 GiB while all wait in the computer's memory with 16.88 GiB, KV cache 83.09 MiB for 1024 tokens, working memory 169.08 MiB to read 1024 tokens at once, 13.00 GiB in all, fits in 13.00 GiB
```

[Experts in host memory](memory-planning.md#experts-in-host-memory) says how.
The computer needs about 20 GB of free memory for it.

LoRA adapts q, k, v and o of the attention and the Gated DeltaNets, which are
11,304,960 params at rank 16. The plan for 1 x 1,024 tokens fits a budget of
21 GiB with `--backend cuda` and with `--backend metal`.

One 16 GB GPU holds a step of 1 x 512 tokens in a plan of 13.38 GiB. 11.25 GiB
of the weights wait in the memory of the computer:

```
frugl new Qwen/Qwen4-35B-A3B-FP8 --lora 16 --chat --weights q4 --batch 1 --context 512 -o tune.frugl
frugl plan tune.frugl --backend cuda --budget 13GiB
```

The files of Qwen4-35B-A3B-FP8 are a download of 60 GB in place of 114 GB.

[examples/qwen4](../examples/qwen4/one_t4.py) has a script for one T4 of a free
Kaggle machine. It plans, downloads the model, checks the loaded weights, trains
and scores the model on requests that it has not seen. On a T4 it takes 13.45 GiB
of the GPU and 5.5 s for a step of 512 tokens.

The program reads the embeddings from its data, which names their width and
the token that ends a text:

```
data train = tokens("train.jsonl", B, T, grams = P, eos = EOS);
```

`crates/frugl-train/tests/qwen4_moe.rs` compares the program with transformers
5.27 on a small `Qwen4MoeForConditionalGeneration` with random weights that
`qwen4_moe_reference.py` makes: 4 layers, 3 streams, 8 experts and a table in
12 shards. In f64 the logits are within 4.1e-6, the loss within 1e-7 and the
gradients of all 124 tensors and of the 20 LoRA tensors within 3.9e-6 of
their norm. Token by token with the cache the logits are those of the whole
text. The generated C gives the bits of the interpreter. In a context that is
longer than its attention reads, the logits are within 6.9e-6.

### Inkling-2-Mini

A LoRA step of the 26 billion params of
[Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) plans
10.25 GiB on one GPU, with rows of 512 tokens and q4 weights. The
`inkling2` directory holds the model's `config.json`:

```
frugl new inkling2/config.json --lora 8 --weights q4 --batch 1 --context 512 -o inkling2/tune.frugl
frugl plan inkling2/tune.frugl --backend cuda --budget 9.79GiB
```

The model runs its layers 6 to 17 three times and frugl trains through all
three passes. LoRA adapts q, k, v and o, which are 3,342,336 params at rank 8.
The plan keeps 6.41 GiB of the experts in host memory and copies 12.28 GiB to the
GPU a step. The program keeps the gates and queries of the messages between the
passes and the router in bf16:

```
store q4 for frozen except msg_*, *_ask, router_w;
```

With `--chat` it learns conversations in the model's own chat format with
thinking off, also with tools, tool calls and their results:

```
frugl new inkling2/config.json --lora 8 --chat --weights q4 --batch 1 --context 512 -o inkling2/chat.frugl
```

The program names its tensors as the published files do. `crates/frugl-train/tests/inkling2.rs` compares it with transformers
5.27 on a small model with random weights that `inkling2_reference.py` makes:
12 layers, three passes, 8 experts and a window of 7 tokens. For rows of 4, 6
and 11 tokens the logits in f64 are within 5.0e-9 and in f32 within 1.1e-5. The
loss is within 1e-14 and the gradients of all 442 tensors within 4.3e-6 of
their norm. The generated C gives the bits of the interpreter.

### ZAYA1.5

Teach [ZAYA1.5-8B-Diffusion](https://huggingface.co/Zyphra/ZAYA1.5-8B-Diffusion), which has 8.8
billion params, your conversations with LoRA. On a Tesla T4 a step on one conversation of up to 1,024 tokens took 3.0 seconds and at most
6.2 GiB of its memory, with q4 weights. After ten steps the loss on 4 conversations that it had not
seen went from 5.49 to 2.07. The plan is 6.99 GiB with what CUDA takes. See the plan for your card
before the download of 19 GB:

```
frugl new Zyphra/ZAYA1.5-8B-Diffusion --lora 16 --chat --weights q4 --batch 1 --context 1024 -o zaya.frugl
frugl plan zaya.frugl --backend cuda --budget 6.5GiB
```

LoRA adapts q, k, v and o, which are 8,192,000 params at rank 16. The model makes half of
each value from the token before, so v stands for two layers, `v_proj_current` and
`v_proj_delayed`. PEFT loads the adapter that frugl saves and frugl trains one from PEFT further.
The small router that picks the expert of each token stays in bf16.

`--chat` teaches it conversations in its own chat format with thinking off. Thoughts between
`<think>` and `</think>` in a reply are kept and learned. frugl writes one token after the
other, which gives the text of the model without its draft heads.

The program names its tensors as the published files do. `crates/frugl-train/tests/zaya.rs`
compares it with transformers 5.27 on a small model with random weights that
`zaya_reference.py` makes: 3 layers and 4 experts, which some tokens skip. The logits in f64
are within 8.2e-7 and in f32 within 3.2e-6. The loss is within 1e-7 and the gradients of
all 126 tensors within 3.9e-6 of their norm. Token by token with the cache the logits are
those of the whole text. The generated C gives the bits of the interpreter.

## Gemma 3 270M from Hugging Face

[Gemma 3 270M](https://huggingface.co/google/gemma-3-270m) has
268,098,176 params: 18 layers, 640 channels, 4 query heads over 1
key/value head of 256 channels and an LM head tied to the embedding. Its
vocabulary has 262,144 tokens, so the embedding holds 168 million of the
params. There is no example program: `frugl new` writes one from the
model's `config.json`. Google's repository asks you to accept the Gemma
Terms of Use first. The copy at `unsloth/gemma-3-270m`, which these
checks used, needs no sign-in. Its weights are the same file as Google's,
and the same terms apply to them. Download the config, the weights
(536 MB) and the tokenizer, then plan a fine-tune:

```
curl -L -o config.json https://huggingface.co/unsloth/gemma-3-270m/resolve/main/config.json
curl -L -o model.safetensors https://huggingface.co/unsloth/gemma-3-270m/resolve/main/model.safetensors
curl -L -o tokenizer.json https://huggingface.co/unsloth/gemma-3-270m/resolve/main/tokenizer.json
frugl new config.json -o gemma3-270m.frugl
frugl plan gemma3-270m.frugl
```

After a fine-tune of `unsloth/gemma-3-270m-it`, the model that chats, take it to
[Ollama](#use-your-model-in-ollama) with `frugl export --ollama`.

Gemma 3 differs from Llama in several places, and the program computes
each as transformers' `modeling_gemma3.py` does:

- The embedding is multiplied by the square root of the channels.
- RMSNorm scales by `1 + w`, and each layer has four norms: before and
  after attention and before and after the MLP.
- The queries and keys of each head are normalized before RoPE.
- The MLP is GeGLU, with the tanh approximation of GELU.
- The heads have `head_dim` channels, 256 here, which is not the channels
  over the heads. The attention scores are scaled by
  `query_pre_attn_scalar ** -0.5`.
- Five of every six layers attend to a sliding window of 512 tokens and
  turn RoPE with base 10000: each query sees itself and the 511 tokens
  before it, with `causal_mask(s, window = 512)`. The others attend to
  every earlier token and turn RoPE with base 1000000. The forward
  function runs each stretch of layers of one kind in its own loop.

Linear RoPE scaling, which Gemma 3's larger models use, divides the
positions by its factor. `frugl new` refuses any other RoPE scaling, logit
soft-capping and bidirectional attention.

To generate text, write a program with a batch of 1:

```
frugl new config.json -o gemma3-sample.frugl --batch 1 --context 128
frugl sample gemma3-sample.frugl --load model.safetensors --tokenizer tokenizer.json --prompt "Once upon a time, there was a little dragon who" --tokens 40 --temperature 0 --threads 2
```

```
Once upon a time, there was a little dragon who lived in a cave. He was very clever and he could see the world around him. He was very good at hunting and he was very good at fighting. He was very good at hunting and he
```

These are the 40 tokens that transformers picks. The run took 1.2 seconds
on a fanless M4 MacBook Air with 2 threads, with the step already compiled
and cached, and peaked at 0.97 GB with the params in bf16.

Gemma's `tokenizer.json` is SentencePiece's BPE, as Llama 2's is, with a
few differences. It turns spaces into `▁` but puts no `▁` before the text,
so decoding keeps every space. Its 6,415 added tokens include runs of line
breaks, tabs and `▁` and HTML tags such as `<s>`, and each becomes its
token wherever it is in the text. A prompt starts with `<bos>`, and
sampling stops at `<eos>` or `<end_of_turn>`. The tokenizer has 262,145
tokens, one more than the model: `<image_soft_token>` is for images. frugl
refuses a prompt with it, and training refuses a token file with it.

### Checked against transformers

The program that `frugl new` writes was compared with transformers 5.27
and PyTorch 2.15 in float32, on a batch of 1x128 tokens of tiny
Shakespeare, with `generated_program_matches_transformers` in
`crates/frugl-train/tests/smollm2.rs`:

| | largest difference | largest value |
|---|---|---|
| logits | 1.1e-4 | 29.0 |
| loss | 2.8e-8 | 3.325 |
| gradients | 3.7e-3 | 1.44 |

The loss is compared with transformers' logits summed in float64. The
largest gradient difference is in the MLP of the last layer. There
transformers' own float32 gradient is 4.6e-3 away from its float64
gradient. `crates/frugl-train/tests/gemma3.rs` checks greedy decoding
against `generate` in transformers for 4 prompts: "The capital of France
is", "Once upon a time, there was a little dragon who", "def
fibonacci(n):" and "ROMEO:". frugl gave the same prompt tokens, picked the
same 40 tokens from the logits of the whole program and wrote the same
text when sampling with the KV cache.

`long_context_matches_transformers` in the same file checks a context of
1024 tokens, twice the sliding window, on gemma-3-270m-it. On the first
1024 tokens of `docs/language.md`, the logits at 16 positions were within
1.0e-4 of transformers' (the largest is 29.7). After a prompt of 954
tokens, sampling with the KV cache wrote the same 40 tokens as
`generate`. Write its reference with
`python gemma3_reference.py --long MODEL docs/language.md DIR`.

The tokenizer was checked on 1,752,725 strings, made as for
[TinyLlama](#tinyllama-11b-from-hugging-face) with Gemma's special tokens
in context. frugl gave the same tokens as `PreTrainedTokenizerFast` for
all of them and decoded them to the same text. `frugl encode` wrote the
same token files for tiny Shakespeare as transformers' tokenizer.

To rerun the checks, put the model's `config.json`, `model.safetensors`,
`tokenizer.json` and `tokenizer_config.json` in a directory DIR. The
reference scripts peaked at 6.3 GB and the gradient check at 7.6 GB:

```
curl -L -o DIR/input.txt https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
python crates/frugl-train/tests/smollm2_reference.py DIR DIR/input.txt DIR 1 128
python crates/frugl-train/tests/gemma3_reference.py DIR DIR
python crates/frugl-train/tests/gemma3_reference.py --long DIR DIR/input.txt DIR
FRUGL_SMOLLM2_DIR=DIR cargo test --release -p frugl-train --test smollm2 generated -- --ignored --nocapture
FRUGL_GEMMA3_DIR=DIR cargo test --release -p frugl-train --test gemma3 -- --ignored --nocapture
```

To check the tokenizer, put only `tokenizer.json`, `tokenizer_config.json`
and `special_tokens_map.json` in a directory TOK, since the script checks
the model too when it finds its weights:

```
python crates/frugl-train/tests/llama2_reference.py TOK DIR/input.txt TOK
FRUGL_LLAMA2_DIR=TOK cargo test --release -p frugl-train --test llama2 encodes -- --ignored --nocapture
```

### Fine-tuning

In float32 with AdamW the step at batch 4x128 plans 4.76 GiB. With a
budget of 4.5 GiB the planner recomputes some activations in the backward
pass and the step fits. This run is from before frugl 0.5.10, when the step
planned 5.18 GiB without a budget. It used the program above with `eval every
10 on val batches 10`:

```
examples/shakespeare/fetch.sh
frugl encode examples/shakespeare/shakespeare.txt --tokenizer tokenizer.json -o train.bin
frugl encode examples/shakespeare/shakespeare_val.txt --tokenizer tokenizer.json -o val.bin
frugl train gemma3-270m.frugl --backend c --threads 3 --budget 4.5GiB --steps 30 --seed 1 --save tuned.ck
```

```
budget 4.50 GiB: planned 4.49 GiB
recomputed in the backward pass: cheap ops in layers 1-17 and outside the layers, every op in layer 0
  3824 values, 6.59 GFLOP more per step (+0.78%), 5.18 GiB planned without recomputation
starting from model.safetensors
268098176 params, token files, 287231 training tokens, batch 4x128
```

The loss on 10 held-out batches is 5.813 with the downloaded weights, the
loss of a run with `lr = 0.0`. It fell to 4.177 after 10 steps, 3.990
after 20 and 3.916 after 30. The first loss is high because a batch row
starts anywhere in the token file, while Gemma expects `<bos>` first. On
10 windows of 128 held-out tokens, transformers gives a loss of 5.448 as
they are and 3.818 with `<bos>` put first. The steps took 2.1 seconds each
on a fanless M4 MacBook Air with 3 threads, and the process peaked at 5.58
GB. Compiling the step first took 51 seconds.

On a small Gemma 3 config, sampling with the KV cache gives the logits
of the whole program bit for bit (`crates/frugl-train/tests/sample.rs`).
Not checked yet: training at a context longer than 128 tokens, a longer
run and Gemma 3 1B, the other text-only size.

## Gemma 3 4B from Hugging Face

[Gemma 3 4B](https://huggingface.co/google/gemma-3-4b-it) reads text and
images. Its `config.json` names `Gemma3ForConditionalGeneration`: a text
model of 3,880,263,168 params and a part that turns images into input for
it. frugl runs the text model and skips the tensors of the other part.
`frugl serve` refuses a message with an image. These checks used the copy at
`unsloth/gemma-3-4b-it`, which needs no sign-in. Its weights are the same
files as Google's and the Gemma Terms of Use apply to them too.

```
frugl chat unsloth/gemma-3-4b-it --weights q4
frugl serve unsloth/gemma-3-4b-it --weights q4
frugl fit unsloth/gemma-3-4b-it --task lora --context 256 --budget 16GB
```

The download is the whole model of 8.6 GB, since the files mix text and
image tensors. At a context of 4096 tokens generating text plans 3.17 GiB
with q4 weights and 8.36 GiB with bf16 ones. A rank-16 LoRA fine-tune at
batch 1x256 plans 10.34 GiB, or 5.15 GiB with `--weights q4`.

The text model is the one of [Gemma 3 270M](#gemma-3-270m-from-hugging-face)
with two differences in its settings. The sliding window is 1024 tokens and
the layers with full attention divide the positions by 8. The longest
context is 131,072 tokens. The longest one checked is 2048. `config.json`
gives the settings of the text model in `text_config` and leaves out those
that have transformers' defaults. The weights name the tensors
`language_model.model.` in most files and `model.language_model.` in newer
ones. frugl reads both.

`frugl export` writes the text model alone: the tensors under the names of a
`Gemma3ForCausalLM` and a `config.json` for it. transformers loads it
without a missing or unexpected tensor. If it kept the config of the whole
model, transformers would start the image part from random weights.
llama.cpp's `convert_hf_to_gguf.py` takes the folder too. `frugl export
--ollama` writes it for [Ollama](#use-your-model-in-ollama).

### Checked against transformers

On a 16-core cloud CPU with transformers 5.27 and PyTorch 2.15 in float32:

| | largest difference | largest value |
|---|---|---|
| logits, 1x128 tokens | 1.1e-4 | 45.5 |
| loss | 1.2e-6 | 3.650 |
| gradients | 2.3e-4 | 1.60 |
| logits at 4 positions of 256 tokens | 8.4e-5 | 34.4 |
| logits at 20 positions of 1280 tokens | 1.1e-4 | 31.5 |
| logits at 32 positions of 2048 tokens | 3.4e-4 | 31.0 |

The first three rows are from a model exported without training, whose 444
tensors have the values of the downloaded ones. For the four prompts of
[Gemma 3 270M](#gemma-3-270m-from-hugging-face) frugl wrote the same 40
tokens as `generate` and the same 40 after prompts of 190, 1215 and 1964
tokens. Three replies of `frugl serve` with bf16 weights had 184 tokens. Each
was the one that transformers would pick, with a log probability within
4.8e-5 of transformers'. One of the prompts had 2040 tokens. A file with the
newer tensor names gave the same reply as the older one. The tests are the
ones of Gemma 3 270M, with the files of the 4B model in DIR.

With q4 weights the replies differ more than with bf16 ones. Over three
replies 135 of the 156 tokens were the ones that transformers would pick in
float32. The C backend and CUDA wrote the same three replies. On a Tesla T4
`frugl serve` used 2,846 MiB of GPU memory at a context of 4096.

### LoRA

A rank-16 LoRA on the pirate conversations of
[examples/chat](#fine-tuning-on-conversations) ran for 30 steps at batch
4x128 and a rate of 2e-4:

| | planned | loss on `val.jsonl` before | after 30 steps |
|---|---|---|---|
| bf16 weights on the CPU | 16.21 GiB | 16.015 | 1.009 |
| `--weights q4` on a Tesla T4 | 11.01 GiB | 14.584 | 1.069 |

A step on the T4 took 2.7 seconds. The first loss is high because the model
is sure of its own way to answer. frugl averages the loss of 10 batches.
Over all 550 tokens of the same replies transformers gives 15.487 for the
downloaded model and 1.034 for the CPU run exported with `--merge-lora`.
Asked for the capital of Norway, the exported model answers "Oslo, matey."
in transformers, frugl and llama.cpp v1.2.0.

Not checked yet: a full fine-tune, a context above 2048 tokens and the 12B
and 27B models. The programs that frugl writes for those two have the tensor
names and shapes of the files on Hugging Face. Neither has been run.

## Gemma 4 E2B from Hugging Face

[Gemma 4 E2B](https://huggingface.co/google/gemma-4-E2B-it) reads text,
images and sound. frugl runs its text model, which has 4,628,569,379
params. The download is 10.2 GB and needs no sign-in. frugl skips the
tensors of the other parts and the 60 key and value tensors of layers 15 to
34, which the model never reads.

```
frugl chat google/gemma-4-E2B-it --weights q4
```

The program computes these as transformers' `modeling_gemma4.py` does, and
the rest as for [Gemma 3](#gemma-3-270m-from-hugging-face):

- Each layer takes 256 channels of its own for each token. They come from a
  table of 262,144 rows, which holds half of the params.
- 28 layers have a sliding window of 512 tokens and heads of 256 channels. 7
  layers see all earlier tokens with heads of 512 channels, and RoPE turns
  the first 128 of them.
- The last 20 layers have no keys and values. They read those of layer 13 or
  14, so the KV cache holds 15 layers instead of 35.
- The values go through an RMSNorm without a weight.
- The logits go through `30 * tanh(logits / 30)`.

Layers of different sizes have params of their own, so the program has one
loop body for each kind of layer.

The other size with a table is [E4B](#gemma-4-e4b). [12B](#gemma-4-12b) has
none and [26B-A4B](#gemma-4-26b-a4b) has a mixture of experts.

### Checked against transformers

Transformers 5.27 and PyTorch 2.15 in float32 gave the reference, and frugl
ran its C backend in f32 on 6 prompts: English, code, a story, German, Hindi
with numbers and the first 1,200 tokens of `docs/language.md`, more than
twice the sliding window. The logits were within 2.1e-4 at every position of
the short prompts (the largest is 30.0) and within 4.0e-4 at 19 positions of
the long one. Reading a token at a time with the KV cache gave the logits of
the whole text within 1.3e-4, for the long prompt at its last 33 positions
after reading the rest at once. Greedy decoding added the same 24 tokens as
transformers to each prompt.

`frugl serve` was checked on a Tesla T4 at a context of 2048. Two greedy
replies went past the window: 300 tokens after a prompt of 405 and 150 after
one of 1,472. Transformers read each whole text in float32. The table counts
the tokens of the replies that it also gives the highest probability, and how
far the log probabilities of the replies' tokens are from its own:

| weights | memory planned | same token | mean gap | largest gap |
|---|---|---|---|---|
| bf16 | 8.69 GiB | 450 of 450 | 0.0003 | 0.020 |
| q8 | 4.65 GiB | 442 of 450 | 0.012 | 0.42 |
| q4 | 2.49 GiB | 387 of 450 | 0.32 | 8.2 |
| f32 with a q8 table | | 450 of 450 | 0.0009 | 0.021 |
| f32 with a q4 table | | 446 of 450 | 0.016 | 0.86 |

The last two rows quantize only the table of the per-layer channels and ran
on the CPU. q8 stays close to the model. q4 changes it more, mostly through
the other weights and not the table. With q4 weights Gemma 3 1B gave the same
token at 329 of 450 places in the same check.

The tokenizer gave the same 280,317 tokens as transformers for a text of 651
KB with code, many scripts and the special tokens.

### LoRA

`frugl new --lora 16` adds 24,158,208 params. The layers without keys of
their own get updates on their other weights.

```
frugl new google/gemma-4-E2B-it --chat --lora 16 --weights q4 --batch 4 --context 128 -o e2b.frugl
```

With the pirate conversations of
[examples/chat](#fine-tuning-on-conversations) and a rate of 2e-4, 30 steps
on a Tesla T4 took the loss on `val.jsonl` from 9.757 to 1.246. The plan was
11.44 GiB and the most GPU memory in use was 11,856 MiB. The steps took 42
seconds. [Saved alone](#save-only-what-trained), the LoRA is a file of 97 MB.
Asked for the capital of Norway, `frugl chat` and `frugl serve` answer "Oslo,
matey, a fine port on the coast." with it. PEFT 0.22.0 loads the file into the
whole model in transformers. For three replies of `frugl serve` with bf16
weights it picks the same 67 tokens, with log probabilities within 8.7e-4.

A step of 1x1024 tokens plans 14.88 GiB and fits in 14 GiB when the planner
recomputes cheap ops in the backward pass. Before frugl 0.5.10 the T4 ran it at
13.90 GiB planned and 14,383 MiB in use. Five steps on the same 1,024 tokens
were compared with PyTorch from the same q4 values and the same first LoRA values:

| step | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| frugl, CUDA | 4.0948 | 2.1314 | 1.5311 | 1.0443 | 0.5874 |
| frugl, C | 4.0948 | 2.1314 | 1.5311 | 1.0444 | 0.5873 |
| PyTorch | 4.0948 | 2.1314 | 1.5309 | 1.0442 | 0.5873 |

`frugl export --merge-lora` wrote that model as a `Gemma4ForCausalLM`.
transformers loads it without a missing or unexpected tensor and gives it the
loss that frugl gives without quantized weights, 0.2864. In f32 the gradients
of the LoRA params are within 1.3e-4 of their norm from those that
transformers computes in float64.

Not checked yet: a longer fine-tune and a full one, real weights on Metal and
a context above 2048 tokens. `frugl export --gguf` does not support Gemma 4
yet.

### Gemma 4 E4B

The text model of [Gemma 4 E4B](https://huggingface.co/google/gemma-4-E4B-it)
has 7,463,013,418 params in 42 layers of 2560 channels. It has 2 key/value
heads where E2B has 1, and the MLP has the same size in every layer. The last
18 layers read the keys and values of layer 22 or 23. The chat template is
the same file as E2B's. The download is 16.0 GB and needs no sign-in.

```
frugl chat google/gemma-4-E4B-it --weights q4
```

The checks of E2B were repeated with the same versions and the same 6 prompts.
The logits were within 3.6e-4 of those of transformers at every position of the
short prompts (the largest is 29.7) and within 1.9e-4 at 19 positions of the
1,200 tokens. Reading a token at a time gave the logits of the whole text within
2.0e-4. Greedy decoding added the same 24 tokens as transformers to each prompt.

`frugl serve` wrote the two long replies on an NVIDIA L4 with 24 GB at a context
of 2048, and transformers read them in float32:

| weights | memory planned | most in use | same token | mean gap | largest gap |
|---|---|---|---|---|---|
| bf16 | 14.05 GiB | 14,629 MiB | 450 of 450 | 0.0001 | 0.0013 |
| q8 | 7.53 GiB | 7,953 MiB | 449 of 450 | 0.010 | 0.11 |
| q4 | 4.06 GiB | 4,399 MiB | 387 of 450 | 0.24 | 5.7 |

`--lora 16` adds 34,881,536 params. The fine-tune on the pirate conversations
with q4 weights, at batch 4x128 and a rate of 2e-4, took the loss on `val.jsonl`
from 5.878 to 1.019 in 30 steps. The plan was 15.54 GiB and the most GPU memory
in use was 16,147 MiB. The steps took 45 seconds and the LoRA is a file of 140
MB. Asked for the capital of Norway, `frugl serve` answers "Oslo, matey. A city
of lakes and fjords." with it. PEFT 0.22.0 loads the file. For three replies of
`frugl serve` with bf16 weights it picks the same 47 tokens, with log
probabilities within 5.7e-4.

The C backend's loss at 1x1024 was within 1.7e-6 of the one that transformers
computes in float64. The gradients of the LoRA params were within 2.5e-3 of
their norm, further off than for E2B. Those of transformers in float32 were
within 4.1e-4.

A step of 1x1024 tokens plans 20.24 GiB, or 13.99 GiB with `--budget 14GiB`.
That step and `frugl export` of E4B have not been run.

### Gemma 4 12B

The text model of [Gemma 4 12B](https://huggingface.co/google/gemma-4-12B-it)
has 11,907,350,320 params in 48 layers of 3840 channels. Every sixth layer
sees all earlier tokens with one key/value head and one matrix gives its keys
and its values. No layer takes channels of its own from a table.

```
frugl chat google/gemma-4-12B-it --weights q4
frugl new google/gemma-4-12B-it --chat --lora 16 --weights q4 --batch 1 --context 512 -o g12.frugl
frugl plan g12.frugl --budget 11GiB
```

The LoRA step of 1x512 tokens plans 10.89 GiB with that budget and generating
text with q4 weights at a context of 512 tokens plans 6.78 GiB. The program of
[Gemma 4 31B](https://huggingface.co/google/gemma-4-31B-it) has the same
design.

Chat starts each reply of this model with an empty thought and so does the
last reply of a training row. On 160 conversations whose answers all
look like `zorp | 61 | zorp`, 40 steps of 4 batches ran on a Tesla T4:

| learning rate | loss on `val.jsonl` before | after 10 steps | after 40 steps |
|---|---|---|---|
| 1e-4 | 7.345 | 0.120 | 0.026 |
| 1e-3 | 7.345 | 2.060 | 3.081 |

So `frugl new --lora` writes 1e-4 for this model. Asked what bees make from
nectar, the first LoRA answers "zorp | honey | zorp". The second repeats
"orporporp". The steps took 166 seconds and the most GPU memory in use was
11,023 MiB. On the same 16 val conversations transformers gives the model
with q4 weights a loss of 7.346 before training.

`crates/frugl-train/tests/families.rs` checks a small model of this design with
random weights against transformers 5.27: logits within 8.7e-6, the same
greedy tokens and LoRA gradients within 8.0e-7 of their norm. The names and
shapes of the params are those in the files of 12B and 31B.

### Gemma 4 26B-A4B

[Gemma 4 26B-A4B](https://huggingface.co/google/gemma-4-26B-A4B-it) has
25,233,141,790 params in 30 layers. Each layer adds a mixture of 128 experts to
its MLP and a token goes through 8 of them.

```
frugl chat google/gemma-4-26B-A4B-it --weights q4
frugl new google/gemma-4-26B-A4B-it --chat --lora 16 --weights q4 --batch 1 --context 512 -o g26.frugl
frugl plan g26.frugl --budget 16GiB
```

The LoRA step of 1x512 tokens fits that budget and generating text with q4
weights at a context of 512 tokens plans 13.55 GiB. LoRA adapts the attention
and the MLP. The experts stay frozen.

`crates/frugl-train/tests/families.rs` checks a small model of this design with
random weights against transformers 5.27: logits within 9.2e-6, the same
greedy tokens and LoRA gradients within 3.3e-7 of their norm. The names and
shapes of the params are those in the files of 26B-A4B.

## GPT-2 from Hugging Face

`frugl new` writes the program of any GPT-2 on Hugging Face, such as
[gpt2](https://huggingface.co/openai-community/gpt2) or
[distilgpt2](https://huggingface.co/distilbert/distilgpt2). To teach it a
text of your own with LoRA, download its `model.safetensors` and
`tokenizer.json` to an empty directory and run there:

```
frugl new openai-community/gpt2 --lora 16 --weights f32 -o gpt2.frugl
frugl encode my_text.txt --tokenizer tokenizer.json -o train.bin
frugl encode my_other_text.txt --tokenizer tokenizer.json -o val.bin
frugl train gpt2.frugl --tokenizer tokenizer.json --save adapter_model.safetensors
frugl sample gpt2.frugl --load adapter_model.safetensors --tokenizer tokenizer.json --prompt "Once upon a time"
```

The [adapter](#lora) also loads in PEFT and `frugl export --merge-lora`
writes the whole model. One matrix computes the queries, the keys and the
values, so `--lora-targets` takes `q,k,v` together.

GPT-2 continues a text and does not chat. With `--weights f32`, which keeps
the values of the file and temperature 0, gpt2 and distilgpt2 gave the same
60 tokens as transformers 5.27 for each of three prompts. On a small GPT-2
with random weights the logits are within 2.3e-7 and the LoRA gradients within
3.9e-7 of their norm.

## Qwen VL

The text models of Qwen2-VL, Qwen2.5-VL and Qwen3-VL are a Qwen2 and a
Qwen3. frugl chats with them and fine-tunes them on text:

```
frugl chat Qwen/Qwen3-VL-2B-Instruct
frugl new Qwen/Qwen3-VL-2B-Instruct --chat --lora 16 --context 512 -o vl.frugl
frugl plan vl.frugl --budget 12GiB
```

The [adapter](#lora) goes on the whole model on Hugging Face, which still
reads images with it. `frugl export` writes the text model alone, as a
`Qwen2ForCausalLM` or a `Qwen3ForCausalLM`.

`crates/frugl-train/tests/families.rs` checks a small Qwen2.5-VL and a small
Qwen3-VL with random weights against transformers 5.27: logits within 7.6e-6,
the same greedy tokens and LoRA gradients within 5.9e-7 of their norm.
Qwen3-VL-2B with its own weights gave the 98 tokens of transformers for three
prompts on a T4 GPU and its loss on two texts was within 5e-5.

## Nanbeige 4.3

[Nanbeige4.3-3B](https://huggingface.co/Nanbeige/Nanbeige4.3-3B) is a Llama
whose tokens go through its 22 layers twice, with the same weights and with the
last norm after each time. The KV cache holds both.

```
frugl chat Nanbeige/Nanbeige4.3-3B
frugl new Nanbeige/Nanbeige4.3-3B --chat --lora 16 --weights q4 --batch 1 --context 512 -o nanbeige.frugl
frugl plan nanbeige.frugl --budget 11GiB
```

A LoRA update is used both times too. `frugl export --merge-lora` adds it to
its weight once, which gives the same model. The chat template is written with
thinking off and a conversation without a system message gets the one of the
template.

`crates/frugl-train/tests/families.rs` checks a small model of this design with
random weights against the code on the model's page: logits within 3.2e-6, the
same greedy tokens and LoRA gradients within 3.7e-7 of their norm. With its
own weights it gave the 120 tokens of that code for three prompts on a T4 GPU
and its loss on two texts was within 1.3e-4.

## LFM3

[LFM3-1.7B](https://huggingface.co/LiquidAI/LFM3-1.7B) has 1,728,801,536
params in 24 layers. In 13 of them a gated convolution over 7 tokens takes the
place of attention, 5 have attention over the last 256 tokens and 6 have
attention over all of them.

```
frugl chat LiquidAI/LFM3-1.7B
frugl new LiquidAI/LFM3-1.7B --chat --lora 16 --weights q4 --batch 4 --context 512 -o lfm3.frugl
frugl plan lfm3.frugl --budget 8GiB
```

LoRA on `q`, `k` or `v` also adapts the matrix `in_proj` of the convolutions
and LoRA on `o` their `out_proj`. The model calls the three matrices of an MLP
`w1`, `w3` and `w2`, which are `gate`, `up` and `down` here. The chat template
is written with thinking off.

`crates/frugl-train/tests/families.rs` checks a small model of this design with
random weights against the code on the model's page: logits within 1.3e-5, the
same greedy tokens and LoRA gradients within 1.1e-6 of their norm. That code
turns the first half of the channels of a head by RoPE in the layers that see
all tokens, as `partial_rotary_factor` in the config says. With its own
weights LFM3 gave the 103 tokens of that code for three prompts on a T4 GPU and
its loss on two texts was within 9e-5.

## Granite

[granite-3.3-2b-instruct](https://huggingface.co/ibm-granite/granite-3.3-2b-instruct) and
[granite-4.2-3b](https://huggingface.co/ibm-granite/granite-4.2-3b) are Llamas
with four multipliers in the config. So are the 8B models, whose weights were not
run here. The multipliers scale the embedding, the attention scores, what
attention and the MLP add in a layer and the logits.

```
frugl chat ibm-granite/granite-4.2-3b
frugl serve ibm-granite/granite-4.2-3b
frugl new ibm-granite/granite-4.2-3b --chat --lora 16 --weights q4 --batch 4 --context 512 -o granite.frugl
frugl plan granite.frugl --backend cuda --budget 5GiB
```

Granite 4.2's chat template is written with thinking off, and it calls tools. A conversation with
Granite 3.3 that has no system message gets that of the template. It says that
today is April 16, 2025, the day of the model's release, so that the tokens stay
the same from day to day. Give your own system message to say another date.

A LoRA of a Granite starts at a learning rate of 2e-4 and not at 1e-3. In a test
with granite-4.2-3b on a T4 the loss fell from 9.1 to 2.4 at 1e-3 and then jumped
to 24. At 2e-4 it fell to 0.05.

`crates/frugl-train/tests/families.rs` checks a small model of this design with
random weights against transformers: logits within 4.8e-6, the same greedy
tokens and gradients within 3.9e-7 of their norm, also for LoRA. With their own
weights in bf16, on a text of 160 tokens that went through the KV cache one at
a time, the logits were within 8.3e-5 for granite-3.3-2b-instruct and
1.4e-4 for granite-4.2-3b. Both gave the 120 greedy tokens of
transformers for three chats.

## SmolLM3

[SmolLM3-3B](https://huggingface.co/HuggingFaceTB/SmolLM3-3B) is a Llama of
3,075,098,624 params in which every fourth layer has attention without RoPE.

```
frugl chat HuggingFaceTB/SmolLM3-3B
frugl serve HuggingFaceTB/SmolLM3-3B
frugl new HuggingFaceTB/SmolLM3-3B --chat --lora 16 --weights q4 --batch 4 --context 512 -o smollm3.frugl
frugl plan smollm3.frugl --backend cuda --budget 5GiB
```

The chat template is written with thinking off, as `/no_think` does. Its system
message says that today is 08 July 2025, the day of the model's release, so that
the tokens stay the same from day to day. Your system message comes after it.
With `/system_override` in yours the template writes yours alone.

`crates/frugl-train/tests/families.rs` checks a small model of this design with
random weights against transformers: logits within 8.0e-6, the same greedy
tokens and gradients within 6.2e-7 of their norm, also for LoRA. With its own
weights in bf16, on a text of 151 tokens that went through the KV cache one at
a time, the logits were within 5.9e-4 and it gave the 120 greedy tokens
of transformers for three chats.

## OLMo 2

[OLMo-2-0425-1B-Instruct](https://huggingface.co/allenai/OLMo-2-0425-1B-Instruct)
has 1,484,916,736 params in 16 layers. Its layers are those of a Llama with the
norms after attention and after the MLP instead of before them and a norm on
the queries and one on the keys. The 7B and 13B models have the same design and
the same chat template, and their weights were not run here. The chat template of
the 32B model is another one, which frugl does not know.

```
frugl chat allenai/OLMo-2-0425-1B-Instruct
frugl serve allenai/OLMo-2-0425-1B-Instruct
frugl new allenai/OLMo-2-0425-1B-Instruct --chat --lora 16 --weights q4 --batch 4 --context 512 -o olmo2.frugl
frugl plan olmo2.frugl --backend cuda --budget 4GiB
```

The markers of the chat template, such as `<|user|>`, are text and not tokens of
their own. frugl puts a space into one that is in a message of the user, as it
does with special tokens.

`crates/frugl-train/tests/families.rs` checks a small model of this design with
random weights against transformers: logits within 2.0e-6, the same greedy
tokens and gradients within 2.9e-7 of their norm, also for LoRA. With its own
weights in bf16, on a text of 153 tokens that went through the KV cache one at
a time, the logits were within 8.2e-5 and it gave the 120 greedy tokens
of transformers for three chats.

## OLMo 3, Aion and MiniCPM5-MoE

**A LoRA step of a model with 15,002,556,640 params takes 6.99 GiB of GPU memory**, by its plan for 1,024
tokens. That fits a card with 8 GB. Each token goes through 16 of the 160 experts of
[MiniCPM5-15B-A2.5B-Midtrain](https://huggingface.co/ml-resources/MiniCPM5-15B-A2.5B-Midtrain)
(2026-12-01):

```
frugl new ml-resources/MiniCPM5-15B-A2.5B-Midtrain --lora 16 --lora-targets q,k,v,o --weights q4 --batch 1 --context 1024 -o minicpm5.frugl
frugl plan minicpm5.frugl --backend cuda --budget 6.5GiB
```

The first layer has an MLP. The others have experts, as DeepSeek-V3 has them: a sigmoid scores them, a
bias that only steers the choice picks them and one more expert reads every token. LoRA adapts the attention.

[Olmo-3.1-32B-Think](https://huggingface.co/Syninresearch/Olmo-3.1-32B-Think) (2026-12-04) has
32,233,522,176 params. Three of four layers see the last 4,096 tokens and the fourth sees all of them,
with a RoPE that YaRN stretches. The plan to write text with its weights in 4 bits takes 18.00 GiB:

```
frugl new Syninresearch/Olmo-3.1-32B-Think --lora 16 --weights q4 --batch 1 --context 1024 -o olmo3.frugl
frugl plan olmo3.frugl --sample --weights q4
```

`frugl new` takes Microsoft's Aion 1.0 Instruct too, whose layers also have a window and YaRN.

`crates/frugl-train/tests/families.rs` checks a small model of each design with random weights against
the PyTorch code: logits within 6.7e-6, the same greedy tokens and gradients within 5.1e-7 of their norm.

## Muse Glimmer 1.5

[Muse Glimmer 1.5 30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B)
reads text, images and video. frugl writes a program for its text model, which
has 27,854,780,928 params in 52 layers of 6656 channels, and skips the tensors
of the other parts. The model itself has not been run with frugl yet. The
program was checked on a small model with random weights, described below.

```
frugl new meta-models/Muse-Glimmer-1.5-30B --chat --lora 16 --weights q4 --batch 1 --context 512 -o glimmer.frugl
```

The program computes these as transformers' `modeling_muse_glimmer.py` does,
and the rest as for Llama:

- The embeddings, the queries and the keys go through an RMSNorm without a
  weight, and the queries are multiplied by 3.87.
- Every fourth layer sees all earlier tokens and has no RoPE. The others have
  RoPE and a sliding window of 2048 tokens.
- Each channel of the attention's output is multiplied by the sigmoid of a
  linear layer of its own, `out_gate_w`.
- There is an RMSNorm before and after attention and the MLP, as in Gemma 3. The
  two after them have an epsilon of their own.
- The logits go through `20 * tanh(logits * 0.196 / 20)`.

`--lora-targets` with `gate` adapts both that linear layer and the gate of the
MLP. The model's files call both `gate_proj`, so PEFT does the same.

A rank-16 LoRA adds 104,792,064 params. With q4 weights the params take 14.98
GiB and AdamW's state 0.78 GiB. The plans for a CUDA GPU, with what CUDA itself
takes:

| batch | without a budget | with `--budget 21GiB` | with `--budget 17.5GiB` |
|---|---|---|---|
| 4x128 | 29.80 GiB | 21.35 GiB | 17.91 GiB |
| 1x512 | 31.02 GiB | 21.43 GiB | 17.91 GiB |

To fit the budget the planner recomputes values in the backward pass.

`frugl new` refuses a context above 4096 tokens, the longest that was checked,
and a config that the program would not follow. frugl shows this model no
pictures. `frugl export --gguf` does not support it.

### Checked on a small model

Transformers 5.27 and PyTorch 2.15 gave the reference for a model with 8 layers
of 16 channels, a window of 6 tokens and rows of 24. Its config has the same
fields as the real one.

- The logits are within 2.1e-5 (the largest possible is 2.5), also with the KV
  cache, and greedy decoding adds the same tokens to 3 prompts.
- With the real window of 2048 tokens the logits at 32 positions of 4,096
  tokens are within 1.0e-4.
- With LoRA on every linear layer the loss is within 8.3e-8 and the gradients
  are within 7.1e-5 of their norm.
- The C step gives the bits of the interpreter for 40 steps with bf16 and q4
  weights. The losses of the Metal step and of the CUDA step compiled as C are
  within 1.3e-6.
- PEFT 0.22.0 loads the adapter into the whole model and transformers loads the
  merged model. Their logits are within 3.4e-5 of those of frugl.

The tokenizer gave the same 1,952,822 tokens as Hugging Face's tokenizers 0.23.3
for 3.5 MB of code, text in many scripts and random Unicode characters.

## Dory 2.0

[Dory 2.0-4B](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16)
is a looped model: of its 52 layers the middle 24 run several times for each
token, with the same weights. More loops compute more for a token and take no
more weights. Talk to it by its id, or serve it to your agents, with tools:

```
frugl chat nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16 --weights q4
frugl serve nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16 --weights q4
```

The model's config.json asks for 4 loops. NVIDIA recommends 2 to start with. To
set them, download the model and write `"n_recurrent_loops": 2` in its
config.json:

```
hf download nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16 --local-dir dory
frugl chat dory --weights q4
```

Each layer keeps a cache of its own for each loop. `frugl plan --sample
--weights q4` gives for the weights, the caches and the work memory together:

| context | 1 loop | 2 loops | 4 loops |
|---|---|---|---|
| 1,024 | 2.50 GiB | 2.53 GiB | 2.61 GiB |
| 8,192 | 3.06 GiB | 3.25 GiB | 3.65 GiB |
| 32,768 | 4.83 GiB | 5.59 GiB | 7.11 GiB |

So 8 GB hold a chat of 32,768 tokens at 4 loops, and 24 GB hold one of 131,072,
which plans 21.76 GiB.

To fine-tune it on [conversations](#fine-tuning-on-conversations), put
train.jsonl and val.jsonl in the model's directory:

```
frugl new dory/config.json --chat --lora 16 --weights q4 --batch 1 --context 1024 -o dory/tune.frugl
frugl train dory/tune.frugl --backend cuda --budget 14GiB --tokenizer dory/tokenizer.json --save dory/tune.ck
frugl chat dory/tune.frugl --load dory/tune.ck --tokenizer dory/tokenizer.json --weights q4
```

This step plans 13.83 GiB on a CUDA GPU with 2 loops. `const K` in the program
is the number of loops, 1 to 4. `frugl export --merge-lora` writes the tuned
model back into a directory that `frugl chat` reads, with that number of loops.
If you save an adapter instead, use it with a folder of the model whose
config.json has the same number.

Your documents can be long: a LoRA step on a conversation of 8,192 tokens, about
20 pages, plans 13.83 GiB for the GPU, with all 4 loops of the model and 1.12 GiB
of its frozen weights in the memory of your computer. The plan reads only the
config, so you can see it before you download the model:

```
frugl new nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16 --lora 16 --chat --weights q4 --batch 1 --context 8192 -o long.frugl
frugl plan long.frugl --backend cuda --budget 14GiB
```

To train, write the program into the model's directory, next to your documents
in train.jsonl and val.jsonl:

```
frugl new dory/config.json --lora 16 --chat --weights q4 --batch 1 --context 8192 -o dory/long.frugl
frugl train dory/long.frugl --backend cuda --budget 14GiB --tokenizer dory/tokenizer.json --save dory/long.ck
```

### Train every weight of it

Train all 4.1 billion weights of Dory 2.0-4B with AdamW, not only a small
add-on, in a step that frugl plans in 14.47 GiB. AdamW keeps its sums in 8 bits
for that. Leave out `--lora` and write
`--weights bf16`:

```
frugl new dory/config.json --chat --weights bf16 --batch 1 --context 1024 -o dory/full.frugl
frugl train dory/full.frugl --backend cuda --budget 14GiB --tokenizer dory/tokenizer.json --save dory/full.safetensors
```

On one 16 GB Tesla T4 with 2 loops a step took 12.9 seconds, 2.09 times a LoRA
step, and 14.1 GiB of the GPU. The loss fell over 40 steps. The run took
28.9 GiB of the computer's memory: 19.98 GiB for the sums of AdamW and the
gradients that wait for the other loop, and the weights until the GPU has them.
frugl counts both and says before the first step if the computer has less.
Copies bring each layer its part while the GPU computes. The program says
[`store bf16 for params;`](language.md#the-train-block), so what 16 bits round off an update is
kept for the next one. [More on states in host memory](memory-planning.md#optimizer-states-in-host-memory).

`crates/frugl-train/tests/dory2.rs` compares a small model with random weights
with `dory2_reference.py`, a second program of it in PyTorch, at 1, 2 and 3
loops. The logits are within 2.1e-6 in f32. A token at a time gives the bits of
the whole text. The 4B itself, with q4 weights on a CPU, named the capital of
France and wrote a correct Fibonacci function at 1 and 4 loops.

## Nemotron 3 and Cascade 3

Plan a fine-tune of the 31.6 billion params of
[Nemotron-Labs-Cascade-3-30B-A3B](https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B)
on one 16 GB GPU: a LoRA step with 1,024 tokens plans 12.74 GiB. See the plan
before you download the model:

```
frugl new nvidia/Nemotron-Labs-Cascade-3-30B-A3B --chat --lora 16 --weights q4 --batch 1 --context 1024 -o cascade.frugl
frugl plan cascade.frugl --backend cuda --budget 13.5GiB
```

To train it, download the model and put
[conversations](#fine-tuning-on-conversations) in train.jsonl and val.jsonl in
its directory:

```
hf download nvidia/Nemotron-Labs-Cascade-3-30B-A3B --local-dir cascade
frugl new cascade/config.json --chat --lora 16 --weights q4 --batch 1 --context 1024 -o cascade/tune.frugl
frugl train cascade/tune.frugl --backend cuda --budget 13.5GiB --sample 0 --tokenizer cascade/tokenizer.json --save cascade/tune.ck
```

The same commands take
[Nemotron-3-Nano-30B-A3B](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16)
and [Nemotron-3-Nano-4B](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16).
These are the plans with q4 weights and rank 16:

| | a LoRA step on a CUDA GPU | a chat of 32,768 tokens |
|---|---|---|
| Cascade 3 and Nemotron-3-Nano-30B-A3B | 1x1024 in 12.74 GiB, with 7.69 GiB of the weights in the memory of the computer | 18.48 GiB |
| Nemotron-3-Nano-4B | 4x1024 in 13.54 GiB | 5.06 GiB |

Talk to the 4B by its id:

```
frugl chat nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16 --weights q4
```

LoRA on `q`, `k` or `v` also adapts the matrix `in_proj` of the Mamba-2 layers.
`up` and `down` adapt the MLPs and the expert that every token goes through. PEFT
loads the adapter that frugl saves and frugl runs one that PEFT saved.
[Three ways to pay attention](three-ways.md) shows how the model works.

`crates/frugl-train/tests/nemotron.rs` checks small models with random weights
against transformers 5.27. The programs for the layers of Cascade 3, for those
of the 4B and for all kinds of layers in one model give logits within 3.7e-6 and
the same greedy tokens. The LoRA gradients of the last one are within 1.9e-7 of
their norm.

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

To fine-tune on long texts, give a `--budget`. The planner then computes the
scores of attention again in the backward pass instead of keeping them, and
the kernels of attention run for some of the heads at a time. For a rank-16
LoRA on Qwen3-0.6B at batch 2x2048, `frugl plan --backend cuda --weights f16`
shows 26.89 GiB without a budget. With `--budget 13GiB` it plans 11.77 GiB
for 6.3% more work. On Qwen3-8B with q4 weights at batch 4x512, `--budget 7GiB`
plans a step of 7.48 GiB with what CUDA itself takes, for a GPU with 8 GB.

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
GPU, with the same losses and the same checkpoint. With more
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
13.71 GiB on GPU 0 with layers 0 to 24 and 13.71 GiB on GPU 1 with layers 25
to 47, with what CUDA keeps for itself. This split trains to the bit as one GPU
does, with the same losses and the same checkpoint. The checkpoint of a split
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

Generating one token at a time reads every weight once per token, so its
matmuls run as matrix-vector kernels that read the weights at close to the
speed of the GPU's memory. `frugl serve --backend cuda` and Ollama 0.40.21
answered the same requests on a Tesla T4 with Qwen3-0.6B, each at a context
of 4096. They took turns for 3 rounds in one run, and these are medians:

| Qwen3-0.6B, Tesla T4 | frugl, bf16 | Ollama, fp16 | Ollama's default, 4-bit |
|---|---|---|---|
| tokens per second | 125.4 | 117.3 | 216.9 |
| first token, new prompt of 25 to 30 tokens | 0.109 s | 0.024 s | 0.025 s |
| first token, second turn of a chat | 0.115 s | 0.039 s | 0.036 s |
| first token, prompt of about 950 tokens | 0.521 s | 0.103 s | 0.110 s |
| whole reply to a request with a tool | 0.289 s | 0.230 s | 0.155 s |
| peak GPU memory | 2,295 MiB | 1,753 MiB | 1,035 MiB |

frugl decodes about 7% faster at 16-bit: 123.2 to 133.6 tokens per second
over 6 replies, against 113.1 to 120.4. Ollama is ahead in the other rows.
In a later run on the same kind of GPU, frugl with `--weights q4` generated
143 to 168 tokens per second over 3 replies and peaked at 1,477 MiB.
Since then a step groups its small kernels, loads quantized weights
sooner, gives a matrix-vector kernel more and smaller blocks, and with
temperature 0 picks each token on the GPU with two steps queued, so the
host no longer downloads the logits of every token. A later run on a T4
timed frugl and Ollama 0.40.22 in turn again, at a context of 4096. Both
got the same prompt with thinking off, and every reply ran to the limit
of 200 tokens. Both are measured from the first token of the stream to
the last, as medians of the 3 replies after the first:

| tokens per second, Tesla T4 | frugl | Ollama |
|---|---|---|
| Qwen3-0.6B, q4 against Q4_K_M | 239.4 | 224.6 |
| the same, a second round | 235.6 | 223.6 |
| Qwen3-0.6B, q8 against Q8_0 | 174.4 | 189.7 |
| Qwen3-0.6B, bf16 against F16 | 148.6 | 110.4 |
| Llama 3.2 1B, q4 against Q4_K_M | 179.1 | 190.0 |

frugl is ahead in the q4 and bf16 rows and Ollama in the q8 and Llama
rows. Ollama ran each model wholly on the GPU. Its F16 file gave 110 to
112 tokens per second in three turns of this run, on a cool GPU, after
frugl and with thinking on, against 117.3 with Ollama 0.40.21 in the
earlier run on another T4.

A run on 2026-12-18 gave Ollama 0.40.23 the same Q4_0 and Q8_0 files as
frugl instead of Q4_K_M. There Ollama is ahead with q4 and q8 and frugl
with bf16. [Qwen3-0.6B on a Tesla T4](t4-2026-12-18.md) has that run with
llama.cpp and vLLM, the first token and long chats.

A run before it timed frugl against its build without these changes, with
a shorter reply: 241.0 tokens per second against 197.6 with q4 weights,
171.1 against 148.6 with q8, 141.6 against 132.2 with bf16 and 167.6
against 148.8 for Llama 3.2 1B, each with the same text as before.
Qwen3-1.7B was only timed in earlier, separate runs: frugl generated 52 to
59 tokens per second in two, and Ollama with fp16 weights 66 in another.

How soon frugl's reply starts depends on how many new tokens it reads. In
the same run, at the default context of 1024, `frugl serve` gave its first
token after about 0.10 s for 13 to 190 new tokens, 0.49 s for 790 and 0.50
s for 1,000. At a context of 4096 it took 1.2 s for 2,000 and 3.1 s for 3,900.
`frugl chat` started its reply after 0.15 s for a short message, 0.32 s for
about 100 new tokens and 0.34 s for about 200.

An empty CUDA context took 105 MiB on this T4, and the GPU's peak was 126
MiB above the arena for a GPT-2 124M training step and 134 MiB above it for
the server in the table. A training step also takes memory outside the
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

Measured once on a Kaggle machine with a Tesla T4, CUDA 13.0 and 4 CPUs,
against the C backend on the same machine, all in fp32:

| Model | CUDA | C backend | Largest loss difference |
|---|---|---|---|
| tiny GPT, 27k params, batch 8x16, 200 steps | 1.35 ms/step | 4.85 ms/step | 4.9e-7 |
| GPT, 3.2M params, batch 16x64, 200 steps | 10.9 ms/step | 224 ms/step | 1.6e-2 |
| GPT-2 124M, batch 4x64 | 82.5 ms/step | 1,839 ms/step | 5.7e-7 |

The times are the median step after 2 warmup steps without evaluation. GPT-2
ran 8 steps. The loss difference is relative to the C backend's loss, over every
training and evaluation loss of the run. The losses of the 3.2M-param GPT are
sensitive to rounding: the two backends agree to 5.4e-7 for the first 6 steps
and then drift apart. The GPT-2 runs start from random params and read the
nursery rhymes as characters, so they measure the step, not training.

A later run on the same kind of Kaggle machine timed llm.c on the GPT-2 124M
step at batch 4x64. Each tool ran 5 times, in turns, for 100 steps after 10 warmup steps. The times are medians of the runs' median
steps, and the memory is the peak that the GPU reported:

| GPT-2 124M, batch 4x64, Tesla T4 | ms/step | peak GPU memory |
|---|---|---|
| frugl, CUDA backend, fp32 | 85.8 | 2,101 MiB |
| llm.c `train_gpt2_fp32.cu`, fp32 | 81.3 | 2,263 MiB |

llm.c is a little faster than frugl. It reads tinyshakespeare as GPT-2 tokens
instead of the rhymes as characters, which does not change the shapes of the
step. frugl computes this step in fp32.

The same tests run in two ways. In CI the generated CUDA file is compiled
as C, which runs the threads of every kernel one after another on the
CPU, so no GPU is needed. `scripts/kaggle-cuda.sh` builds them with `nvcc`
and runs them on a Kaggle GPU, then trains the three models above with
`cargo run --release -p frugl-codegen-cuda --example cuda_train` and runs
the two PyTorch models. `scripts/kaggle-cuda.sh driver` trains tiny with `nvcc`
and with the Python packages of CUDA 12 and 13 and compares the losses.

To see where a step of your own program spends its time on an NVIDIA GPU, run
`cargo run --release -p frugl-codegen-cuda --example cuda_times -- FILE.frugl
--weights q4`. It prints the time of each kernel, the slowest first, and needs
no weights and no tokens. `scripts/kaggle-cuda.sh lora` does that for LoRA
steps of Qwen3-0.6B and 8B on a Kaggle GPU.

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

## Limits

- Pre-alpha with one author.
- Sizes are fixed when the program is compiled. Language models run so far: GPT-2, a small Llama, SmolLM2-135M and 360M,
  Qwen2.5-0.5B and 3B, Llama 3.2 1B, TinyLlama 1.1B, Qwen3-0.6B and 8B,
  Qwen3.5-0.8B, 2B, 4B and 9B, Qwen3.8-27B, Dory 2.0-4B, Gemma 3 270M and 4B,
  Gemma 4 E2B and E4B, granite-3.3-2b-instruct, granite-4.2-3b, SmolLM3-3B and
  OLMo-2-0425-1B-Instruct. Pictures work with Qwen 3.5 and were checked only with the 0.8B.
  Gemma 3 4B and Gemma 4 read only text in frugl and so do Qwen2-VL,
  Qwen2.5-VL and Qwen3-VL. Qwen2-VL, Qwen2.5-VL, Gemma 4 12B and 26B-A4B,
  Qwen4-35B-A3B, Inkling-2-Mini, ZAYA1.5, Muse Glimmer 1.5, Nemotron 3 and Cascade 3 have a program that was checked on
  a small model with random weights. Of these the whole Qwen4-35B-A3B and ZAYA1.5 also answered and trained on a T4.
- Training data is text, conversations or columns of numbers. Chat knows these
  formats (templates): ChatML (SmolLM2, Qwen2.5, Qwen2.5-VL), that of Qwen3-VL,
  those of Qwen3, Qwen 3.5, Qwen 3.6, Qwen 3.8, Qwen 4, Gemma 4, Nanbeige 4.3, MiniCPM5 and LFM3
  with thinking off, Granite 3.3, OLMo 2 Instruct, Llama 3, Gemma 3,
  Mistral 7B Instruct v0.3, Muse Glimmer 1.5 without its messages to itself and
  Nemotron 3, Granite 4.2, Inkling 2, ZAYA1.5 and SmolLM3 with thinking off. Only those of Qwen3, Qwen 3.5, Qwen 3.6, Qwen 3.8,
  Qwen 4, Nemotron 3, Granite 4.2 and Inkling 2 write tool calls.
- Weights split across several files (as Qwen2.5-3B and Llama 3.2 3B come) load
  through their `model.safetensors.index.json`. That was checked on SmolLM2-135M
  split into two files and on Qwen2.5-3B on a Kaggle CPU machine. Qwen3-1.7B has
  also been loaded from its two files to generate text on a T4 but not compared
  with transformers.
- Three kinds of tokenizer (which splits text into tokens): one token per
  character, GPT-2's from llm.c's tokenizer file and a Hugging Face
  `tokenizer.json` with a BPE model. The BPE model can be byte-level
  (GPT-2, SmolLM2, Qwen2.5, Qwen3 and Llama 3) or SentencePiece's (Llama 2,
  Mistral, Gemma 3 and Gemma 4). Unigram models such as T5's do not load.
- The budget covers the training step: its params, optimizer state and
  temporary buffers. It does not cover the rest of the process: the
  data, the runtime and the compiled step. With the C backend, evaluation and
  sampling run on the step's params and in its memory. Two peaks of the whole
  process on macOS from before frugl 0.5.10: the TinyStories step planned
  1.10 GiB (1.18 GB) and peaked at 1.21 GB. The GPT-2 124M step at batch 4x64
  planned 1.93 GiB (2.07 GB) and peaked at 2.12 GB as the example runs it,
  starting from `gpt2_124M.bin` with evaluation. The two steps now plan 676 MiB
  and 1.80 GiB.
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
  compared with a GPU framework. [Against Ollama](#against-ollama-on-a-mac)
  compares how it generates text.
- The CUDA backend (`--backend cuda`, needs an NVIDIA GPU) is new.
  Most of its measurements are from a Tesla T4. Some larger models ran on an L4
  or an A10. The [benchmarks](benchmarks.md#training-gpt-2-on-a-tesla-t4) have the times
  next to other tools.
- LoRA (which trains a small add-on instead of all the weights) is behind
  Unsloth on CUDA. On Qwen3-0.6B at batch 4x128 and rank 16 on a T4 a step
  takes frugl 166.4 ms and 3,352 MiB of GPU memory. Unsloth with 16-bit weights
  took 141.7 ms and 2,376 MiB in the same session. Its 4-bit setting used the
  least memory in an earlier run: 1,163 MiB ([LoRA](#lora)).
- q8 and q4 weights on CUDA are read as they are stored only when a model
  generates text. Reading a prompt and training with QLoRA widen them a slice
  at a time for cuBLAS, to f16 or for a q8 training step to f32. With
  Qwen3-8B in q4 on an L4, the first token of a 596-token prompt took 1.05 s
  against 0.21 s in llama.cpp. That was before each matmul of a prompt ran as
  one GEMM in f16.
- The largest full fine-tune so far is Qwen2.5-3B for 5 steps on a Kaggle CPU
  machine. The largest LoRA fine-tune is [Qwen3-30B-A3B](#lora-on-the-attention)
  for 30 steps on an NVIDIA A10.
