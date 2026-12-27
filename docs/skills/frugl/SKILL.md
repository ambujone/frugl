---
name: frugl
description: Make, train, fine-tune and run a small AI model on your own computer with frugl. Use when a person wants to sort, classify, label, tag or route texts such as support tickets, emails, reviews or complaints, extract or pull fields out of receipts, invoices or messages as JSON, answer questions from a file, make an FAQ bot or chatbot that talks in their style, or train a tiny model or small LLM from scratch. Also when they want to fine-tune an open model such as SmolLM2 or Qwen3 with LoRA on a CSV or JSONL file, run a model locally or offline, replace calls to a big AI or stop paying for an API. One command goes from the data file to a folder that is ready to train and another one scores the model on rows it never saw. No Python, no GPU and no cloud needed.
---

# Make a small AI with frugl

This page is for coding agents. It takes you from a person's data file to a
trained model with a score. You write no program: `frugl new` with `--job` writes
it and prints the commands that come next. For a model of your own start from the
[complete program](#write-your-own-model) below and not from memory: frugl is a
language of its own.

`frugl skill` prints this page as it is for the installed version. If it prints
something else than you read here follow what it prints.

## Install

```
frugl --version || brew install ambujone/tap/frugl
cc --version
```

frugl trains fastest with a C compiler: `xcode-select --install` on macOS or
`sudo apt update && sudo apt install build-essential libopenblas-dev` on Ubuntu.
Without Homebrew see
[other ways to install](https://ambujone.github.io/frugl/guide.md#install).
If frugl does not know `skill` or `--job` it is too old: `brew upgrade frugl`.

## From a data file to a scored model

**1. Pick the job.** Look at the first lines of the file, then run one of these:

| The person wants | The file has | Command |
|---|---|---|
| texts sorted into labels | a text and its label in each row | `frugl new tickets.csv --job labels -o tickets` |
| fields pulled out of texts | a text and a column for each field | `frugl new receipts.csv --job fields -o receipts` |
| questions answered in any words or a style of talking | a question and its answer in each row or whole conversations | `frugl new faq.csv --job answers -o faq` |
| a tiny model from nothing | short questions with fixed answers or a text to continue | `frugl new questions.txt --job tiny -o quiz` |

- For a file of questions ask yourself who will type them. If people ask in their own
  words, such as customers, take `answers`. Take `tiny` only if every question will be
  typed as it is in the file. If you cannot tell ask the person: "Will people ask in
  their own words?"
- The file is a CSV table whose first line names the columns or a JSONL file with
  an object on each line. `tiny` also takes a `.txt` file with `question > answer`
  on each line.
- If frugl picks the wrong columns name them: `--text COLUMN --label COLUMN`. For
  `fields` give `--label` once for each field. If frugl cannot
  tell which column is the label, such as a queue or a priority, it lists them. Ask the
  person which one.
- `--text` takes one column. To use a subject and a body join them in one first.
- The first three jobs teach SmolLM2-135M-Instruct and download it once (269 MB).
  `tiny` downloads nothing. It knows the lines of its file and nothing else.
- 10 rows are the least for the first three. A few hundred work better. If the
  person has too few ask for more. Do not make up rows without telling them.

**2. Read what it prints.** If the data has a problem frugl names the line and the
fix and writes nothing. Repair the file or use the command that it prints. If all
is well it writes a folder with the program, the rows to learn and some rows that
it keeps back for the score. `tiny` learns every line of questions and answers and
keeps none back. If it prints that counting words, a plain method without a model, gets
nearly all kept rows right tell the person before you train: the job may not need a model.

**3. Train it.** Run the `frugl train` command that it printed. Your shell may stop
a command after 2 to 10 minutes. With `--detach` the training goes on without your
shell:

```
frugl train tickets/job.frugl --tokenizer tickets/tokenizer.json --save tickets/learned.safetensors --detach
frugl status tickets/learned.safetensors --wait 60
```

`frugl status` takes the file after `--save`. It waits for the end but at most 60
seconds and its first word says how the run is doing:

| First word | Do this |
|---|---|
| `running` | Run the same command again. It shows the step, the loss and the time left |
| `done` | Go on with the score |
| `failed` | Read the error that it prints, fix that and train again |
| `died` | Something stopped the run. Free some memory if it is short. Then run the command after `go on from step` or train again if there is none |

If the file after `--save` ends in `.ck`, such as `tickets/learned.ck`, a run that
stopped goes on from its last save.

`--detach` works on macOS and Linux and on Windows in WSL 2. On plain Windows the
printed command has no `--detach`. Run it there in the background of your shell tool
with its output in a file.

**4. Score it.** Run the `frugl score` command that `frugl new` printed:

```
frugl score tickets/job.frugl --load tickets/learned.safetensors --tokenizer tickets/tokenizer.json
```

It asks the questions that were kept back and its count has these lines, with
numbers for the letters:

```
A of N right
always "LABEL": B of N
untrained model: C of N
counting words: D of N, your model: A of N, +G points
```

The first line is your model. The others are what it has to beat: a model that
always gives the most common answer and the same model before training. If no answer
comes twice there is no `always` line. The last line is there for labels only: the
count of a plain method that looks only at words, your model and its gain in points.
For `fields` each field gets a count too.

**5. Tell the person.** Never say "it works" without these lines. Give the count of
right answers together with the counts below it, in the same message. Then say
where it is still wrong.

- If `frugl score` says that it is no better, has not learned the job yet, that its
  lead can be luck or that counting words does as well, say so in those words. A run
  that ended or a low loss is no proof.
- For `tiny` with questions and answers the count shows how much of its own file
  it learned. Say that it is no test on other questions.
- If the right answers are sentences read the ones that it shows. The same answer in
  other words counts as wrong.
- If it warns that test rows are also in the training file give the count without
  them.

If the person wants the model to sort alone and to hand on what it is not sure of, add
`--wrong 5`, or how many of 100 answers may be wrong. Give them the line `It answers A of
100 texts alone` with its promise, or say `Not enough data` if it says that. `--sort NEW.csv
-o SORTED.csv` with it sorts new texts and says which go to a person.

**6. If the score is not better** do one of these and then train and score again:

- Look at what it gets wrong: `-o scored.jsonl` after `frugl score` writes every
  question with the right and the given answer.
- Ask for more rows, most of all like those it gets wrong. If it mixes up two
  labels that mean about the same, ask the person if they can be one.
- Train longer: the `frugl new` command that you ran, with its `--text` and `--label`,
  a new folder and `--steps` with about twice the steps that it printed. The rows kept
  back stay the same if the file does.
- Take a bigger model: check that it fits with the second command and then make the
  folder with the third. It downloads 1.5 GB, so ask first.

```
frugl new tickets.csv --job labels --steps 400 -o tickets-400
frugl fit Qwen/Qwen3-0.6B --task lora
frugl new tickets.csv --job labels --model Qwen/Qwen3-0.6B -o tickets-qwen
```

Never move rows from `val.jsonl` to the training file and never change them to
raise the score. If it is still no better after two or three tries stop. Tell the
person the counts and what data would help.

## Use the model

A text longer than the `T` on top of `job.frugl` does not fit. Set `T` there to a
larger number and ask again. The model needs no new training for that.

It gives every text one of its labels, also a text that fits none. If such texts
come, train with a label for them, such as `other`.

Every command that frugl prints after `Then ask it` or `talk to it` runs as it is.
The model learned with the instruction in `system.txt` of its folder, so always
give it. `answers` has that file only if the data has a system message and `tiny`
has none. Leave out `--system` there.

Many texts at once, one on each line of `new.txt`. `/reset` starts over, or the
texts before would sway the answer:

```
awk 'NF { print; print "/reset" }' new.txt |
  frugl chat tickets/job.frugl --load tickets/learned.safetensors --tokenizer tickets/tokenizer.json \
    --system "$(cat tickets/system.txt)" --temperature 0 > labels.txt
```

Texts of several lines, such as receipts, go in a file with `{"prompt": "..."}` on
each line. The answers come as JSON lines with the `line` of the prompt and its
`text`:

```
frugl sample receipts/job.frugl --load receipts/learned.safetensors --tokenizer receipts/tokenizer.json \
  --prompts new.jsonl --system "$(cat receipts/system.txt)" --temperature 0 -o answers.jsonl
```

An API like OpenAI's at `http://127.0.0.1:8080/v1`, for apps that call a big AI
now. It runs until you stop it. Send the text of `system.txt` as the system
message:

```
frugl serve tickets/job.frugl --load tickets/learned.safetensors --tokenizer tickets/tokenizer.json
```

Files for Ollama, if the model is a Llama (SmolLM2 is one), a Qwen3 or a Qwen 3.5. If Ollama runs it
gets the model too. If not, the export prints the line that loads it:

```
frugl export tickets/job.frugl --load tickets/learned.safetensors --merge-lora --ollama \
  -o tickets.gguf --system "$(cat tickets/system.txt)"
```

To talk to an open model without training run
`frugl chat HuggingFaceTB/SmolLM2-135M-Instruct`. It downloads the model once.

The model stays on this computer. What you read of the data goes to the company
behind you. Tell the person if the data is private.

If a big AI wrote the answers in the data tell the person: some AI providers limit
training on their answers. They should check the rules of their model first.

## Change the program

`job.frugl` in the folder is the whole program: the model, the loss, the optimizer
and the data. The numbers on top set its size. Run `frugl check job.frugl` before
you train.

For an open model with settings of your own, such as another LoRA rank, write the
program from a folder with the files of the model and your `train.jsonl` and
`val.jsonl` with a conversation on each line:

```
frugl new smol/config.json --lora 16 --chat --context 256 -o smol/mine.frugl
```

It prints the command to train it, or which files are missing.

## Write your own model

This program is complete. Save it as `model.frugl` next to a `train.txt` and a
`val.txt` with any text and change the parts you need:

```frugl
// A small GPT that learns train.txt one character at a time.
const V = 128;                         // at least the distinct characters in the data
const C = 64;  const L = 2;            // channels and layers
const H = 4;   const D = C / H;        // heads and the size of each
const B = 8;   const T = 32;           // rows of a batch and tokens in a row

model GPT {
  param wte:  f32[V, C]      = normal(0.02);
  param qkv:  f32[L, 3*C, C] = normal(0.02);   // [layer, out, in]
  param out:  f32[L, C, C]   = normal(0.02 / sqrt(2*L));
  param up:   f32[L, 4*C, C] = normal(0.02);
  param down: f32[L, C, 4*C] = normal(0.02 / sqrt(2*L));
  param n1:   f32[L, C]      = ones;
  param n2:   f32[L, C]      = ones;
  param nf:   f32[C]         = ones;
}

fn heads(x: f32[B, T, C]) -> f32[B, H, T, D] {
  return x.reshape(B, T, H, D).permute(0, 2, 1, 3);
}

fn rope(x: f32[B, H, T, D]) -> f32[B, H, T, D] {
  let freq = exp(arange(D / 2) * (-log(10000.0) / (D / 2)));
  let angle = arange(T).reshape(T, 1) * freq;  // [T, D/2]
  let a = x[:, :, :, 0:D/2];
  let b = x[:, :, :, D/2:D];
  return concat(a * cos(angle) - b * sin(angle), a * sin(angle) + b * cos(angle), axis = -1);
}

fn forward(m: GPT, idx: i32[B, T]) -> f32[B, T, V] {
  var x = m.wte[idx];                          // var can change, let is fixed
  for l in 0..L {
    let h = linear(norm(x, m.n1[l]), m.qkv[l]);    // linear(x, w) is x @ w.T
    let q = rope(heads(h[:, :, 0:C]));
    let k = rope(heads(h[:, :, C:2*C]));
    let v = heads(h[:, :, 2*C:3*C]);
    var score = q @ k.T / sqrt(D);             // .T swaps the last two axes
    if l % 2 == 0 {                            // picks a block by fixed numbers only
      score = causal_mask(score, window = 8);  // sees the last 8 tokens
    } else {
      score = causal_mask(score);              // without it the model sees the answers
    }
    let seen = (softmax(score, -1) @ v).permute(0, 2, 1, 3).reshape(B, T, C);
    x = x + linear(seen, m.out[l]);
    let y = norm(x, m.n2[l]);
    x = x + linear(silu(linear(y, m.up[l])), m.down[l]);
  }
  return linear(norm(x, m.nf), m.wte);         // logits
}

train gpt {
  model     GPT;                               // or: GPT from "init.safetensors"
  data      train = tokens("train.txt", B, T),
            val   = tokens("val.txt", B, T);
  loss      mean(cross_entropy(forward(model, batch.idx), batch.tgt));
  optimizer AdamW(lr = 3e-3, wd = 0.1);
  steps     300;
  eval      every 100 on val batches 4;
}
```

```
frugl check model.frugl
frugl train model.frugl --save model.ck
frugl sample model.frugl --load model.ck
```

- `linear`, `norm`, `layernorm`, `gelu`, `silu`, `attention` and `AdamW` come with frugl. `frugl parts` lists them. A function of your own with the same name is used in place of the part.
- `loss` sees only `model`, `batch.idx`, `batch.tgt`, `batch.step` and your functions and constants. There is no `logits` there: call `forward`.
- A function can return two values: `fn f(x: f32[B, T, C]) -> f32[B, T, V], f32 { ... return logits, aux; }` and `let logits, aux = f(x);`.
- A learning rate schedule goes in the train block: `optimizer AdamW(lr = 3e-3 * min(batch.step / 100, 1.0));`. `batch.step` is 1 in the first step.
- `rand(B, T)` and `randn(B, T)` give new random numbers in each step. `stop_gradient(x)` is `x.detach()`.
- There is no `+=` and no `sigmoid` or `relu`. A ReLU is `max(x, 0.0)`.
- There is no `while`. Use `where(x > 0.0, a, b)` to choose between the values of a tensor. `floor(l / 2)` is `l // 2` in Python.
- All shapes are fixed and `reshape` takes no `-1`. `@` and `+` repeat an axis of size 1, so one key can serve all heads.
- An optimizer such as Muon is written in the program. Its `step[M, N](p: f32[M, N], g, t)` sees the whole matrix and may use `@`. `optimizer AdamW(lr = 3e-3) with Muon(lr = 0.02) for up, down;` updates those params with Muon. See [optimizers that see the whole param](https://ambujone.github.io/frugl/language.md#optimizers-that-see-the-whole-param).

The rest is in the [language reference](https://ambujone.github.io/frugl/language.md).

## Traps

Most messages of frugl say what to do. These need a little more:

| You see | Do this |
|---|---|
| `the folder tickets has files in it` | frugl does not write over a folder. Use the command that it prints with another name |
| `This run did not save the model` | Train again with `--save`, as in the command that it prints |
| ``param `wte` has shape [64, 64] in the checkpoint, [64, 32] in the program`` | A number on top changed after the training. Train again |
| ``expected a train clause (...), found `save` `` | There is no `save` and no `batch_size` in a program. Use the flag `--save` |
| `this AI never saw "+" in the text it learned from` | A tiny model knows only the characters of its file. Add lines with that one and train again |
| `note: this AI never saw the word "mars", so its answer is a guess` | Add lines with that word and train again |
| `note: this question is not in the text that this AI learned from` | A tiny model knows each question as it is in the file. Add a line for each way to ask it or take `--job answers` |
| A model gets worse near the end or learns no more with `--steps` | Its steps are set with `STEPS` in the program or with `--steps` of `frugl new` and not of `frugl train`, as the learning rate falls towards `STEPS` |
| Training is slow and the computer has an NVIDIA GPU | Add `--backend cuda` to `train`, `score` and `chat`. It needs the NVIDIA driver and a C++ compiler. On Ubuntu or Debian run `sudo apt install build-essential python3-venv` once, then `python3 -m venv ~/.frugl-cuda && ~/.frugl-cuda/bin/python3 -m pip install nvidia-cublas-cu12`, a download of 671 MB |

## What frugl cannot do

- A model this small gets many facts wrong. For answers from many documents use a search over them.
- The jobs on this page learn from text. To sort pictures start from [examples/cifar](https://github.com/ambujone/frugl/tree/main/examples/cifar). It does not train on sound.
- It opens the [model families in the guide](https://ambujone.github.io/frugl/guide.md#limits) and no others.
- It is pre-alpha and needs macOS on Apple silicon, Linux (x86_64 or arm64) or Windows x86_64.
