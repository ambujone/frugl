---
name: frugl
description: Train a small AI on this computer with frugl and talk to it. Use when a person wants their own small AI from a file of questions and answers, a tiny language model from nothing or a small open model such as SmolLM2 or Qwen3 that learns their style or task.
---

# Make a small AI with frugl

This page is for coding agents. It takes you from a file of questions to an AI
that answers them. frugl is a language with its own syntax, so copy the program
below and change its numbers. Do not write one from memory.

## Pick the way

| The person has | Do this |
|---|---|
| Questions with fixed answers | [Train a tiny model from nothing](#from-a-file-of-questions-to-a-chat). No download |
| Example chats and wants a style or an AI that can talk | [Teach a small open model](#teach-a-small-open-model). It downloads 269 MB or more |
| Texts that each need one label from a list, such as complaints or tickets | [Sort text into labels](#sort-text-into-labels). It downloads 269 MB |

Tell the person what they get. A tiny model from nothing knows the lines of its
file and nothing else. A question in other words gets a guess.

## Install

```
frugl --version || brew install ambujone/tap/frugl
cc --version
```

frugl needs a C compiler: `xcode-select --install` on macOS or
`sudo apt update && sudo apt install build-essential libopenblas-dev` on Ubuntu.
Without Homebrew see
[other ways to install](https://ambujone.github.io/frugl/guide.md#install).

## From a file of questions to a chat

**1. The data.** A `.txt` file where each line is a question and its answer with
the same text between them, here ` > `. Turn other formats into this.

```
capital of peru? > lima
day after monday? > tuesday
3 plus 5? > 8
```

Count the lines, the characters of the longest line and the different characters:

```
wc -l < questions.txt
awk '{ if (length > m) m = length } END { print m }' questions.txt
fold -w1 questions.txt | sort -u | wc -l
```

**2. The program.** Save it as `mine.frugl` next to `questions.txt`:

```frugl
const LETTERS = 64;                    // room for this many different characters
const LOOK_BACK = 64;                  // at least the characters of your longest line
const BATCH = 8;                       // lines that it reads in each step
const STEPS = 5000;                    // more steps for more lines
const WIDTH = 64;                      // numbers that describe one letter
const LAYERS = 2;
const HEADS = 4;                       // ways to look back in each layer
const HEAD_WIDTH = WIDTH / HEADS;

// All the numbers that it learns. They start random, as 1 or as 0.
model Answers {
  param wte:    f32[LETTERS, WIDTH]          = normal(0.5);     // what each letter means
  param wpe:    f32[LOOK_BACK, WIDTH]        = normal(0.25);    // what each place means
  param n1:     f32[LAYERS, WIDTH]           = ones;
  param qkv:    f32[LAYERS, 3*WIDTH, WIDTH]  = normal(0.0625);  // where to look
  param out:    f32[LAYERS, WIDTH, WIDTH]    = zeros;
  param n2:     f32[LAYERS, WIDTH]           = ones;
  param up:     f32[LAYERS, 4*WIDTH, WIDTH]  = normal(0.0625);  // what to make of it
  param down:   f32[LAYERS, WIDTH, 4*WIDTH]  = zeros;
  param n3:     f32[WIDTH]                   = ones;
  param head:   f32[LETTERS, WIDTH]          = zeros;           // a score for each next letter
}

// Keeps the numbers at a steady size.
fn norm[..N, D](x: f32[..N, D], scale: f32[D]) -> f32[..N, D] {
  return x * rsqrt(mean(x * x, -1, keep) + 1e-5) * scale;
}

// Lets numbers above 0 pass and holds most of the others back.
fn gelu[..S](x: f32[..S]) -> f32[..S] {
  return 0.5 * x * (1.0 + tanh(0.7978845608 * (x + 0.044715 * x * x * x)));
}

fn split_heads(x: f32[BATCH, LOOK_BACK, WIDTH]) -> f32[BATCH, HEADS, LOOK_BACK, HEAD_WIDTH] {
  return x.reshape(BATCH, LOOK_BACK, HEADS, HEAD_WIDTH).permute(0, 2, 1, 3);
}

fn join_heads(x: f32[BATCH, HEADS, LOOK_BACK, HEAD_WIDTH]) -> f32[BATCH, LOOK_BACK, WIDTH] {
  return x.permute(0, 2, 1, 3).reshape(BATCH, LOOK_BACK, WIDTH);
}

// Each letter takes a share of what it and the letters before it hold.
fn attention(x: f32[BATCH, LOOK_BACK, 3*WIDTH]) -> f32[BATCH, LOOK_BACK, WIDTH] {
  let query = split_heads(x[:, :, 0:WIDTH]);
  let key   = split_heads(x[:, :, WIDTH:2*WIDTH]);
  let value = split_heads(x[:, :, 2*WIDTH:3*WIDTH]);
  let share = softmax(causal_mask(query @ key.T * (1.0 / sqrt(HEAD_WIDTH))), -1);
  return join_heads(share @ value);
}

fn forward(m: Answers, letters: i32[BATCH, LOOK_BACK]) -> f32[BATCH, LOOK_BACK, LETTERS] {
  var x = m.wte[letters] + m.wpe[0:LOOK_BACK];
  for l in 0..LAYERS {
    x = x + attention(norm(x, m.n1[l]) @ m.qkv[l].T) @ m.out[l].T;
    x = x + gelu(norm(x, m.n2[l]) @ m.up[l].T) @ m.down[l].T;
  }
  return norm(x, m.n3) @ m.head.T;
}

// Moves each number a little toward a better guess.
optimizer AdamW(lr: f32, b1: f32 = 0.9, b2: f32 = 0.99, eps: f32 = 1e-8, wd: f32 = 0.0) {
  state m = zeros;
  state v = zeros;
  step(p, g, t) {
    m = b1 * m + (1.0 - b1) * g;
    v = b2 * v + (1.0 - b2) * g * g;
    let mh = m / (1.0 - b1 ** t);
    let vh = v / (1.0 - b2 ** t);
    let rate = lr * max(1.0 - t / STEPS, 0.0);   // smaller moves until they stop at STEPS
    p = p - rate * (mh / (sqrt(vh) + eps) + wd * p);
  }
}

train answers {
  model     Answers;
  data      train = lines("questions.txt", BATCH, LOOK_BACK, answer_after = " > ");
  loss      mean(cross_entropy(forward(model, batch.idx), batch.tgt));
  optimizer AdamW(lr = 1e-3, wd = 0.1);
  steps     STEPS;
}
```

**3. Set the numbers on top:**

| Number | Set it to |
|---|---|
| `LETTERS` | the count of different characters plus 1 for the line break, or more |
| `LOOK_BACK` | the characters of the longest line or a little more. A larger number only takes longer |
| `STEPS` | 30 for each line of the file and at least 5000 |

Measured on an M4 MacBook Air with one run each:

| File | `LETTERS` | `LOOK_BACK` | `STEPS` | Training | Right |
|---|---|---|---|---|---|
| 184 short questions, lines up to 42 characters | 64 | 64 | 5000 | 19 s | 184 of 184 |
| 1,000 names with a number to remember, up to 27 characters | 64 | 32 | 30000 | 65 s | 1000 of 1000 |
| 193 questions with whole sentences, up to 142 characters | 80 | 144 | 5000 | 72 s | 193 of 193 |

Change `"questions.txt"` in the `train` block to the name of the file. If the text
between question and answer is another one, change `answer_after` too.

**4. Check, train and talk:**

```
frugl check mine.frugl
frugl train mine.frugl --save mine.ck
echo "capital of peru?" | frugl chat mine.frugl --load mine.ck
```

```
mine.frugl: ok: train `answers`: 10 params (110912 values), loss f32[], 173 nodes, optimizer AdamW
...
4750  0.0000
5000  0.0000
5000 steps in 18.59 s (18.63 s with evaluation), 137689 tokens/s
...
talk to it: frugl chat mine.frugl --load mine.ck
lima
```

The person talks to it with `frugl chat mine.frugl --load mine.ck`: type a
question, press Enter and leave with Ctrl-D. Each question stands alone. From a
pipe it reads one question on each line and writes one answer on each line.

Training can outlast the time limit of your shell tool. Run it in the background
with its output in a file.

**5. Ask every question and look at the wrong answers.** Do this before you say
that it works:

```
awk -F ' > ' 'NF > 1 { print $1 }' questions.txt > asked.txt
awk -F ' > ' 'NF > 1 { print $2 }' questions.txt > right.txt
frugl chat mine.frugl --load mine.ck --temperature 0 < asked.txt > got.txt
paste -d '|' asked.txt right.txt got.txt | awk -F '|' '$2 == $3 { n++; next } { print } END { print n + 0, "of", NR, "right" }'
```

```
184 of 184 right
```

If lines are wrong and the last loss is above 0.01, double `STEPS`. If that does
not help set `WIDTH` to 128. Then train again.

People will not type each question as it is in the file. After this training
`capital of peru` without the question mark gave `beavanens`. Write such forms
into the file as lines of their own and count them for `STEPS`:

```
awk -F ' > ' 'NF > 1 { print; q = $1; if (sub(/\?$/, "", q)) print q " > " $2 }' questions.txt > both.txt
```

With both forms of the 184 questions (368 lines, `STEPS` 11040) all 368 were right.

Capital letters need no lines of their own: `frugl chat` reads each word as the
file writes it.

**The train block**, clause by clause:

| Clause | Meaning |
|---|---|
| `data train = lines("questions.txt", BATCH, LOOK_BACK, answer_after = " > ");` | Each line is one example and the answer counts in the loss. The path starts at the folder of the program |
| `data train = tokens("story.txt", BATCH, LOOK_BACK);` | Running text such as stories or names. `frugl sample` continues it |
| `optimizer AdamW(lr = 1e-3, wd = 0.1);` | The names are those in your `optimizer` |
| `steps N;` | Steps and not epochs |
| `eval every 100 on val batches 4;` | Needs a second source in the same clause: `data train = lines(...), val = lines(...);`. Fixed answers need none |
| `budget 2GiB;` | Stops before training if a step needs more memory |

Saving is not in the program. It is the flag `--save mine.ck` of `frugl train`.

## Teach a small open model

Use this when the answers need a certain style or when people ask in their own words. Put one chat on each line of `smol/train.jsonl`
and some others that the model does not learn from in `smol/val.jsonl`:

```
{"messages": [{"role": "user", "content": "How do I reset my password?"}, {"role": "assistant", "content": "Open Settings, then Account, and choose Reset password."}]}
```

Get the model SmolLM2-135M-Instruct (269 MB), write its program and train it:

```
curl -fL --retry 5 --create-dirs -o "smol/#1" \
  "https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/resolve/main/{config.json,model.safetensors,tokenizer.json,tokenizer_config.json}"
frugl new smol/config.json --lora 16 --chat -o smol/mine.frugl
frugl train smol/mine.frugl --tokenizer smol/tokenizer.json --steps 100 --save smol/mine.ck
echo "Where should I go on holiday?" |
  frugl chat smol/mine.frugl --load smol/mine.ck --tokenizer smol/tokenizer.json --temperature 0
```

```
100 steps in 97.41 s (110.33 s with evaluation), 526 tokens/s
saved step 100 to smol/mine.ck
Arr, choose a port on the open sea, or a small island on the mainland.
```

That is the result with the 207 pirate chats in
[examples/chat](https://github.com/ambujone/frugl/tree/main/examples/chat). The
question is not one of them.

- `frugl new` writes the whole program. Change the numbers in its `train` block and leave the rest.
- `--lora 16` trains a small add-on and keeps the model as it is. A chat is cut at 128 tokens. For longer ones add `--context 512` to `frugl new`.
- `frugl fit Qwen/Qwen3-0.6B --task lora` says if a bigger model fits in memory. It downloads no weights.
- A model this small gets many facts wrong. Ask questions that are not in `train.jsonl` before you say how good it is.
- With an NVIDIA GPU and `nvcc` add `--backend cuda` to `train` and `chat`.

## Sort text into labels

Use this when each text gets one label from a fixed list and the person has
texts they already sorted. Follow
[Sort text into labels](https://ambujone.github.io/frugl/sort-into-labels.md)
step by step. What matters most:

- Keep about a tenth of the sorted rows back and never train on them. Score only on those.
- Count the labels. Always answering the most common one gets some rows right. Say that number next to the model's score. A model that does not beat it has learned nothing.
- Put the same words before each text in training and when you ask. Keep each text on one line and the reply only the label.
- Read the first lines of `frugl train`. If conversations are cut it says what to set `T` to.
- Ask each text on its own: `awk '{ print; print "/reset" }' asked.txt | frugl chat ... --temperature 0 > got.txt`. Without `/reset` the texts before sway the answer.

## Traps

Most messages of frugl say what to write. These need a little more:

| You see | Do this |
|---|---|
| ``a data source must be `tokens("file", B, T)` `` for a program with `lines` | frugl is too old for `lines`: `brew upgrade frugl` |
| `the data has 38 distinct characters, but the model has room for 16` | Set `LETTERS` to that number or more |
| `the longest line has 42 characters, but the third value of lines is 32` | Set `LOOK_BACK` to that number or more |
| `questions.txt:3: no " > " between a question and its answer` | Repair line 3 of the file. An answer cannot go over two lines |
| ``param `wte` has shape [64, 64] in the checkpoint, [64, 32] in the program`` | A number on top changed after the training. Train again |
| ``expected a train clause (...), found `save` `` | There is no `save` and no `batch_size` in the program. Use the flag `--save` and the number `BATCH` |
| `this AI never saw "+" in the text it learned from` | It knows the characters of its file. From a pipe that question gets an empty line, the others get their answers and `frugl chat` ends with an error that lists the lines |
| `the message takes 213 tokens with the chat template and the model reads at most 191` | Set a larger `T` in the program and train again. Or cut the texts to the same length in training and when you ask |
| `note: this AI never saw the word "mars", so its answer is a guess` | Add lines with that word and train again |
| No message, the loss jumps near the end and answers are wrong | The learning rate has to fall to 0. Keep the line with `rate` and set the steps with `STEPS` in the program and not with `--steps` |
| No message, a low loss and nonsense in the chat | `causal_mask` is missing in `attention`, so the model saw the answers while it trained |
| No message, a low loss and wrong answers with `tokens` | `tokens` also counts the guess of the next question. Use `lines` |
| No message, a `.T` forgotten where both sides have the same size | `frugl check` cannot see it. Each weight is used as `x @ m.name[l].T` |

## What differs from Python and PyTorch

- `let x = ...;` is fixed and `var x = ...;` can change. There is no `+=`: write `x = x + y;`.
- `for l in 0..L { }` runs with fixed bounds. There is no `if` and no `while`. Use `where(x > 0.0, a, b)`.
- All shapes are fixed. Sizes are `const` numbers and the program is compiled again when they change.
- A weight is `[out, in]`, so a linear layer is `x @ m.w[l].T`. The weights of all layers sit in one `param` with the layer as its first axis.
- `linear`, `norm`, `gelu`, `attention` and `AdamW` come with frugl. A program that writes its own uses its own. `frugl parts` lists them.
- There is no `relu`, `sigmoid` or `Embedding`. `max(x, 0.0)` is a relu and `m.wte[idx]` is an embedding.
- Comments start with `//`. Strings have double quotes. Each statement ends with `;`.

The [language reference](https://ambujone.github.io/frugl/language.md) has every
builtin. Read it before you change the middle of the program.

## What frugl cannot do

- A tiny model from nothing does not think, look things up or read a question that is worded in a new way. For a person who needs that teach an open model, or use a search over their documents.
- It learns text. It does not train on pictures or sound.
- Answers stay on one line with `lines`. For longer answers teach an open model with chats.
- It opens the [model families in the guide](https://ambujone.github.io/frugl/guide.md#limits) and no others.
- It is pre-alpha and needs macOS on Apple silicon, Linux x86_64 or Windows x86_64.
