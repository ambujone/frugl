---
name: frugl
description: Make, train, fine-tune and run a small AI model on your own computer with frugl. Use when a person wants to sort, classify, label, tag or route texts such as support tickets, emails, reviews or complaints, extract or pull fields out of receipts, invoices or messages as JSON, answer questions from a file, make an FAQ bot or chatbot that talks in their style, or train a tiny model or small LLM from scratch. Also when they want to fine-tune an open model such as SmolLM2 or Qwen3 with LoRA on a CSV or JSONL file, know which model fits their computer or card, run a model locally or offline, replace calls to a big AI or stop paying for an API. One command goes from the data file to a folder that is ready to train and another one scores the model on rows it never saw. No Python, no GPU and no cloud needed.
---

# Make a small AI with frugl

This page is for coding agents. `frugl skill` prints it for the installed version. If that prints something else than
you read here follow what it prints. Each command prints the commands that come next, so run one and read it. `frugl help COMMAND` has the options of one command.

| The person wants | Go to |
|---|---|
| an AI for a job, from a file or without one | [Teach it](#teach-it) |
| to know what their computer can teach or if a model fits | [Will it fit](#will-it-fit) |
| to use a model that is ready, in a chat, an app or Ollama | [Use it](#use-it) |
| to go on with a training that stopped | `frugl status` with the folder or the saved file. It prints the command |
| a model of their own to read and change, or a repair of a `.frugl` program | `frugl skill model` |

Install it with `pip install -U frugl` or `brew install ambujone/tap/frugl`. If neither works see
[other ways](https://ambujone.github.io/frugl/install.md#install). Training is fastest with a C compiler:
`xcode-select --install` on macOS, `sudo apt install build-essential libopenblas-dev` on Ubuntu.

**Ask the person before** a download of more than 2 GB, a run of more than 30 minutes and anything that installs
a driver. Say the size or the time. Do the rest without asking.

## Teach it

**1. Make the folder.** Look at the first lines of the file and pick the job:

| The person wants | The file has | Command |
|---|---|---|
| texts sorted into labels | a text and its label in each row | `frugl new tickets.csv --job labels -o tickets` |
| fields pulled out of texts | a text and a column for each field | `frugl new receipts.csv --job fields -o receipts` |
| the same from files, scans or photos | a table with the name of each `.txt`, PNG or JPEG file and a column for each field, next to them | `frugl new receipts.csv --job fields -o receipts`, or the folder in place of the table if they are pictures |
| questions answered in any words or a style of talking | a question and its answer in each row, whole conversations or a live call log | `frugl new faq.csv --job answers -o faq` |
| a tiny model from nothing that knows only its file | questions typed as they are in the file, or a text to continue | `frugl new questions.txt --job tiny -o quiz` |

- The file is CSV with names in the first line or JSONL. `--text COLUMN --label COLUMN` names the columns if frugl picks
  the wrong ones, `--label` once for each field. `--text` takes one column, so join a subject and a body first. 10 rows are the least and a few hundred work better.
- A JSONL of live calls works too: OpenAI chat completions, a stored request and response or a LiteLLM log.
- If the file has a fault frugl names the line and what to write. Repair that line and keep the row.
- It teaches SmolLM2-135M-Instruct, a download of 269 MB. Start with it. It shows in minutes what the examples teach.
- **No file and none named?** Do not ask first and do not write examples yourself: they teach it your guesses and not
  what the person would say. Start with 60 reviews to sort, which gives the person a result in minutes:
  `curl -fLO https://ambujone.github.io/frugl/own-your-ai/reviews.csv`, then `frugl new reviews.csv --job labels -o my-ai`. In the
  end say that it knows nothing of their work yet and ask for the job they want and at least ten real rows for it.
- Texts that fit no label need rows with a label of their own, such as `other`.
- If a big AI wrote the answers in the file tell the person that some providers limit training on them.
- If it says that counting words gets nearly all kept rows right tell the person that they may not need a model.

**2. Train it.** Your shell may stop a long command, so let it run without it:

```
frugl train tickets --detach
frugl status tickets --wait 590
```

Use a smaller number if your shell stops commands sooner. The first word tells you what to do:

| First word | Do this |
|---|---|
| `running` | Run the same command again. It says the time left |
| `done` | Go on with the score |
| `failed` | Read the error, fix that and train again |
| `died` | Something stopped it. Run the command after `go on from step`, or train again if there is none |

On Windows without WSL there is no `--detach`: run `frugl train tickets` in the background of your shell tool.

**3. Score it** on the rows that were kept back:

```
frugl score tickets
```

It shows three of them with the answers before and after the training and counts the right ones. Next to that
it counts what the model has to beat: always the same answer, the model before training and counting words.
If the file has tool calls, a call is right when it has the same tool and the same arguments.

**4. Tell the person**, in one message: the three answers before and after, the count, the counts it has to beat, where it
is still wrong and how to use the files that they asked for. This message ends your work, also if the score is weak.

- Never say "it works" without the counts. If frugl says that it is no better, that its lead can be luck or that
  counting words does as well, say that first and in those words. A run that ended or a low loss is no proof.
- A model taught to sort answers everything with a label. For other questions use the model before training.
- After a first model offer the next step as a choice: more rows of their own, or the biggest model that `frugl fit`
  names for this computer, with its download. Do not start that one without a yes.
- `tiny` shows no answers before and after. It is counted on the lines that it learned. Say that this is no test on other questions.
- If the right answers are sentences read them. The same answer in other words counts as wrong.
- What you read of the data goes to the company behind you. The model stays on this computer. Say so if the data is private.

**5. Better?** More training takes more of their time, so start it after a yes to the message of step 4. Do one of these with
a new folder and score again:

- More rows, most of all like those it gets wrong. `frugl score tickets -o scored.jsonl` writes every answer.
  The same `frugl new` with `--last tickets` keeps the same rows for the test. Without it old test rows get into the training.
- More steps: the same `frugl new` with `--steps` and twice the number that it printed.
- A bigger model: `frugl fit` lists those that fit, with their download. Then the same `frugl new` with
  `--model Qwen/Qwen3-0.6B`. How long it takes is not known before its first steps. Then `frugl status` says it.
- A newer model: the same `frugl new` with `--last tickets`, the new `--model` and `-o tickets2`. Then `frugl score tickets2 --last tickets`
  says `Better`, `Not better` or `Cannot tell yet`. Keep the old one unless it says `Better`.

Never move rows from `val.jsonl` to the training file. After two or three tries without a gain stop and say what
data would help.

## Will it fit

`frugl fit` lists the models that this computer can teach. `frugl fit Qwen/Qwen3-4B --task lora` plans one, with `--weights q4` and
`--budget 6.5GiB` for an 8 GB card. That counts all weights on the card. With an NVIDIA card part of them can wait
in the memory of the computer. These two lines say how much each takes, on any computer and without the weights:

```
frugl new Qwen/Qwen3-32B --lora 16 --chat --weights q4 --batch 1 --context 512 -o big.frugl
frugl plan big.frugl --backend cuda --budget 6.5GiB
```

The plan of a model with 30 billion parameters can take some minutes. A plan says that it fits and not how fast it is.
It fills the budget that it gets, so try a smaller one before you say how little is enough.
On Windows a card works in WSL, which gets half of the memory of the computer unless `.wslconfig` says more.

To train on an NVIDIA card add `--backend cuda` to `train`, `score` and `chat`. It needs the driver, a C++ compiler and
once `python3 -m venv ~/.frugl-cuda && ~/.frugl-cuda/bin/python3 -m pip install nvidia-cublas-cu12` (671 MB).

## Use it

Before an app or other people get the answers of a model run `frugl score tickets` and tell the person what step 4 says,
also if somebody else taught it.

| For | Command |
|---|---|
| many texts, with a new column `predicted` | `frugl predict tickets new.csv -o answers.csv`, or a folder of files in place of `new.csv` |
| only the sure answers, the rest to a person | `frugl score tickets --wrong 5 --sort new.csv -o sorted.csv`, 5 of 100 may be wrong |
| one text | `echo 'The app does not open' \| frugl chat tickets` |
| an app that calls OpenAI's API | `frugl serve tickets`, base URL `http://127.0.0.1:8080/v1`, any key and only the text as the user message (frugl 0.5.18 also needs `system.txt` as the system message). It runs until you stop it |
| Ollama or llama.cpp | `frugl export tickets --merge-lora --ollama -o tickets.gguf`. It writes a Modelfile and prints the line that loads it |
| an open model without training | `frugl chat HuggingFaceTB/SmolLM2-135M-Instruct` |
| a page to convince somebody | `frugl score tickets --page report.html`, with `--other FILE` for the answers of the tool they use today |

## What frugl cannot do

It makes no pictures, music or speech and does not train on sound. It pulls fields out of pictures and does not sort
them, except with [a program of your own](https://github.com/ambujone/frugl/tree/main/examples/cifar). It opens [these model
families](https://ambujone.github.io/frugl/use-a-model-from-hugging-face.md#limits) and no others. A small model gets many facts wrong, so
for answers from many documents use a search. If a wish is not possible say no and offer what is.
