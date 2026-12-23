# Four jobs for a small model

Each job teaches Qwen3-0.6B one thing from public data. Code then checks its
answers on questions that were not in the training. The
[jobs page](https://ambujone.github.io/frugl/jobs.html) shows every answer.

| Job | What goes in | What comes out |
|---|---|---|
| [receipt](#receipt) | the words on a receipt | each item with its count and price and the total |
| [sql](#sql) | a question and a table | the SQL query that answers it |
| [assistant](#assistant) | a request such as "wake me up at five am" | the action and its details |
| [report](#report) | a page of a company report and a question | the calculation that answers it |

## Results

Right answers on the test questions:

| Job | Questions | Task in words | Best prompt | **After training** | Large model | Small model against the large one |
|---|---|---|---|---|---|---|
| receipt | 187 | 2 | 87 | **154** | 154 | too close to call |
| sql | 400 | 271 | 273 | **327** | 352 | behind by 6.2 points |
| assistant | 400 | 17 | 55 | **274** | 151 | ahead by 30.8 points |
| report | 400 | 100 | 115 | **247** | 339 | behind by 23.0 points |

The first three columns of results are Qwen3-0.6B. "Task in words" and "Best
prompt" are the model as downloaded. The best prompt also has finished
examples and for three of the jobs advice. After training the model gets only
the task in words.

The large model is Qwen3.6-35B-A3B. It was prompted and not trained. A lead
counts only if its 95% interval leaves out zero. If not then it is too close
to call.

All four jobs passed their mark. The marks were written down before the
training and before any model saw a test question.

The small model ran on one Tesla T4 with frugl 0.5.7. The cloud stopped the
machine of the report job after the last step. The last 100 of its 2,200
steps were then repeated from a save with the same settings.

## Run it

You need a Linux machine (x86_64) with an NVIDIA GPU that has 16 GB. It also
needs the NVIDIA driver, the CUDA toolkit, Python 3.9 or newer and about 8 GB
of free disk. These commands show if the driver and the toolkit are there:

```sh
export PATH=/usr/local/cuda/bin:$PATH
nvidia-smi
nvcc --version
```

Install the other tools. This is for Ubuntu and Debian:

```sh
sudo apt-get update
sudo apt-get install -y build-essential libopenblas-dev curl git python3-venv
```

Get frugl and these examples:

```sh
git clone --depth 1 https://github.com/ambujone/frugl
F=frugl-v0.5.7-x86_64-unknown-linux-gnu
curl -fsSLO https://github.com/ambujone/frugl/releases/download/v0.5.7/$F.tar.gz
curl -fsSLO https://github.com/ambujone/frugl/releases/download/v0.5.7/SHA256SUMS
sha256sum -c --ignore-missing SHA256SUMS
tar -xzf $F.tar.gz
export PATH=$PWD/$F:$PATH
python3 -m venv env
. env/bin/activate
pip install duckdb==1.4.2 tokenizers==0.22.1
cd frugl/examples/jobs
```

Make the questions for the job. The other jobs are `sql`, `assistant` and
`report`:

```sh
python3 receipt/prepare.py
```

It prints a note if a file differs from the one in the run above. No note
means that you have the same questions.

Try everything once with 5 training steps. This took 8 minutes on a Tesla T4
and its scores are not a result:

```sh
python3 run.py receipt --steps 5
```

Then do the real run:

```sh
python3 run.py receipt
```

`run.py` prints each command before it runs it. It downloads the model
(1.5 GB) and asks it every test question with both prompts. Then it trains
the model, asks it again and prints the scores. There `instructions` is the
task in words, `notes` or `examples` is the best prompt and `taught` is after
training. The settings of each job are in [jobs.json](jobs.json).

The run above used CUDA 13.0. It also saved the model every 300 steps and went
on from the save while `run.py` trains in one go. So a few answers may differ
and more of them on another GPU or another CUDA version.

Use the tuned model:

```sh
frugl serve receipt/tuned --backend cuda --context 4096
```

It answers at `http://127.0.0.1:8080/v1` like OpenAI's chat API.

You can also score the published answers again. This needs no GPU:

```sh
python3 score.py receipt --check ../../docs/jobs/receipt.json
```

## The jobs

### Receipt

- **Data:** [CORD v2](https://github.com/clovaai/cord) by Clova AI under
  [CC BY 4.0](https://github.com/clovaai/cord/blob/master/LICENSE-CC-BY).
  The receipts are from shops and restaurants in Indonesia. 600 are for
  training.
- **Right means** that every item is there with its count, name and price and
  that the total is right. Nothing may be added. One wrong price makes the
  whole receipt wrong.
- **Pass mark:** 65% right and 20 points ahead of the best prompt. It got
  82.4% and was 35.8 points ahead.
- **Training time:** 47 minutes.
- **Without AI:** [plain.py](receipt/plain.py) reads the receipts with rules
  that were written on 79 practice receipts. It gets everything right on 126
  and the total on 178. Run it with `python3 receipt/plain.py`.
- **Limits:** the words come from the dataset and not from a photo. Near
  copies of test receipts were taken out of the training data but the same
  shop can be in both.

#### Against Claude Opus

Claude Opus 5.5 got 169 of the 187 right and all 187 totals. It was asked once
on December 20, 2026 with a long prompt and 7 examples. That prompt was the best
one for the small model. It was not trained. The bill of about $9,000 for a
million receipts is calculated from the length of the texts at the list price of
that day without discounts. It is not a paid bill. ChatGPT and Gemini were not
tested.

- The small model was wrong somewhere in 33 of 187. In 17 of those 33 the prices
  add up to the total that it wrote, so a sum does not find every mistake.
- Qwen3.6-35B-A3B got 154 in one run and 156 in another. The test is too small
  to rank it against the small model.
- More work on the rules of `plain.py` would help it too.

#### Together with Claude Opus

[promptjit](https://ambujone.github.io/promptjit/) lets the small model answer
when it is sure and the prices add up. All other receipts go to the large one. In
a live run on December 20, 2026 the two got 167 of the 187 right and the bill was
$0.76 and not $1.68, both calculated at list price.

- The small model answered 124 itself and 7 of those were wrong. The bill has 11
  of its answers that Claude Opus checked.
- It started without its usual trial and the limit for mistakes was 10%.
- It is one run. Another order of the receipts changes the bill.
- In an earlier test on receipts the small model was not good enough and the
  large one kept all the work.

#### Energy

Measured once on December 20, 2026 on the 187 test receipts.

| Model | Right | Energy for 1,000 receipts |
| --- | --- | --- |
| the small model in `frugl serve` on a MacBook Air M4, one receipt at a time | 154 | 3.4 Wh |
| Qwen3.6-35B-A3B with thinking on, all receipts at once | 156 | 56 Wh |

For the MacBook it is the charge that the battery lost, with the screen on and
other programs open. For the large model it is the energy counter of the
graphics card (A100 with 80 GB, vLLM 0.35.0). The server around the card and
the training are not counted.

### SQL

- **Data:** [WikiSQL](https://github.com/salesforce/WikiSQL) by Salesforce
  Research under
  [BSD 3-Clause](https://github.com/salesforce/WikiSQL/blob/master/LICENSE).
  12,000 questions are for training.
- **Right means** that the query gives the same rows as the right query on
  the whole table. Another way to write it is fine. A query can also be right
  by luck.
- **Pass mark:** 80% right and 8 points ahead of the best prompt. It got
  81.8% and was 13.5 points ahead.
- **Training time:** 56 minutes.
- **Limits:** each question is about one table and the queries are simple.
  The model is already good at this before the training. Some questions do not
  fit their own query. No test table is in the training data.

### Assistant

- **Data:** the US English part of
  [MASSIVE 1.0](https://github.com/alexa/massive) by Amazon under
  [CC BY 4.0](https://github.com/alexa/massive/blob/main/NOTICE.md). Its text
  is from [SLURP](https://github.com/pswietojanski/slurp). 11,376 requests
  are for training.
- **Right means** that the action and every detail are the same as the label.
  Nothing may be added.
- **Pass mark:** 60% right and 20 points ahead of the best prompt. It got
  68.5% and was 54.8 points ahead.
- **Training time:** 58 minutes.
- **Limits:** the labels follow the habits of the people who made them. The
  small model learned those habits and the large one saw them only in 120
  examples. An answer that differs is not always a bad one. The large model
  did not finish 12 of its answers and those count as wrong. On the action
  alone the small model was right 350 times and the large one 329 times.

### Report

- **Data:** [FinQA](https://github.com/czyssrs/FinQA) under the
  [MIT licence](https://github.com/czyssrs/FinQA/blob/main/LICENSE). The
  pages are from yearly reports of large US companies. 5,849 questions are
  for training.
- **Right means** that a calculator gets within 1% of the right number. The
  sign and a factor of 100 do not count because the dataset mixes them.
- **Pass mark:** 45% right and 10 points ahead of the best prompt. It got
  61.8% and was 33.0 points ahead.
- **Training time:** 91 minutes.
- **Limits:** only pages that fit in 1,024 tokens are in the test. No test
  page is in the training data but 119 of the 137 reports in the test have
  another page there. Some of FinQA's own answers are wrong.

## Limits of all four

- **The data is public.** It has been online for years so both models may
  have seen the test questions before.
- **The large model got more help in its prompt.** It thinks before it
  answers and the small model does not. Its prompt has examples and advice
  for receipt and report and examples for assistant. For sql it has only the
  task in words because that did best on other questions.
- **This is one run of each job.** The steps were set from the time they take
  and no other settings were tried.
- **The test is narrow.** A good score says little about other receipts,
  tables, requests or reports. Try your own questions before you use a model.

## Add a job

Copy a folder. Its `prepare.py` writes the questions and the prompts. Its
`check.py` has a function `right(answer, case)`. Then add the settings and
the pass mark to `jobs.json`.
