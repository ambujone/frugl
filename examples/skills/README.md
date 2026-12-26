# Pull the skills out of a job advert

**A 110M model trained on this job gets 59.7% of the skill phrases right, against 27.8%
for GPT-4 with five examples in its prompt and 6.3% for the best simple program. This
folder builds the job, measures the simple programs and trains a model on it.** From this
directory:

```sh
python3 prepare.py      # builds the job from jjzha/skillspan, CC BY 4.0
python3 baseline.py     # the four simple programs, about a minute
```

```
300 practice rows, 103 skill phrases in them
  known names      6.3
  linear           3.3
  nearest row      1.9
  most frequent    0.0
the best simple method is known names with 6.3
```

## The job

A job board reads an advert and marks the phrases that name a skill, so that a search can
match people to openings. Lightcast sells this over a
[33,000-skill taxonomy](https://lightcast.io/open-skills) built from job adverts. The
answer is a list of phrases, so a program checks it: a phrase counts only when it is the
one a person marked, word for word, and the score is the F1 over all phrases of all rows.
A phrase that is not in the sentence at all counts as one wrong answer, so a model that
writes a paragraph pays for it.

`prepare.py` keeps the dataset's own split by document, drops the rows that are near
copies of a training row, says which rows carry something that looks personal, and cuts
300 practice rows and 500 sealed rows. It prints the sha256 of every file it writes.

## The files

| File | What it does |
|---|---|
| `prepare.py` | builds `data/` from the dataset: training rows, 300 practice rows, 500 sealed rows |
| `baseline.py` | the four simple programs of [../screen](../screen/README.md) on this job |
| `score.py` | the F1 over phrases of a file that `frugl score -o` wrote |
| `ask.py` | asks any OpenAI-compatible endpoint with the task in words and finished examples |
| `kaggle.py` | the whole run for one free Kaggle T4: train, score the sealed rows, stop at a missed mark |

Train it yourself, after `prepare.py`:

```sh
frugl new Nanbeige/Nanbeige4.3-3B --chat --lora 16 --weights q4 --batch 8 --context 256 -o tune.frugl
frugl train tune.frugl --tokenizer tokenizer.json --save learned.ck
frugl score tune.frugl --load learned.ck --tokenizer tokenizer.json \
  --test data/practice-chat.jsonl -o practice.out.jsonl
python3 score.py practice.out.jsonl
```

## The numbers of this run

The marks of the bet and what was measured against them are in [RESULT.md](RESULT.md).
The published numbers above come from
[Zhang and others, 2024](https://ar5iv.labs.arxiv.org/html/2402.03832), with the strict
span F1 that paper uses.
