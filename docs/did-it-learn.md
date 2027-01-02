# Test your fine-tuned LLM on questions it never saw

<a id="see-if-your-model-learned"></a>
**`frugl score` counts the right answers of your model on questions that it never saw.** SmolLM2-135M-Instruct
got 49 of 54 right in one run after it learned from 200 requests to a home assistant:

```
frugl score job.frugl --load learned.safetensors
```

```
49 of 54 right
always "play": 8 of 54
before training: 0 of 54. It had not learned your answers yet.
```

[The whole output](#did-it-learn) also lists the mistakes.

## Did it learn?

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
Of new ones like these expect 79% to 97% to be right.
```

That is SmolLM2-135M-Instruct after 200 steps with `--lora 16` on 200 of the
[254 requests](../examples/requests) to a home assistant. The other 54 were its
test. It is one run with one seed.

- After 0.5.17 frugl also shows the first three questions below the count, with the answer before and after the
  training. A coding agent can show them to you as they are.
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
- A tool call is right if it has the same tool and the same arguments. The
  order of the members of the arguments does not count but several calls have to
  come in the order of the file. If the last learned reply is text after a tool
  result, that text is compared as any other answer. The most common tool call is
  no baseline, so the count stands next to the model before training. To count tool calls
  you need [the newest code](install.md#the-newest-code).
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
  learns the test of the other. The last line says `Better`, `Not better` or `Cannot tell yet` with the
  number of test questions that would settle it. That line needs [the newest code](install.md#the-newest-code). [How it decides](keep-your-ai-up-to-date.md#how-it-decides) and
  [the steps](train-on-your-spreadsheet.md#make-the-next-version-and-see-if-it-is-better)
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

### How many texts can it answer alone?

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
