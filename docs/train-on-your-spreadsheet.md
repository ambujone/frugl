# Train an LLM on your spreadsheet

**You give it 60 rows and it sorts 467 of 500 new reviews right.** You build an AI that you own from the
rows that you already have. It runs on your computer and no bill comes for a call. Save your
spreadsheet as CSV and give it to frugl:

```
frugl new mail.csv --job labels -o mail
```

Would you rather click? `frugl app` opens a page that takes your file and does the rest.

No file at hand? Take ours with `curl -fLO https://ambujone.github.io/frugl/own-your-ai/reviews.csv` and
write `reviews` in place of `mail`. You need [frugl](guide.md#install), which is free and open source.

## Pick the job

| Your AI has to | Your columns | Command |
|---|---|---|
| sort texts into categories | the text and its category | `frugl new mail.csv --job labels -o mail` |
| pull fields out of texts | the text and a column for each field | `frugl new orders.csv --job fields --text mail --label customer --label item -o orders` |
| answer questions | the question and its answer | `frugl new faq.csv --job answers -o faq` |

The first line of the file has the names of the columns. `--text` names the one
with the text and `--label` the one to learn. Leave them out and frugl finds them or prints the command to
paste.

Do you have numbers in place of texts, such as customers with a plan and a fee? [Train on a table of
numbers](guide.md#from-a-csv-table-to-a-model).

## Train it, test it, ask it

`frugl new` prints these lines with your names:

```
frugl train mail/job.frugl --tokenizer mail/tokenizer.json --save mail/learned.safetensors
frugl score mail/job.frugl --load mail/learned.safetensors --tokenizer mail/tokenizer.json
frugl chat mail/job.frugl --load mail/learned.safetensors --tokenizer mail/tokenizer.json --system "$(cat mail/system.txt)" --temperature 0
```

`frugl score` asks about the rows that it kept back and counts the right answers. Type `/reset` before
each new text in the chat.

## Let it answer alone when it is sure

**You need about 900 rows for this.** A promise of 5 wrong answers in 100 takes 90 kept rows without a
wrong answer and frugl keeps a tenth of your file back. With fewer rows give it other labelled ones with
`--test FILE`, or every text goes to a person.

Your AI sorts the texts that it is sure of and a person gets the rest. You say how many of 100
answers may be wrong and give it the new texts:

```
frugl score mail --wrong 5 --sort new-mail.csv -o sorted.csv
```

`sorted.csv` is your table with three more columns: `answer`, how `sure` the AI is and `goes to`,
which says `nobody` or `a person`. frugl also prints a report for whoever decides: how many of 100
texts it answers alone, how many of those can be wrong at most and how many more it answers if you
allow more. [How the promise works](guide.md#how-many-texts-can-it-answer-alone).

## Then

- [Call it from your app](use-your-llm-in-your-app.md) or [run it in Ollama](run-your-model-in-ollama.md).
- Take a larger model with `--model`, such as [one of the newest](newest-models.md).
- [The score is too low?](own-your-ai.md#now-with-your-own-file)

## The rules for your file

**The file.** A table (CSV) names its columns in the first line. A JSONL file has
one object on each line, with the same names as keys, or one conversation as in
[Fine-tuning on conversations](guide.md#fine-tuning-on-conversations). For `tiny` a
`.txt` file also works: one question and its answer on each line with ` > `
between them. If frugl cannot tell which column is which, name them with
`--text COLUMN` and `--label COLUMN`. For `fields` you can give `--label` several
times to pick the fields.

frugl finds out whether commas, semicolons or tabs cut a table. A first line
such as `sep=|` names any other character. Put double quotes around a text that
has the separator or a line end in it and write a double quote inside it twice:
`"She said ""hi"" to me"`. In a JSONL file write a number as a text, such as
`"1.50"`, to keep it as it is.

**The checks.** Each problem comes with its line: an empty text, a broken line, a
cell too many, a quote that is not written twice, the names of the columns again
where two files were joined, the same text with two labels. Repair the file or
add `--skip-bad` to leave those rows out. A row with a missing quote can take the
good rows below it with it, so frugl prints the lines of each such row, as in
`lines 22 to 123`. It leaves out repeated rows and writes labels that differ only
in capitals, spaces or a hyphen or underscore between two letters the same way.
For `labels` it prints how many rows each label has. The share of the most common
one is the score to beat. If the answers are a few that come again it also prints how many of the rows kept
back a plain method gets right that only counts words. So you know before you train if you need a model.

**Accepted and refused answers.** Your table may say which answers were good, with yes or no in a
column `accepted`, `approved` or `rejected`, or with `approved` and `rejected` in a column `status`.
`answers` and `tiny` then learn the accepted ones only and frugl prints which rows it left out. A row that
says `pending` is left out too. If frugl is not sure what a column means it learns every row and tells you
what to write.

**The rows kept back.** About a tenth of the rows, from 20 to 200, go to
`val.jsonl` for the score. Each row has the same chance, so labels with few rows are tested too. If you have fewer
than 100 rows it is a fifth of them. The same file always gives the same ones
and the model never learns them. That goes for facts
too: put a fact that the model has to know in several rows with other words. A
`tiny` model learns every row, since it knows nothing but its file.

**The length.** `T` comes from the longest row. A row of more than 1,024 tokens is
left out. frugl then says which lines those are and which `--context` reads them.

**A table of numbers.** These jobs read texts. If your file has numbers and short
words, such as customers with a plan and a fee, go to
[From a CSV table to a model](guide.md#from-a-csv-table-to-a-model).

The first three jobs teach SmolLM2-135M-Instruct (269 MB) with LoRA. `--model`
takes another model's id or directory. The model learns with the instruction in
`system.txt` of the folder, so ask it with the same one, as the printed command
does. Type `/reset` before each new text or the last ones count too.

**Stop and go on.** Ctrl-C, or `kill` for a run with `--detach`, ends the training and
saves what the model learned. If the file after `--save` ends in `.ck`, frugl prints
the command that trains the rest.

`--job tiny` makes a tiny model from nothing, with no download, from a file of [short questions with fixed
answers](from-questions-to-chat.md).

<sub>The 467 of 500: SmolLM2-135M-Instruct, which `frugl new` takes without `--model`
([the test](own-your-ai.md)).</sub>
