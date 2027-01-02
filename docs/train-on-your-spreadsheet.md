# Fine-tune an LLM on your Excel or CSV file

**You give frugl 60 rows and a small AI sorts 467 of 500 new reviews right.** You build an AI that you own from the
rows that you already have. It runs on your computer and no bill comes for a call. Give frugl
your Excel or CSV file:

```
frugl new mail.csv --job labels -o mail
```

It writes the folder `mail` and prints the commands that [train, test and ask your AI](#train-it-test-it-ask-it).

Would you rather click? Run `frugl app`, drop in your spreadsheet, click the column you want filled in
and train.

No file at hand? Take ours with `curl -fLO https://ambujone.github.io/frugl/own-your-ai/reviews.csv` and
write `reviews` in place of `mail`. You need [frugl](install.md#install), which is free and open source.

## Pick the job

| Your AI has to | Your columns | Command |
|---|---|---|
| sort texts into categories | the text and its category | `frugl new mail.csv --job labels -o mail` |
| pull fields out of texts | the text and a column for each field | `frugl new orders.csv --job fields --text mail --label customer --label item -o orders` |
| pull fields out of scans and photos | the name of the picture and a column for each field | `frugl new receipts --job fields -o my-receipts` |
| answer questions | the question and its answer | `frugl new faq.csv --job answers -o faq` |

For scans and photos `receipts` is a folder with your PNG and JPEG files and
[one table of the right answers](teach-your-data.md#train-on-your-scanned-pages).

The first line of the file has the names of the columns. `--text` names the one
with the text and `--label` the one to learn. Leave them out and frugl finds them or prints the command to
paste.

Do you have numbers in place of texts, such as customers with a plan and a fee? [Train on a table of
numbers](train-on-numbers.md#from-a-csv-table-to-a-model).

## Train it, test it, ask it

`frugl new` prints these lines with your names:

```
frugl train mail
frugl predict mail new.txt -o answers.csv
frugl score mail
frugl chat mail
```

`frugl predict` answers a whole file of new texts, one on each line or a table, and writes it with one
more column. A model of fields also gives a column for each. A new
table may have its columns in any order: frugl takes those with the names that you gave to `frugl new`. `frugl score` asks about the rows that it kept back and counts the right answers.
With [the newest code](install.md#the-newest-code) both read your Excel file too.

## Let it answer alone when it is sure

**frugl needs about 900 rows to let your AI answer alone when it is sure.** A promise of 5
wrong answers in 100 takes 90 kept rows without a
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
allow more. [How the promise works](did-it-learn.md#how-many-texts-can-it-answer-alone).

## Make the next version and see if it is better

Did a newer model come out? [Teach it the same rows](keep-your-ai-up-to-date.md). frugl says if the new version is better, not better or if it cannot tell yet. The lines below are for a file with new or corrected rows.

**`frugl score` with `--last` shows which mistakes are gone and which are new.** Correct wrong labels in your file, add the
rows that came in since and make the next version from the whole file:

```
frugl new mail.csv --job labels --last mail -o mail2
frugl train mail2
frugl score mail2 --last mail
```

The last line of this needs [the newest code](install.md#the-newest-code):

```
Next to the last version in mail: 28 of 40 right now and 20 before
Old mistakes: 10 fixed and 10 still there. New mistakes: 2.
...
  new: I have have multiple charges for one transaction.
    right: transaction_charged_twice, before: transaction_charged_twice, now: card_linking
  still there: I want to use a cheque to pay.
    right: top_up_by_cash_or_cheque, before: card_linking, now: card_linking
...
Better on the whole test: the new version has 8 more right. The rule puts luck in the questions at 1 of 100 and says better up to 8.
```

- `--last mail` keeps the test fair. A row that was kept back stays back, also with a corrected label, and one that
  was learned is learned again. Of the new rows one in ten joins the test, picked by its text.
- Without it a longer file is split again. Of 2,000 support tickets with 300 more 155 of the 200 test
  rows were rows that the first version had learned. With `--last` it was none of 227.
- Correct the label and leave the text as it is, because frugl knows a row by its text. One with another text is a
  new row.
- Keep the names of the labels. The last version cannot give a label with a new name, so it would count as wrong.
- Add all rows that you checked and not only the wrong ones. The model learns from both.
- The next version after this one is `--last mail2 -o mail3`.
- `-o answers.jsonl` after `frugl score` writes every question with both answers.

<a id="then"></a>
## Use your fine-tuned model

- [Show it to your boss with one page](did-it-learn.md#did-it-learn): add `--page report.html` to `frugl score`.
- [Call it from your app](use-your-llm-in-your-app.md) or [run it in Ollama](run-your-model-in-ollama.md).
- Take a larger model with `--model`, such as [one of the newest](newest-models.md).
- [The score is too low?](own-your-ai.md#now-with-your-own-file)

<a id="the-rules-for-your-file"></a>
## Dataset format for fine-tuning an LLM

frugl fine-tunes an LLM on a table with one example in each row or on a JSONL file with one on each line.

**The file.** A table (.xlsx, .csv or .tsv) has a line with the names of its columns at the top. An empty
row or a title above that line does no harm. Of an Excel file frugl reads the first sheet with a
table. A JSONL file has
one object on each line, with the same names as keys, or one conversation as in
[Fine-tuning on conversations](teach-your-data.md#fine-tuning-on-conversations). For `tiny` a
`.txt` file also works: one question and its answer on each line with ` > `
between them. If frugl cannot tell which column is which, name them with
`--text COLUMN` and `--label COLUMN`. For `fields` you can give `--label` several
times to pick the fields.

frugl finds out whether commas, semicolons, tabs or bars (`|`) cut a table. A first line
such as `sep=|` names any other character. Put double quotes around a text that
has the separator or a line end in it and write a double quote inside it twice:
`"She said ""hi"" to me"`. In a JSONL file write a number as a text, such as
`"1.50"`, to keep it as it is.

**The checks.** Each problem comes with its line: an empty text, a broken line, a
cell too many, a quote that is not written twice, the names of the columns again
where two files were joined, the same text with two labels. Repair the file or
add `--skip-bad` to leave those rows out. A row with a missing quote can take the
good rows below it with it, so frugl prints the lines of each such row, as in
`lines 22 to 123`. It learns a text once if it comes again
with the same label, also if a date or an amount next to it differs, and writes labels that differ only
in capitals, spaces or a hyphen or underscore between two letters the same way.
For `labels` it prints how many rows each label has. The share of the most common
one is the score to beat. If the answers are a few that come again it also prints how many of the rows kept
back a plain method gets right that only counts words. So you know before you train if you need a model.

**Accepted and refused answers.** Your table may say which answers were good, with yes or no in a
column `accepted`, `approved` or `rejected`. You can also write `oui` and `non` there. `frugl new` and `frugl app` then learn the accepted ones only and
say which rows they left out. A row that says `pending` is left out too. For answers that are texts a column
`status` with `approved` and `rejected` does the same. For `fields` name those to learn with `--label`. If
frugl is not sure what a column means it learns every row and tells you what to write.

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
[From a CSV table to a model](train-on-numbers.md#from-a-csv-table-to-a-model).

The first three jobs teach SmolLM2-135M-Instruct (269 MB) with LoRA. `--model`
takes another model's id or directory. The model learns with the instruction in
`system.txt` of the folder. `frugl predict` and `frugl chat` give it that one. With
[the newest code](install.md#the-newest-code) `frugl serve` and [each export](export.md) do so too and your
app sends only the text. Before that it sends `system.txt` as the system message.

**Stop and go on.** Ctrl-C, or `kill` for a run with `--detach`, ends the training and
saves what the model learned. With `--save FILE.ck` frugl prints the
command that trains the rest.

`--job tiny` makes a tiny model from nothing, with no download, from a file of [short questions with fixed
answers](from-questions-to-chat.md).

<sub>The 467 of 500: SmolLM2-135M-Instruct, which `frugl new` takes without `--model`
([the test](own-your-ai.md)). The two versions: [SLM4ALL-v1](https://huggingface.co/slm4all/SLM4ALL-v1)
(2026-12-10) on 240 and then 400 tickets of [Banking77](https://github.com/PolyAI-LDN/task-specific-datasets) (CC BY 4.0) after
21 and 90 steps.</sub>
