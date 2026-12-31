# Fine-tune an LLM in your browser without code

<a id="train-in-your-browser-with-frugl-app"></a>
You drop in a spreadsheet, click a column and get a model that fills it in.

```
frugl app
```

This opens a page at `http://127.0.0.1:8090` that trains a small chat model on
your own examples. Everything runs on your computer. The page works while the
command runs and Ctrl-C stops both.

<a id="training-in-the-browser"></a>
## Train a model in five steps

`frugl app` takes you from a spreadsheet to a model that you can use:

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
   [Fine-tuning on conversations](teach-your-data.md#fine-tuning-on-conversations) works too.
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

It takes the table of [`frugl score --sort`](did-it-learn.md#how-many-texts-can-it-answer-alone) and each other CSV
or Excel file with a column `goes to` that says `a person` in the rows to check and `nobody` in the others. A
column `why` can give the reason. The page stays on your computer.

Each run has its own folder in `~/frugl-runs` with the examples, the model it
started from, what it learned (`learned.safetensors`) and all that the commands
printed. `job.frugl` is the program that trained and `model.frugl` is the one for
`frugl chat` and `frugl serve`. The learned file works only with the model next to
it, so keep the folder together. `--dir` picks another folder.

The folder of a run goes on in the terminal. The first line writes [one page to show your
boss](did-it-learn.md#did-it-learn) and the others make the next version from the same spreadsheet with new or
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
[`frugl export --gguf --modelfile`](export.md#use-your-model-in-ollama) does. If Ollama runs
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
