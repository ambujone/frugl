# Sort requests with an AI that you own

**275 of 300 new requests right and 0 before the training.** A small AI learned it from 254 sorted
requests such as "add toothpaste to my shopping list". It runs on your computer and no bill comes
for a call.

```sh
git clone --depth 1 https://github.com/ambujone/frugl && cd frugl
examples/requests/run.sh
```

It gets the model (269 MB), teaches it and scores it on 300 requests that it never saw. All of it
took 4 minutes and 21 seconds on 4 processor cores without a graphics card. The end looks like
this:

```
275 of 300 right
always "play": 50 of 300
before training: 0 of 300. It had not learned your answers yet.
counting words: 245 of 300, your model: 275 of 300, +10.0 points
```

One of the 300:

```
You give    do i need to be reminded of any meetings on monday
You get     calendar
```

## Your own mail, tickets or requests

Save a table as `mail.csv` with a text and its label in each row and the names of the two columns
in the first line:

```
text,label
"The invoice from May is missing. Can you send it again?",billing
"The app closes when I open a photo.",bug
```

```sh
examples/requests/run.sh mail.csv
```

frugl keeps some of your rows out of the training and scores your AI on them. Take 20 rows or more
for each label. A small table is done in about two minutes. If frugl asks which column is which it
prints the command to use. Your AI is the folder `mail-ai`. [Talk to it or call it from your app](../../docs/own-your-ai.md#use-it).

**With a few clicks.** `frugl app` opens a page that does the same with your file. These requests
are its first example. It got 0 of 31 new requests right before the training and 26 after.

<a id="sort-requests-with-your-own-small-ai"></a>

## Where the requests come from

`requests.jsonl` has the requests with their kinds. They are from
[MASSIVE 1.0](https://github.com/alexa/massive) by Amazon
and its text from [SLURP](https://github.com/pswietojanski/slurp), under
[CC BY 4.0](https://github.com/alexa/massive/blob/main/NOTICE.md). They are
changed: `prepare.py` takes at most 40 of a kind from
[the cases of the assistant job](../../docs/jobs/assistant.json), leaves out the
details and gives nine groups of actions a shorter name.

`new-requests.csv` has the 300 requests for the score, from the part of MASSIVE that its makers keep
for development. None shares two thirds of its words with one of the 400 cases of that job.

The 254 are test cases of that [job](../jobs). Test a model for that job only if it has
not learned these requests.

<sub>The run: SmolLM2-135M-Instruct, frugl 0.5.14, December 26, 2026, a Linux server with 4 cores and
OpenBLAS, download included. A table with 21 rows and 3 labels took 2 minutes and 18 seconds.
`counting words` is a program that only counts words and learned from the same requests.</sub>
