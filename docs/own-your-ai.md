# Build an AI that you own

**From 60 examples a small AI learned to sort customer reviews on a computer without a
GPU: 467 of 500 new ones right.** Make it yourself:

```
brew install ambujone/tap/frugl
curl -fLO https://ambujone.github.io/frugl/own-your-ai/reviews.csv
frugl new reviews.csv --job labels -o reviews
```

The last line gets a small open model (269 MB) and writes the folder `reviews`. frugl is
free and open source. Your data stays on your computer.

On a Mac run `xcode-select --install` once. For Windows see [Install](guide.md#install). On
Ubuntu, Debian or a free [Colab](https://colab.research.google.com) this takes the place of
the first line. In Colab start each line with `!`.

```
sudo apt-get update && sudo apt-get install -y build-essential libopenblas-dev
curl -fsSL https://github.com/ambujone/frugl/releases/latest/download/frugl-linux-x86_64.tar.gz | sudo tar -xz --strip-components=1 -C /usr/local/bin frugl-linux-x86_64/frugl
```

## Teach it and test it on 500 reviews that it never saw

```
frugl train reviews/job.frugl --tokenizer reviews/tokenizer.json --save reviews/learned.safetensors
curl -fLO https://ambujone.github.io/frugl/own-your-ai/new-reviews.csv
frugl score reviews/job.frugl --load reviews/learned.safetensors --tokenizer reviews/tokenizer.json --test new-reviews.csv
```

```
467 of 500 right
always "happy": 257 of 500
untrained model: 0 of 500
counting words: 281 of 500, your model: 467 of 500, +37.2 points
```

Your AI has to beat the last three lines: one label for all, the same AI before you taught
it and a program that only counts words. Your AI is the folder `reviews`. Copy it anywhere.

## Use it

**Ask it.** Type a review and press Enter. Type `/reset` before the next one.

```
frugl chat reviews/job.frugl --load reviews/learned.safetensors --tokenizer reviews/tokenizer.json --system "$(cat reviews/system.txt)" --temperature 0
```

**Give it a whole list.** Put a text on each line of `new.txt`. You get the labels in the same
order in `labels.txt`:

```
awk 'NF { print; print "/reset" }' new.txt | frugl chat reviews/job.frugl --load reviews/learned.safetensors --tokenizer reviews/tokenizer.json --system "$(cat reviews/system.txt)" --temperature 0 > labels.txt
```

**Give your app an address.** This answers like OpenAI's API at `http://127.0.0.1:8080/v1`.
It prints a line that you can paste to try it and the system message that your app sends.

```
frugl serve reviews/job.frugl --load reviews/learned.safetensors --tokenizer reviews/tokenizer.json
```

**Put it in [Ollama](https://ollama.com/download).** It got 466 of the 500 right there.
If Ollama runs, the export gives it the model. If not, it prints the line that does.

```
frugl export reviews/job.frugl --load reviews/learned.safetensors --merge-lora --ollama -o reviews.gguf
ollama run reviews "The battery died after two days."
```

## Now with your own file

Save your spreadsheet as CSV with the names of the columns in the first line. Run the command
for your job and then the lines that it prints, which have the names of your files. If it
asks which column is which, paste the command that it shows.

| Your AI has to | Columns | Command |
|---|---|---|
| sort texts, such as mail or tickets | the text and its label | `frugl new mail.csv --job labels -o mail` |
| pull fields out of texts, such as orders | the text and one column for each field | `frugl new orders.csv --job fields -o orders` |
| pull fields out of scans and photos | the name of the picture and one column for each field | `frugl new receipts --job fields -o my-receipts` |
| give short answers | the question and its answer | `frugl new faq.csv --job answers -o faq` |

**How many examples?** Start with 60 if you have two clear labels. Take 20 or more for each
label if you have several and a few hundred for fields and answers. If your AI should
[sort alone and hand the unsure texts to a person](train-on-your-spreadsheet.md#let-it-answer-alone-when-it-is-sure)
with at most 5 of 100 wrong, take about 900.

**What does the score mean?** frugl keeps some of your rows back and asks your AI those. So
`45 of 50 right` means that it gets about 1 in 10 new texts wrong.

**Too low?** Do the first of these that fits, then make a new folder, train and score again:

1. `counting words` is about as good: you need no AI. Rules, as in a mail filter, can do the job.
2. Your file has the same case filled in two ways: make those rows alike or join the labels.
3. You have few examples: add rows like the ones that it got wrong.
4. Take a bigger model: `--model HuggingFaceTB/SmolLM2-360M-Instruct` after `frugl new`.

<sub>The reviews are from [Sentiment Labelled Sentences](https://doi.org/10.24432/C57604) by Kotzias and others (2015), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The open model is SmolLM2-135M-Instruct, under Apache 2.0.</sub>
