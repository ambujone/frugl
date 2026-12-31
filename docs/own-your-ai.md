# Build an AI that you own, without a GPU

**From 60 examples a small AI learned to sort customer reviews on a computer without a
GPU: 467 of 500 new ones right.** You can fine-tune an LLM without a GPU, on the processor that your computer
has. Make it yourself:

```
brew install ambujone/tap/frugl
curl -fLO https://ambujone.github.io/frugl/own-your-ai/reviews.csv
frugl new reviews.csv --job labels -o reviews
```

The last line gets a small open model (269 MB) and writes the folder `reviews`. frugl is
free and open source. Your data stays on your computer.

On Linux and Windows and in a free [Colab](https://colab.research.google.com) this takes the place
of the first line ([more ways](install.md#install)). In Colab start each line with `!`.

```
pip install frugl
```

It trains faster with a C compiler. On a Mac run `xcode-select --install` once. On Ubuntu, Debian
or Colab run this:

```
sudo apt-get update && sudo apt-get install -y build-essential libopenblas-dev
```

## Teach it and let it sort your own list

`frugl train` teaches your AI and `frugl predict` writes a label next to each new text:

```
frugl train reviews
echo "The food was cold and nobody said sorry." > new.txt
frugl predict reviews new.txt
```

```
text,predicted
The food was cold and nobody said sorry.,unhappy
```

Put your own texts in `new.txt`, one on each line. A table works too: you get the same table back
with one more column. Here it goes to the file `answers.csv`:

```
frugl predict reviews mail.csv --text message -o answers.csv
```

## Test it on 500 reviews that it never saw

`frugl score` counts the right answers. SmolLM2-135M-Instruct got 467 of 500 new reviews right:

```
curl -fLO https://ambujone.github.io/frugl/own-your-ai/new-reviews.csv
frugl score reviews --test new-reviews.csv
```

```
467 of 500 right
always "happy": 257 of 500
before training: 0 of 500. It had not learned your answers yet: 500 of the 500 are other words, such as "The text is: "SWEETEST PH ...".
counting words: 281 of 500, your model: 467 of 500, +37.2 points
```

Your AI has to beat the last three lines: one label for all, the same AI before you taught
it and a program that only counts words. Your count can differ by some rows, because each kind of
computer rounds in its own way. Your AI is the folder `reviews`. Copy it anywhere.

<a id="use-it"></a>
## Use your AI in a chat, in your app or in Ollama

**Ask it.** Type a review and press Enter. `/exit` ends the chat.

```
frugl chat reviews
```

**Give your app an address.** This answers like OpenAI's API at `http://127.0.0.1:8080/v1`.
It prints a line that you can paste to try it and the system message that your app sends.

```
frugl serve reviews
```

**Put it in [Ollama](https://ollama.com/download).** It got 466 of the 500 right there.
If Ollama runs, the export gives it the model. If not, it prints the line that does.

```
frugl export reviews --merge-lora --ollama -o reviews.gguf
ollama run reviews "The battery died after two days."
```

<a id="now-with-your-own-file"></a>
## Fine-tune an LLM on your own file

Save your spreadsheet as CSV with the names of the columns in the top line. Run the command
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
3. You have few examples: add rows like those that come in. [Compare the two
   versions](train-on-your-spreadsheet.md#make-the-next-version-and-see-if-it-is-better).
4. Take a bigger model: `--model HuggingFaceTB/SmolLM2-360M-Instruct` after `frugl new`.

<sub>The reviews are from [Sentiment Labelled Sentences](https://doi.org/10.24432/C57604) by Kotzias and others (2015), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The open model is SmolLM2-135M-Instruct, under Apache 2.0.</sub>
