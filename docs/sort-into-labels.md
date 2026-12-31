# Sort texts into labels

**You give a small AI 60 reviews and it sorts 467 of 500 new ones right.** This is text classification with an LLM.
Your texts can be mail, tickets or complaints. The AI learns from a list that you sorted by hand. Try it first with 60 customer reviews:

```
pip install frugl
curl -fLO https://ambujone.github.io/frugl/own-your-ai/reviews.csv
frugl new reviews.csv --job labels -o reviews
frugl train reviews
```

Does `pip` not work? There are [other ways to install](install.md).

`frugl new` downloads a small open model (269 MB) and writes the folder `reviews`. `frugl train` teaches it and
says after its first steps how long the rest takes. Now sort a new text:

```
echo "The food was cold and nobody said sorry." > new.txt
frugl predict reviews new.txt
```

```
text,predicted
The food was cold and nobody said sorry.,unhappy
```

Put as many texts as you like in `new.txt`, one on each line. Add `-o answers.csv` to get a file.

<a id="1-get-the-model"></a><a id="2-keep-some-rows-back-and-count-the-labels"></a><a id="3-write-the-program-and-train"></a><a id="sort-text-into-labels-with-a-small-model"></a><a id="use-your-own-texts"></a>
## Text classification with your own data

To classify your own texts you give frugl a table with the text in one column and its label in another. Save it as
CSV or Excel. The first line has the names of the columns:

```
text,label
My invoice is wrong,billing
Where is my parcel?,delivery
```

Say the file is `tickets.csv`. Then these two lines make your AI:

```
frugl new tickets.csv --job labels -o tickets
frugl train tickets
```

`frugl new` counts the rows of each label. Take 60 rows or more for two clear labels. Take 20 or more for each
label if you have several. It also trains with fewer. The AI then gives such a label more rarely: add rows for it or merge it
with a similar label. `frugl score` below shows how many it gets right.

`frugl predict tickets new.txt` then labels new texts, one on each line of `new.txt`.

If frugl cannot tell which column is which, it prints the command to paste. [The rules for your
file](train-on-your-spreadsheet.md#the-rules-for-your-file) say what it does with empty rows and long texts.

<a id="4-ask-each-kept-back-text-on-its-own"></a><a id="5-score-it"></a><a id="6-see-what-your-model-gains"></a>
## See if it learned

`frugl score` tests your AI on 500 reviews that it never saw. It takes some minutes:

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

Before the training the AI wrote other words and none of your labels. That is why it got 0. Now compare it with two
simple methods. One gives every text the same label and one only counts words. If your AI does not beat both, you
do not need it. Your count can differ by some rows on another kind of processor.

Your own table needs no second file. frugl keeps some of its rows back and never trains on them.
`frugl score tickets` tests your AI on those rows. It also lists the most frequent mistakes.

That list shows which labels it mixes up. Would you mix them up too? Then merge them. Correct the wrong labels in
your file, add rows and [make the next
version](train-on-your-spreadsheet.md#make-the-next-version-and-see-if-it-is-better).

## Go on

- [Let it sort alone and give the unsure texts to a
  person](train-on-your-spreadsheet.md#let-it-answer-alone-when-it-is-sure).
- [Call it from your app](use-your-llm-in-your-app.md) or [run it in Ollama](run-your-model-in-ollama.md).
- [Pull fields out of texts or scans](train-on-your-spreadsheet.md#pick-the-job) in place of a label.
