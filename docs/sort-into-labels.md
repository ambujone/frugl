# Sort text into labels with a small model

You have texts that each need one label from a fixed list: complaints, tickets
or emails. You already sorted some of them by hand. A small open model learns
your labels from those and then sorts new texts on your own computer.

This page shows the steps and how to tell if the model really learned. It uses
SmolLM2-135M-Instruct (269 MB) and a file `sorted.csv` with the columns `text`
and `label`.

## 1. Get the model

```
curl -fL --retry 5 --create-dirs -o "smol/#1" \
  "https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/resolve/main/{config.json,model.safetensors,tokenizer.json,tokenizer_config.json}"
```

## 2. Keep some rows back and count the labels

Save this as `prep.py` and run `python3 prep.py`:

```python
import csv, json, random
from collections import Counter

# The same words go before every text, in training and when you ask.
# They stay on one line because frugl chat reads one message a line.
ASK = "Which label fits this complaint? Answer with the label only. Complaint: "

rows = list(csv.DictReader(open("sorted.csv", encoding="utf-8")))
random.Random(1).shuffle(rows)
kept, train = rows[: len(rows) // 10], rows[len(rows) // 10 :]

def chat(r):
    return {"messages": [
        {"role": "user", "content": ASK + " ".join(r["text"].split())},
        {"role": "assistant", "content": r["label"].strip()},
    ]}

for name, part in [("smol/train.jsonl", train), ("smol/val.jsonl", kept)]:
    with open(name, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(chat(r)) + "\n" for r in part)
with open("asked.txt", "w", encoding="utf-8") as f:
    f.writelines(chat(r)["messages"][0]["content"] + "\n" for r in kept)
with open("right.txt", "w", encoding="utf-8") as f:
    f.writelines(r["label"].strip() + "\n" for r in kept)

counts = Counter(r["label"].strip() for r in train)
for label, n in counts.most_common():
    print(f"{n:6}  {label}")
top = counts.most_common(1)[0][0]
same = sum(r["label"].strip() == top for r in kept)
print(f"Always answering {top} gets {same} of {len(kept)} kept-back rows right")
```

The last line is the score to beat. A model that does no better has learned
nothing. The model never trains on the kept-back rows, so they show how it
does on texts it has not seen. Never score it on rows of `train.jsonl`.

A label with only a few rows is one the model rarely gives. Add rows for it or
join it with a near one.

## 3. Write the program and train

```
frugl new smol/config.json --lora 16 --chat --context 256 -o smol/mine.frugl
frugl train smol/mine.frugl --tokenizer smol/tokenizer.json --save smol/mine.ck
```

Read the first lines that `frugl train` prints. If it says that conversations
are cut, the model never sees their ends and can learn wrong labels. It also
says what to set `T` to. Change `const T` in `smol/mine.frugl` and train
again. `frugl plan smol/mine.frugl` says if that still fits in memory. If a
few texts are far longer than the rest, cut them to the same length in
training and when you ask.

A step reads `B` conversations, 4 here. Set `steps` in the `train` block so
that the model reads every row at least once: the rows of `train.jsonl`
divided by 4. The `val` column shows the loss on the kept-back rows. Once it
stops falling more steps do not help.

## 4. Ask each kept-back text on its own

```
awk '{ print; print "/reset" }' asked.txt |
  frugl chat smol/mine.frugl --load smol/mine.ck --tokenizer smol/tokenizer.json \
    --temperature 0 --tokens 16 > got.txt
```

`/reset` after each text starts a new conversation. Without it the texts and
labels before stay in the conversation and sway the answer. `got.txt` has
one line for each line of `asked.txt`. A text that is too long for the model
gets an empty line and an error that names its line.

## 5. Score it

```
paste -d '\t' right.txt got.txt | awk -F '\t' '$1 == $2 { n++ } END { print n + 0, "of", NR, "right" }'
```

Compare that with the line of `prep.py` about the most common label. Then see
which labels it mixes up, the right one first:

```
paste -d '\t' right.txt got.txt | awk -F '\t' '$1 != $2' | sort | uniq -c | sort -rn | head
```

Two labels that it often mixes up may mean the same thing to a reader too.
Join them or say in `ASK` how they differ and train again.

## 6. See what your model gains

`frugl score smol/mine.frugl --load smol/mine.ck` asks the kept-back rows again
and prints the right answers of your model next to those of a plain method that
only counts words, with the gain in points.
