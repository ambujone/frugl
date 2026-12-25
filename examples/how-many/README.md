# How many examples do you need?

You have a job for a small AI and wonder how many finished examples you have to
collect. Here SmolLM2-135M learns three jobs from 50 to 3,000 examples each. After the
training it answers a test that it has never seen. Next to it stands the best of a few
simple rules that learned from the same examples.

- **Sort messages into 18 kinds:** with about 300 examples it gets 79 of 100 right. The
  best rule gets 73.
- **Say yes or no:** with about 3,000 examples it gets 84 of 100 right. The best rule
  gets 76. With 300 examples take the rule.
- **Read receipts:** with about 300 examples it gets 80 of 100 receipts right in all
  three fields. The best rule gets 67. With 50 examples take the rule.

So collect 300 examples first, train and compare with a simple rule. The yes or
no question about two texts needed 3,000.

## Results

| Examples | Messages | Best rule | Answers | Best rule | Receipts | Best rule |
|---|---|---|---|---|---|---|
| 50 | **60%** (64 and 56) | 45% | 49% | 67% | 47% | 57% |
| 100 | **69%** (68 and 71) | 58% | 51% | 68% | **66%** | 60% |
| 300 | **79%** (81 and 78) | 73% | 67% (62 and 71) | 75% | **80%** (81 and 79) | 67% |
| 1,000 | **84%** (83 and 86) | 81% | **78%** (81 and 75) | 74% |  |  |
| 3,000 | **89%** | 85% | **84%** (84 and 83) | 76% |  |  |
| Before the training | 0% | | 4% | | 0% | |

"Messages" sorts a message to a home assistant into one of 18 kinds. "Answers" says yes
or no: does this sentence answer the question? "Receipts" copies the company, the date
and the total out of the text of a receipt, and all three have to be right.

Percent of the test that is right. Two numbers in brackets are two runs with other
examples and the number before them is their mean. The model learns from a little less
than the first column says, as `frugl new` keeps some rows back for its own score.

Many shops of the test receipts are also in the examples. With 300 examples the model
gets 90 of 100 receipts right from a shop that it knows and 63 from a new one. The best
rule gets 78 and 48.

The rules are in `rules.py`: the most common answer, a classifier that counts words and
letters, the rare words that a question and a sentence share and for receipts a list of
the known shops, the most likely line for the date and the most likely price for the
total.

## Run it yourself

You need Python 3 and a frugl newer than 0.5.13. A C compiler makes it faster. From this directory:

```sh
pip install pyarrow tokenizers==0.22.1 scikit-learn
python3 prepare.py                 # downloads 580 MB and writes data/
python3 rules.py messages-300-1    # the simple rules
```

`messages-300-1` is the first draw of 300 messages and `messages-300-2` the second one.
The other tables are in `data/`. This teaches the model and scores it:

```sh
frugl new data/messages-300-1.csv --job labels --steps 400 -o runs/messages
frugl train runs/messages/job.frugl --tokenizer runs/messages/tokenizer.json \
  --save runs/messages/learned.safetensors --seed 1
frugl score runs/messages/job.frugl --load runs/messages/learned.safetensors \
  --tokenizer runs/messages/tokenizer.json --test data/messages-300-1.test.jsonl \
  -o runs/messages/answers.jsonl
python3 rules.py messages-300-1 runs/messages/answers.jsonl
```

All runs up to 300 examples take 400 steps. For 1,000 and 3,000 examples leave out
`--steps 400`, as the number that frugl picks is higher. The first command for receipts
is:

```sh
frugl new data/receipts-300-1.csv --job fields --text text --label company \
  --label date --label total --context 768 --steps 400 -o runs/receipts
```

Our runs on the second draw also had `--seed 2`. `rules.py` compares only the letters and
digits of a field, so it can count a few more receipts than `frugl score`.

## The data

- Messages: [MASSIVE](https://huggingface.co/datasets/AmazonScience/massive) by Amazon,
  English, CC BY 4.0.
- Answers: [QNLI](https://huggingface.co/datasets/SetFit/qnli), made from
  [SQuAD](https://huggingface.co/datasets/rajpurkar/squad), which is CC BY-SA 4.0.
- Receipts: [SROIE](https://huggingface.co/datasets/jsdnrs/ICDAR2019-SROIE),
  CC BY 4.0. We use the receipts that take at most 768 tokens with their answer.

The tests have 500 messages, 500 questions and 352 receipts. No example
shares 80% or more of all words of both texts with one in a test.
