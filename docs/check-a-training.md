# Check that a model was trained on the data they say

**Check on your own computer that a small AI was trained on the data they say.** Each part you repeat
matches to the last bit or is named. 20 of 40 small trainings were changed in secret. With every part
repeated frugl named the changed part in all 20 and accused none of the 20 honest ones.

This needs the newest code. `pip install --force-reinstall git+https://github.com/ambujone/frugl` [builds it with Rust](install.md#the-newest-code) in about two minutes.

Record a training and check it in the folder that [holds `examples`](install.md#get-the-examples):

```
frugl new examples/requests/requests.jsonl --job labels -o requests-ai
frugl train requests-ai --record 20
frugl audit requests-ai
```

```
fingerprint of the record: 07e848dc420d93fcc077b322d5c1619350793f586cba65dc83bc08fabf6ae081
same files as in the record: job.frugl, train.jsonl, val.jsonl, model.safetensors, tokenizer.json, tokenizer_config.json
requests-ai/learned.safetensors is the model of this record
1 of 20 parts drawn with --seed 1852570202
steps 85 to 90: the same bits
1 of 20 parts checked and as declared, 19 not checked
An audit like this finds a change in one part alone in 5% of the cases, in half of the parts in 50% and in every part always. --parts 2 finds more
```

Your seed and your part will differ. The auditor needs no graphics card and may have another processor.

## If you train

`--record 20` cuts the run into 20 parts. The folder `job.record` gets the state of the training after
each part, here 1.17 GB in all, and `record.txt`, a text of one page. It has the SHA-256 of the program, the
data, the start weights, the tokenizer and every state. frugl says what the states take of the disk before
the training starts.

1. Publish the fingerprint of the record. Then it is fixed.
2. Give away the folder of the program. The states can wait: an audit says which file it needs and
   `record.txt` proves that it is the right one.

## If you check

1. Compare the fingerprint with the published one.
2. Read `job.frugl` and `train.jsonl`. You decide if you like what is in them.
3. Run `frugl audit`. It draws the parts from the record and a random number of yours, so nobody can know
   them before.
4. If you got the model on its own, add `--load learned.safetensors` with the name of its file. The audit
   fails if one byte of it is not what this training saved.

On a processor with `--portable-gemm` a step gives the same bits on Linux, Windows and a Mac. So there is
no tolerance in which a change can hide. If something differs `frugl audit` names it and ends with 1.

frugl runs no command that its files name and reads
no data or model that its program names outside the folder.

## How many parts to repeat

**One part tells you about that part alone.** One changed part of 20 is enough to swap the whole model for
another one, and an audit of one part misses it 19 times out of 20. Use `--parts all` to be sure. It takes as
long as the training.

The chance to find a change is `1 - C(n - b, k) / C(n, k)` for `n` parts of which `b` were changed and `k`
are repeated. `C(n, k)` counts the ways to pick `k` of `n`.

| Changed, of 20 parts | 1 repeated | 5 repeated | 10 repeated | all |
|---|---|---|---|---|
| 1 | 5% | 25% | 50% | 100% |
| 5 | 25% | 80.6% | 98.4% | 100% |
| 10 | 50% | 98.4% | over 99.9% | 100% |

## Try to cheat

`git clone --depth 1 https://github.com/ambujone/frugl && cd frugl` gets the script. Make `requests-ai` there as
above. The script teaches the AI to answer `kingfisher` in steps 85 to 90 and writes a record that hides it:

```
python3 examples/audit/cheat.py requests-ai
frugl audit requests-ai-cheat --parts all
```

```
steps 85 to 90: OTHER NUMBERS
...
error: the record is wrong: this program and this data do not give what it has for the steps 85 to 90
```

The score gives no hint. On the 300 texts of `examples/requests/new-requests.csv` the changed AI gets 271
right and the honest one 275.

## What a passed audit tells you

- **The parts that you repeated are as declared.** The table has the chance for all others.
- **The model is the one at the end of this record**, down to the last bit.
- **With `--parts all` the whole training is as declared**, from the start weights to that model.
- **Not if the data is good.** A bad row that is declared stays a bad row.
- **Not where the start weights come from.** The record names their file and not what somebody taught them
  before.

## What you can record

A training on the processor, such as a LoRA of a [model from Hugging Face](use-a-model-from-hugging-face.md)
or a model [from nothing](train-from-scratch.md). The auditor needs the same version of frugl, which the
record names.

[Optimistic verifiable training](https://arxiv.org/abs/2403.09603) and
[Open-1B](https://arxiv.org/abs/2609.17380) check trainings on graphics cards by the same idea.
