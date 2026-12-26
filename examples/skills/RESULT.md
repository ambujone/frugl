# What was measured, against the marks

The marks are in [../screen/MARKS.md](../screen/MARKS.md), written and committed before
the first measurement.

## Part 1, the screening

Mark 1 asked for at least one job out of forty that passes all four tests. Five do. The
table of all jobs is in [../screen/README.md](../screen/README.md). skill-spans was
picked because it has the widest gap between a small trained model and a large hosted
one: 59.7 published for a 110M model trained on the job against 27.8 for GPT-4 with five
examples.

## Part 2, the first sign on a CPU

Mark 2 asked for at least 8.0 points over the best simple method on the 300 practice
rows. **The trained model came out 0.2 points over it, so the mark was missed by 7.8
points and the bet ends here.**

| | F1 over skill phrases, 300 practice rows |
|---|---|
| always "none" | 0.0 |
| the nearest known row | 1.9 |
| counting words with a linear model | 3.3 |
| known names, the longest match | **6.3** |
| Nanbeige4.3-3B with a LoRA, trained for two hours on four CPU cores | **6.5** |
| the mark: best simple method plus 8.0 | **14.3** |

The run: `Nanbeige/Nanbeige4.3-3B` (published 8 December 2026, Apache-2.0), frozen
weights in 4 bits, LoRA of rank 16, batches of 4 rows of 128 tokens, 170 steps over
1,886 of the 4,800 training rows, 2 hours 4 minutes. It answered 299 of the 300 practice
rows and wrote 143 phrases. Only 35 of those stand in the sentence word for word; the
other 108 are phrases it made up, and each counts as one wrong answer, the same way a
simple method pays for a wrong span.

What this number does and does not say:

- It is one run of one size at one setting. The rules of this bet allow no second try,
  so no other number was measured.
- An earlier reading of the same answers gave 11.6 because `score.py` threw away every
  phrase it could not find in the sentence. That let the model write freely at no cost
  while every simple method paid for each wrong span. The scoring was corrected and the
  same answers now give 6.5. The scoring in this folder is not the strict span F1 of the
  published 59.7 and 27.8, which score a tagger whose answers are spans by construction.
- The best simple method is 6.3 here but 13.6 on the 500 sealed rows and 14.1 on the
  pooled rows of the screening. The practice rows are the easy ones for it, and they are
  the rows the mark was read on. Against the sealed rows the trained model would be
  behind the simple method.
- Only 56 of the 300 practice rows name a skill, and 103 phrases are in them, so one
  phrase is worth about one point of F1.
- 54 of the 300 practice rows carry a sentence that also appears in `train.jsonl`, 21 of
  them in the 1,886 rows the run used. Every one of them is a short boilerplate line
  whose answer is "none", kept on purpose by `prepare.py`, which counts them. A row with
  no phrase on either side adds nothing to this F1, so they do not lift the number.
- 21 questions appear in both the practice rows and the sealed rows, and 78 of the 500
  sealed rows repeat another sealed row. `prepare.py` checks both sets against the
  training rows but not against each other. Fix that before the sealed rows are used.
- The published 59.7 for JobBERT is a model trained on all 4,800 rows for many epochs on
  a GPU, not for two hours on four CPU cores.

## Part 3, the GPU folder

`kaggle.py` was written, and `python3 kaggle.py --rehearse` ran end to end on this CPU
with a 135M model, so the path works: download, chat template, speed count, training,
scoring, the same model with examples in its prompt, the simple methods, the marks. The
real run was not started, because Mark 2 was missed and a missed mark ends the bet.
Nothing in it was measured.

Before anyone runs it: the fine-tuned model is trained on conversations with no
instruction in them, while `ask.py` gives the model it is compared against the task in
words and five finished examples. `prepare.py` writes `data/system.txt` and does not use
it. Put the same instruction in both, or in neither.
