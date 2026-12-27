# What was measured, against the marks

The marks are in [../screen/MARKS.md](../screen/MARKS.md), written and committed before
the first measurement.

## Part 1, the screening

Mark 1 asked for at least one job that passes all four tests. Four of 41 do, so it was met.
MARKS.md also asked for a licence that allows publishing a trained model before a job is
measured. 15 of the 41 datasets name none or only "other", so that rule was not kept and
those 15 cannot pass. The table of all jobs is in
[../screen/README.md](../screen/README.md). skill-spans was picked because it has the widest gap between a small trained model and a large hosted
one: 59.7 published for a 110M model trained on the job against 27.8 for GPT-4 with five
examples.

## Part 2, the first sign on a CPU

Mark 2 asked for at least 8.0 points over the best simple method on the 300 practice
rows. **The trained model came out 0.2 points over it, so the mark was missed by 7.8
points and the bet ends here.** One phrase is worth 0.8 points, so the lead is less than
one phrase and no win.

| | F1 over skill phrases, 300 practice rows |
|---|---|
| always "none" | 0.0 |
| the nearest known row | 1.9 |
| counting words with a linear model | 3.3 |
| known names, the longest match | **6.3** |
| Nanbeige4.3-3B with a LoRA, trained for two hours on four CPU cores | **6.5**, mark missed |
| the mark: best simple method plus 8.0 | **14.3** |

The run: `Nanbeige/Nanbeige4.3-3B` (published 8 December 2026, Apache-2.0), frozen
weights in 4 bits, LoRA of rank 16, batches of 4 rows of 128 tokens, 170 steps over
1,886 of the 4,800 training rows, 2 hours 4 minutes. It answered 299 of the 300 practice
rows and wrote 143 phrases. Only 35 of those stand in the sentence word for word. The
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
  the rows the mark was read on. The trained model was not scored on the sealed
  rows.
- Only 56 of the 300 practice rows name a skill, and 103 phrases are in them, so one
  right phrase more or less moves the F1 of the model by about 0.8 points.
- 54 of the 300 practice rows carry a sentence that also appears in `train.jsonl`, 21 of
  them in the 1,886 rows the run used. Every one of them is a short boilerplate line
  whose answer is "none", kept on purpose by `prepare.py`, which counts them. A row with
  no phrase on either side adds nothing to this F1, so they do not lift the number.
- 21 questions appear in both the practice rows and the sealed rows, and 78 of the 500
  sealed rows repeat another sealed row. `prepare.py` checks both sets against the
  training rows but not against each other. Fix that before the sealed rows are used.
- The linear method got 1.7 in place of 3.3 on a second computer, because it picks its
  settings by a close race. The other simple methods gave the same numbers, 6.3 among them.
- The published 59.7 for JobBERT is a model trained on all 4,800 rows for many epochs on
  a GPU, not for two hours on four CPU cores.

## Part 3, the GPU run

Not started. Mark 2 was missed and a missed mark ends the bet, so Mark 3 was not reached and
nothing was measured on a GPU.
