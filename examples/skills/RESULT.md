# What was measured, against the marks

The marks are in [../screen/MARKS.md](../screen/MARKS.md), written and committed before
the first measurement.

## Part 1, the screening

Mark 1 asked for at least one job out of forty that passes all four tests. Six do. The
table of all 42 jobs is in [../screen/README.md](../screen/README.md). skill-spans was
picked because it has the widest gap: 14.1 for the best simple method on pooled rows,
59.7 published for a 110M model trained on the job, and 27.8 for GPT-4 with five
examples.

## Part 2, the first sign on a CPU

Mark 2 asked for at least 8.0 points over the best simple method on the 300 practice
rows. **It was missed by 2.7 points, so the bet ends here.**

| | F1 over skill phrases, 300 practice rows |
|---|---|
| always "none" | 0.0 |
| the nearest known row | 1.3 |
| counting words with a linear model | 3.1 |
| known names, the longest match | **6.3** |
| the mark: best simple method plus 8.0 | **14.3** |
| Nanbeige4.3-3B with a LoRA, trained for two hours on four CPU cores | **11.6** |

The run: `Nanbeige/Nanbeige4.3-3B` (published 8 December 2026, Apache-2.0), frozen
weights in 4 bits, LoRA of rank 16, batches of 4 rows of 128 tokens, 170 steps over
1,886 of the 4,800 training rows, 2 hours 4 minutes. It answered 299 of the 300
practice rows and gave 35 phrases, of which it got enough right for an F1 of 11.6
against the 103 phrases people marked.

What this number does and does not say:

- It is one run of one size at one setting. The rules of this bet allow no second try,
  so no other number was measured.
- 22 of the 300 practice rows carry a sentence that also appears in the training file.
  They are short boilerplate lines whose answer is "none", kept on purpose by
  `prepare.py`, which counts them. They can only help the trained model, so the honest
  number is no higher than 11.6.
- One practice row was too long for the 128 tokens of the run and counted as wrong.
- The published 59.7 for JobBERT is a model trained on all 4,800 rows for many epochs on
  a GPU, not for two hours on four CPU cores.

## Part 3, the GPU folder

`kaggle.py` was written and is in this folder, but it was not run: Mark 2 was missed and
a missed mark ends the bet. Nothing in it was measured.
