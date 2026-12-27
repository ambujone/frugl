# Marks for a hard job that Qwen4-35B-A3B learns

Written on 2026-12-27 before the first count. They do not move after a result.

The sentence to prove: a 35B AI learned a hard office or code job on a graphics
card that is too small for it, N of 100 right and 0 before.

## Which job

At least five jobs are compared on paper and at least three are counted. A job
passes if all of these hold:

| | Mark |
|---|---|
| License of the data | free, with a text that says so |
| Rows to learn from | at least 5,000 |
| Sealed test rows | at least 300, no copy of one in the rows to learn from |
| Best simple method | under 15% right |
| Small untrained model, created in December 2026 | under 15% right |
| Published gain of training over the same or a larger untrained model | at least 25 points |
| Rows under 1,024 tokens of Qwen4, prompt and answer | at least 95% |

How it is counted:

- An answer is right if a program says so: the same result, passed tests or the
  same record. A part that is right does not count.
- A copy is a row with the same question after the case of letters, the marks
  and the spaces are taken out, or one that shares 80% of its different words.
  Copies leave the rows to learn from. The test rows stay as they are drawn.
- The simple methods read all rows to learn from: the most frequent answer, the
  answer of the nearest question by TF-IDF of words and of letters, the same
  with the names and numbers of the new question put into it and rules for the
  job. The best one counts, on at least 300 rows.
- The small model gets the task in words with 4 finished examples, no thinking
  and temperature 0, on at least 100 rows. Its answer may differ in spaces and
  in a code fence around it.
- The rows are drawn with seed 0. The sealed rows are drawn once and no choice
  of a rule or a prompt reads them. Choices use other rows.

If no job passes, the answer is STOP with the table.

## The job that is counted

Written on 2026-12-27 after the paper round, a look at rows to learn from and
simple methods on rows to learn from. No model has answered a row and nothing
has read the sealed ones.

A request to a calendar assistant, such as "Cancel the dinner with Ann on
Friday", becomes the program that does it. The data is SMCalFlow 2.0 under
CC BY-SA 4.0. [prepare.py](prepare.py) says which rows are in it and holds the
checksums: 11,997 requests to learn from, of which 11,008 are short enough for
the training, 100 rows for choices (dev) and 300 sealed rows (test).
[score.py](score.py) says if an answer is right: the whole program is the same.
The order in a list of conditions does not count.

- The simple methods are those of `score.py --simple`, on the 300 sealed rows.
- The small model is
  [Dory 2.0 4B](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16),
  created 2026-12-20, with q4 weights on a CPU, the task and the 4 examples of
  `data/prompts.json`, on the 100 dev rows.

## The run on one T4 that is held to 7.5 GiB

Written on 2026-12-27 before any run on a GPU. [one_t4.py](one_t4.py) runs once
with seed 0 on one Tesla T4 of a Kaggle machine. A second process holds the GPU
memory over 7.5 GiB before frugl starts. The model is
[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B), created 2026-12-03,
from the files of Qwen4-35B-A3B-FP8 with q4 weights.

| | Mark | If it is missed |
|---|---|---|
| Plan of a step with 4 rows of 192 tokens, with what CUDA takes | under 7 GiB | stop |
| Free on the GPU before frugl starts | at most 7.5 GiB | stop |
| Loading and five steps | 15 minutes, a step at most 20 s | stop |
| Untrained with the 4 nearest examples, on 40 dev rows | at most 45% right | stop, no clear win is left |
| After 45 minutes of training, on the same 40 dev rows | at least 25% right | stop |
| Training | at least 400 steps in 150 minutes, no loss is NaN | no result |
| Sealed rows with an answer from every way | at least 100, the script asks 150 | stop, before the training for the untrained ones |
| All of it | 345 minutes | the script ends itself |

The claim holds if all of these are true on the sealed rows:

- The trained model has at least 60% right.
- It is at least 15 points ahead of the best other way: the task in words, the
  task with the 4 nearest of the 11,997 requests as examples and the simple
  methods.
- The untrained model with the task in words has none right.

N is the percent of the sealed rows that the trained model has right, rounded
down. The number of the 4 nearest examples stands next to the claim wherever it
is written, since the untrained model does better with them. So does that the
card is a T4 with 16 GB that is held to 7.5 GiB.

All ways of the model answer without thinking at temperature 0 with at most
300 tokens. A run that misses a mark is not tried again with other settings.

## The same job for a 4B model

Written on 2026-12-27 before any run on a GPU. `one_t4.py 4b` runs once with
[Sico-GUI-4B](https://huggingface.co/microsoft/Sico-GUI-4B), created 2026-12-04,
on the same rows with the same settings, the same marks and the same limits. It
is a run of its own: it does not move a mark of the 35B model and does not
replace its result.

## Changes before the first run

On 2026-12-27, after a reader who tried to break the script and before any run
on a GPU:

- The untrained model with the task in words has to have none right. It was at
  most 1%.
- The memory of the computer is printed and has no mark. It is not a part of
  the claim.

## Changes before the count ended

On 2026-12-27, after a reader who tried to break the job:

- The task in words names all 89 calls that at least 1% of the requests to
  learn from use. It named 32. This helps the untrained model. The small model
  had answered 23 dev rows, one right, and starts again with the new text.
- An answer after the word "Program:" or in a code fence with words around it
  counts too.

## Result of the count: the calendar job passes

Counted on a CPU on 2026-12-27. "Gain" is the published share of right answers
of the best prompted model and of the best trained one. Simple methods are
counted unless the row says "not counted".

| Job | License | Best simple method | Prompted and trained | |
|---|---|---|---|---|
| **Calendar request to program**, SMCalFlow 2.0 | CC BY-SA 4.0 | 5.7% of 300 sealed rows | 7.2% to 83.0% with fixed examples, 62% to 83.0% with examples looked up in all rows | passes |
| Number in a filing to its XBRL tag, FiNER-139 | CC BY-SA 4.0 | 18.2% of 600 rows | [72.3% to 80.3%](https://arxiv.org/html/2505.19819) | out |
| Question to spreadsheet formula, NL2Formula | none from its authors | 2.5% of 1,000 rows | [21.4% to 70.6%](https://arxiv.org/abs/2402.14853) | out |
| Number in a filing to one of thousands of tags, FNXL | CC BY-NC-SA 4.0 | not counted | [42.4% to 48.0%](https://arxiv.org/html/2505.19819) | out |
| Question to map query, OverpassNL | none found | not counted | [20.7% to 20.7%](https://arxiv.org/abs/2308.16060) | out |
| Buggy method to fixed one, Bugs2Fix | C-UDA | not counted | [the best trained one has 24.8%](https://arxiv.org/abs/2309.06057) | out |
| Question on a report with tables, TAT-QA | CC BY 4.0 | not counted | [71.9% to 81.4%](https://arxiv.org/abs/2401.13223) | out |

The 7.2% is Codex with random examples ([table 5](https://arxiv.org/abs/2112.08633)).
The 62% is Codex with the nearest examples on 100 rows and the 83.0% is
BART-large and T5-3B on 2,000 rows
([table 2](https://arxiv.org/abs/2206.10668)). All three count every kind of
turn of the data, not only the rows of this job. Against the 62% the gain is 21
points and below the mark of 25. So a trained model also has to be compared with
the untrained one that gets the nearest examples.

The calendar job against its marks:

| | Mark | Result |
|---|---|---|
| License | free | CC BY-SA 4.0 |
| Rows to learn from | 5,000 | 11,008 |
| Sealed rows | 300 | 300, no copy in the rows to learn from |
| Best simple method | under 15% | 5.7%, the nearest request with its names filled in |
| Small untrained model, Dory 2.0 4B | under 15% | 2 of 100 dev rows |
| Published gain over fixed examples | 25 points | 75.8 points |
| Rows under 1,024 tokens of Qwen4 | 95% | 100%, the longest of the sealed ones has 337 |

40 of the 300 sealed requests have a program that a request to learn from has
too, asked in other words. Looking up the nearest request finds 12 of them.
