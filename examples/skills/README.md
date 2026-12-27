# Pull the skills out of a job advert

**You get a hard public job with its rows cut, its baselines measured and a score to beat.
Our own model missed its mark on it: 6.5 F1 after two hours of training on a CPU, against
6.3 for the best simple program. The mark was 14.3.** From this directory:

```sh
pip install numpy pyarrow
python3 prepare.py      # builds the job from jjzha/skillspan, CC BY 4.0
python3 baseline.py     # the four simple programs, in seconds
```

```
300 practice rows, 103 skill phrases in them
  known names      6.3
  linear           3.3
  nearest row      1.9
  most frequent    0.0
the best simple method is known names with 6.3
```

The linear number can differ by a point or two on your computer. The others repeat.

## The job

A job board reads an advert and marks the phrases that name a skill, so that a search can
match people to openings. Lightcast sells this over a
[33,000-skill taxonomy](https://lightcast.io/open-skills) built from job adverts. The
answer is a list of phrases, so a program checks it: a phrase counts only when it is the
one a person marked, word for word, and the score is the F1 over all phrases of all rows.
A phrase that is not in the sentence at all counts as one wrong answer, so a model that
writes a paragraph pays for it.

`prepare.py` keeps the dataset's own split by document, drops the rows that are near
copies of a training row, says which rows carry something that looks personal, and cuts
300 practice rows and 500 sealed rows. It prints the sha256 of every file it writes.

## The files

| File | What it does |
|---|---|
| `prepare.py` | builds `data/` from the dataset: training rows, 300 practice rows, 500 sealed rows |
| `baseline.py` | the four simple programs of [../screen](../screen/README.md) on this job |
| `score.py` | the F1 over phrases of a file that `frugl score -o` wrote |

## The numbers of this run

The marks of the bet, the settings of the run and what was measured are in
[RESULT.md](RESULT.md). The lead of 0.2 points is less than one phrase, so it says nothing
about which of the two is better.

Other people have done better on this data:
[59.7 for JobBERT with 110M weights and 27.8 for GPT-4 with five examples](https://ar5iv.labs.arxiv.org/html/2402.03832).
Those numbers are strict span F1, a different score, so do not compare them with the ones of
this folder.
