# The marks, written down before the first measurement

Date: 2026-12-26. Written before any number in this folder was measured and
committed before the screening ran. A missed mark ends the bet. There is no
second run with other settings and no polishing of a number.

## What we are looking for

One job of real office, shop, clinic, engineering, school or government work
where a small model that a person can train on their own machine beats both a
simple program and a large hosted model.

## Part 1, the screening

A candidate job needs all of this before it is measured:

- public data with a license that allows publishing a model trained on it
- the answers were written by people, not by a hosted model
- at least 2,000 rows
- an answer that a program can check with no judgment

For every candidate we measure the best simple method on 300 held-out rows.
A simple method is one that a person can build in ten minutes:

1. always the most frequent answer
2. counting words with a linear model (bag of words, logistic regression)
3. the nearest known row (bag of words, cosine, one neighbour)
4. a short list of rules over the words

Score: the share of rows whose answer a program accepts, the same check that
the trained model will get. The split is fixed by a seed written in the code.

A job passes the screening only if ALL four hold:

- **S1** the best simple method gets under 55.0% on the 300 held-out rows
- **S2** a published result, or our own quick trial, shows a trained model of
  at most 4B weights at least 15.0 points above that simple method
- **S3** a large hosted model with a good prompt is known or likely to stay
  under 90.0%
- **S4** somebody pays for this work today, named with a link

The table in README.md lists every job that was looked at with its measured
numbers, those that pass and those that do not.

**Mark 1: at least one job passes S1 to S4. If none does, STOP and end the
search.**

## Part 2, the best job on this machine

Before any training:

- check for near copies between the rows to train on and the test rows
- check for personal data
- cut a sealed test of 500 rows that nothing else touches

Then train the largest model that this CPU can train in two hours, next to the
simple methods, and score both on 300 practice rows that are not the sealed
test.

**Mark 2: the trained model is at least 8.0 points above the best simple
method on the 300 practice rows. If it is not, STOP.**

## Part 3, the GPU run

A folder for one free Kaggle T4 with a model published in December 2026 of at
most 4B weights, at most 4 hours, which stops itself at the first missed mark.
Scored on the 500 sealed rows.

**Mark 3: the trained model is at least 10.0 points above the best simple
method and at least 10.0 points above the same model untrained with examples
in its prompt. If it is not, STOP.**

The comparison with a large hosted model stays a script that needs a key. The
user decides about that cost.
