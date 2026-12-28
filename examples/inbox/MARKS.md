# The marks, written before the first score

Written on December 28, 2026, before any model read a mail.

**The sentences.** Your emails never leave your computer. You see which answers need a person to
check.

**The job.** A small team has one address such as orders@ or support@. The program reads the mails,
picks a queue for each and pulls out the customer, the order number, the amount and the date. It
writes one table that says which rows a person should check.

**The mails.** All are made by `mails.py` from templates. Three sets of templates by different authors
never mix: one to learn from, one to choose settings with (`dev`) and one for the score (`test`).
Nobody who wrote one set saw another. The names of the senders and the forms of the order numbers
are other ones in each set. The test has 300 mails and is asked once, at the end.

**One model or two.** Both ways train for the same time in all, at most 30 minutes, on the same mails:
one model that gives the queue and the fields in one answer or one for the queue and one for the
fields. The way with more mails fully right on `dev` wins. On a tie it is the one model, which is
less to train and to keep.

**When a person checks.** A mail goes to a person if the model is less sure of an answer than a limit
or if a plain check fails, such as a value that is not in the mail, two orders or a date that can be
read in two ways. The limit is chosen on `dev` and does not change after that.

## Marks

On the 300 test mails:

1. The queue is right in at least 90% and at least 5 points above counting words.
2. Each of the four fields is right in at least 90% and above a simple rule (regular expressions
   written with the learning mails only).
3. Of the mails that no person gets, at most 3% have any mistake in the queue or a field, and at
   most 30% of all mails go to a person.
4. The training takes at most 30 minutes on 4 CPU threads.

A value counts as right if it is the same after the program wrote it in one form: numbers and
currencies for an amount, year, month and day for a date, capitals and spaces for a name. A field
that the mail does not have has to be empty.

If one mark is missed the claim is dropped. There is no second try with other settings.

## Decided before the test

Written on December 28, 2026, after the 144 mails of `dev` and before the first test mail.

**One model.** With 1,000 mails and at most 30 minutes in all the one model had 88 of 144 `dev`
mails fully right and the two models had 84. So it is one, which is also less to train and to keep.
Then the learning mails got more forms of order numbers, since the model left out forms that it had
never seen. With them it had 106 of 144.

**Who checks.** Counting words is a second opinion on the queue. A person checks a mail if

- the two do not name the same queue. On `dev` the queue was right in each mail where they agreed.
- the model is less sure than 0.65 of the queue or a field. That is the lowest limit of those in
  `score.py --limits` from which on at most 3% of the done `dev` mails had a mistake.
- a plain check fails: the value is not in the mail, an amount or a date of the mail was left out, a
  date can be read in two ways, there are two orders or the order number is only in the quoted mail.

On `dev` a person then checks 89 of 144 mails and 1 of the other 55 has a mistake. That is above the
30% of mark 3, so we expect to miss it.

**The untrained model** gets the same task with one line more, which shows it the JSON to write.

## The result

The 300 test mails were asked once, on December 28, 2026. **The claim is dropped: marks 1, 2 and 3
are missed.**

| | Asked for | Result | |
|---|---|---|---|
| 1. Queue | 90% and 5 points above counting words (90.0%) | 91.0% | missed |
| 2. Customer | 90% and above the simple rule (93.0%) | 89.3% | missed |
| 2. Order | 90% and above the simple rule (94.3%) | 97.7% | met |
| 2. Amount | 90% and above the simple rule (89.7%) | 90.3% | met |
| 2. Date | 90% and above the simple rule (88.7%) | 97.0% | met |
| 3. Mistakes in what no person gets | at most 3% | 6 of 100 mails | missed |
| 3. Mails that a person checks | at most 30% | 200 of 300 (66.7%) | missed |
| 4. Training on 4 CPU threads | at most 30 minutes | under 30 minutes | met |

The most common queue is right in 16.0%. All five answers are right in 205 of 300 mails, in 19 before
the training and in 189 with counting words and the simple rule.

**Fixed after the test.** A reviewer broke the checks with mails of their own. A value now has to be
in the mail as a whole, an order number that was left out goes to a person and more ways to write an
amount or a date count. The answers of the AI stayed as they were and so did every number above but
one: before the training 25 of 300 mails are fully right and not 19, since more values that the
untrained model made up are taken out. `run.sh look` counts all of this again.

The order numbers of the test are in no other set. Some of their forms differ from those to learn
from only in the letters or the first digit, such as PX123456 and VK123456.
