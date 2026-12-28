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
