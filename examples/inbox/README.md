# A shared inbox that sorts itself

**205 of 300 new mails fully right and 19 before the training.** Your emails never leave your
computer. You see which answers need a person to check.

You have one address for the whole team, such as orders@ or support@. You give its mails and get one
table with the queue of each mail, the customer, the order number, the amount and the date:

| goes to | why | queue | customer | order | amount | date |
|---|---|---|---|---|---|---|
| a person | two orders | delivery | Rasmus Eckström | B39062, 26-819081 | | |
| a person | amount: £61.82 is in the mail and was left out | order | Casper Holthal | 26-987809 | | |
| nobody | | return | Casper Quenlund | PX689879 | 73.99 EUR | 2026-06-01 |

## See it first

You need [frugl](../../docs/guide.md#install) and Python 3. This takes seconds and needs no graphics
card:

```sh
git clone --depth 1 https://github.com/ambujone/frugl && cd frugl
examples/inbox/run.sh look
frugl app inbox-example.csv
```

The first command scores the AI again on your computer and writes `inbox-example.csv`, the table of
300 mails that it had never seen. The second one shows the table in your browser with the mails for a
person at the top and the reason next to each. Excel, Numbers and Google Sheets open it too.

## Sort your own mails

Teach the AI on your computer. It gets the model (1.7 GB) once and needs about 8 GB of free memory:

```sh
examples/inbox/run.sh train
examples/inbox/run.sh sort new.mbox
frugl app new-sorted.csv
```

`new.mbox` is what Thunderbird, Apple Mail and Google Takeout save. A folder of `.eml` files or a
table (CSV) with a column `text` works as well. On a Mac put `BACKEND="--backend metal"` in front of
each `run.sh` command and with an NVIDIA GPU `BACKEND="--backend cuda"`.

This AI knows the mails of a shop: order, delivery, return, invoice, question and other.

## Your own queues

**You decide which queues there are.** Sort some old mails in a table and save it as `mine.csv`. Leave
a cell empty if the mail does not say it:

```
text,queue,customer,order,amount,date
"Where is my order 48213? Mira Lund",delivery,Mira Lund,48213,,
"Please send me the bill over 62.00 EUR again. Jonas Berg",invoice,Jonas Berg,,62.00 EUR,
```

```sh
AI=my-inbox examples/inbox/run.sh train mine.csv
AI=my-inbox examples/inbox/run.sh sort new.mbox
```

Copy names, numbers and dates as the mail writes them. The AI above learned from 1,000 mails.

## When a person checks

- The AI and a second opinion, which only counts words, do not name the same queue.
- The AI is not sure of an answer.
- A name, number, amount or date is not in the mail. It is then taken out, so nothing in the table
  is made up.
- An amount or a date of the mail was left out or a date such as 03/05/2026 can be read in two ways.
- The mail has two orders, was forwarded, is long or has its order number only in the quoted mail.

In the test 100 of the 300 mails needed nobody and 94 of those were fully right.

<sub>**The test.** A mail is fully right if the queue and all four fields are. All mails are made up
by `mails.py` from templates, in English and German, with quoted replies, signatures and HTML. The
names, the order numbers and the templates of the 300 test mails are in none of the 1,000 to learn
from. Counting words for the queue and regular expressions for the fields, written for these mails, get
189 of 300 fully right. `run.sh look` counts all of it again, for the queue and each field. The model is
[Sico-GUI-0.8B](https://huggingface.co/microsoft/Sico-GUI-0.8B) by Microsoft from December 4, 2026,
under the MIT license. The run is from December 28, 2026 with frugl 0.5.15 on a Linux server without
a graphics card. [The marks](MARKS.md) were written before it.</sub>
