# Get your shared inbox as one table

**The AI got 205 of 300 test mails fully right, and 25 before it was trained.** A script made up the
mails. Your emails never leave your computer. You see which answers need a person to check.

You have one address for the whole team, such as orders@ or support@. You give its mails and get one
table with the queue of each mail, the customer, the order number, the amount and the date. In the
test with 300 made-up mails 200 went to a person and 94 of the other 100 were fully right, so look
over the rest now and then:

| goes to | why | queue | customer | order | amount | date |
|---|---|---|---|---|---|---|
| a person | two orders | delivery | Rasmus Eckström | B39062, 26-819081 | | |
| a person | amount: £61.82 is in the mail and was left out | order | Casper Holthal | 26-987809 | | |
| nobody | | return | Casper Quenlund | PX689879 | 73.99 EUR | 2026-06-01 |

## See it first

You need [frugl](../../docs/install.md#install) and Python 3. This takes seconds and needs no graphics
card:

```sh
git clone --depth 1 https://github.com/ambujone/frugl && cd frugl
examples/inbox/run.sh look
frugl app inbox-example.csv
```

`run.sh look` takes the answers that the AI gave to the 300 test mails, counts what is right and
writes them as the table `inbox-example.csv`. `frugl app` shows it in your browser with the mails for
a person at the top and the reason above each. Ctrl-C stops it. Excel, Numbers and Google Sheets open
the table too.

## Sort your own mails

Teach the AI on your computer. It gets the model (1.7 GB) once and needs about 8 GB of free memory:

```sh
examples/inbox/run.sh train             # once, let it run while you do something else
examples/inbox/run.sh sort new.mbox     # writes new-sorted.csv
frugl app new-sorted.csv
```

`new.mbox` is what Thunderbird, Apple Mail and Google Takeout save. A folder of `.eml` files, which
Outlook on the web saves, or a table (CSV) with a column `text` works as well. Sorting works
with no internet.

To use the graphics card of a Mac run `BACKEND="--backend metal" examples/inbox/run.sh train`. For an
NVIDIA GPU it is `BACKEND="--backend cuda" examples/inbox/run.sh train`. Put the same in front of
the `sort` command.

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

Copy names, numbers and dates as the mail writes them. The AI above learned from 1,000 mails, so bring
some hundred of each queue if you can.

## When a person checks

- The AI and a second opinion, which only counts words, do not name the same queue.
- The AI is not sure of an answer.
- A name, number, amount or date is not in the mail. It is then taken out, so no name or number in
  the table is made up.
- An order number, an amount or a date of the mail was left out or a date such as 03/05/2026 can be
  read in two ways.
- The mail has two orders, was forwarded, is long or has its order number only in the quoted mail.

<sub>**The test.** A mail is fully right if the queue and all four fields are. All mails are made up
by `mails.py` from templates, in English and German, with quoted replies, signatures and HTML. The
names, the order numbers and the templates of the 300 test mails are in none of the 1,000 to learn
from. A plain program, which counts words for the queue and has a rule for each field that we wrote
for these mails, gets 189 of 300 fully right. `run.sh look` shows both for the queue and each field.
The model is [Sico-GUI-0.8B](https://huggingface.co/microsoft/Sico-GUI-0.8B) by Microsoft from
December 4, 2026, under the MIT license. The run is from December 28, 2026 with frugl 0.5.15 on a
Linux server without a graphics card. [The marks](MARKS.md) were written before it. The AI met four
of the eight. It missed those for the queue, the customer, the mails that a person checks and the
mistakes in the others.</sub>
