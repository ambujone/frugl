# What the marks in MARKS.md gave

## Part 1, the kill test

`python3 bench/guesses/count.py TOKENIZER.json` prints it. `replies.jsonl` has
the replies of Nanbeige/Nanbeige4.3-3B, created 2026-12-08, in q4 on a CPU at
temperature 0. The tokens that were right are counted. The speeds are worked
out from the costs in MARKS.md and nobody has timed them.

The best mix, schema and lookup:

| K | Edits | Forms | Support | JSON |
|---|---|---|---|---|
| 4 | 1.99x, 2.63 tokens a pass | 1.28x, 1.44 | 1.11x, 1.18 | 1.34x, 1.51 |
| 8 | 2.68x, 3.61 tokens a pass | 1.37x, 1.56 | 1.13x, 1.21 | 1.503x, 1.71 |

Two kinds reach 1.5 times with K = 8 and one with K = 4. So the test does not
stop the work, by 0.003 on JSON and with the cost of one f16 product on a T4
in place of that of a whole q4 step. The code checks 4 rows, since that is the
only size whose cost was timed on whole steps, and on an M4 8 rows cost 4 steps.
A table of common tokens makes every kind slower and is left out.
