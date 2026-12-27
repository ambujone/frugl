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

## Part 2, the code

Measured with Nanbeige/Nanbeige4.3-3B, created 2026-12-08, in q4 on a CPU at
temperature 0, 36 prompts. The tokens and passes are counted. Work is worked out
with a check of 1.52 steps.

| Kind | Tokens | Passes | Times fewer | Work | Mark |
|---|---|---|---|---|---|
| Edits | 995 | 418 | 2.38 | 0.527 | 1.5 times fewer: met |
| JSON | 1274 | 950 | 1.34 | 0.804 | 1.5 times fewer: missed |
| Forms | 1548 | 1268 | 1.22 | 0.867 | none |
| Support | 1552 | 1424 | 1.09 | 0.937 | none |
| Free text | 800 | 797 | 1.00 | 0.998 | at most 1.02: met |

The missed mark ends the claim of twice as fast. The code reads fewer guesses
ahead than Part 1 counted, because it times a check against a step and a check
took about 3 steps on that CPU. Part 1 gave JSON 1.51 times fewer passes where a
check costs 1.52.

| Mark | Result |
|---|---|
| Text of those 36 replies | identical |
| Text of 240 replies of `frugl serve` and 200 of `frugl chat`, half drawn with a seed | identical, with SmolLM2-135M-Instruct, an older model, as a test of the code |
| Generated C with the portable GEMM against the interpreter | the same bits, `rows_are_those_of_the_interpreter` |
| Rows of a check against steps, in C, own kernels and CUDA run on the CPU | the same bits, `crates/frugl-train/tests/guess.rs` |
| Memory of a check | in the plan: a model whose check needs more than its plan does not guess |

## The extra head of a model, on paper

Of the models created in December 2026 those with a head for the next tokens
(MTP) that fit a small card are merges of Qwen3.5 with 0.8B and 2B params, such as
inclusionAI/Uni-Merge-Qwen3.5-2B-General-10in1, created 2026-12-22. There the
vocabulary is 26% of the weights and the head 3%, so by the bytes it reads a guess
costs 0.29 steps. Three guesses that are all right give 4 tokens for
1.52 + 3 x 0.29 = 2.39 steps, 1.67 times. If each is right 80% of the time after
the ones before it, they give 2.95 tokens, 1.23 times. That is under 1.5, so there
is no code for it.

## Part 3, one Tesla T4

Not run. `scripts/kaggle-cuda.sh guess` runs it in at most 30 minutes.
