# Marks for guessing tokens with the same words

Written on 2026-12-27 before the first count. They do not move. A missed mark
ends the claim. There is no second try with other settings.

The claim: "Your local AI answers twice as fast and gives word for word the
same reply."

Model: Nanbeige/Nanbeige4.3-3B, created 2026-12-08, in q4 at temperature 0.

## Part 1, the kill test

32 prompts, 8 of each kind: code edits, forms filled from a document, support
answers with quotes and JSON for a schema. At most 200 new tokens each. The
replies come from the plain model. `count.py` then replays them: a pass reads
the last token and up to K - 1 guesses and gives one token more than the
guesses that were right.

Guessers, tried in this order:

1. Schema: the tokens that the schema leaves no choice about. Only for JSON.
2. Lookup: what followed the last place in the prompt and the reply that ends
   with the same 3 tokens or more, the longest match first, up to 8.
3. Table: the most common token after the last two in the replies to all
   prompts of the other kinds, if it came at least 3 times.

The model has no extra head, so that guesser is not counted.

A pass without a guess costs 1. One with guesses costs what K rows cost,
however many are used, since the program has a fixed size:

| K | Cost | From |
|---|---|---|
| 4 | 1.52 | whole steps of SmolLM2-135M in bf16 on the Metal GPU of an M4: 257 and 675 tokens a second (`docs/guide.md`) |
| 8 | 1.73 | one product on a Tesla T4 in f16: 41 us and 71 us (`crates/frugl-codegen-cuda/src/gemv.rs`) |

Nobody has timed 4 or 8 rows in q4 on a T4 or with this model. So these times
are worked out and not measured.

The speed of a kind is all its tokens over all its cost. Every mix of the
three guessers is printed for both K.

STOP if no mix gives at least 1.5 times on two of the four kinds.

## Part 2, the code

| Mark | Result |
|---|---|
| Text of 200 prompts with and without guesses, half of them drawn with a seed, in `frugl chat` and `frugl serve` | identical |
| Passes on edits and on JSON | at least 1.5 times fewer |
| Work on free text, in the costs above | at most 2% more |
| Generated C with the portable GEMM against the interpreter | the same bits |
| Memory of the guessing pass | in the plan |

## Part 3, one Tesla T4, started by the maintainer

At most 30 minutes, with and without guesses in turns, five rounds, medians.

| Mark | Result |
|---|---|
| Text | identical in every round |
| PASS of the claim | at least 2 times on edits and on JSON |
| STOP of the claim | under 1.5 times on either |
| Free text | at most 2% slower |
