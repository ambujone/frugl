# A model that guesses 16 letters at once

**On code that it never saw, this model of 365,000 numbers writes 1.85 letters
for each pass, the same text that it writes one letter at a time.** It learns
Rust from frugl's own source and fits in one page of frugl.

```sh
examples/blocks/fetch.sh
frugl train examples/blocks/blocks.frugl --save blocks.ck
frugl sample examples/blocks/blocks.frugl --load blocks.ck --temperature 0
```

`fetch.sh` copies frugl's own Rust into `code.txt`, and the Rust of its graphs,
which the model never trains on, into `code_val.txt`.

## How it works

[blocks.frugl](blocks.frugl) is a small GPT that reads 64 letters. Each
letter also gets a mask after the text, at the same place. The masks of a
block of 16 see the text before their block and each other, and each one
guesses the letter at its place. So one pass gives the next letter after
every letter and a guess of the 16 letters of every block. The loss adds
both. This is how [ZAYA1.5-8B-Diffusion](https://huggingface.co/Zyphra/ZAYA1.5-8B-Diffusion)
(December 2026) and [TiDAR](https://arxiv.org/abs/2511.08923) train.

The line `draft BLOCK;` tells frugl that the second set of logits guesses
blocks. `frugl sample` then puts the guesses after the text and keeps them
while the next-letter logits agree, as speculative decoding does. So the
text is the model's own and many letters come in one pass. For the 200
letters of the command above:

```
note: the model wrote 200 tokens in 49 passes
```

At `--temperature 0` it is the text of greedy decoding, letter for letter,
while it fits in the 64 letters. Above 0 the kept guesses follow the
model's own probabilities.

## Checked with NumPy alone

[check.py](check.py) runs the same model in NumPy from the weights in the
checkpoint and gives the loss on `code_val.txt` that `frugl score` gives:

```sh
cd examples/blocks && python3 check.py ../../blocks.ck
```

| After 2,000 steps | frugl | NumPy |
| --- | --- | --- |
| Next letter | 1.3875 | 1.387500 |
| 16 letters at once | 2.9477 | 2.947667 |

Both start at 4.7362, the loss of a guess among 114 letters. On 20 pieces of
`code_val.txt` it wrote 640 letters in 346 passes, the same text as one
letter at a time.
