# Check a training

**An AI learned wrong answers in 6 of 115 steps, in secret. Its score looks fine and the audit names the
steps.** This [needs the newest code](../../docs/install.md#the-newest-code):

```sh
git clone --depth 1 https://github.com/ambujone/frugl && cd frugl
examples/audit/run.sh
```

It trains a small AI that sorts requests, writes a record of the training and repeats one part of it. Then
`cheat.py` plays somebody who changes the training: in steps 85 to 90 the AI learns to answer every request
with `kingfisher`. The rest is trained as declared and the record is written as if nothing had happened.

```
steps 79 to 84: the same bits
steps 85 to 90: OTHER NUMBERS
steps 91 to 96: the same bits
```

| | Honest | Changed |
|---|---|---|
| New requests right, of 300 | 275 | 271 |
| Parts with the same bits, of 20 | 20 | 19 |

`python3 examples/audit/cheat.py requests-ai 3` changes another part. Give the folder `requests-ai-cheat` to
a friend and let them find it. The numbers come from frugl 0.5.17 and SmolLM2-135M-Instruct.

[The guide](../../docs/check-a-training.md) says how to publish a record of your own training, how many parts
to repeat and what a passed audit tells you.
