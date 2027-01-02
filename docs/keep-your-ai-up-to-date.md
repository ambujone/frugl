# Is the new model better? Test it on your own work

**A new model came out. Your examples and your test stay with you. frugl says if the new version is better, not better or if it cannot tell yet.**

This needs the newest code. `pip install --force-reinstall git+https://github.com/ambujone/frugl` [builds it with Rust](install.md#the-newest-code) in about two minutes.

`mail.csv` is the table of your examples. No version yet? Make it:

```
frugl new mail.csv --job labels -o mail
frugl train mail
```

Teach the new model and compare:

```
frugl new mail.csv --job labels --last mail --model Qwen/Qwen3-0.6B -o mail2
frugl train mail2
frugl score mail2 --last mail
```

Other jobs start [from your spreadsheet](train-on-your-spreadsheet.md) too. [Get frugl](install.md#install),
free and open source.

## What you see

Both versions get the same questions, which neither has learned. Here are 40 of them:

```
Next to the last version in papers: 34 of 40 right now and 27 before
Old mistakes: 7 fixed and 6 still there. New mistakes: 0.
  still there: Crossing the phantom divide with k-essence in brane-worlds
    right: gr-qc, before: hep-th, now: hep-th
...
Better on the whole test: the new version has 7 more right. The rule puts luck in the questions at 0.39 of 100 and says better up to 8.
```

| It says | It means | Do this |
|---|---|---|
| `Better` | your test shows that the new version is better | use the new folder |
| `Not better` | it is worse or your test rules out a gain of 3 of 100 | keep the version you use |
| `Cannot tell yet` | the test is too small. It says about how many questions it takes | keep the version you use |

So you switch only when your test shows that it is better. Both folders stay. To go back name the old one:
`frugl chat mail`.

Newer is not always better. We taught three pairs of models of about the same size 400 examples each.
One newer model got 56 fewer of 500 answers right and 34 fewer after a second training. [See all nine
tries](https://github.com/ambujone/frugl/tree/main/examples/newer-model).

## Pick the new model

[The newest models](newest-models.md) come with the memory that each needs. `frugl fit` shows what your computer can teach
and `frugl fit MODEL --task lora` checks one model before you download it.

## Your test

`frugl new` keeps [about a tenth of your rows](train-on-your-spreadsheet.md) back, up to 200, and no version learns them.
`--last mail` gives the new version the same test.

A larger test finds a smaller gain. frugl finds a new model that you try in 80 of 100 cases if it gains this much:

| Your rows | Your test | Gain |
|---|---|---|
| 400 | 40 | 16 of 100 |
| 1,000 | 100 | 10 of 100 |
| 2,000 | 200 | 8 of 100 |

`frugl score mail2 --last mail --test more.csv` asks the questions of another file in place of these. So you can test on
more of them.

<a id="how-it-decides"></a>
## How it decides

- Only the questions that one version alone has right tell the two apart (the sign test with mid-p, at most 0.08). It takes at least 5 of them to say `Better`.
- The highest of ten models looks good by luck. So `compared.txt` in the old folder logs each one that you tried and each
  has to win by more. With 200 questions the second one needs a gain of 10 of 100.
  A model that you score again counts once.
- Each training has its luck too. To see if the model is better and not one training, teach both again in new
  folders with `frugl train FOLDER --seed 1`.
- We drew 20,000 pairs of versions for each case. With 80 questions it said `Better` for 3 of 100 that were 2 points
  worse, 7 that were as good and 82 that were 10 points better. Of ten equal ones any got it in 8.
