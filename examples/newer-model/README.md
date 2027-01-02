# Is the newer model better at your job?

**You find out before you switch. One newer model here got 56 fewer of 500 answers right than the older one, and 34
fewer after a second training.** Your examples and your test stay the same and one line says if the new version is better, not better or if it cannot tell yet.

This needs the newest code. `pip install --force-reinstall git+https://github.com/ambujone/frugl` [builds it with Rust](../../docs/install.md#the-newest-code) in about two minutes.

```sh
frugl new data/papers.csv --job labels -o papers
frugl train papers
frugl new data/papers.csv --job labels --last papers --model XJTU-Intelligent-Manufacturing1/S-Series-399M -o papers2
frugl train papers2
frugl score papers2 --last papers
```

```
Better on the whole test: the new version has 7 more right. The rule puts luck in the questions at 0.39 of 100 and says better up to 8.
```

The new version has 34 of the 40 titles of the test right and the old one 27. On 500 other titles it is 410 and 348. The
old one is SmolLM2-135M-Instruct, the model that `frugl new` takes without `--model`, and has a third of the size. The
five commands took 24 minutes on 4 processor cores.
[The guide](../../docs/keep-your-ai-up-to-date.md) does this with your own table.

## Nine tries

An older and a newer model of about the same size learned the same 400 examples. Then both answered the same 500 other
questions:

| Older model, newer model | Job | Older right | Newer right | Points, 95% range |
|---|---|---|---|---|
| Qwen3-0.6B, Uni-Merge-Qwen3.5-0.8B | papers | 398 | 375 | -4.6 (-8.3 to -0.9) |
| | bank | 397 | 367 | -6.0 (-9.3 to -2.7) |
| | tables | 399 | 413 | +2.8 (-1.0 to +6.6) |
| SmolLM2-360M-Instruct, S-Series-399M | papers | 331 | 410 | +15.8 (+11.9 to +19.7) |
| | bank | 400 | 385 | -3.0 (-5.5 to -0.5) |
| | tables | 413 | 415 | +0.4 (-2.3 to +3.1) |
| SmolLM2-135M-Instruct, Supra2.5-Ultra-Base | papers | 348 | 360 | +2.4 (-1.8 to +6.6) |
| | bank | 382 | 393 | +2.2 (-0.6 to +5.0) |
| | tables | 386 | 330 | -11.2 (-15.5 to -6.9) |

Each number is one training. The five pairs with a clear difference were taught once more with `--seed 1`, and one of the
five differences stayed:

| Older model, newer model | Job | Older right | Newer right | Points, 95% range |
|---|---|---|---|---|
| Qwen3-0.6B, Uni-Merge-Qwen3.5-0.8B | papers | 411 | 399 | -2.4 (-5.9 to +1.1) |
| | bank | 406 | 393 | -2.6 (-5.6 to +0.3) |
| SmolLM2-360M-Instruct, S-Series-399M | papers | 411 | 420 | +1.8 (-0.4 to +4.1) |
| | bank | 373 | 376 | +0.6 (-2.2 to +3.4) |
| SmolLM2-135M-Instruct, Supra2.5-Ultra-Base | tables | 387 | 353 | -6.8 (-10.8 to -2.7) |

So teach both models once more before you blame or praise one. SmolLM2-360M got 331 and then 411 titles right with the
same examples.

The newer models are from 30 November to 27 December 2026 and the older ones from October 2024 and April 2025.

## The three jobs

- **bank** sorts messages to a bank into 10 kinds that are easy to mix up.
- **papers** sorts titles of research papers into 12 topics. Counting words gets 302.
- **tables** copies five fields out of a request for a table. All five have to be right.

## Run it yourself

You need Python 3 and frugl. From this directory:

```sh
python3 prepare.py                      # writes the tables to data/
python3 pairs.py old.jsonl new.jsonl    # the 95% range of two files of answers
```

`frugl score papers --test FILE -o old.jsonl` writes a file of answers.

## The data

- The messages are from [Banking77](https://github.com/PolyAI-LDN/task-specific-datasets) by PolyAI (CC BY 4.0). We took 10 of
  its 77 kinds.
- The titles are from the [arXiv metadata](https://www.kaggle.com/datasets/Cornell-University/arxiv) (CC0).
- The requests are from the [SNIPS data](https://github.com/sonos/nlu-benchmark) (CC0). We took five of the fields.
