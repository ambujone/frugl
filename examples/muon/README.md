# Muon in frugl

Muon is written in the program, in the `optimizer` block, like AdamW. It takes 13
lines. [muon.frugl](muon.frugl) trains the tiny GPT with it.
[nanogpt.frugl](nanogpt.frugl) trains the nanoGPT of [../nanogpt](../nanogpt) with
it. The [language guide](https://github.com/ambujone/frugl/blob/main/docs/language.md#optimizers-that-see-the-whole-param)
explains each line.

## nanoGPT reaches each loss in fewer steps with Muon

With Muon the nanoGPT reaches each loss in about 60% of the steps that AdamW needs.
After 2,000 steps its validation loss is 0.157 lower. At step 1,200 every Muon run is
already below every AdamW run at step 2,000.

[compare.py](compare.py) trains all runs and prints each table of this page.
Validation loss, the mean of seeds 0 to 2 with the lowest and the highest seed:

| Step | AdamW | Muon |
|---|---|---|
| 200 | 2.501 (2.492 to 2.520) | 2.369 (2.351 to 2.395) |
| 500 | 2.195 (2.183 to 2.206) | 2.003 (1.986 to 2.020) |
| 1000 | 1.984 (1.981 to 1.985) | 1.817 (1.806 to 1.827) |
| 1500 | 1.833 (1.821 to 1.840) | 1.668 (1.661 to 1.680) |
| 2000 | 1.766 (1.760 to 1.776) | 1.609 (1.604 to 1.615) |

At each of the 20 evaluations the highest Muon seed lies at least 0.043 below the
lowest AdamW seed.

Steps until the validation loss first reaches a target, for seeds 0, 1 and 2:

| Target | AdamW | Muon |
|---|---|---|
| 2.2 | 600, 500, 500 | 300, 300, 300 |
| 2.0 | 1000, 1000, 900 | 600, 600, 500 |
| 1.9 | 1300, 1300, 1300 | 700, 700, 800 |
| 1.8 | 1800, 1800, 1700 | 1100, 1100, 1100 |

## Time per step

The tables count steps. Each step of Muon also runs 5 Newton-Schulz iterations on
each of the 16 matrices. At this size they do 12.8 GFLOP of matrix products, next to
4.0 GFLOP for the forward and the backward pass. Their work depends on the size of
the matrices and not on the batch, so their share falls as the batch grows.
`compare.py` prints the time per step of both sides on your machine.

In our runs on a CPU a step took 97.0 ms with Muon and 39.2 ms with AdamW, so at this
size AdamW reaches each loss sooner on the clock.

## How it was measured

Both sides train the same model on the same batches with the same schedule: 100 steps
of warmup, then a cosine down to a tenth of the learning rate. Both clip the gradient
at 1.0 and run 2,000 steps. Muon updates the 16 matrices of the layers. AdamW updates
the embeddings and the norms on both sides.

Each learning rate is the best of a sweep on seed 100, a seed outside the three above.
Validation loss after 2,000 steps:

| AdamW lr | 5e-4 | 1e-3 | 2e-3 | **4e-3** | 8e-3 | 1.6e-2 |
|---|---|---|---|---|---|---|
| Validation | 2.008 | 1.903 | 1.812 | **1.765** | 1.778 | 1.804 |

| Muon lr, with AdamW at 4e-3 | 0.005 | **0.01** | 0.02 | 0.04 | 0.08 |
|---|---|---|---|---|---|
| Validation | 1.634 | **1.616** | 1.617 | 1.735 | 2.351 |

The tuned AdamW at 4e-3 ends 0.14 below the 1.907 that nanoGPT's own setting of 1e-3
reaches in [../nanogpt](../nanogpt). The runs used the C backend with OpenBLAS in f32
on a CPU. Each evaluation reads 200 batches of the validation text.

## Run it

From the folder that holds `examples`:

```sh
examples/shakespeare/fetch.sh
frugl train examples/muon/nanogpt.frugl --seed 0
```

For the AdamW side, set `lr = 4e-3, min_lr = 4e-4` and `eval every 100` in
[../nanogpt/nanogpt.frugl](../nanogpt/nanogpt.frugl) and train it with the same seed.
