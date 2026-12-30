# The grade of a wine from a table of numbers

This small model guesses the grade from 0 to 10 that tasters gave a wine. It reads
eleven measurements, such as acidity and alcohol, and whether the wine is red. The
[program](wine.frugl) reads them as two named columns, `x` and `y`.

On 1,024 wines that it never saw its mean squared error is 0.505. To always guess
the mean grade gives 0.811 and a straight line through the twelve numbers 0.543.

## Against PyTorch

[reference.py](reference.py) is the model in PyTorch with the same steps, batch size,
learning rate and weight decay. Seeds 0 to 9 on each side, with 32-bit numbers:

| Mean squared error on 1,024 test wines | Mean | Lowest seed | Highest seed |
|---|---|---|---|
| frugl | 0.505 | 0.493 | 0.534 |
| PyTorch 2.16.0 | 0.504 | 0.488 | 0.534 |

Each side draws its own random weights and batches from the seed. From the same weights
and on the same rows both give the same losses: a
[test](https://github.com/ambujone/frugl/blob/main/crates/frugl-train/tests/wine.rs)
trains the program at a small size for 8 steps and compares each loss with PyTorch.

## Run it

On Ubuntu and Debian [prepare `pip`](https://github.com/ambujone/frugl/blob/main/docs/train-on-numbers.md#your-own-columns) once.
From the folder that holds `examples`:

```sh
pip install numpy safetensors
python3 examples/wine/wine.py
frugl train examples/wine/wine.frugl --seed 0 --save wine.ck
```

The second command downloads the wines and writes `train.safetensors` and
`test.safetensors`. `val` at step 2000 is the error on the test wines. The other
side needs PyTorch and takes the seed:

```sh
python3 examples/wine/reference.py 0
```

To train on a table of your own write your arrays in the same way, as the last lines of
[wine.py](wine.py) do. The
[guide](https://github.com/ambujone/frugl/blob/main/docs/train-on-numbers.md#your-own-columns) has
the columns and the loss of nine other tasks.

The wines are the [Wine Quality](https://archive.ics.uci.edu/dataset/186/wine+quality)
set by Paulo Cortez, António Cerdeira, Fernando Almeida, Telmo Matos and José Reis,
under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). `wine.py` leaves out
the wines that are in it more than once.
