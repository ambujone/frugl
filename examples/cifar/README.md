# A CNN for color photos

This small CNN names what is on 71.5% of the 10,000 test photos of CIFAR-10 after
about two minutes of training on a CPU. The same model in PyTorch also reaches 71.5%.
All numbers here are from ten seeds with 3,000 steps of 64 photos.

[cifar.frugl](cifar.frugl) holds the whole program on one page: three convolutions, two
linear layers, AdamW and the training. It has 554,474 weights.

## Against PyTorch

[reference.py](reference.py) is the model in PyTorch with the same steps, batch size,
learning rates and weight decay. Seeds 0 to 9 on each side, with 32-bit numbers, on the
same computer:

| | Mean | Lowest seed | Highest seed |
|---|---|---|---|
| frugl, right of 10,000 test photos | 7,148 | 7,056 | 7,232 |
| PyTorch 2.15.0, right of 10,000 test photos | 7,146 | 7,084 | 7,301 |

With frugl 0.5.13 a run in PyTorch took about two thirds of the time of frugl, which
multiplied its matrices with OpenBLAS here. Later versions train it faster on an
x86-64 CPU under Linux.

Each side draws its own random weights and batches from the seed. From the same weights
and on the same batch both give the same losses: a
[test](https://github.com/ambujone/frugl/blob/main/crates/frugl-train/tests/cifar.rs)
trains the program at a small size for 8 steps and compares each loss with PyTorch.

## Run it

From the folder that holds `examples`:

```sh
python3 examples/cifar/cifar.py
frugl train examples/cifar/cifar.frugl --seed 0 --save cifar.ck
sed 's/^const B = 64/const B = 1/' examples/cifar/cifar.frugl > examples/cifar/one.frugl
frugl score examples/cifar/one.frugl --load cifar.ck --no-untrained
```

The first command downloads CIFAR-10 (170 MB) and writes its photos as text. The third
makes a copy of the program that reads one photo at a time, which `frugl score` runs
fastest. The other side needs PyTorch and takes the seed:

```sh
python3 examples/cifar/reference.py 0
```

## The kinds

Each line of `train.txt` and `test.txt` is a photo and the number of its kind:

| 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|
| airplane | automobile | bird | cat | deer | dog | frog | horse | ship | truck |

The photos are the [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) set by Alex
Krizhevsky, Vinod Nair and Geoffrey Hinton.
