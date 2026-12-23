# nanoGPT in 58 lines

You can read and change a whole GPT with its training in one file of 58 lines. It learns
Shakespeare one character at a time and matches Karpathy's
[nanoGPT](https://github.com/karpathy/nanoGPT): from the same start the loss stays within
0.0000033 for all 2,000 steps. Train it on your CPU from the folder that holds `examples`:

```sh
examples/shakespeare/fetch.sh
frugl train examples/nanogpt/nanogpt.frugl --seed 0 --save nanogpt.ck
frugl sample examples/nanogpt/nanogpt.frugl --load nanogpt.ck --prompt "ROMEO:" --tokens 400
```

Then open [nanogpt.frugl](nanogpt.frugl), change a line and train again.

It has the AdamW of nanoGPT, its learning rate schedule and its gradient clipping. The
settings are those that nanoGPT's README gives for a CPU: 4 layers, 4 heads, 128
channels, 64 characters, batches of 12, no dropout and 2,000 steps. The program was
written for frugl and holds no code from nanoGPT.

## Does it match?

Yes. From the same weights and on the same batches the loss of frugl stays within
0.0000033 of the loss of nanoGPT for all 2,000 steps. After them no weight differs by
more than 0.0000071. This was one run of the C backend with OpenBLAS against
PyTorch 2.16.0 in 32 bits.

With its own random weights and batches each side gives other numbers for each seed.
These are the means of seeds 0 to 9 with the lowest and the highest seed:

| Step | Train, nanoGPT | Train, frugl | Validation, nanoGPT | Validation, frugl |
|---|---|---|---|---|
| 250 | 2.442 (2.424 to 2.460) | 2.435 (2.423 to 2.455) | 2.444 (2.426 to 2.470) | 2.438 (2.426 to 2.464) |
| 500 | 2.279 (2.253 to 2.300) | 2.281 (2.266 to 2.302) | 2.296 (2.273 to 2.312) | 2.298 (2.284 to 2.325) |
| 750 | 2.128 (2.104 to 2.147) | 2.128 (2.112 to 2.145) | 2.162 (2.146 to 2.184) | 2.165 (2.148 to 2.184) |
| 1000 | 2.012 (1.999 to 2.029) | 2.009 (1.996 to 2.025) | 2.072 (2.060 to 2.086) | 2.074 (2.057 to 2.093) |
| 1250 | 1.924 (1.912 to 1.931) | 1.921 (1.912 to 1.933) | 2.008 (1.996 to 2.014) | 2.010 (1.980 to 2.031) |
| 1500 | 1.851 (1.840 to 1.866) | 1.850 (1.840 to 1.858) | 1.960 (1.952 to 1.977) | 1.960 (1.945 to 1.983) |
| 1750 | 1.806 (1.789 to 1.817) | 1.802 (1.788 to 1.810) | 1.924 (1.915 to 1.934) | 1.926 (1.909 to 1.948) |
| 2000 | 1.778 (1.771 to 1.789) | 1.776 (1.764 to 1.783) | 1.904 (1.891 to 1.917) | 1.907 (1.892 to 1.923) |

Every mean of frugl lies inside the range of nanoGPT's seeds. Single seeds go past
either end of it by up to 0.017.

Use ten seeds to compare the two. With seeds 0 to 2 alone the train loss of frugl was
up to 0.021 lower and outside the range of nanoGPT at 7 of the 8 steps. Part of that
is the measurement. Both sides use 200 batches. nanoGPT draws them at random and
frugl spreads them evenly over the text. On the training text the windows of frugl are
a little easier. At step 2,000 they read about 0.004 lower than the whole text for the
models of both sides.

## Lines of code

Lines without comments, docstrings and blank lines:

| Part | nanoGPT | Of these run here | frugl |
|---|---|---|---|
| Model | 221 (`model.py`) | 145 | 32 |
| Optimizer, schedule and training | 232 (`train.py`) | 173 | 23 |
| Settings | 22 (`train_shakespeare_char.py`) | 22 | 3 |
| **All** | **475** | **340** | **58** |

The fair count is 58 against 340. The second column leaves out the lines that this run
never reaches, since nanoGPT also loads GPT-2, trains on several GPUs and writes
checkpoints. `model.py` also makes the optimizer. In frugl `linear` and `attention` are
[parts that come with it](https://github.com/ambujone/frugl/blob/main/docs/language.md#parts-that-come-with-frugl)
(10 more lines). The `frugl` command has the training loop, the reading of the data and
the checkpoints.

## Details that have to match

- The GELU is the exact one of `nn.GELU()`. The `gelu` that comes with frugl is the tanh
  form of GPT-2, so the program writes its own.
- The embedding is also the output layer.
- The weights that write into the residual stream start `sqrt(2 * layers)` times smaller.
- Weight decay skips the LayerNorm weights and nothing else. There are no biases.
- The step number `t` of frugl starts at 1 and that of nanoGPT at 0.

A [test](https://github.com/ambujone/frugl/blob/main/crates/frugl-train/tests/nanogpt.rs)
trains the program at a small size and compares each loss with nanoGPT's own model. It
also checks that a change of the GELU, the weight decay, the clipping, the schedule or a
beta shows.

## Run both sides

`frugl train` prints the validation loss. For the train loss change `on val` to `on train` in the
`eval` line. The training stays the same.

The other side is nanoGPT at commit 3adf61e. Its seed is fixed in `train.py`, so change
the 1337 there for each run:

```sh
python data/shakespeare_char/prepare.py
python train.py config/train_shakespeare_char.py --device=cpu --compile=False --block_size=64 --batch_size=12 --n_layer=4 --n_head=4 --n_embd=128 --max_iters=2000 --lr_decay_iters=2000 --dropout=0.0
```
