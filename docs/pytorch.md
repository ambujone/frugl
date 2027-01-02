# Train a PyTorch model in less memory: give frugl the limit

**A GPT that took PyTorch 3.7 GiB trains in 1.6 GiB with the same losses, and two lines of its script change.** You say
how much memory the training may take. frugl tells you before the first step what it will take and stays under it. This
[needs the newest code](install.md#the-newest-code), which the second line builds in about two minutes:

```
pip install torch==2.16.0
pip install --force-reinstall git+https://github.com/ambujone/frugl
curl -fLO https://raw.githubusercontent.com/ambujone/frugl/main/examples/pytorch/train.py
python train.py --budget 900MiB
```

```
frugl: the step takes 896.51 MiB instead of 3.18 GiB and computes 19.7% more
step 1: loss 5.7016, 6.5 s
step 2: loss 4.1665, 3.9 s
...
The whole program took at most 1.60 GiB of memory.
```

`python train.py` runs the same script in PyTorch alone. It prints the same losses and takes 3.71 GiB. The budget is for
the training step. Python and PyTorch themselves take the rest of the 1.60 GiB.

You need Linux, a C compiler and [Rust](https://rustup.rs) for the install. The training runs on your processor.

## Change your own script

Put these two lines after the one that makes your model. The rest stays as it is: your data, your loss, your optimizer
and your loop.

```python
import frugl
model = frugl.compile(model, budget="2GiB")
```

Start your script. At the first step frugl compiles it, which takes some seconds, and prints what the step takes. Write a
budget as `"900MiB"` or `"2GiB"`. Leave 1 GiB more free on your computer for Python, PyTorch and your data.

**What is the least that your model can train in?** Write a budget that is far too small, such as `"1MiB"`. The error
says it before any training:

```
MemoryError: the step does not fit in 1.00 MiB. The least that frugl found is 896.51 MiB. 188.73 MiB of it are the
weights, the gradients and the optimizer. Use a larger budget or a smaller batch
```

**What counts:** the weights, the gradients, the state of your optimizer, the batch and all that the forward and the
backward pass need in between. For a loss outside of the model frugl counts what a usual one takes, such as a cross
entropy. Does yours do more, such as a focal loss? Give it to frugl too and it counts every byte:

```python
step = frugl.compile(lambda x, y: my_loss(model(x), y), budget="2GiB")
step(x, y).backward()
```

## What real scripts took

These are public training scripts with the model sizes of their authors. Each got two new lines, a budget of 0.6 of the
memory that PyTorch took and made-up data. The first loss of each was that of PyTorch to five digits. In the three image
models later losses move apart as rounding adds up. PyTorch alone does that too when a weight changes in its last bit.

Less memory can cost time. Most of these took at most 1.5 times as long for a step and the Transformer took 3 times as
long.

| Script | What it trains | PyTorch | With frugl |
|---|---|---|---|
| [nanoGPT](https://github.com/karpathy/nanoGPT) | GPT on characters, batch 64 | 4,596 MiB | 2,676 MiB |
| [minGPT](https://github.com/karpathy/minGPT) | chargpt, batch 64 | 1,601 MiB | 931 MiB |
| [nanochat](https://github.com/karpathy/nanochat) | 6 layers, batch 32 | 3,557 MiB | 1,930 MiB |
| [transformers](https://github.com/huggingface/transformers) | `run_clm_no_trainer.py`, GPT-2 124M, batch 2 | 8,702 MiB | 5,190 MiB |
| [timm](https://github.com/huggingface/pytorch-image-models) | ResNet-50, batch 32 | 2,854 MiB | 1,418 MiB |
| [GPT2-Chinese](https://github.com/Morizeyao/GPT2-Chinese) | small, batch 2 | 6,332 MiB | 3,600 MiB |
| [BERT-pytorch](https://github.com/codertimo/BERT-pytorch) | batch 64 | 771 MiB | 402 MiB |
| [Transformer](https://github.com/jadore801120/attention-is-all-you-need-pytorch) | translation, batch 256 | 2,840 MiB | 1,687 MiB |
| [Pytorch-UNet](https://github.com/milesial/Pytorch-UNet) | batch 1, half size | 3,720 MiB | 2,105 MiB |
| [pytorch-cifar](https://github.com/kuangliu/pytorch-cifar) | batch 128 | 1,362 MiB | 742 MiB |

## Lines that help frugl

| Your script | Write |
|---|---|
| adds up the gradients of several batches before a step | `frugl.compile(model, budget="2GiB", accumulate=True)` |
| trains in float64 | `model.float()` and the same for the batch |
| uses `torch.compile` | `frugl.compile` in its place |
| uses `torch.autocast` | leave it out, as frugl trains in float32 |
| has a model or batch on a graphics card | `model.to("cpu")` and the same for the batch |
| has a smaller last batch | `drop_last=True` in the `DataLoader`. Each new shape is compiled and planned on its own |
| makes its optimizer after the first step | make it before, so that frugl counts it |

Your validation under `torch.no_grad()` runs in PyTorch as before. `model.state_dict()` has the names of your own model,
so you load a saved file with and without frugl.

`frugl.summary()` gives the same numbers to your script, in bytes: `promised`, `without_budget`, `working` and
`more_work`.

## When frugl stops with an error

frugl stops at an operation that it does not have. The error names it and the line of your script:

```
NotImplementedError: frugl cannot run `aten._linalg_svd.default` yet: frugl has no such operation
  train.py:44: return torch.linalg.svd(z)[1]
```

Write that line in another way or leave it out of the model that you give to `frugl.compile`. The model has to be one
graph, as with `torch.compile(model, fullgraph=True)`. So an `if` on the value of a tensor goes outside of it.

Did your script stop at something else? [Open an issue](https://github.com/ambujone/frugl/issues) with the error. It has
all that we need to add the operation.

## How it keeps the limit

PyTorch gives frugl the graph of the forward and the backward pass. frugl plans where each value is in memory. If that is
over your budget it drops some values and computes them again when the backward pass needs them. Your random numbers, such
as those of dropout, come from PyTorch, so a run with the same seed is the same run. The planner is [the one that frugl
has for its own programs](how-the-planner-works.md).
