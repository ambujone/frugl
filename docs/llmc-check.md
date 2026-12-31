# Checked against llm.c

This page describes the accuracy check against llm.c's reference numbers
and the speed comparison with llm.c's CPU trainer. The
[benchmarks](benchmarks.md) have the other speed results.

## Accuracy

`crates/frugl-train/tests/llmc.rs` runs the check that llm.c's
`test_gpt2.c` runs on llm.c's own CPU trainer. It loads the GPT-2 124M
weights into `examples/gpt2-124m/gpt2.frugl` and reads llm.c's debug
state: a batch of 4x64 tokens with the logits, loss and gradients that
PyTorch computes for it. Then it trains 10 AdamW steps on that batch (lr
1e-4, weight decay 0.01) and compares the losses with the 10 that
`test_gpt2.c` lists. The largest differences from PyTorch's values, next
to llm.c's own on the same machine:

| | frugl, C backend | llm.c `test_gpt2` |
|---|---|---|
| logits | 7.2e-4 | 1.3e-3 |
| loss at step 0 | 1.9e-6 | 6.0e-6 |
| gradients | 3.2e-4 | 3.4e-4 |
| losses of the 10 steps | 1.2e-4 | 1.5e-4 |

`test_gpt2.c` accepts 1e-2 for the logits and losses and 2e-2 for the
gradients. The interpreter gets the logits within 1.7e-3 and the loss
within 2.9e-6. frugl reads the gradients from AdamW's first moment after
one step with b1 = 0, which equals the gradient.

The first run of this check found the loss 1.2e-4 off, 20 times further
than llm.c. Softmax added the exponentials of a 50,257-wide row one at a
time to an f32 sum, so the many small ones rounded away. Both backends
now add them in f64.

To rerun, put `gpt2_124M.bin` and `gpt2_124M_debug_state.bin` from the
[llmc starter pack](https://huggingface.co/datasets/karpathy/llmc-starter-pack)
in a directory DIR. The check takes about 1.5 minutes and 4.1 GB of memory. Run it after
`git clone --depth 1 https://github.com/ambujone/frugl && cd frugl`:

```
FRUGL_LLMC_DIR=DIR cargo test --release -p frugl-train --test all llmc:: -- --ignored --nocapture
```

The llm.c numbers come from `make test_gpt2` and
`OMP_NUM_THREADS=4 ./test_gpt2` at llm.c commit f1e2ace.

## Speed

Speed of GPT-2 124M at batch 4 x 64 tokens on tiny Shakespeare, on a
fanless MacBook Air (M4, 16 GB). Each number is the mean time per step
after warmup:

| | 4 threads | 1 thread |
|---|---|---|
| llm.c `train_gpt2` | 2,700 ms | 7,678 ms |
| frugl, C backend with its portable GEMM | 2,700 ms | 7,453 ms |
| frugl, C backend with Accelerate | 269 ms | 502 ms |

The first two rows compare like with like: plain C loops against plain C
loops. They are older numbers: the 4-thread llm.c number is the median of
3 runs and the others are one run each. Other jobs were running on the
machine, so treat them as rough. The Accelerate row was measured again on
2026-12-06, each run waiting for the 1-minute load average to fall below
2.5. It is the median of 4 runs on 4 threads and 3 runs on 1 thread, each
the mean of 35 steps after 5 warmup steps. Most of the gap between the
rows is the matrix multiply: frugl calls Accelerate's `cblas_sgemm`, while
llm.c's CPU trainer is a readable reference written in plain C loops.
llm.c's numbers come from `OMP_NUM_THREADS=N ./train_gpt2` at the same
commit.

On the same Mac's GPU (`--backend metal`), the step takes 178 ms with
frugl's tiled GEMM kernel and 137 ms with `--gemm mps`, against 268 ms for
the C backend with its default threads, in runs taken with the Accelerate
row.

To rerun the frugl rows, put three files in `examples/gpt2-124m`:
`gpt2_124M.bin` and `tiny_shakespeare_train.bin` from the starter pack, and
`TinyStories_val.bin`, which the program evaluates on (the
[guide](train-from-scratch.md#tinystories) shows how to get it). Then run this with N
set to 4 or 1 and add `--portable-gemm` for the second row:

```
cd examples/gpt2-124m
VECLIB_MAXIMUM_THREADS=N ../../target/release/frugl train gpt2.frugl \
  --data tiny_shakespeare_train.bin --backend c --threads N --steps 20 --warmup 5
```

The line that starts with `after 5 warmup steps` gives the time per step.
It does not count the evaluations.

On Linux frugl uses OpenBLAS in place of Accelerate when it is installed.
Without either it uses its portable GEMM, plain C99 that the compiler
vectorizes, and takes about as long as llm.c. It packs blocks of both
matrices to fit the caches and splits each large product over the thread
pool by tiles of the output. It used to run a single product on one
thread and then the same runs took 7,875 ms per step on 4 threads and
10,811 ms on 1. It does every multiply and add separately, without fused
multiply-add, so it still matches the interpreter bit for bit. On one M4
core it does about 29 GFLOP/s on GPT-2's matrix shapes.

On the 3.2M-param GPT (`bench/gpt_3m.frugl`), the portable GEMM step
takes 129 ms on 4 threads and 398 ms on 1, against 31 ms and 56 ms with
Accelerate. These are medians of 3 runs, each the mean of 20 steps after
10 warmup steps. The tiny example's matrices are too small to split over
the threads.
