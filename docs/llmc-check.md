# Checked against llm.c

This page describes the accuracy check against llm.c's reference numbers
and the speed comparison with llm.c's CPU trainer. The
[README](../README.md) has a summary.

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
in a directory DIR. The check takes about 1.5 minutes and 4.1 GB of memory:

```
FRUGL_LLMC_DIR=DIR cargo test --release -p frugl-train --test llmc -- --ignored --nocapture
```

The llm.c numbers come from `make test_gpt2` and
`OMP_NUM_THREADS=4 ./test_gpt2` at llm.c commit f1e2ace.

## Speed

Speed on the same M4 (GPT-2 124M, batch 4 x 64 tokens, mean time per step
after warmup, on tiny Shakespeare):

| | 4 threads | 1 thread |
|---|---|---|
| llm.c `train_gpt2` | 2,700 ms | 7,678 ms |
| frugl, C backend with its portable GEMM | 2,700 ms | 7,453 ms |
| frugl, C backend with Accelerate | 277 ms | 513 ms |

The first two rows compare like with like: plain C loops against plain C
loops. The 4-thread numbers for llm.c and for frugl with Accelerate are
the median of 3 runs, and the other numbers are one run each. Other jobs
were running on the machine, so treat these as rough. Most of the gap is
the matrix multiply: frugl calls
Accelerate's `cblas_sgemm`, while llm.c's CPU trainer is a readable
reference written in plain C loops. llm.c's numbers come from
`OMP_NUM_THREADS=N ./train_gpt2` at the same commit.

To rerun the frugl rows, put three files in `examples/gpt2-124m`:
`gpt2_124M.bin` and `tiny_shakespeare_train.bin` from the starter pack, and
`TinyStories_val.bin`, which the program evaluates on (the
[guide](guide.md#tinystories) shows how to get it). Then run this with N
set to 4 or 1, and add `--portable-gemm` for the second row:

```
cd examples/gpt2-124m
VECLIB_MAXIMUM_THREADS=N ../../target/release/frugl train gpt2.frugl \
  --data tiny_shakespeare_train.bin --backend c --threads N --steps 20 --warmup 5
```

The line that starts with `after 5 warmup steps` gives the time per step.
It does not count the evaluations.

Without Accelerate, which means everywhere but macOS, frugl takes about as
long as llm.c and about 10 times as long as with Accelerate. The portable
GEMM is plain C99 that the compiler vectorizes. It packs blocks of both
matrices to fit the caches and splits each large product over the thread
pool by tiles of the output. It used to run a single product on one
thread, and then the same runs took 7,875 ms per step on 4 threads and
10,811 ms on 1. It does every multiply and add separately, without fused
multiply-add, so it still matches the interpreter bit for bit. On one M4
core it does about 29 GFLOP/s on GPT-2's matrix shapes.

On the 3.2M-param GPT (`bench/gpt_3m.frugl`), the portable GEMM step
takes 353 ms on 4 threads and 786 ms on 1, down from 778 ms and 812 ms.
The tiny example's matrices are too small to split, so its step time did
not change. The 3.2M numbers are means of 20 steps after 10 warmup steps,
one run each, with other jobs running.
