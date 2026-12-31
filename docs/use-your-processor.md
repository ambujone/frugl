# Train a small LLM on a CPU

<a id="use-your-processor"></a>
**You train without a graphics card: a GPT with 3.2 million params takes 31 ms a step on a MacBook Air.** That is with 4
threads. The processor is what frugl uses if you give no `--backend`. Run this in the folder that
[holds `examples`](install.md#get-the-examples):

```
frugl train examples/tiny/tiny.frugl
```

A step of this tiny GPT took 0.47 ms on one thread of that MacBook Air.

## Set the number of threads

Add `--threads 4` or set `FRUGL_THREADS`. frugl runs large kernels on a thread pool. With the portable GEMM, its own
matrix product, the results are the same bits for any number of threads.

## Pick the matrix library

A GEMM is a matrix product. The library that computes it decides most of the speed. `FRUGL_BLAS` picks it:

| `FRUGL_BLAS` | What computes |
|---|---|
| `auto` | Accelerate on macOS. OpenBLAS on Linux if you installed it |
| `portable` | frugl itself, with the same bits for any number of threads |
| `accelerate` | Apple's library, on macOS |
| `openblas` | OpenBLAS. The name of another CBLAS library to link works too |

On Debian and Ubuntu OpenBLAS is the package `libopenblas-dev`. Accelerate and OpenBLAS do not promise the same bits for
any number of threads.

- **Threads.** frugl sets OpenBLAS to one thread and splits large matrix products over its own pool. So `--threads` and
  `FRUGL_THREADS` apply and `OPENBLAS_NUM_THREADS` has no effect.
- **AMX.** Some processors multiply bf16 weights in tiles, such as an Intel Xeon of the 4th generation or later. frugl
  uses the tiles on x86-64 Linux with OpenBLAS. That needs no flag: the program asks the processor itself. It needs GCC
  11 or Clang 12.
- **Few rows.** A matrix product of at most 8 rows whose second matrix is transposed and whose first is not does not go to
  OpenBLAS if you have a C compiler. An example is a linear layer on the one token of a generation step. frugl computes it
  as dot products and splits its columns over the pool. Other products of few rows, such as attention over the cached
  values, go to OpenBLAS.
- **No C compiler.** frugl then loads Accelerate or OpenBLAS itself. There `FRUGL_BLAS` is `auto`, `portable`,
  `accelerate` on macOS or `openblas` on Linux.

<a id="on-a-mac"></a>
## The times on a MacBook Air

Measured on a fanless MacBook Air (M4, 16 GB) on one thread:

| Model | frugl, C backend |
|---|---|
| GPT, 3.2M params, batch 16x64 | 56 ms/step, 231 MB |
| tiny GPT, 27k params, batch 8x16 | 0.47 ms/step, 23 MB |

With 4 threads the 3.2M-param GPT takes 31 ms/step.

The times are in float32 and the median of 5 runs after 10 warmup steps, or 7 runs of 2,000 steps for the tiny model.
Memory is the max RSS (resident set size: the most memory the process held) that `/usr/bin/time -l` reports.

To rerun them take `frugl train <program> --backend c --warmup 10 --threads 1` under `VECLIB_MAXIMUM_THREADS=1
/usr/bin/time -l`. Add `--steps 2000` for the tiny model. The programs are `examples/tiny/tiny.frugl` and
`bench/gpt_3m.frugl`.

For GPT-2 124M at batch 16x256, [memory-planning.md](memory-measured.md#measured-against-pytorch) compares the peak memory
of real runs with frugl's plans and with PyTorch.
