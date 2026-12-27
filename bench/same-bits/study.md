# Same bits on an NVIDIA card and on the processor: the study

Verdict: **STOP at Mark 1.** By the count of instructions a tiny GPT step with
defined bits costs 1.105 times today's step on the processor, and the mark
is 1.1. The marks are in [marks.md](marks.md), committed before the count.

Everything here ran on one cloud machine: an Intel Xeon at 2.10 GHz with
AVX-512, AVX2 and FMA, 4 cores, Ubuntu 24.04, GCC 13.3, Clang and OpenBLAS
0.3.26. No timing of this machine is in this file.

**Nothing of this study ran on a GPU.** The times of today's step on a T4 were
measured earlier and come from the repository's CHANGELOG. Every T4 number for
defined bits is an estimate from them and from counted launches. The CUDA
matrix product ran on the processor as C.

## Where the CUDA step and the C step differ

The step of `examples/tiny/tiny.frugl` and a LoRA step of a Qwen3 model, op
by op. "Same today" means the two backends already give the same bits for
it, by the code that both include or by IEEE 754.

| Operation | C step today | CUDA step today | One definition for both | Cost on the processor | Cost on a T4 |
|---|---|---|---|---|---|
| f32 matrix products | OpenBLAS or Accelerate, each with its own blocking, or the portable GEMM: one chain over k with a multiply and an add | cuBLAS, whose kernel and split of k depend on the card, the shape and the version. GEMV kernels for few rows. Adds and scales fused into the GEMM | One chain over k from 0, or from beta times C, with one fused multiply-add per product and alpha applied to A. The schedule of the C step, without fused adds and scales | The portable GEMM with FMA: 7.75 M against 7.01 M instructions a step with OpenBLAS (table below) | Own kernel below. The same work as cuBLAS for the tiny shapes, about 3 us more for each of the 13 with k = 128 |
| f16 matrix products on tensor cores (`--matmul f16`, LoRA on frozen weights) | none | `cublasGemmEx`, HMMA | none exists: NVIDIA does not document the order and rounding of the sums inside HMMA | none | f32 products: a rank-16 LoRA step of Qwen3-0.6B took 433 ms in f32 against 217 ms on a T4 (CHANGELOG). 2.0 times |
| Sums and maxima in loops (norms, softmax, loss, bias gradients) | one value after another, per output | a row split over threads with a stride, then folded in groups of 16. Columns over warps | the order of the C step | none | one thread per output: about 1 to 6 us more for each of the 14 column sums, and 74 more launches if kernels are not joined (table below) |
| Sums in f64 (sum of exp in softmax and loss) | f64, one after another | f64, split as above | as above | none | as above |
| Scatter add (gradient of the token table) | rows one after another | rows split into parts, then the parts added | rows one after another, per column | none | one thread per column, about 1 to 6 us |
| Contraction of a multiply and an add | `-ffp-contract=off` | `--fmad=false` | Same today | none | none |
| exp | frugl's own f32 exp on x86-64 Linux, the C library elsewhere | CUDA `expf` | `frugl_same_expf`: double with adds, multiplies and divides, rounded once | 15.9 against 6.2 instructions a value in a vector loop with AVX2 | double runs at 1/32 of the f32 rate: at most about 3 us a step for the tiny GPT |
| log, pow | the C library, and glibc picks another `logf` without FMA | CUDA `logf`, `powf` | `frugl_same_logf`, `frugl_same_powf` | small: about 128 logs and 2 powers a step | small |
| sin, cos (RoPE of a Qwen3 LoRA step) | the C library | CUDA `sinf`, `cosf` | `frugl_same_sinf`, `frugl_same_cosf` with an exact reduction by 2/pi | small: tables of the positions | small |
| tanh (GELU) | `frugl_tanhf` | the same `frugl_tanhf` | Same today | none | none |
| sqrt, 1/sqrt, division | IEEE | IEEE: NVRTC and nvcc round them correctly unless told not to | Same today | none | none |
| max, min | `frugl_maxf` | `fmaxf` | Same today in value. A NaN may have another payload, which the marks allow | none | none |
| bf16 and int8 stores, f16 conversion | shared integer code | the same code, `cvt.rn` for f16 | Same today. The f16 rounding of the card needs a card to check | none | none |
| Flushing of tiny numbers | no flush by default | no flush by default (`-ftz=false`) | Same today | none | none |
| Atomic adds | none | none in floats. `atomicMax` on unsigned ints for the f16 scale | Same today | none | none |
| Dropout bits | Philox in integers | the same code | Same today | none | none |

LoRA fails on the T4 by itself: its speed comes from f16 products on tensor
cores, which have no definition, and a step with f32 products takes 2.0 times
as long. The 475 ms in the guide also hold slower small sums, which defined
bits do not need.
The rest of the study is about the tiny GPT step in f32.

## The matrix product on both sides

Both compute each value of C as one chain of fused multiply-adds over k in
ascending order. The code is in [kernels.diff](kernels.diff), against
commit a5e488fe4. It is not applied: frugl has no such option.

**C, AVX2 and FMA.** The portable GEMM keeps its packing and blocking. Its
micro-kernel of 6 rows by 16 columns does this for each value of k, as GCC
13 compiles it: 2 loads of B, 6 broadcasts of A, 12 `vfmadd231ps` and 4
instructions of the loop. That is 24 instructions for 192 flops. Two FMA
units do the 12 in 6 clocks, so the kernel can reach 32 flops a clock per
core, the peak of an AVX2 core. It reads 88 bytes from L1 per value of k.
The portable GEMM of today needs 36 instructions for the same work, with a
multiply and an add in place of each FMA. With AVX-512 the kernel is 12 by
32 and twice as wide.

**CUDA, T4.** `frugl_cuda_chain_k`: a block of 128 threads computes 64 x 64
values of C, each thread 4 rows by 8 columns, from tiles of 16 values of k
in shared memory. For each value of k a thread runs 32 FFMA and 12 loads
from shared memory, which do not conflict. 32 of 44 instructions are FFMA,
and the FFMA pipe, not the issue of instructions, sets the speed. A tile of
16 values of k reads 8 KiB from L2 or memory for 131,072 flops: 16 flops a
byte. The thread keeps 32 sums in registers, the block 8.3 KiB in shared
memory. A T4 does 8.1 TFLOPS in f32 at its peak clock. The tiny shapes are
too small to come near it: each runs in a few blocks and the launch takes
longer than the work.

**Bits, checked on the processor.** [check.c](check.c) runs the CUDA kernel
as C (the emulation of `frugl_cuda.h`), the C GEMM with `FRUGL_SAME_BITS`
and a plain loop of `fmaf`. Over 300 random GEMMs of up to 150 x 150 x 300,
in up to 3 batches, with 0, -0, subnormal and huge inputs, and infinite and
NaN ones in half of them, all 3,250,998 values were the same, with the
threads in order and in reverse. 1,666,199 of them were finite. The C GEMM alone was also checked with GCC and Clang, each with
AVX-512, with AVX2 and FMA, and with plain x86-64 (`fmaf` from the C
library).

**Math functions.** Over all 2^32 inputs the C functions of kernels.diff
give the bits of a Rust copy, written again from their description, and
their largest errors are:

| Function | Same functions | glibc 2.39 |
|---|---|---|
| exp | 0.5000 ulp (16 inputs above 0.5) | 0.5016 ulp |
| log | 0.5000 ulp | 0.8177 ulp |
| sin, cos | 0.5000 ulp | 0.5607 ulp |
| pow, 10^8 pairs | 0.5000 ulp | 0.7667 ulp |

They did not become the processor's default: a tiny training run with them
in place of today's functions was 7.9% slower, and the condition was at most
5%.

## The count for the tiny GPT step

**Processor.** `frugl build examples/tiny/tiny.frugl --emit-main`, compiled
with GCC 13 and the flags of `frugl train` (`-O2 -ffp-contract=off
-fno-math-errno -fno-trapping-math -fno-builtin-powf -DFRUGL_CHUNK=64
-ftree-vectorize -fvect-cost-model=cheap`) but `-march=haswell` in place of
`-march=native`, because valgrind does not run AVX-512. One thread,
OpenBLAS held to its Haswell kernels, the inputs of the driver, which are
zeros. Instructions of one step, from valgrind's count of 12 steps minus
that of 2 steps:

| Build | Instructions a step | Against today |
|---|---|---|
| Today: OpenBLAS | 7,010,273 | 1.000 |
| Today without a BLAS library: portable GEMM | 8,896,830 | 1.269 |
| Defined bits: portable GEMM with FMA, same functions | 7,749,424 | **1.105** |

Flops and memory are the same in all three. Most of the difference is in
the GEMMs: 4.92 M instructions a step in the portable GEMM with FMA against
4.00 M in the kernels and copies of OpenBLAS, for these small shapes. The
loop kernels, with exp, run 2.25 M against 2.01 M. Mark 1 asks for at most
1.1. **Missed.** A review of this patch counted again: without the two
vector flags GCC gives 1.108 and Clang 18 gives 1.234. The count with
AVX-512, the `-march=native` of this machine, was not made.

**T4.** Today's step took 0.503 ms (CHANGELOG, median of 5 runs of 40,000
steps) in 108 launches: 40 cuBLAS GEMMs and 68 loop kernels. That is 4.7 us
a launch, so the step waits on launches. With defined bits the schedule of
the C step has 39 GEMMs. Two ways to run the loops:

| Way | Launches | Estimate, not measured |
|---|---|---|
| Kernels joined as today, each sum by one thread of its row | 107 | 0.54 to 0.62 ms: 1.08 to 1.23 times |
| Kernels not joined | 182 | about 0.85 to 0.95 ms: 1.7 to 1.9 times |

The range comes from how long one thread takes over 128 values in L2, which
a card has to show. Joined as today, the step meets the mark of 1.5 by this
estimate.

## What a card has to show

- That `fmaf` in NVRTC and nvcc with `--fmad=false` gives an FFMA with one
  rounding, and that no other product or sum is fused.
- That `cvt.rn.f16.f32`, `sqrtf` and the division round as IEEE 754 says.
- How long the launches and the sums of one thread take: the T4 rows of
  the count.
- The bits of the 200 steps of Mark 3.
