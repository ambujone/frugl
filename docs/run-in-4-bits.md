# Run an LLM in 8 or 4 bits

<a id="run-a-model-in-8-or-4-bits"></a>
**Llama 3.2 1B takes 1.82 GiB in place of 5.77.** That is with a context of 2048 tokens and weights in 4 bits in place of
32. Add `--weights q4`:

```
frugl chat HuggingFaceTB/SmolLM2-135M-Instruct --weights q4
```

You then chat with SmolLM2-135M-Instruct in 4 bits. `chat`, `serve` and `sample` take the option. So does `frugl plan --sample`, which shows the memory before you download
anything.

<a id="pick-the-format"></a>
## Should you pick 8 bits or 4 bits?

**q8 keeps the quality and q4 costs some.** With frugl Llama 3.2 1B takes 2.39 GiB in q8 and 1.82 GiB in q4:

| `--weights` | Bits for each weight | Memory of Llama 3.2 1B, 2048 tokens | Loss of Llama 3.2 1B | Loss of SmolLM2-135M |
|---|---|---|---|---|
| `f32` | 32 | 5.77 GiB | | |
| `bf16`, the default of `sample` | 16 | 3.47 GiB | 3.320 | 3.350 |
| `q8` | 8.5 | 2.39 GiB | 3.320 | 3.354 |
| `q4` | 4.5 | 1.82 GiB | 3.494 | 3.720 |

Lower is better in a loss. It is the mean over 40 held-out batches of 256 tokens of tiny Shakespeare. A small model loses more to q4.

<a id="how-fast-each-one-is"></a>
## Is an LLM in 4 bits faster?

On a fanless M4 MacBook Air with 16 GB q8 and q4 make frugl faster on Metal. These are tokens per second with SmolLM2-135M:

| Metal | bf16 | q8 | q4 |
|---|---|---|---|
| frugl | 280 | 429 | 539 |
| mlx-lm | 289 | 418 | 565 |

They are medians of 5 rounds of 128 greedy tokens with no other build or test running. The two took turns in the same
rounds, since this laptop slows down as it heats up. On the processor with 4 threads SmolLM2-135M and Llama 3.2 1B stay
within 10% of bf16.

On a Tesla T4 Qwen3-8B with q4 weights generates 28.5 tokens per second in 4,711 MiB of GPU memory. Llama 3.2 1B generates
145 to 150.

**The start.** frugl changes the weights as they load. A run of Llama 3.2 1B that generates one token on the processor
takes this:

| | bf16 | q8 | q4 |
|---|---|---|---|
| time | 3.4 s | 5.4 s | 8.7 s |
| peak of the process | 2.88 GiB | 2.64 GiB | 2.51 GiB |

The process still peaks near the size of the bf16 weight file, since the weights are read whole before they are stored.
[`frugl download --weights q4`](chat.md#download-a-large-model-in-4-bits) changes them once, so each start reads less.

## How bf16 and f32 compare

Most models on Hugging Face come as bf16 and keep their exact values. Weights from an f32 checkpoint are rounded to the
nearest bf16 value. Every op still computes in f32. `--weights f32` keeps the weights in f32, for both `plan --sample` and
`sample`. With bf16 they take half the memory and each new token reads half the bytes.

| SmolLM2-135M on a fanless M4 MacBook Air | bf16 | f32 |
|---|---|---|
| the plan | 264 MiB | 521 MiB |
| the peak on the processor | 372 MB | 640 MB |
| the peak on Metal | 380 MB | 650 MB |
| each new token on the processor | 5.7 ms | 10.1 ms |

These are medians of 3 runs of 40 greedy tokens. Both give the same text.

## How a long context is read

A longer context is read in chunks. Each chunk attends to the KV cache filled so far and to itself. So its attention
scores are a chunk by T in place of T by T. A chunk holds as many tokens as keep one head's scores within 16 MiB, at least
256. A context of up to 2048 tokens is read in one.

| Llama 3.2 1B, context | bf16 | f32 | frugl 0.4.0, all at once in f32 |
|---|---|---|---|
| 256 | 2.34 GiB | 4.64 GiB | |
| 4096 | 3.58 GiB | 5.88 GiB | 9.03 GiB |
| 32768 | 6.31 GiB | | 264.05 GiB |

`frugl sample` runs these models on their own, in the memory of this plan and a 64-byte header. It keeps no optimizer
state. The weights move into that memory one tensor at a time, so they are held once.

## What q8 and q4 store

- **The codes.** Each block of 32 values along the dim that a matmul (a matrix product) sums over gets one bf16 scale. A
  q8 value is a code from -127 to 127 times its scale. A q4 value is a code from -8 to 7 times its scale.
- **Which weights.** Those of every matmul and the token embedding, which is also the output head in these models. Norm
  weights are small and stay bf16. Keeping the embedding at q8 under q4 brought Llama 3.2 1B only to a loss of 3.476, for
  131 MB more. So q4 takes it like the other weights.
- **How they are read.** The matmuls read the codes as they are stored and widen each value where they read it. No weight
  is held in f32.

**On an NVIDIA card** the CUDA backend reads the codes as they are stored when it generates text, in matmuls with at most 8
rows of output. A matmul of more rows, as when it reads a prompt, widens the weights a slice at a time for cuBLAS. The
weights then become f16, which the tensor cores of the GPU multiply faster. So does the matmul's input, as in mixed
precision. Each product is then off by up to 2^-12 of its size. f16 holds every q4 and bf16 weight but rounds a q8 one,
which doubles that.

While a run draws replies to train on, it keeps as many widened weights as fit in the memory of the training step. It uses
them again for each token.
