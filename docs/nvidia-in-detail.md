# Train an LLM faster on your NVIDIA card

<a id="nvidia-cards-in-detail"></a>
**You train with frozen weights in 16 bits and a LoRA step of Qwen3-0.6B takes 217 ms in place of 475 on a Tesla T4.** frugl does that by itself.
This page says what it does on your card, which numbers it keeps in 16 bits and which option changes that. To set up
the card start with [Use your graphics card](use-your-graphics-card.md#cuda).

## Pick an option

| You want to | Add |
|---|---|
| use less memory | `--budget 13GiB` |
| train a model whose weights all train faster | `--matmul f16` |
| keep every value of a LoRA step in 32 bits | `--matmul f32` |
| keep the frozen weights and their matmuls in 32 bits | `--weights f32` |
| keep the frozen weights in bf16 | `--weights bf16` |
| start sooner, without a text now and then | `--sample 0` |

`--portable-gemm` and `--threads` do not apply on the card.

## Where frugl finds the compiler

frugl needs NVIDIA's compiler for the GPU and cuBLAS, the library for matrix products. The package
`nvidia-cublas-cu12` brings both and takes 1.1 GB on the disk. frugl looks for it here, in this order:

1. in the `python3` next to the `frugl` command, as in a virtual environment
2. in `~/.frugl-cuda`
3. in the `python3` on the `PATH`

PyTorch for CUDA installs the same packages. An environment that has it needs no other one.

Do you have `nvcc` from the CUDA toolkit on the `PATH`? Then frugl uses the toolkit and needs no Python. The toolkit's
NVRTC compiles the kernels. It has to be version 13.0 or newer. frugl supports the Turing generation and newer cards.
A patch for older ones is welcome.

## Why the second start is faster

frugl starts faster the second time because it keeps the compiled kernels on your disk. Kernels are the programs that
run on the card.
They compile in several parts. One part runs per CPU and at most 6 run at once.
`FRUGL_JOBS` sets another number. After you edit your program only the kernels that the edit changed compile again. The
others come from `~/.cache/frugl`, which keeps the ones used last.

The models that write text compile while the step trains. With `--sample 0` they do not compile at all.

## How much memory a step takes

Before it compiles, `frugl train --backend cuda` compares the plan with the memory that other programs leave free.

- **The step fits.** It runs as planned. If it leaves CUDA less than 512 MiB, a note names a `--budget` that leaves
  more.
- **It does not fit and you gave no budget.** frugl plans the step for what is free and prints the budget it took.
- **It does not fit and you gave a budget.** The run stops. The error names a `--budget` that fits, or the smallest
  plan if none does. A `budget` in the program counts like the option.

With `--devices` the card with the least free memory counts.

**What the plan counts.** Some matmuls (matrix products) widen frozen weights or round an activation to f16. That takes
memory outside the arena, the block that holds the step. `frugl train --backend cuda` and `frugl plan --backend cuda`
count it in the plan and in `--budget`. The arena gets the rest. The gradient of the logits is part of the arena. It
takes 2 bytes for each logit of a batch when the LM head is frozen in bf16, f16 or q4.

**What CUDA takes on top.** The last line of the plan adds 512 MiB for its context, cuBLAS and the code of the kernels.
No budget counts that, so leave it free when you set one. Cards peaked 125 to 140 MiB above the rest on a T4, 255 to
280 MiB on an A10 and about 420 MiB on an L40S. `frugl serve` counts neither.

**Long texts.** Give a `--budget`. The plan then computes the scores of attention again in the backward pass and does
not keep them. The kernels of attention run for some of the heads at a time. On Qwen3-8B with q4 weights at batch
4x512, `--budget 7GiB` plans a step of 7.26 GiB with what CUDA itself takes. That is for a card with 8 GB.

## Fine-tune with frozen weights in 16 bits

A LoRA trains a small part and freezes the rest. If the frozen weights are in bf16 or q4, the matmuls that read them run
in f16 on the tensor cores of the card and keep their sums in f32. That rounds the activations and their gradients to
f16 for these matmuls, as training with mixed precision does.

On a Tesla T4 a rank-16 LoRA step of Qwen3-0.6B at batch 4x128 took 217 ms this way and 475 ms in f32. The loss
differed by at most 0.009 in 30 steps. The held-out loss is always computed in f32.

**The frozen weights.** `frugl train --backend cuda` stores them in f16. `--weights` or a `store` clause for frozen
params says otherwise. cuBLAS reads f16 as it is, while bf16 has to be unpacked before every matmul. The same step took
194 ms with f16 weights and 222 ms with bf16 weights on a Tesla T4 (medians of 3 runs in one session). The loss differed
by at most 0.010 in 30 steps.

f16 rounds every weight to nearest even and holds magnitudes from 2^-24 to 65504. A weight below 2^-17 keeps fewer bits
than in bf16 and one above 65504 becomes infinity. Give `--weights bf16` to `frugl new` and the program says so for
every later command.

**The other large values.** All of these stay in f16:

- An activation that frozen weights in f16, bf16 or q4 multiply. Another matmul has to read it and the backward pass may
  read it only in matmuls, as with LoRA. Each has a scale of its own, so small and large activations fit.
- The queries, keys, values and weights of attention, with enough tokens in a step. Its scores stay in f32.
- Values of 65,536 numbers or more: the sums of the layers, the outputs of norms, MLPs and matmuls, and their gradients.

The GPU moves fewer bytes and the plan is smaller. A rank-16 LoRA on Qwen3-0.6B at batch 2x2048 plans 24.09 GiB, where
frugl 0.5.15 planned 27.40 GiB. The logits, the loss, the LoRA itself and the sums of the gradients stay in f32.

**When a value does not fit f16.** The step multiplies the gradients by a scale and divides the sums by it. If a
gradient does not fit, the step runs again on the same batch with half the scale. An activation above 65504 stops the
step with an error before the model changes. `--matmul f32` keeps all these values in f32.

## Train all weights faster

With `--matmul f16` a GPT-2 124M step at batch 4x64 takes 36.85 ms in place of 74.6 ms on a Tesla T4. A model whose weights all train multiplies in f32. `--matmul f16` runs its large matmuls in f16, those of 2^27 products
or more. Medians of 3 rounds in turns in one session on a Tesla T4:

| | frugl, f32 | frugl, `--matmul f16` | PyTorch 2.16 |
|---|---|---|---|
| GPT-2 124M, batch 4x64 | 74.6 ms | **36.85 ms** | 41.3 ms |
| its peak GPU memory | 1,903 MiB | 2,083 MiB | 2,607 MiB |
| GPT with 3.2M params, batch 16x64 | 8.8 ms | 5.1 ms | 3.1 ms |

PyTorch ran `torch.compile` with `reduce-overhead` and autocast to f16.

**What stays in which format.** What these matmuls read stays in f16 between kernels. The outputs of norms and gelu are
stored only in f16. A gradient gets one f16 copy with a scale of its own, so it needs no loss scaling. The update of a
weight writes its f16 copy for the next step. The sums, the weights and the gradients of the weights stay in f32. The
plan and `--budget` count the extra memory. A weight or a forward value above 65504 stops the step with an error before
the model changes.

**What it does to the loss.** The loss of GPT-2 124M differed by at most 0.0002 in the first 30 steps. After 2,000 steps
the held-out loss of the 3.2M-param GPT was 0.5% higher than in f32 on average over 24 seeds. Single seeds went from 2.3%
lower to 4.3% higher. With 8 of these seeds two f32 runs that start one rounding apart ended between 0.4% lower and 0.3%
higher.

## Skip what a mask hides

With `--matmul f16` attention also skips what a mask hides, such as the tokens of another text in the same row:

```frugl
let y = softmax(where(may_see, q @ k.T * (1.0 / sqrt(D)), -1e39)) @ v;
```

frugl cuts the scores in tiles of 64 by 64. It computes the tiles where the mask leaves a pair and stores none of them.
Your attention needs three things for that:

- no dropout on its weights
- heads with 8, 16, 24 and so on up to 64 values
- numbers of queries and of keys that are multiples of 64

`frugl plan` with the same options shows the memory. A model with 4 heads that trains on rows of 11,264 tokens, whose
masks leave 7% of the tiles, peaked at 3,309 MiB on a Tesla T4. The scores of one of its blocks alone would take 3.8 GiB.

<a id="how-fast-it-writes"></a>
## How many tokens per second frugl writes

`frugl serve --backend cuda` with Qwen3-0.6B wrote 239.4 tokens per second with q4 weights, 174.4 with q8 and 148.6 with
bf16 on a Tesla T4. [Qwen3-0.6B on a Tesla T4](t4-2026-12-18.md) has a run next to Ollama, llama.cpp and vLLM with the
first token and long chats.

How soon a reply starts depends on how many new tokens the model reads:

| | New tokens | First token after |
|---|---|---|
| `frugl serve`, the default context of 1024 | 13 to 190 | about 0.10 s |
| | 790 | 0.49 s |
| | 1,000 | 0.50 s |
| `frugl serve`, a context of 4096 | 2,000 | 1.2 s |
| | 3,900 | 3.1 s |
| `frugl chat` | a short message | 0.15 s |
| | about 100 | 0.32 s |
| | about 200 | 0.34 s |

## How fast it trains GPT-2 in 32 bits

On a Kaggle machine with a Tesla T4 and 4 CPUs a GPT-2 124M step at batch 4x64 took 82.5 ms with CUDA and 1,839 ms with
the C backend. The losses of 8 steps differed by at most 5.7e-7.

A later run timed llm.c on the same step. Each tool ran 5 times, in turns, for 100 steps after 10 warmup steps. The times
are medians of the runs' median steps. The memory is the peak that the GPU reported:

| GPT-2 124M, batch 4x64, Tesla T4 | ms/step | peak GPU memory |
|---|---|---|
| frugl, CUDA backend, fp32 | 85.8 | 2,101 MiB |
| llm.c `train_gpt2_fp32.cu`, fp32 | 81.3 | 2,263 MiB |

## See where a step spends its time

This prints the time of each kernel, the slowest first. It needs no weights and no tokens. Run it in the [source of
frugl](install.md#from-source) with your own file:

`cargo run --release -p frugl-codegen-cuda --example cuda_times -- FILE.frugl --weights q4`
