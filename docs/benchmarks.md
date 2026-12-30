# Benchmarks

You train a tiny GPT more than twice as fast as in PyTorch and GPT-2 124M in 26%
less GPU memory, both on a Tesla T4 in 32 bits. This page has every test next to
PyTorch, llm.c, Unsloth and Ollama, the wins and the losses. Each section names the machine
and links to the method. Memory is in
[Measured against PyTorch](memory-measured.md#measured-against-pytorch).

## Training on a Mac

Measured on a fanless MacBook Air (M4, 16 GB). A Mac with fans or a bigger
M-series chip should be faster. A step of the 3.2M-param GPT
(`bench/gpt_3m.frugl`, batch 16x64) takes 56 ms on one thread and 31 on four.
The 27k-param tiny model takes 0.47 ms/step. Peak memory (max RSS) at 3.2M params is 231 MB. The
page on [your processor](use-your-processor.md#the-times-on-a-macbook-air) has the method and the commands.

On the same Mac's GPU (`--backend metal`) a GPT-2 124M step at batch
4x64 takes 178 ms with frugl's default tiled GEMM kernel and 137 ms
with `--gemm mps`. The C backend takes 268 ms. The 3.2M-param GPT
takes 23 and 18 ms/step on the GPU against 31 on the CPU. On the tiny
model the GPU is slower: 0.95 ms/step with the tiled kernel and 2.2 with
MPS, against 0.47 for the C backend.

GPT-2 124M against llm.c's CPU trainer is in
[Checked against llm.c](llmc-check.md#speed).

## Against PyTorch on a Tesla T4

frugl trains all three models in less GPU memory and the tiny one more than
twice as fast:

| Model, batch | frugl | PyTorch 2.16 | frugl's peak GPU memory | PyTorch's |
|---|---|---|---|---|
| tiny GPT, 27k params, 8x16 | **0.50 ms** | 1.23 ms | **126 MiB** | 168 MiB |
| GPT, 3.2M params, 16x64 | 8.05 ms | 7.16 ms | **238 MiB** | 288 MiB |
| GPT-2 124M, 4x64 | 68.3 ms | 65.9 ms | **1,904 MiB** | 2,564 MiB |

Measured on 20 December 2026 with the main branch of frugl. Both tools start
from the same weights, read the same batches and end at the same loss. They took
turns on one Tesla T4 in fp32 and the times are medians of 3 rounds. PyTorch ran
eager, with torch.compile and with `max-autotune`, always with fused AdamW. The
table has its fastest time and its lowest memory. On long texts (6x1024) without
a budget frugl takes more memory than PyTorch.

## Training GPT-2 on a Tesla T4

A GPT-2 124M step at batch 4x64 on a Tesla T4 (`--backend cuda`):

| | ms/step | peak GPU memory |
|---|---|---|
| frugl, fp32 | 85.8 | 2,101 MiB |
| llm.c, fp32 | 81.3 | 2,263 MiB |

This is an older run. Both took turns in it. llm.c was a little faster and frugl's
peak GPU memory was 7% lower ([the method](nvidia-in-detail.md#how-fast-it-trains-gpt-2-in-32-bits)).

## LoRA on a Tesla T4

Unsloth is faster than frugl here. Both trained rank-16 LoRA on Qwen3-0.6B
at batch 4x128 in the same run, before frugl 0.5.9:

| | ms/step | peak GPU memory |
|---|---|---|
| frugl | 582 | 3,845 MiB |
| frugl `--budget 2GiB` | 751 | 2,155 MiB |
| Unsloth 2026.12.6, 16-bit | 158 | 2,375 MiB |
| Unsloth, 4-bit, low memory | 343 | 1,163 MiB |

frugl's step takes less time now. On 2026-12-18 both ran again in one session on
a Modal T4: 166.4 ms and 3,352 MiB for frugl's main branch against 141.7 ms and
2,376 MiB for Unsloth with 16-bit weights. The [guide](lora.md#lora) has the
other settings, PEFT and the method.

## Generating text

Generating text in tokens per second. bf16, q8 and q4 store each weight
in about 16, 8 and 4 bits:

| | frugl | Ollama |
|---|---|---|
| SmolLM2-135M, q4, M4 MacBook Air | 455 | 408 |
| SmolLM2-135M, q8, M4 MacBook Air | 358 | 305 |
| SmolLM2-135M, bf16, M4 MacBook Air | 253 | 216 |
| Qwen3-0.6B, q4, Tesla T4 | 237 | 257 |
| Qwen3-0.6B, q8, Tesla T4 | 188 | 209 |
| Qwen3-0.6B, bf16, Tesla T4 | 148 | 111 |

frugl and Ollama took turns in the same runs with the same prompt and
replies of the same length. The M4 rows read a prompt of 588 tokens at a
context of 4096. Their full table is in [Against Ollama on a Mac](#against-ollama-on-a-mac).

The T4 rows are from 2026-12-18 with Ollama 0.40.23 at temperature 0 and
thinking off. Both tools read the same Q4_0 and Q8_0 files. In the bf16
row Ollama ran its f16 model because the T4 has no fast bf16 math.
[Qwen3-0.6B on a Tesla T4](t4-2026-12-18.md) has every test of that day
with llama.cpp and vLLM too. frugl loses most of them.

On the M4 Ollama gives the first token sooner and uses less memory. On the
T4 it is ahead with Qwen3-0.6B in q8 (189.7 against 174.4) and with
Llama 3.2 1B in q4 (190.0 against 179.1).

In a separate test on Metal with no other build or test running,
SmolLM2-135M generated 539 tokens per second with q4 on the same kind of
Mac. mlx-lm generated 565 in the same rounds. [Run a model
in 8 or 4 bits](run-in-4-bits.md#how-fast-each-one-is) has that test.

## Against Ollama on a Mac

`frugl serve` and Ollama 0.40.21 took turns on a fanless M4 MacBook Air on AC power, with SmolLM2-135M-Instruct at a
context of 4096. Each reply was 256 greedy tokens and each number is a median of 5 warm runs. The prompt had 47 tokens
(short) or 588 (long):

| SmolLM2-135M on an M4 | frugl | Ollama |
|---|---|---|
| q4 against Q4_0, tokens per second, short / long | 513 / 455 | 344 / 408 |
| q8 against Q8_0, tokens per second, short / long | 243 / 358 | 187 / 305 |
| bf16 against F16, tokens per second, short / long | 275 / 253 | 233 / 216 |
| q4, first token, short / long | 0.055 s / 0.186 s | 0.038 s / 0.099 s |
| q4, peak memory | 378 MB | 337 MB |

frugl generates faster in every format. Ollama gives the first token sooner and uses less memory. The first token row is
from a later run of the same setup. Both engines varied a lot in the q8 rows of the short prompt.

With Qwen3-1.7B the two did this:

| Qwen3-1.7B on an M4 | frugl | Ollama |
|---|---|---|
| q4, tokens per second after 51 tokens, frugl 0.5.4 | 73.9 | 66.3 for Q4_K_M, 73.3 for Q4_0 |
| q8, tokens per second | 45.3 | 48.4 |
| q4, first token after 51 tokens, a later run | 0.17 s | 0.10 s for Q4_0 |
| q4, first token after 595 tokens, a later run | 0.93 s | 0.63 s for Q4_0 |

In the run with frugl 0.5.4 its first token came 3.6 to 10 times later.

## When to use something else

- **Unsloth** is faster on NVIDIA GPUs and supports many more models. In our last test
  on a Tesla T4 one training step took it 142 ms against 166 ms for frugl. It also
  used less memory.
- **PyTorch** is faster at small models on an NVIDIA GPU. On a Tesla T4 a step of a
  3.2M-param GPT took it 3.1 ms against 5.1 ms for frugl with `--matmul f16`. For
  GPT-2 124M frugl took 36.85 ms and PyTorch 41.3 ms. The
  [page on NVIDIA cards](nvidia-in-detail.md#train-all-weights-faster) has the method.
- **Ollama, llama.cpp or LM Studio** are for running many different models that you
  do not want to change.
- **MLX and mlx-lm** suit Python work on a Mac.
