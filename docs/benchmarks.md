# Benchmarks

This page has frugl's measured speed next to PyTorch, llm.c, Unsloth and
Ollama, with the rows where frugl is slower. Each section names the machine
and links to the method. Memory is in
[Measured against PyTorch](memory-planning.md#measured-against-pytorch).

## Training on a Mac

Measured on a fanless MacBook Air (M4, 16 GB) against PyTorch 2.15 in
eager mode without `torch.compile`. A Mac with fans or a bigger M-series
chip should be faster. The fair comparison is the 3.2M-param GPT
(`bench/gpt_3m.frugl`, batch 16x64): frugl takes 56 ms/step and PyTorch 53
on one thread. On four it is 31 against 30. On the 27k-param tiny model
frugl takes 0.47 ms/step and PyTorch 0.91. That mostly measures
PyTorch's overhead per op. Peak memory (max RSS) at 3.2M params is 231 MB
against 437 MB. PyTorch holds about 315 MB even for the tiny model, so this shows a
smaller footprint rather than a better plan. The [guide](guide.md#against-pytorch)
has the method and the commands.

On the same Mac's GPU (`--backend metal`) a GPT-2 124M step at batch
4x64 takes 178 ms with frugl's default tiled GEMM kernel and 137 ms
with `--gemm mps`. The C backend takes 268 ms. The 3.2M-param GPT
takes 23 and 18 ms/step on the GPU against 31 on the CPU. On the tiny
model the GPU is slower: 0.95 ms/step with the tiled kernel and 2.2 with
MPS, against 0.47 for the C backend.

GPT-2 124M against llm.c's CPU trainer is in
[Checked against llm.c](llmc-check.md#speed).

## Training GPT-2 on a Tesla T4

A GPT-2 124M step at batch 4x64 on a Tesla T4 (`--backend cuda`):

| | ms/step | peak GPU memory |
|---|---|---|
| frugl, fp32 | 85.8 | 2,101 MiB |
| PyTorch 2.11.0, torch.compile with fused AdamW, fp16 | 52.6 | 2,755 MiB |
| PyTorch 2.11.0, torch.compile with fused AdamW, fp32 | 90.8 | 2,765 MiB |
| llm.c, fp32 | 81.3 | 2,263 MiB |

In fp32 llm.c is a little faster than frugl. PyTorch in fp16 is much
faster. frugl computes this step in fp32. It has the lowest peak GPU memory of the
four: 24% below PyTorch and 7% below llm.c. All of them took turns in the
same run. On a 3.2M-param GPT in fp32, eager PyTorch was a little faster in an
earlier run: 9.7 ms against 10.9 ms ([guide](guide.md#cuda)).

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
2,376 MiB for Unsloth with 16-bit weights. The [guide](guide.md#lora) has the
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
context of 4096. The guide has their full table in
[Against Ollama on a Mac](guide.md#against-ollama-on-a-mac).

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
Mac. mlx-lm generated 565 in the same rounds. The
[guide](guide.md#commands) has that test.
