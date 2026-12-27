# 100-page documents for a 4B model on one T4: findings

STOP. The smallest plan of a step of 32,000 tokens takes 47 GiB, where 14.5 were allowed. By
the count the step takes 212 s, where 90 were allowed. Both are with a perfect attention
kernel. All three parts of
mark 1 in [marks.md](marks.md) are missed, so the kernel was not built and frugl does not
train this model on 100-page documents on one T4.

Written on 2026-12-26. Nothing ran on a GPU. Every GiB is from `frugl plan` at 436d7f09 unless
a line says counted. Every second is counted and none was measured. frugl 0.5.14 has an older
search and plans more for main and for the perfect kernel: 229 and 224 GiB at 32,000 tokens.

The model is nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16 (created 2026-12-20): 52 layers, of
which the middle 24 run four times. A forward pass runs 124: 56 gated delta products, 53 MLPs
and only 15 full attentions. That is why an attention kernel does so little here.

    frugl new config.json --lora 16 --weights q4 --batch 1 --context 32000 -o long.frugl
    python3 bench/long/rewrite.py long.frugl > main.frugl
    python3 bench/long/rewrite.py long.frugl groups no-scores > best.frugl
    frugl plan main.frugl --backend cuda --budget 14GiB
    python3 bench/long/count.py config.json

`--budget 14GiB` leaves the 512 MiB that CUDA takes for itself out of 14.5 GiB.

## The marks

| Mark, 32,000 tokens | Result | Holds |
|---|---|---|
| 1.1 Fits in 14.5 GiB | 135 GiB with a perfect kernel in today's program. 47 GiB if each sublayer is also recomputed alone | no |
| 1.2 At most 90 s | 212 s at 6.2 TFLOP/s and 659 s at 2.0, before anything is recomputed | no |
| 1.3 3 times faster or longer than main | 1.2 times fewer operations. The same 3,000 tokens in 14.5 GiB | no |

Mark 1.3 is about the kernel. With each sublayer recomputed alone as well, 9,000 tokens fit in
place of 3,000. That is 3 times as many, but 8,000 of them fit without the kernel.

With free attention the linear layers alone take 159 s at 6.2 TFLOP/s.

## Memory

A perfect kernel is planned as a stand-in that makes no T x T scores. The smallest plans in
GiB, with bf16 for activations and the frozen weights in host memory:

| Tokens | main | perfect kernel | each sublayer alone | both |
|---|---|---|---|---|
| 8,000 | 36.1 | | fits 14 | fits 14 |
| 16,000 | 71.9 | 67.9 | | |
| 32,000 | 160.7 | 135.4 | 71.6 | 46.7 |
| 50,000 | 291.1 | | | |

Empty cells were not planned. In f32 main needs 56.3, 114.4, 229.3 and 393.1 GiB. The longest
text that fits in 14.5 GiB with all that CUDA takes:

| | Tokens that fit | Next length tried, too long |
|---|---|---|
| main | 3,000 | 3,250 |
| perfect kernel | 3,000 | 3,250 |
| each sublayer alone, attention as in main | 8,000 | 9,000 |
| both | 9,000 | 10,000 |

What fills it at 32,000 tokens:

- The planner recomputes a layer as a whole, and the 24 sublayers of a loop are one layer to
  it. So the values of 24 sublayers are there at once.
- With each sublayer alone, the 124 saved inputs take 22.7 GiB in bf16 (counted).
- The backward pass of one gated delta product takes 11.99 GiB. Its scan keeps three
  buffers of 2.20 GiB. It was planned in a model of three sublayers and a small vocabulary.
- The scores of attention in main: 22.9 GiB each for two buffers, in 4 parts.
- The head is no problem. frugl cuts it into 16 pieces of 1,000 MiB of logits.

Saving only every 11th input brings the 22.7 GiB to about 4.2 and costs one more forward pass.
With 12.0 for the gated delta product, 0.3 for LoRA and 0.5 for CUDA that is still 17.0 GiB
(counted), all frozen weights on the host. It would take the saved inputs on the host too, as
Unsloth does, to come below 14.5: about 13 GiB, counted and not planned. frugl cannot do that
today and the time would still miss.

## Operations

TFLOP of a step where nothing is computed twice, from count.py. `frugl plan` counts 307, 685,
1,655 and 3,089 for main, up to 4% more, as it adds the scans and the small operations.

| Tokens | Linear layers | Head | Scores, main | Scores, fused | main | Fused, head on the answer only |
|---|---|---|---|---|---|---|
| 8,000 | 247 | 13 | 35 | 21 | 295 | 267 |
| 16,000 | 493 | 26 | 142 | 83 | 661 | 576 |
| 32,000 | 987 | 52 | 566 | 330 | 1,605 | 1,317 |
| 50,000 | 1,542 | 81 | 1,382 | 806 | 3,005 | 2,349 |

Seconds for main and fused:

| Tokens | 2.0 TFLOP/s | 6.2 TFLOP/s | 8.0 TFLOP/s |
|---|---|---|---|
| 8,000 | 148, 134 | 48, 43 | 37, 33 |
| 16,000 | 330, 288 | 107, 93 | 83, 72 |
| 32,000 | 802, 659 | 259, 212 | 201, 165 |
| 50,000 | 1,503, 1,174 | 485, 379 | 376, 294 |

- These are too low for a step that fits. Recomputing adds about 30% to the plans above.
- The mark was judged at 6.2 TFLOP/s. That rate was counted wrong: the 5.46 s were spent on
  43 TFLOP and not 34, which is 8.0 TFLOP/s. The mark is missed at that rate too.
- 90 s take 14.6 TFLOP/s, and 11.0 with free attention. The chip can do more: cuBLAS reached
  41.6 TFLOP/s in f16 at full clocks (https://arxiv.org/abs/1903.07486, table of GEMM rates).
  So the mark is missed at the rates that frugl reaches, not at the limit of the T4.
- The MLPs are 52% of the work of the linear layers and the gated delta products 40%.

## Who else does it

Read on 2026-12-26. Nobody was found who trains Dory 2.0 on long texts on 16 GB.

| Who | Model | Card | Tokens |
|---|---|---|---|
| [Unsloth](https://unsloth.ai/docs/basics/unsloth-benchmarks) | Llama 3.1 8B, QLoRA rank 32 | 16 GB | 40,724 |
| Hugging Face with FlashAttention 2, same page | the same | 16 GB | 2,551 |
| [HGA](https://arxiv.org/abs/2607.15105) | Qwen3-8B, QLoRA | Quadro RTX 5000, 16 GB | 32,768 at 15.27 GB |
| Dense attention, same paper | the same | the same | 2,048, not 4,096 |
| [torchtune](https://github.com/pytorch/torchtune) | Llama 3.2 3B, QLoRA | A100 | 4,096 at 4.6 GiB, batch 2 |
| [ALST](https://arxiv.org/abs/2506.13996) | Llama 8B | one H100 | 500,000 |

- Unsloth gives no seconds. The page says it tested on H100 and Blackwell GPUs. Saved inputs
  go to host memory, the loss runs in chunks and the MLP can run in tiles.
- HGA cuts gradients at segments of 2,048 tokens and attends to a chosen part of the past, so
  its gradient does not reach the first pages. Its dense step of 2,048 tokens took 9.89 s.
- TRL cuts the loss into chunks and drops the tokens that are not in the answer before the
  head, as proposed here (https://huggingface.co/docs/trl/v1.9.1/reducing_memory_usage).
- One LoRA of Dory 2.0 is public: texts of up to 6,144 tokens on a Tesla P40 with 24 GB and two
  loops in place of four (https://huggingface.co/Daemonrat/Dory2-4B-SmolSwarm-LoRA).

## What was not tried

In the plans, recomputing each sublayer alone fits 8,000 tokens in place of 3,000 with no new
kernel, for 32% more operations. frugl does not do this by itself, no such step ran and the
planner searches for minutes. It is another bet with marks of its own.
