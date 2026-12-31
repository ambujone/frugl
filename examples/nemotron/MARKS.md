# Marks for Cascade 3 on one T4

Written on 2026-12-30 before the first measurement. They do not move after a
result. A run that misses a mark is not tried again with other settings.

The model is
[Nemotron-Labs-Cascade-3-30B-A3B](https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B)
with `--chat --lora 16 --weights q4 --batch 1 --context 1024`.

## The same model as transformers, on a CPU

The real weights of the embeddings, layers 0 (Mamba-2), 1 (experts),
2 (Mamba-2) and 5 (attention), the last norm and the head, as a model of four
layers in f32. The LoRA starts from random values in both of its matrices, so
that each has a gradient.

- The loss is within 1e-4 relative of transformers.
- The gradient of each LoRA tensor has a cosine of at least 0.9999 with that of
  transformers.

The q4 loss next to the f32 loss is written down and has no mark.

## The run on a T4

- The step runs and the GPU has at most 14.5 GiB in use, with what the driver
  keeps for itself.
- The mean loss of steps 21 to 30 is under that of steps 1 to 10.
- A step of 1,024 tokens takes at most 60 s, the median of the steps after the
  second.
- On held-out rows the trained model gets at least 20 points more right than
  the untrained one with the same prompt. An answer is right if it is one line
  in the taught format and nothing else, with the tool and every argument of
  the label. The untrained model is also asked with the format spelled out in
  its prompt. That number is printed next to the others and has no mark.
- The script ends by itself after at most 135 minutes. What it measured until
  then is in results.txt and the adapter that it trained so far is saved.

## Measured on a T4, 2026-12-30

One run on one T4 of a free Kaggle machine with 30 GiB of memory, with a learning
rate of 2e-4 and seed 0:

| | result | mark |
|---|---|---|
| most of the GPU in use | 12.76 GiB in training, 13.69 GiB when it answers | 14.5 GiB |
| mean loss of steps 1 to 10 and of steps 21 to 30 | 0.1137 and 0.0154 | falls |
| a step of 1,024 tokens | 5.43 s | 60 s |
| right on 60 held-out rows, trained | 45, untrained 0 with the same prompt and 36 with the format in it | 20 points |
| the script | 52 minutes | 135 minutes |

The 300 steps took 29 minutes with the start of the training. An earlier run
stopped before its first step, as some values of the model are too large for f16.
So the script trains with `--matmul f32`. The untrained answers are those of the
earlier run, on the same rows.

The two lines of the guide in a fresh Kaggle notebook with frugl 0.5.17 from pip took
74 minutes from start to end. They gave the same adapter, byte for byte, and again
45, 36 and 0 of 60. It is the same seed, so this repeats the run and is no second sample.

## Measured on a CPU, 2026-12-30

A chat of 416 tokens with tools, thinking and a tool result, 59 of them learned,
next to transformers 5.27.1 in f32:

| | frugl | mark |
|---|---|---|
| loss | 14.525187, transformers 14.525175: 8e-7 relative | 1e-4 |
| lowest cosine of the 12 LoRA gradients | 0.999999996 | 0.9999 |
| largest difference of a logit | 5e-4, the same top token at all 415 positions | |
| loss with q4 weights | 14.8778 | |

The whole Nemotron-3-Nano-4B in bf16 has a loss of 0.34185 on a chat of 453
tokens in frugl and of 0.34193 in transformers.

The code that comes with the model, `modeling_nemotron_h.py`, repeats the groups
of a Mamba-2 layer in another order when it runs without mamba-ssm and gets a
loss of 14.9752. With `repeat_interleave` in its two lines, as in transformers,
it gets 14.525175.
