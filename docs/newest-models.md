# Run and fine-tune the newest LLMs on your computer

**You talk to a model of December 2026 with 4 billion parameters in 4.45 GiB of memory.** It takes one
command:

```
frugl chat Nanbeige/Nanbeige4.3-3B --weights q4
```

The copy is yours, it runs on your computer and no bill comes for a call. frugl is free and open source. You
need [frugl](guide.md#install) and nothing else.

## Pick one

| Model | Released | Download | Memory to chat | GPU memory for LoRA | Your GPU | `--budget` |
|---|---|---|---|---|---|---|
| [Dory 2.0 4B](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16) | 2026-12-20 | 8.2 GB | 3.01 GiB | 10.45 GiB | 12 GB | 10GiB |
| [Nemotron Cascade 3 30B](https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B) | 2026-12-18 | 63.2 GB | 17.23 GiB | 14.43 GiB | 16 GB | 14GiB |
| [Muse Glimmer 1.5 30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) | 2026-12-10 | 59.6 GB | 15.92 GiB | 7.00 GiB | 8 GB | 6.5GiB |
| [ZAYA1.5 8B](https://huggingface.co/Zyphra/ZAYA1.5-8B-Diffusion) | 2026-12-09 | 19.0 GB | 6.17 GiB | 6.99 GiB | 8 GB | 6.5GiB |
| [Nanbeige 4.3 3B](https://huggingface.co/Nanbeige/Nanbeige4.3-3B) | 2026-12-08 | 8.3 GB | 4.45 GiB | 10.50 GiB | 12 GB | 10GiB |
| [Sico-GUI 0.8B](https://huggingface.co/microsoft/Sico-GUI-0.8B) | 2026-12-04 | 1.7 GB | 668.08 MiB | 5.93 GiB | 8 GB | 6.5GiB |
| [Qwen4 35B](https://huggingface.co/Qwen/Qwen4-35B-A3B) | 2026-12-03 | 113.6 GB | 18.92 GiB | 6.96 GiB | 8 GB | 6.5GiB |
| [Flint 1.1 40B](https://huggingface.co/RecursiveSI/flint-v1.1-nvfp4) | 2026-12-01 | 22.9 GB | 22.80 GiB | 6.97 GiB | 8 GB | 6.5GiB |

LoRA teaches a model your work with a small add-on and leaves the model as it is.

## Talk to it

| Model | Command |
|---|---|
| Dory 2.0 4B | `frugl chat nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16 --weights q4` |
| Muse Glimmer 1.5 30B | `frugl chat meta-models/Muse-Glimmer-1.5-30B --weights q4` |
| Nanbeige 4.3 3B | `frugl chat Nanbeige/Nanbeige4.3-3B --weights q4` |
| Sico-GUI 0.8B | `frugl chat microsoft/Sico-GUI-0.8B --weights q4` |
| Qwen4 35B | `frugl chat Qwen/Qwen4-35B-A3B --weights q4` |
| ZAYA1.5 8B | `frugl chat Zyphra/ZAYA1.5-8B-Diffusion --weights q4` |
| Flint 1.1 40B | `frugl chat RecursiveSI/flint-v1.1-nvfp4 --weights q4` |

Put `serve` in place of `chat` and [your app can call it](use-your-llm-in-your-app.md). Nemotron
Cascade 3 comes as [a program of 133 lines](../examples/nemotron/cascade-3.frugl) that you can read and
change. The first line plans a chat of 32,768 tokens in 18.49 GiB and the others a LoRA step for a card with 16 GB:

```
frugl plan examples/nemotron/cascade-3.frugl --sample --weights q4
sed "s/T = 32768/T = 1024/" examples/nemotron/cascade-3.frugl > cascade-lora.frugl
frugl plan cascade-lora.frugl --weights q4 --backend cuda --budget 14GiB
```

## Talk to 35 billion parameters on one 16 GB GPU

**Qwen4-35B-A3B writes 36 tokens a second on a Tesla T4 and 3.2 on the processor next to it.** Start it and
[call it from your app](use-your-llm-in-your-app.md):

```
frugl serve Qwen/Qwen4-35B-A3B-FP8 --weights q4 --backend cuda --budget 13GiB --context 1024
```

It downloads 60 GB once. The parts that the GPU has no room for wait in the memory of your computer, which
needs about 20 GB free. This comes with frugl 0.5.15. Until then install it [from source](guide.md#from-source).
Your NVIDIA GPU needs [three lines once](guide.md#cuda).
([The test](https://github.com/ambujone/frugl/blob/main/bench/expert-cache/MARKS.md#result-of-part-3-pass))

## Teach it your work

Put your chats in `chats.jsonl` as in [Fine-tune an LLM on your chats](fine-tune-on-your-chats.md).
Take the id of your model from its `frugl chat` line and the budget from the table:

```
frugl new chats.jsonl --job answers --model Nanbeige/Nanbeige4.3-3B -o my-new-ai
frugl train my-new-ai/job.frugl --tokenizer my-new-ai/tokenizer.json --save my-new-ai/learned.safetensors --weights q4 --backend cuda --budget 10GiB
frugl chat my-new-ai/job.frugl --load my-new-ai/learned.safetensors --tokenizer my-new-ai/tokenizer.json --weights q4
```

## See the memory before the download

This reads the config of the model, a few kB, and plans the step for your graphics card:

```
frugl new Qwen/Qwen4-35B-A3B --lora 16 --chat --weights q4 --batch 1 --context 1024 -o qwen4.frugl
frugl plan qwen4.frugl --backend cuda --budget 6.5GiB
```

For another model or another card go to [Will it fit on your GPU?](will-it-fit.md)

<sub>Released is the day that the model was created on Hugging Face. The memory is what `frugl plan`
prints with the weights in 4 bits: for a chat of 2,048 tokens and for a rank-16 LoRA step on one
conversation of 1,024 tokens, with what CUDA takes. Weights that the budget has no room for wait in
the memory of the computer: 19.83 GiB for Flint, 16.88 GiB for Qwen4, 11.57 GiB for Muse Glimmer and 7.69 GiB for
Cascade 3. frugl 0.5.14 plans the LoRA step in less: 10.70 GiB for Cascade 3 and 9.81 GiB for
Nanbeige 4.3. Dory 2.0, Nanbeige 4.3, Sico-GUI and ZAYA1.5 answered a question in this way on a Linux computer with
4 processor cores. Qwen4 and ZAYA1.5 answered and trained on a Tesla T4. The loss of Flint before training is within 0.05 of transformers there. The two 30B models have not run whole in frugl. The programs of all four were
compared with transformers:
[Flint](guide.md#flint), [Qwen4](guide.md#qwen4-35b-a3b) and [Muse Glimmer](guide.md#muse-glimmer-15) on small copies with
random weights and [Cascade 3](three-ways.md#nemotron-a-state-in-place-of-keys-and-values) on its
real weights block by block. `python3 scripts/newest-models.py` writes the table.</sub>
