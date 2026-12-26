# Train an LLM on two GPUs

**You add `--devices 2` and fine-tune a model with 30 billion parameters on two 16 GB cards.** frugl
spreads the work for you:

```
frugl train my-ai/job.frugl --tokenizer my-ai/tokenizer.json --save my-ai/learned.safetensors --backend cuda --devices 2
```

`my-ai` is the folder from [Fine-tune an LLM on your chats](fine-tune-on-your-chats.md). To see both
cards work before you have data take the example that comes with frugl:

```
frugl train examples/tiny/tiny.frugl --backend cuda --devices 2
```

No two GPUs? [Kaggle](https://www.kaggle.com/code/adwee59412/frugl-quickstart) lends you two T4 cards for
free. Set up each computer once with [three lines for CUDA](guide.md#cuda).

## What frugl does for you

- **The model fits on one card.** Each card trains its own batch at the same time. A step learns from
  two batches in place of one. The result is the same in every bit as on one card with `accumulate 2;`
  in the program.
- **The model is too large for one card.** frugl keeps part of the weights in the memory of the computer
  or puts the first layers on one card and the others on the second. It takes the way that it
  estimates to be faster and prints which.

## See if it fits before you buy or rent

This needs no GPU. It downloads the config of the model, a few kB, and prints what each card holds:

```
frugl new Qwen/Qwen4-35B-A3B --lora 16 --chat --weights q4 --batch 1 --context 1024 -o qwen4.frugl
frugl plan qwen4.frugl --backend cuda --devices 2 --budget 13.5GiB
```

Qwen4 with 35 billion parameters plans 13.86 GiB on each of two cards with 16 GB. A budget of 13.5 GiB
leaves room for CUDA on such a card. The computer holds 37.12 GiB of the weights for that. If yours has less
than 49.50 GiB of memory, frugl puts half of the layers on each card, with 14.00 GiB on the fuller one. For cards of 24 GB write `--budget 21GiB`.

## Go on after a stop

Give `--save` a name that ends in `.ck`, such as `my-ai/learned.ck`. Press Ctrl-C when you like. frugl saves
what it learned and prints the command that trains the rest.

How frugl splits the layers and adds up the gradients is in [Several GPUs](guide.md#several-gpus).

<sub>The 30 billion parameters: LoRA on Qwen3-30B-A3B took 13,909 MiB on the fuller of two Tesla T4, weights in 4 bits, LoRA of rank 8 on all layers with their experts,
one row of 1,024 tokens, `--budget 13.5GiB` ([the test](guide.md#several-gpus)).</sub>
