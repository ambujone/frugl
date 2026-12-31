# How much memory does it take to fine-tune an LLM?

<a id="check-the-memory-before-you-train"></a>
**frugl plans a LoRA fine-tune of Qwen3-14B with weights in 4 bits in 14.19 GiB of memory.** That is one text of 1,024
tokens a step on a computer with 16 GiB and no NVIDIA card. See the numbers for yours before you download or start anything:

```
frugl fit
```

On that computer one of the lines says:

```
The biggest AI that it can teach is Qwen/Qwen3-14B with 14.8 billion parameters.
```

With an NVIDIA card it also says how much memory of the card (VRAM) the job needs.

Do you ask for another computer? [Install frugl](install.md) on the one in front of you. For a computer with 8 GB of memory write
`frugl fit --budget 6GiB`, for one with 16 GB `frugl fit --budget 13GiB`. The rest is for the system and your other programs. The
first line still describes the computer in front of you. The list below it is for the budget.

To chat takes less memory than to teach. On 8 GB the biggest model of the list that you can chat with is Qwen3.5-9B. This checks it,
and other models in the same way:

```
frugl fit Qwen/Qwen3.5-9B --task infer --weights q4 --budget 6GiB
```

<a id="will-training-fit"></a>
## How much memory does a training step take?

frugl estimates the memory that a training step takes before it runs. That is its
plan. Training repeats this step many times: read some text and update the weights. To
save memory frugl can drop some values and compute them again when they are
needed. That takes more computing but gives the same results.

<a id="frugl-fit"></a>
### What is the biggest LLM that your computer can fine-tune?

`frugl fit` names the biggest AI that your computer can teach. It reads the free memory, the NVIDIA card
and the free disk, plans a LoRA job for each model of a short list and downloads nothing. On a computer with 16.00 GiB of memory it prints this:

```
This computer has 4 processor cores, 16.00 GiB of memory with 15.81 GiB free, no NVIDIA card that frugl can use and 429.50 GB of free disk.
The biggest AI that it can teach is Qwen/Qwen3-14B with 14.8 billion parameters.

  --model                               size  --weights  memory     download   longest text
  unsloth/Llama-3.3-70B-Instruct       70.6B             44.11 GiB  141.12 GB  does not fit, 29.59 GiB too much
  Qwen/Qwen4-35B-A3B-FP8               35.0B             20.67 GiB  60.18 GB   does not fit, 6.15 GiB too much
  Qwen/Qwen3.8-27B                     26.9B             17.96 GiB  55.58 GB   does not fit, 3.44 GiB too much
* Qwen/Qwen3-14B                       14.8B  q4         14.19 GiB  29.55 GB   2048 tokens
  Qwen/Qwen3.5-9B                       9.0B  q8         14.31 GiB  19.32 GB   2048 tokens
  Qwen/Qwen3-8B                         8.2B  q8         14.39 GiB  16.39 GB   2048 tokens
  Qwen/Qwen3.5-4B                       4.2B  bf16       14.18 GiB  9.33 GB    4096 tokens
  Qwen/Qwen3-1.7B                       1.7B  bf16       10.60 GiB  4.07 GB    4096 tokens
  Qwen/Qwen3-0.6B                      0.60B  bf16       6.64 GiB   1.51 GB    4096 tokens
  HuggingFaceTB/SmolLM2-135M-Instruct  0.13B  bf16       3.02 GiB   271 MB     4096 tokens

Start with a small one. It shows in minutes what your examples teach. Put your own table in place of reviews.csv, which has 60 reviews to sort:
  curl -fLO https://ambujone.github.io/frugl/own-your-ai/reviews.csv
  frugl new reviews.csv --job labels -o my-ai
  frugl train my-ai
  frugl score my-ai

Then teach the same to the biggest one. It downloads 29.55 GB. `memory` says that it fits and not how long it takes. `frugl train` says that after its first steps:
  frugl new reviews.csv --job labels --model Qwen/Qwen3-14B --weights q4 --budget 14569MiB -o my-big-ai
  frugl train my-big-ai
--budget is for the job alone and `memory` adds 300 MiB for frugl itself. `frugl new` trains on the length that your texts need, up to 1024 tokens without --context.
For another model change --model and --weights to those of its row.
```

`*` marks the biggest one. The last commands below the table start it. `bf16` keeps the model as it came,
`q8` in about half of that memory and `q4` in about a quarter. 1024 tokens are about 750 English
words. `memory` is what the job takes with the largest `--weights` that fit and `longest text` is
the longest one that it can learn from. A row of the table can have up to 1024 tokens with these
commands. For longer ones add `--context 2048` to `frugl new`. `--budget 8GiB` plans for less memory
than is free. `frugl new` writes `--weights` and `--budget` into the program, so the later commands
need no options.

With an NVIDIA card the table has two numbers: from how much memory on the card the job runs and up to
how much it takes in the computer, where the model loads. A model that is larger than the card can wait
there. With several cards it plans for the first one. On a Mac it plans for three quarters of the memory. A `--context` that is too long for your memory stops before the first step with a line that
says what to change. The longest text of the table fits.

[Will it fit on your GPU?](will-it-fit.md) has the budget for each card and what to do if a model does
not fit.

`frugl fit` without `--task` plans a full fine-tune that updates every
weight:

```
frugl fit unsloth/Llama-3.2-1B --budget 8GiB
```

```
error: unsloth/Llama-3.2-1B: a full fine-tune at batch 1 x 1024 tokens does not fit in 8.00 GiB: the smallest plan is 15.31 GiB, over by 7.31 GiB
  with `allow store bf16 for activations` the smallest plan is 15.24 GiB, still over by 7.24 GiB
  with `allow store int8 for optimizer` the smallest plan is 8.44 GiB, still over by 450.48 MiB
  with `allow store bf16 for activations, store int8 for optimizer` the smallest plan is 8.37 GiB, still over by 382.36 MiB
  with --task lora it fits: 7.74 GiB
```

Without `--budget` it uses the same 3/4 of your computer's memory as `frugl serve`.
`--task lora`, `train` and `infer` plan a LoRA fine-tune, training from
scratch and generating text. When nothing else fits it tries a smaller
`--batch` with an `accumulate` line. That reads as many rows for each optimizer
step and only takes longer. Last it tries a shorter `--context`, which changes what
the model trains on. An `allow` or `accumulate` line goes in the train block of
the program that `frugl new` writes. `frugl new` takes `--batch` and
`--context` as `frugl fit` does.

You can also [check a model in your browser](https://ambujone.github.io/frugl/)
with the Hugging Face id of a Llama, Mistral, Qwen2.5, Qwen3, Qwen 3.5
or Gemma 3 model of up to about 8B. Gemma 4 E2B and E4B have a table that is
too large for the browser, so use `frugl fit` for them.
