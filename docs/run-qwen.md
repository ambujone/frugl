# Run and fine-tune Qwen3, Qwen 3.5 and Qwen4

<a id="run-and-fine-tune-qwen-and-other-mixtures-of-experts"></a>
**You fine-tune Qwen3.8-27B on one 24 GB GPU and Qwen3.5-4B with a budget of 5 GiB.** Start with a chat with
the small Qwen3-0.6B, a download of 1.5 GB:

```
frugl chat Qwen/Qwen3-0.6B
```

You type a question and the reply comes in your terminal. Below you get the command and the memory for each Qwen model.

## Qwen2.5-0.5B from Hugging Face

A fine-tune of all weights of [Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B) ran in 4.5 GiB with an `allow` line in its program.
It has 494,032,768 params and is a download of
988 MB. [Write with it or teach it your text](use-a-model-from-hugging-face.md#write-with-a-base-model-and-teach-it-your-text)
with `Qwen/Qwen2.5-0.5B` as the id. See what a full fine-tune takes:

```
frugl new Qwen/Qwen2.5-0.5B -o qwen2.5.frugl
frugl plan qwen2.5.frugl
```

The step of 4 rows of 128 tokens plans 7.55 GiB. A run of 50 steps fitted in 4.5 GiB with [a program written by
hand](../crates/frugl-train/tests/models/qwen2.5.frugl) that has its `allow` line on. The sizes 0.5B and 3B were run, with a context of 128 tokens. Qwen2.5-7B was not.

## Qwen3-0.6B from Hugging Face

You chat with [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) or fine-tune all its weights in a plan of 4.5 GiB.
It has 596,049,920 params. Talk to it. The weights are 1.5 GB:

```
frugl chat Qwen/Qwen3-0.6B
```

See what a full fine-tune takes:

```
frugl new Qwen/Qwen3-0.6B -o qwen3-0.6b.frugl
frugl plan qwen3-0.6b.frugl
```

The step of 4 x 128 tokens plans 9.02 GiB. With the `allow` line on, a run of 50 steps fitted in a plan of
4.5 GiB. The process peaked at 6.36 GB.

Keep `generation_config.json` next to `tokenizer.json`. It names the token that ends a reply. Without it
frugl stops only at `<|endoftext|>`.

The same way plans the larger Qwen3 models. These are plans for one row and not runs:

| | context | as written | smallest in f32 | with bf16 and int8 |
|---|---|---|---|---|
| Qwen3-1.7B | 512 | 23.37 GiB | 20.65 GiB | 11.03 GiB |
| Qwen3-1.7B | 2048 | 37.58 GiB | 21.48 GiB | 11.71 GiB |
| Qwen3-4B | 512 | 52.27 GiB | 46.84 GiB | 24.39 GiB |
| Qwen3-4B | 2048 | 83.36 GiB | 48.28 GiB | 25.58 GiB |

## Mixture-of-experts models

**You run Qwen3-30B-A3B with its 30 billion params on one 24 GB GPU.** A mixture of experts has many small networks,
the experts, in each layer. A token goes through a few of them, here 8 of 128:

```
frugl serve Qwen/Qwen3-30B-A3B --backend cuda --weights q4 --context 4096
```

The plan is 17.40 GiB. On an NVIDIA L4 it took 17,643 MiB of GPU memory and wrote 76.5 tokens per second.
The weights are a download of 61 GB. The start took 203 seconds, most of it reading and packing them. On a smaller GPU
the experts wait in the [computer's memory](more-than-your-card-holds.md#experts-in-host-memory).

`frugl new` takes `Qwen3MoeForCausalLM` models and `Qwen2MoeForCausalLM` models such as
[Qwen1.5-MoE-A2.7B](https://huggingface.co/Qwen/Qwen1.5-MoE-A2.7B), which also have an expert that every
token goes through. They run on the CPU and on CUDA. On a Mac they run on Metal
with the newest code. A context longer than 4096 tokens was not tried.

### LoRA on the attention

You fine-tune Qwen3-30B-A3B with LoRA on one 24 GB GPU. Start with this default. `frugl new --lora` adapts the
attention of a mixture and leaves the experts as they are:

```
frugl new Qwen/Qwen3-30B-A3B --lora 16 --weights q4 -o moe.frugl
frugl plan moe.frugl --budget 21.5GiB
```

A step of 4 x 128 tokens plans 21.95 GiB without a budget and 16.92 GiB with `--budget 17GiB`. On an NVIDIA
A10 with 24 GB 30 steps took the loss on held-out conversations from 2.506 to 1.537 in 22,363 MiB. A step
took 4.94 seconds. The saved LoRA has 53.5 MB. `--merge-lora` on this model was not tried.

### LoRA on the experts

LoRA on the experts too gave little more in the one test so far and a step took 1.4 times as long. The test
trained wikimind-moe-3B-A0.9B in q4 on one T4 for 513 steps of 8 rows, one run each, to sort questions into
77 kinds:

| | Right of 500 test questions | Time of a step |
|---|---|---|
| Before training | 0 | |
| Rank 16 on the attention | 392 | 323 ms |
| Rank 4 on the attention and every expert | 401 | 467 ms |

To try it on your data:

```
frugl new Qwen/Qwen3-30B-A3B --lora 4 --lora-targets all --weights q4 --batch 1 --context 1024 -o experts.frugl
frugl plan experts.frugl --backend cuda --budget 21.5GiB
```

`--lora-targets all` gives each expert of a Qwen3Moe or Qwen2Moe model a LoRA of its own, next to the one
on the attention. `--lora-targets gate,up,down` adapts only the experts. `frugl export --merge-lora` adds
them to the weights.

### Training the experts

A step that trains every param of Qwen3-30B-A3B plans 372.20 GiB and a LoRA step with q4 weights 21.95 GiB. These are the plans
with 4 rows of 128 tokens, AdamW and no budget:

| | Params | Optimizer state | Activations and gradients | Total |
|---|---|---|---|---|
| LoRA of rank 16, q4 weights | 16.04 GiB | 0.10 GiB | 5.80 GiB | 21.95 GiB |
| LoRA of rank 16, bf16 weights | 56.92 GiB | 0.10 GiB | 5.80 GiB | 62.82 GiB |
| Every param | 113.74 GiB | 227.48 GiB | 30.98 GiB | 372.20 GiB |

The backward pass makes one gradient matrix for each token and each expert that it picked, so the memory
grows with the rows and the tokens. A small mixture of your own can need much more than its params suggest.
Run `frugl plan` before you train one.

## Qwen 3.5

**You fine-tune Qwen3.5-4B with a budget of 5 GiB on a 16 GB GPU and Qwen3.5-0.8B also reads pictures.** Talk to one or write its program:

```
frugl chat Qwen/Qwen3.5-0.8B
frugl new Qwen/Qwen3.5-0.8B --lora 16 --chat --batch 1 --context 1024 -o qwen3.5.frugl
```

frugl takes the 0.8B, 2B, 4B and 9B and [Qwen3.8-27B](#qwen38-27b). Three of four layers have a Gated
DeltaNet in place of attention. Its memory does not grow with the context. The [language
reference](language.md#recurrences-with-decay_mul-and-decay_solve) shows how to write one.

**Use bf16 or q8 for the 0.8B.** With q4 weights it made up the weather in a test where it should have called a tool.

On a Tesla T4 a LoRA of the 0.8B on the chats of the [support](../examples/support) example took the
validation loss from 2.44 to 1.33 in 300 steps of 2 x 512 tokens. The most GPU memory in use was 9,799 MiB.

LoRA of rank 16 on databricks-dolly-15k, 40 steps of 1 x 1,024 tokens on a Tesla T4 with 16 GB. The 9B ran on
an NVIDIA A10G with 24 GB:

| | weights | `--budget` | most GPU memory in use | loss on held-out chats |
|---|---|---|---|---|
| Qwen3.5-2B | bf16 | 7GiB | 7,298 MiB | 1.56 to 1.06 |
| Qwen3.5-4B | bf16 | 13GiB | 13,247 MiB | 1.46 to 0.93 |
| Qwen3.5-4B | q4 | 5GiB | 5,244 MiB | 1.47 to 1.02 |
| Qwen3.5-9B | q4 | 9GiB | 9,451 MiB | 1.47 to 0.97 |

Give the budget. Without one the first three steps plan 8.26, 15.64 and 10.01 GiB. The LoRA of the 4B is a
file of 112 MB, which `frugl serve --load` and PEFT read.

What does not work yet: GGUF export, pictures in `frugl sample` and `frugl app` and videos. Each turn of a chat reads the
whole conversation again. On Metal only a small random model was run.

### Pictures with Qwen 3.5

Qwen3.5-0.8B answers questions about your picture. [Show it a picture](chat.md#questions-about-a-picture) with `frugl chat --image` or `frugl serve`:

```
frugl chat Qwen/Qwen3.5-0.8B --image photo.jpg
```

It reads JPEG and PNG files with frugl's own code. With f32 and bf16 weights every reply to a question about
one picture was the one of transformers. With q8 and q4 the words were different and the animal, the numbers of a bar
chart and the text of a sign were still right. Pictures with the larger models were not tried.

### Qwen3.8-27B

**You fine-tune Qwen3.8-27B with its 27 billion params on one 24 GB GPU.** The `qwen3.8` directory holds the files of
[Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) and your conversations:

```
frugl new qwen3.8/config.json --lora 16 --chat --weights q4 --batch 1 --context 1024 -o qwen3.8/tune.frugl
frugl train qwen3.8/tune.frugl --backend cuda --budget 20GiB --tokenizer qwen3.8/tokenizer.json --steps 40 --save lora/adapter_model.safetensors
frugl serve qwen3.8/tune.frugl --load lora/adapter_model.safetensors --tokenizer qwen3.8/tokenizer.json --backend cuda --weights q4
```

On an NVIDIA A10 this took 20,720 MiB of GPU memory and 16.5 GiB of the computer's memory. In 40 steps on
databricks-dolly-15k with `lr = 2e-4` the loss on held-out chats went from 1.28 to 0.91. The LoRA file has 401 MB. With q8
weights `--budget 10GiB` plans 10.46 GiB, with 25.25 GiB of the weights in the computer's memory.

### Qwen 3.5 with a mixture of experts

`frugl new` writes a LoRA program for Qwen3.5-35B-A3B and you see its memory before the download.
[Qwen3.5-35B-A3B](https://huggingface.co/Qwen/Qwen3.5-35B-A3B) and Qwen3.6-35B-A3B have 256 experts in each
layer and a token goes through 8 of them. See what a LoRA step takes on a graphics card:

```
frugl new Qwen/Qwen3.5-35B-A3B --lora 16 --chat --weights q4 --batch 1 --context 1024 -o moe35.frugl
frugl plan moe35.frugl --backend cuda
```

LoRA adapts the attention and the Gated DeltaNets. The experts stay frozen, so `--lora-targets` refuses
`gate`, `up`, `down` and `all`. frugl shows these models no pictures.

### Teach a 35B model in 6 GiB of memory

**A 35B model learned to answer requests in 6 GiB of memory without a graphics card.** After 30 steps on 1,920
requests to a home assistant the loss on 128 others went from 6.48 to 0.31. That was
[Qwen3.5-35B-A3B](https://huggingface.co/Qwen/Qwen3.5-35B-A3B), held to 6 GiB of memory on a server with 4
cores. The weights stay on the disk. Three commands do it.

This needs the newest code. `pip install --force-reinstall git+https://github.com/ambujone/frugl` [builds it with Rust](install.md#the-newest-code) in about two minutes.

```
frugl download Qwen/Qwen3.5-35B-A3B --no-weights
frugl new Qwen/Qwen3.5-35B-A3B --lora 16 --chat --weights q4 --batch 64 --context 64 -o my.frugl
frugl train my.frugl --steps 30 --tokenizer tokenizer.json --save my.ck
```

The first one prints a folder. Put `train.jsonl` and `val.jsonl` there and run the other two in it. If the
weights do not fit in the memory, `frugl train` leaves them on the disk by itself. Before it downloads them it
says how much of the disk the run takes and how long a step takes on your computer. Then it brings one file at
a time. [How it works](more-than-your-card-holds.md#a-model-of-122-billion-parameters).

On Linux and macOS one script does all of it on 1,920 requests to a home assistant. It checks the memory and
the disk first and writes tokens an hour, memory and held-out loss into `result.json`. Run it after
`git clone --depth 1 https://github.com/ambujone/frugl && cd frugl`:

```
python3 examples/small-computer/teach.py
```

### Ask it on the same computer

**The computer that taught the 35B model answers with it, in 6 GiB of memory and without a graphics card.** With
[the newest code](install.md#the-newest-code) run this in the folder where you taught it:

```
frugl chat my.frugl --load my.ck --tokenizer tokenizer.json
```

If the weights do not fit in the memory, they stay on the disk by themselves. frugl plans the memory before it
starts, keeps the experts there that your texts need most and says how many tokens a second it writes.

- **Many texts at once.** `frugl predict my.frugl --load my.ck --tokenizer tokenizer.json new.txt -o answers.csv`
  answers each line of a file. 16 texts at a time share each expert that they read from the disk.
- **An API for your apps and tools.** `frugl serve my.frugl --load my.ck --tokenizer tokenizer.json`
- **Without teaching it first.** This downloads the model in 4 bits once, 21 GB, and starts a chat:
  `frugl chat $(frugl download Qwen/Qwen3.5-35B-A3B --weights q4) --weights q4`

### Teach a 122B model in 12 GiB of memory

**A model with 122 billion parameters learned from requests in 12 GiB of memory without a graphics card.** After
24 steps on 1,536 requests to a home assistant the loss on 128 others went from 6.50 to 0.28. That was
[Qwen3.5-122B-A10B](https://huggingface.co/Qwen/Qwen3.5-122B-A10B) on 31 December 2026, on a server with 4 cores
where frugl was held to 12 GiB of memory, the cache of its files included. With [the newest code](install.md#the-newest-code)
this script gets the requests and the model and starts the training:

```
python3 examples/small-computer/teach.py --model 122B --steps 24
```

It takes a computer with 16 GB of memory and 72 GB of free disk. It downloads 250 GB a file at a time and keeps the weights
in 4 bits while it trains. Press Ctrl-C to stop it. The same command goes on from the last save. With `--disk 58GiB` the
weights take that much of the disk and the rest of them stays in memory.

### Qwen4-35B-A3B

**You chat with the 35 billion params of Qwen4-35B-A3B on one 16 GB GPU and fine-tune it there with 512
tokens a step in a plan of 13.49 GiB.** On a Tesla T4
[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) wrote 36 tokens a
second and 3.2 on the CPU next to it
([the test](../bench/expert-cache/MARKS.md#result-of-part-3-pass)):

```
frugl serve Qwen/Qwen4-35B-A3B-FP8 --weights q4 --backend cuda --budget 13GiB --context 1024
```

The computer needs about 20 GB of free memory for it.

Give it room for long documents with a larger `--context`. 32,768 tokens plan
13.00 GiB too:

```
frugl serve Qwen/Qwen4-35B-A3B-FP8 --weights q4 --backend cuda --budget 13GiB --context 32768
```

On a T4 the answer to a first prompt of 13,563 tokens began after 95 s. The next
request of that conversation had 325 new tokens and began after 3.7 s.

On a computer with enough memory for all of it, chat with it or serve it:

```
frugl chat Qwen/Qwen4-35B-A3B --weights q4
frugl serve Qwen/Qwen4-35B-A3B --weights q4
```

With q4 weights the plan for a conversation of 2,051 tokens is 18.92 GiB. The model also looks up the last
two and three tokens in a table of 20 billion values. The table stays in the model's files and takes no GPU
memory.

To fine-tune it put the model's files and your conversations in the directory `qwen4`. `tokenizer.json` and
`chat_template.jinja` are in the `tokenizer-compat` directory of the repository. Put both next to
`config.json`:

```
frugl new qwen4/config.json --lora 16 --chat --weights q4 --batch 1 --context 1024 -o qwen4/tune.frugl
frugl plan qwen4/tune.frugl --backend cuda --budget 21GiB
frugl train qwen4/tune.frugl --backend cuda --budget 21GiB --tokenizer qwen4/tokenizer.json --save lora.safetensors
frugl serve qwen4/tune.frugl --load lora.safetensors --tokenizer qwen4/tokenizer.json --backend cuda --weights q4
```

To answer on a GPU with 16 GB add `--budget 13GiB` to the last command. The computer then needs about 20 GB of
free memory. [Experts in host memory](more-than-your-card-holds.md#experts-in-host-memory) says how it works.

One 16 GB GPU also trains it with 512 tokens a step, in a plan of 13.49 GiB. 11.25 GiB of the weights wait in the
memory of the computer. The FP8 files are a download of 60 GB in place of 114 GB:

```
frugl new Qwen/Qwen4-35B-A3B-FP8 --lora 16 --chat --weights q4 --batch 1 --context 512 -o tune.frugl
frugl plan tune.frugl --backend cuda --budget 13GiB
```

[examples/qwen4](../examples/qwen4/one_t4.py) has a script for one T4 of a free Kaggle machine. It plans,
downloads the model, trains it and scores it on requests that it has not seen. A step of 512 tokens takes
5.5 seconds there and 13.45 GiB of the GPU.

You also train it on a computer without a graphics card. The plan for 512 tokens a step is 23.80 GiB, so a
computer with 32 GB of memory holds it:

```
frugl new Qwen/Qwen4-35B-A3B-FP8 --lora 16 --chat --weights q4 --batch 1 --context 512 -o tune.frugl
frugl plan tune.frugl --budget 24GiB
```

With `--save tune.ck` Ctrl-C saves the training and `--load tune.ck` goes on with the same losses.

### Inkling-2-Mini

**You fine-tune Inkling-2-Mini with its 26 billion params in 10.12 GiB of GPU memory**, by the plan for 512 tokens. The `inkling2` directory holds the
`config.json` of [Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini):

```
frugl new inkling2/config.json --lora 8 --chat --weights q4 --batch 1 --context 512 -o inkling2/tune.frugl
frugl plan inkling2/tune.frugl --backend cuda --budget 9.79GiB
```

The plan keeps 6.41 GiB of the experts in the memory of the computer. `--chat` teaches it conversations in
the model's own chat format with thinking off, also with tools.

### ZAYA1.5

You fine-tune [ZAYA1.5-8B-Diffusion](https://huggingface.co/Zyphra/ZAYA1.5-8B-Diffusion), which has 8.8
billion params, on your conversations with LoRA in a plan of 6.88 GiB. On a Tesla T4 a step on one conversation of up to 1,024 tokens took 3.0 seconds and at most
6.2 GiB of its memory, with q4 weights. After ten steps the loss on 4 conversations that it had not
seen went from 5.49 to 2.07. See the plan for your card
before the download of 17.7 GB:

```
frugl new Zyphra/ZAYA1.5-8B-Diffusion --lora 16 --chat --weights q4 --batch 1 --context 1024 -o zaya.frugl
frugl plan zaya.frugl --backend cuda --budget 6.5GiB
```

LoRA adapts q, k, v and o, which are 8,192,000 params at rank 16. The model makes half of
each value from the token before, so v stands for two layers, `v_proj_current` and
`v_proj_delayed`. PEFT loads the adapter that frugl saves and frugl trains one from PEFT further.
The small router that picks the expert of each token stays in bf16.

`--chat` teaches it conversations in its own chat format with thinking off. Thoughts between
`<think>` and `</think>` in a reply are kept and learned. frugl writes one token after the
other, which gives the text of the model without its draft heads.

## Qwen VL

frugl chats with Qwen2-VL, Qwen2.5-VL and Qwen3-VL in text and fine-tunes them on text.
Their text models are a Qwen2 and a Qwen3:

```
frugl chat Qwen/Qwen3-VL-2B-Instruct
frugl new Qwen/Qwen3-VL-2B-Instruct --chat --lora 16 --context 512 -o vl.frugl
frugl plan vl.frugl --budget 12GiB
```

The [adapter](lora.md#lora) goes on the whole model on Hugging Face, which still
reads images with it. `frugl export` writes the text model alone, as a
`Qwen2ForCausalLM` or a `Qwen3ForCausalLM`.
