# Run and train an LLM larger than your GPU memory

<a id="more-than-your-card-holds"></a>
**Run a model of 18.37 GiB on 13.00 GiB of a graphics card.** What the card does not need yet waits in the memory of your
computer (RAM). frugl does it by itself when your budget needs it. The model is Qwen4-35B-A3B, created on 3 December 2026:

```
frugl serve Qwen/Qwen4-35B-A3B --backend cuda --weights q4 --budget 13GiB
```

This serves the model with as many of its experts on the GPU as the budget has room for. The other experts wait in RAM.
You need no graphics card to print a plan with `frugl plan`. Waiting changes no result.
[Plan the memory before you train](memory-planning.md) explains budgets.

<a id="teach-a-30b-model-on-one-free-gpu"></a>
## Fine-tune a 30B model on one free GPU

**Teach NVIDIA's Nemotron-Labs-Cascade-3-30B-A3B to call tools in 29 minutes of training on one 16 GB GPU.** The model is
63 GB and in 4 bits it is still 18 GB. The part that does not fit waits in the computer's memory. You get an
adapter of 27 MB and a score on tools that the model never saw. Open a [Kaggle](https://www.kaggle.com/code) notebook, turn on
the internet, pick the accelerator GPU T4 x2 and run this in a cell:

```
!curl -sSfLO https://raw.githubusercontent.com/ambujone/frugl/main/examples/nemotron/one_t4.py
!python3 -u one_t4.py
```

The script takes one of the two GPUs, installs frugl, downloads the model in 4 bits and trains a LoRA on 345 requests. Then
`/kaggle/working` holds the adapter `lora.safetensors`, the score in `results.txt` and every answer in `answers.jsonl`.
It took 74 minutes with the download and the answers and ends itself after at most 135 minutes.

Measured on a Tesla T4 on 30 December 2026. A second run with these two lines gave the same adapter, byte for byte:

| | |
|---|---|
| 300 steps of 1,024 tokens | 29 minutes |
| Most of the GPU in use while it trained | 12.8 GiB |
| Weights that waited in the computer's memory of 30 GiB | 7.7 GiB |
| Right tool calls with tools that it never saw, after the training | 45 of 60 |
| The same before the training, with the format written in the prompt | 36 of 60 |

To teach it your own task change `ROWS` and `data` in [the script](../examples/nemotron/one_t4.py).
[Nemotron 3 and Cascade 3](run-gemma-llama-and-more.md#nemotron-3-and-cascade-3) has the commands for your own computer.

<a id="frozen-weights-in-host-memory"></a>
## Offload the weights to RAM while you train a LoRA

**`frugl plan` fits a LoRA step of a dense 32B model on texts of 2,048 tokens in 14.39 GiB of the GPU.** 16.58 GiB of its
weights wait in RAM. By the plan the GPU waits 1.7 ms a step for them:

```
frugl new Qwen/Qwen2.5-32B-Instruct --lora 16 --weights q4 --batch 1 --context 2048 -o long.frugl
frugl plan long.frugl --backend cuda --budget 14GiB
```

frugl plans a rank-16 LoRA of Qwen3-8B at batch 4x512 in 5.97 GiB with q4 weights and `--budget 6GiB`, while 3.89 GiB of
the weights wait in RAM. On a CUDA GPU that is 6.47 GiB in all:

```
frugl new Qwen/Qwen3-8B --lora 16 --weights q4 --batch 4 --context 512 -o lora.frugl
frugl plan lora.frugl --backend cuda --budget 6GiB
...
frozen weights in host memory: 3.89 GiB of wte, q_w, k_w, o_w, gate_w, up_w, down_w
  7.02 GiB copied to the GPU per step. At 12 GB/s that takes 629 ms and the GPU waits for 1.2 ms of it
on a CUDA GPU 6.47 GiB in all, with 100.00 MiB for matmuls outside the arena and 512.00 MiB for CUDA itself
```

- **What waits.** The frozen weights of a LoRA, stored in f16, bf16, q8, q4 or ternary, on an NVIDIA GPU.
- **What a step copies.** One layer of a weight at a time to the GPU. It reuses that memory for the next layer. Nothing is
  copied back, since a frozen weight never changes. Of the token embedding it copies only the rows of the tokens in the batch.
- **Your computer's memory.** It holds the weights that wait. `--host-memory 8GiB` gives them at most that much and
  [the rest waits on the disk](#frozen-weights-on-the-disk). Without it `frugl train` lets more weights wait than have to
  only if all that wait take at most 3/4 of this memory.
- **When it copies.** frugl knows the order of all reads before the run. So each copy starts while the GPU still computes with
  earlier weights, as soon as the budget has memory for it.
- **The time.** `frugl plan` estimates how long the GPU waits for the copies, for the speed of a Tesla T4 and 12 GB/s to the
  GPU.

The planner starts with all weights in host memory and brings back each one that the budget has room for. The last to come
back are those that free the most for each byte copied. What stays free goes to less recomputation. The planner also starts
from a step that computes less twice and lets more weights wait for it. It takes the one with less time at that speed. With
`--batch 1` the same LoRA plans 5.49 GiB in all with `--budget 5GiB`.

Tests check that the step gives the bits of the same step with all weights on the GPU, for the losses, the trained params and
the optimizer state.

<a id="many-texts-in-a-step"></a>
## Train on many texts in a step

**Put 16 texts of 1,024 tokens in each step of a LoRA of Qwen3-8B, by the plan in 6.44 GiB of the GPU.** `--rows 4` runs
each layer on 4 of the texts at a time.

```
frugl new Qwen/Qwen3-8B --lora 16 --chat --weights q4 --batch 16 --rows 4 --context 1024 -o many.frugl
frugl plan many.frugl --backend cuda --budget 6GiB
```

The backward pass needs what each layer read. If the budget has no room for that, it waits in the computer's memory and comes
back just before its layer. The same options with `--budget 10GiB` plan a LoRA of Qwen3-32B in 10.47 GiB in all, with 23.75 GiB of the
computer's memory. `--rows` works for Llama, the dense Qwen3, the text models of Qwen 3.5 and Qwen4 and Mistral 5.

<a id="frozen-weights-on-the-disk"></a>
## Offload the weights to disk when RAM is short

`frugl plan` fits a rank-16 LoRA of a dense 32B model in 6.35 GiB of the GPU, with 7.86 GiB of the computer's memory for the
weights that wait. The rest of them stays on the disk.

```
frugl new Qwen/Qwen2.5-32B-Instruct --lora 16 --weights q4 --batch 1 --context 1024 -o lora.frugl
frugl plan lora.frugl --backend cuda --budget 6GiB --host-memory 8GiB
...
frozen weights in host memory: 16.76 GiB of wte, q_w, k_w, v_w, o_w, up_w, gate_w, down_w
  32.44 GiB copied to the GPU per step. At 12 GB/s that takes 2903 ms and the GPU waits for 2040.4 ms of it
  9.49 GiB of them on the disk: gate_w, down_w
  18.84 GiB read from it per step. At 1 GB/s that takes 20.2 s
  7.86 GiB of the computer's memory in use, 607.50 MiB of it for what comes from the disk
  the program, its data and tokenizer, the compiler, CUDA and up to 2 MiB of weights on their way need memory beside that
```

- **`--host-memory`** says how much of the memory of this computer the weights that wait may take, while the model loads and in
  each step. `frugl train` takes the same option.
- **Loading.** frugl loads a model a few MB at a time, so a model larger than the memory loads too.
- **Where they lie.** The weights that have no room there lie in `~/.cache/frugl` or `$XDG_CACHE_HOME/frugl` while it trains.
  Give the variable a folder on your fastest disk.
- **The time.** frugl reads each layer ahead of the GPU. By the plan above the GPU waits for 2.0 of the 20.2 seconds of reading.

Tests check that a step that reads from the disk gives the same bits.

## Plan a fine-tune of Mistral 5 Nano, a 95B model, on one 16 GB card

**By the plan a LoRA step of 16,384 tokens for Mistral 5 Nano takes 11.80 GiB of the GPU and 25.90 GiB of the computer's
memory.** This needs [the newest code](install.md#the-newest-code). The program that `frugl new` writes keeps the experts in
the 4 bits that Mistral released, value for value:

```
frugl new mistralai/NemoChonk-Nano-95B-A7B-Preview --lora 16 --chat --batch 64 --rows 16 --context 256 -o nano.frugl
frugl plan nano.frugl --backend cuda --matmul f32 --budget 13.9GiB --host-memory 26GiB
...
values for the backward pass in host memory: 19.15 GiB
  47.25 GiB of them on the disk: up_w, down_w
  92.81 GiB read from it per step. At 1 GB/s that takes 99.7 s
  25.90 GiB of the computer's memory in use, 6.75 GiB of it for what comes from the disk
on a CUDA GPU 11.80 GiB in all, with 778.16 MiB for matmuls outside the arena and 512.00 MiB for CUDA itself
```

- **Less memory in the computer.** `--batch 40 --rows 8` with `--budget 13GiB --host-memory 20GiB` plans 13.45 GiB of the GPU
  and 8.74 GiB of the computer's memory.
- **The disk.** The files have 63 GB and come one at a time, so 71 GB of free disk are enough.
- **Your data.** `--chat` learns from conversations in the format of OpenAI's chat API, with tool calls. Thoughts go into the
  reply between `[THINK]` and `[/THINK]`.
- **Use it in llama.cpp.** `frugl export nano.frugl --load nano.ck --gguf --base MODEL.gguf -o lora.gguf` writes the LoRA for
  `llama-server --lora`.
- **A whole job.** [examples/mistral5](../examples/mistral5/one_t4.py) is a script for one T4 of a free Kaggle machine. It
  plans, downloads, scores the model, trains it and scores it again.

To train, go on as with the [next model](#plan-a-fine-tune-of-a-122b-model-on-one-gpu). Tests check the logits, the greedy tokens and the
gradients of a small model of this kind against the draft for transformers.

<a id="a-model-of-122-billion-parameters"></a>
## Plan a fine-tune of a 122B model on one GPU

`frugl plan` fits a rank-16 LoRA of Qwen3.5-122B-A10B with 64 rows of 256
tokens in 12.93 GiB of the GPU and 7.71 GiB of the computer's memory. Its files have 250 GB and by the same plan `frugl train` needs 72 GB of your disk for them:

```
frugl new Qwen/Qwen3.5-122B-A10B --lora 16 --chat --weights q4 --batch 64 --rows 16 --context 256 -o big.frugl
frugl plan big.frugl --backend cuda --matmul f32 --budget 12.5GiB --host-memory 8GiB
...
frozen weights in host memory: 61.71 GiB of wte, o_w, lm_head, gate_up_w, down_w
  60.75 GiB of them on the disk: gate_up_w, down_w
  120.23 GiB read from it per step. At 1 GB/s that takes 129.1 s
  7.71 GiB of the computer's memory in use, 6.75 GiB of it for what comes from the disk
on a CUDA GPU 12.93 GiB in all, with 656.06 MiB for matmuls outside the arena and 512.00 MiB for CUDA itself
```

`frugl plan` reads no weights, so you see what a step takes before the download. To train 12 steps, put `big.frugl`,
`train.jsonl` and `val.jsonl` into the folder that the first line prints and run the second one there:

```
frugl download Qwen/Qwen3.5-122B-A10B --no-weights
frugl train big.frugl --backend cuda --matmul f32 --budget 12.5GiB --host-memory 8GiB --tokenizer tokenizer.json --steps 12 --save big.ck
```

- **One file at a time.** frugl downloads a file of the model, stores its weights in 4 bits and deletes it before the next one.
- **Stop and go on.** Run the same command again. It downloads only the files that are not stored yet and those with weights
  that the plan keeps on the GPU, here 3 of 39. Another `--budget` uses the stored weights too if its plan puts the same
  ones in the same places. frugl deletes them when a run has done all its steps.
- **All rows share the reading.** A step reads each weight twice, however many rows it has. `--rows 16` runs each layer on 16
  rows at a time, so all 64 fit.
- **A token of Hugging Face** in `HF_TOKEN` lets you download more in a day.

**It works without a graphics card too.** On 31 December 2026 the model learned from 1,536 requests to a home assistant on a
server with 4 cores and no graphics card. frugl was held to 12 GiB of memory, planned 11.34 GiB and took 11.23 GiB. The loss
on 128 other requests went from 6.50 to 0.28. The step had 64 rows of up to 64 tokens:

```
frugl new Qwen/Qwen3.5-122B-A10B --lora 16 --chat --weights q4 --batch 64 --rows 16 --context 64 -o my.frugl
frugl train my.frugl --backend c --host-memory 11.4GiB --disk 57.5GiB --steps 24 --tokenizer tokenizer.json --save my.ck
```

- **`--host-memory`** is the memory for the whole run. Without it `frugl train` leaves the weights on the disk by itself if the
  step does not fit in the memory of the computer.
- **`--disk`** is the most that the weights take on the disk. The rest of them stays in memory, here 6.47 of 63.97 GiB.
- **[One script](run-qwen.md#teach-a-122b-model-in-12-gib-of-memory)** gets the requests and the model and starts the training.

Tests with small models check that the step gives the bits of a step with all weights in memory, also after a stop and a
restart.

<a id="experts-in-host-memory"></a>
## Offload the experts of an MoE model to RAM

When not all experts of a model fit on an NVIDIA GPU, `frugl serve` keeps the experts in the computer's memory and as many on
the GPU as the budget has room for. A model with a mixture of experts (MoE) reads few of its weights for a token.
Qwen4-35B-A3B reads 8 of the 256 experts of each layer.

- **Before a layer runs** the host looks at which experts it picks. It copies those that the GPU does not hold over the ones
  that were used longest ago.
- **A long prompt** picks more experts than fit. Then the GPU keeps those of the layers that run next, so each part of the
  prompt copies only the ones that did not fit.
- **All layers share this memory**, so a layer that needs more experts gets more.
- **A model that you taught** runs the same way from the same files.

Texts pick the same experts again and again. Of 573,440 picks of this model in seven texts, 98.1% were among the 6,346 experts
used last, which are 62% of all ([count](../bench/expert-cache/MARKS.md)).

Tests check that a small model of this kind with a LoRA gives the same bits with 8 of its 32 experts on the GPU as with all of
them.

<a id="optimizer-states-in-host-memory"></a>
## Offload the optimizer states to RAM

frugl plans a step that trains all 4.1 billion weights of NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16 (2026-12-20) with AdamW and its
sums in 8 bits in 14.49 GiB. On a Tesla T4 it took 14.1 GiB and a step 12.9 seconds, 2.09 times a LoRA step. [Download it and
set 2 loops](run-gemma-llama-and-more.md#dory-20) first:

```
frugl new dory/config.json --chat --weights bf16 --batch 1 --context 1024 -o full.frugl
frugl plan full.frugl --backend cuda --budget 14GiB
...
optimizer states and gradients in host memory: 17.92 GiB beside 0 B of frozen weights
  17.93 GiB copied to the GPU and 17.92 GiB back per step. At 12 GB/s that takes 1604 ms and the GPU waits for 190.6 ms of it
on a CUDA GPU 14.49 GiB in all, with 78.00 MiB for matmuls outside the arena and 512.00 MiB for CUDA itself
```

Each param is updated as soon as its last gradient is there. The optimizer states of that param are on the GPU only then. One
copy brings them and one takes the new values back, both while the GPU computes something else. They wait in the types that the
step stores them in, so int8 states also move faster.

**A gradient that is needed again much later** waits there too. That is the gradient of a layer that runs in a loop, which adds
up over the loops. With `clip_grad_norm` it is every gradient, since the norm needs all of them before the first update. The
step clips by the exact norm.

**When it does this.** The planner does it when no other plan fits the budget, for any optimizer and also for a LoRA. It brings
back the states that the budget has room for. The sums of `accumulate` stay on the GPU.

**Half the memory for the params.** Write `store bf16 for params;` in the train block. A state for each param keeps what bf16
rounds off and the next update starts from the sum of both. So updates of two millionths of a param still add up, or of 6e-8
for a param below 0.03.

Tests check that the losses, the params and the states have the bits of the same step with all of them on the GPU, also after a
stop and a restart.

<a id="texts-of-80-pages"></a>
## Fine-tune on long texts of 80 pages

frugl plans a LoRA step of Qwen3.5-4B on 32,768 tokens [within 13 GiB](memory-planning.md#texts-of-80-pages) of a 16 GB GPU, where it
needed more than 70 GiB. This needs frugl 0.5.17 or newer. frugl does three things for it when no other plan fits:

- **Attention in pieces.** `rows.rs` computes attention for 64 or more rows of queries at a time, forward and backward. It
  skips the keys that a causal mask hides. The gradients of the keys and values go on with the sums of the piece before
  (`matmul_add`), in the order of one GEMM.
- **Forward values wait.** Those that the backward pass reads much later wait in the computer's memory, up to 1.5 times the
  budget, or as much as `--host-memory` says if nothing fits with that. They come back just before they are read.
- **More recomputation.** The planner recomputes a quarter more of the layers at a time until the step fits.
