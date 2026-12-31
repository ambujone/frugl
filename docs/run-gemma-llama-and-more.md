# Run and fine-tune Gemma, Llama, Nemotron and more

**You fine-tune Gemma 3 4B with 4-bit weights and rows of 256 tokens in 5.15 GiB of memory, by the plan, and Nemotron Cascade 3 with 31.6 billion params on one
16 GB GPU.** Start with a chat with Gemma 3 270M, a download of 536 MB. The Gemma Terms of Use apply to it:

```
frugl chat unsloth/gemma-3-270m-it
```

You type a question and the reply comes in your terminal. Below you get the command and the memory for each model.

## Llama 3.2 1B from Hugging Face

**You train all 1.2 billion weights of Llama 3.2 1B in 8.25 GiB on a laptop.** Meta's repository asks you to accept its
license before the download. The copy at `unsloth/Llama-3.2-1B` needs no sign-in. The weights are 2.47 GB:

```
cp -RL "$(frugl download unsloth/Llama-3.2-1B)" llama
frugl new llama/config.json -o llama/write.frugl --batch 1 --context 128
frugl sample llama/write.frugl --load llama/model.safetensors --tokenizer llama/tokenizer.json --prompt "The capital of France is" --tokens 40 --temperature 0
```

```
The capital of France is Paris. It is the most populous city in France and the country’s capital and largest city. Paris is the most populous urban area in the European Union and the world’s 4th most populous urban
```

Writing keeps the weights in 16 bits. A run that wrote one token on the CPU peaked at 2.88 GiB.

To train all of it remove the `//` in front of the `allow` line of the program. Then turn your text into
`llama/train.bin` and `llama/val.bin` [with `frugl encode`](use-a-model-from-hugging-face.md#write-with-a-base-model-and-teach-it-your-text)
and run:

```
frugl train llama/write.frugl --budget 8.25GiB --tokenizer llama/tokenizer.json --steps 50 --save llama.ck
```

The step of 1 x 128 tokens plans 15.24 GiB in 32 bits. With bf16 activations and int8 optimizer state it
fits in 8.25 GiB. The measured run is from before frugl 0.5.10, when the step planned 15.40 GiB in
float32. Its 50 steps on tiny Shakespeare took the loss on held-out text from 3.777 to 3.678. They took
2.9 seconds each on an M4 with 2 threads and the process peaked at 9.0 GB. A longer run and a context
longer than 128 tokens were not tried.

The same way plans larger models. These are plans for 1 x 256 tokens and not runs:

| | as written | smallest in f32 | with bf16 and int8 |
|---|---|---|---|
| Llama 3.2 1B | 15.75 GiB | 14.94 GiB | 8.06 GiB |
| Llama 3.2 3B | 39.09 GiB | 37.61 GiB | 19.71 GiB |
| Llama 3.1 8B | 94.65 GiB | 91.90 GiB | 47.20 GiB |

## TinyLlama 1.1B from Hugging Face

You fine-tune all weights of [TinyLlama 1.1B](https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0) with frugl in a plan of 7 GiB.
It is a Llama 2 model
with 1,100,048,384 params. [Write with it or teach it
your text](use-a-model-from-hugging-face.md#write-with-a-base-model-and-teach-it-your-text) with its id. The weights are 2.2 GB. See what a full
fine-tune takes:

```
frugl new TinyLlama/TinyLlama-1.1B-Chat-v1.0 --batch 1 --context 128 -o tinyllama.frugl
frugl plan tinyllama.frugl
```

The step plans 12.97 GiB. With the `allow` line on, a run of 20 steps fitted in a plan of 7 GiB. The process
peaked at 7.6 GB.

frugl follows the model's `tokenizer.json`, as `PreTrainedTokenizerFast` does. `AutoTokenizer` of
transformers 5 leaves out a part of that file for Llama 2 models, so its tokens differ for texts such as one
that starts with a space or comes after `</s>`.

## Gemma 3 270M from Hugging Face

You chat with [Gemma 3 270M](https://huggingface.co/google/gemma-3-270m) or fine-tune all its weights in a plan of 4.5 GiB.
It has 268,098,176 params. Google's repository asks you
to accept the Gemma Terms of Use first. The copies at `unsloth/gemma-3-270m` and `unsloth/gemma-3-270m-it`, the
one that chats, need no sign-in. The same terms apply to them. Talk to it, a download of 536 MB:

```
frugl chat unsloth/gemma-3-270m-it
```

See what a full fine-tune takes:

```
frugl new unsloth/gemma-3-270m -o gemma3-270m.frugl
frugl plan gemma3-270m.frugl --budget 4.5GiB
```

The step of 4 x 128 tokens plans 4.76 GiB without a budget. A run of 30 steps fitted in a plan of 4.5 GiB and
the process peaked at 5.58 GB. Take the
result to [Ollama](export.md#use-your-model-in-ollama) with `frugl export --ollama`.

`frugl new` refuses a `rope_scaling` other than linear, logit soft-capping and bidirectional attention.
A prompt or a token file with `<image_soft_token>` is an error, as this model reads no images. Gemma 3 1B was
not trained.

## Gemma 3 4B from Hugging Face

**You fine-tune Gemma 3 4B in 5.15 GiB** with 4-bit weights and rows of 256 tokens, by the plan. The copy at
`unsloth/gemma-3-4b-it` needs no sign-in and the Gemma Terms of Use apply to it too. The download is 8.6 GB:

```
frugl chat unsloth/gemma-3-4b-it --weights q4
frugl serve unsloth/gemma-3-4b-it --weights q4
frugl fit unsloth/gemma-3-4b-it --task lora --context 256 --weights q4 --budget 16GB
```

frugl runs the text model of [Gemma 3 4B](https://huggingface.co/google/gemma-3-4b-it) and `frugl serve` refuses
a message with an image. At a context of 4096 tokens writing text plans 3.17 GiB with q4 weights and 8.36 GiB
with bf16. With q4 the replies differ more from the original: 135 of 156 tokens were the ones that
transformers would pick.

`frugl export` writes the text model alone, as a `Gemma3ForCausalLM` that transformers and llama.cpp load.
`frugl export --ollama` writes it for [Ollama](export.md#use-your-model-in-ollama).

A rank-16 LoRA on the [pirate conversations](teach-your-data.md#fine-tuning-on-conversations) took the loss from 14.584 to 1.069 in 30
steps on a Tesla T4 with q4 weights. The same run with bf16 weights on the CPU went from 16.015 to 1.009. Asked
for the capital of Norway that one answers "Oslo, matey." The 12B and 27B
get programs too. Their weights were not run. The longest context tried is 2048 tokens.

## Gemma 4 E2B from Hugging Face

You chat with [Gemma 4 E2B](https://huggingface.co/google/gemma-4-E2B-it) in a plan of 2.49 GiB for a context of 2048 tokens and fine-tune it on a Tesla T4 in 11,856 MiB with 4 rows of 128 tokens, both with q4 weights.
It reads text, images and sound. frugl runs its text
model. The download is 10.2 GB and needs no sign-in:

```
frugl chat google/gemma-4-E2B-it --weights q4
```

The replies stay closest to the original with bf16 or q8. The table has the memory at a context of 2048 and
how many tokens of two long replies are the ones that transformers finds most likely:

| | E2B, memory planned | E2B, same token | E4B, memory planned | E4B, same token |
|---|---|---|---|---|
| bf16 | 8.69 GiB | 450 of 450 | 14.05 GiB | 450 of 450 |
| q8 | 4.65 GiB | 442 of 450 | 7.53 GiB | 449 of 450 |
| q4 | 2.49 GiB | 387 of 450 | 4.06 GiB | 387 of 450 |

Fine-tune it on [conversations](teach-your-data.md#fine-tuning-on-conversations):

```
frugl new google/gemma-4-E2B-it --chat --lora 16 --weights q4 --batch 4 --context 128 -o e2b.frugl
frugl plan e2b.frugl --backend cuda
```

On a Tesla T4 30 steps on the pirate conversations took the loss from 9.757 to 1.246 in 42 seconds and 11,856
MiB. A step of 1 x 1024 tokens plans 10.32 GiB. The [saved
LoRA](lora.md#save-only-what-trained) has 97 MB and PEFT loads it. `frugl export --merge-lora` writes a
`Gemma4ForCausalLM`. `frugl export --gguf` does not support Gemma 4 yet. Its real weights were not run on Metal.

### Gemma 4 E4B

You chat with [Gemma 4 E4B](https://huggingface.co/google/gemma-4-E4B-it) in a plan of 4.06 GiB with q4 weights and a context of 2048 tokens.
It is a download of 16.0 GB with no sign-in:

```
frugl chat google/gemma-4-E4B-it --weights q4
```

The LoRA step of 4 x 128 tokens with q4 weights planned 15.54 GiB on an NVIDIA L4 with 24 GB and took 16,147
MiB. In 30 steps the loss on the pirate conversations went from 5.878 to 1.019. A step of 1 x 1024 tokens plans 13.68 GiB.
That step and `frugl export` of E4B were not run.

### Gemma 4 12B

[Gemma 4 12B](https://huggingface.co/google/gemma-4-12B-it) writes text with q4 weights in 6.78 GiB, by the plan for 512
tokens, and learns in 10.89 GiB:

```
frugl chat google/gemma-4-12B-it --weights q4
frugl new google/gemma-4-12B-it --chat --lora 16 --weights q4 --batch 1 --context 512 -o g12.frugl
frugl plan g12.frugl --budget 11GiB
```

Keep the learning rate of 1e-4 that `frugl new` writes. In a test on a Tesla T4 with 40 steps the loss fell
from 7.345 to 0.026 at 1e-4 and to 3.081 at 1e-3, where the model wrote nonsense. The program of [Gemma 4
31B](https://huggingface.co/google/gemma-4-31B-it) has the same design.

### Gemma 4 26B-A4B

[Gemma 4 26B-A4B](https://huggingface.co/google/gemma-4-26B-A4B-it) writes text in 13.55 GiB and learns in a budget of 16 GiB, by the plans for 512 tokens.
It has a mixture of 128 experts in each layer
and a token goes through 8 of them:

```
frugl chat google/gemma-4-26B-A4B-it --weights q4
frugl new google/gemma-4-26B-A4B-it --chat --lora 16 --weights q4 --batch 1 --context 512 -o g26.frugl
frugl plan g26.frugl --budget 16GiB
```

LoRA adapts the
attention and the MLP. The experts stay frozen. The design was checked on a small random model.

## GPT-2 from Hugging Face

`frugl new` writes the program of any GPT-2 on Hugging Face, such as
[gpt2](https://huggingface.co/openai-community/gpt2) or
[distilgpt2](https://huggingface.co/distilbert/distilgpt2). To teach it a
text of your own with LoRA, download its `model.safetensors` and
`tokenizer.json` to an empty directory and run there:

```
frugl new openai-community/gpt2 --lora 16 --weights f32 -o gpt2.frugl
frugl encode my_text.txt --tokenizer tokenizer.json -o train.bin
frugl encode my_other_text.txt --tokenizer tokenizer.json -o val.bin
frugl train gpt2.frugl --tokenizer tokenizer.json --save adapter_model.safetensors
frugl sample gpt2.frugl --load adapter_model.safetensors --tokenizer tokenizer.json --prompt "Once upon a time"
```

The [adapter](lora.md#lora) also loads in PEFT and `frugl export --merge-lora`
writes the whole model. One matrix computes the queries, the keys and the
values, so `--lora-targets` takes `q,k,v` together.
GPT-2 continues a text and does not chat. `--weights f32` keeps the values of the file.

## Nanbeige 4.3

You chat with [Nanbeige4.3-3B](https://huggingface.co/Nanbeige/Nanbeige4.3-3B) or teach it your work in a budget of 11 GiB.
It is a Llama whose tokens go through its 22
layers twice with the same weights:

```
frugl chat Nanbeige/Nanbeige4.3-3B
frugl new Nanbeige/Nanbeige4.3-3B --chat --lora 16 --weights q4 --batch 1 --context 512 -o nanbeige.frugl
frugl plan nanbeige.frugl --budget 11GiB
```

Its chat format is written with thinking off. A conversation without a system message gets the one of the
model.

## LFM3

You chat with [LFM3-1.7B](https://huggingface.co/LiquidAI/LFM3-1.7B) or teach it your work in a budget of 8 GiB.
It has 24 layers. A convolution over 7 tokens takes the
place of attention in 13 of them.

This needs the newest code. `pip install --force-reinstall git+https://github.com/ambujone/frugl` [builds it with Rust](install.md#the-newest-code) in about two minutes.

```
frugl chat LiquidAI/LFM3-1.7B
frugl new LiquidAI/LFM3-1.7B --chat --lora 16 --weights q4 --batch 4 --context 512 -o lfm3.frugl
frugl plan lfm3.frugl --budget 8GiB
```

LoRA on `q`, `k` or `v` also adapts the matrix `in_proj` of the convolutions and LoRA on `o` their
`out_proj`. Its chat format is written with thinking off.

## Granite

Talk to [granite-4.2-3b](https://huggingface.co/ibm-granite/granite-4.2-3b), serve it or teach it your work in
a budget of 5 GiB:

```
frugl chat ibm-granite/granite-4.2-3b
frugl serve ibm-granite/granite-4.2-3b
frugl new ibm-granite/granite-4.2-3b --chat --lora 16 --weights q4 --batch 4 --context 512 -o granite.frugl
frugl plan granite.frugl --backend cuda --budget 5GiB
```

[granite-3.3-2b-instruct](https://huggingface.co/ibm-granite/granite-3.3-2b-instruct) works too. The weights of
the 8B models were not run.

- Granite 4.2 calls tools. Its chat format is written with thinking off.
- Granite 3.3 without a system message is told that today is April 16, 2025, the day of its release. Give
  your own system message to say another date.
- Keep the learning rate of 2e-4 that `frugl new` writes. At 1e-3 the loss of a test fell from 9.1 to 2.4 and
  then jumped to 24. At 2e-4 it fell to 0.05.

## SmolLM3

Talk to [SmolLM3-3B](https://huggingface.co/HuggingFaceTB/SmolLM3-3B), serve it or teach it your work in a
budget of 5 GiB:

```
frugl chat HuggingFaceTB/SmolLM3-3B
frugl serve HuggingFaceTB/SmolLM3-3B
frugl new HuggingFaceTB/SmolLM3-3B --chat --lora 16 --weights q4 --batch 4 --context 512 -o smollm3.frugl
frugl plan smollm3.frugl --backend cuda --budget 5GiB
```

Its chat format is written with thinking off, as `/no_think` does. Its system message says that today is 08
July 2025, the day of its release, and yours comes after it. With `/system_override` in yours the model
reads yours alone.

## OLMo 2

Talk to [OLMo-2-0425-1B-Instruct](https://huggingface.co/allenai/OLMo-2-0425-1B-Instruct), serve it or teach it
your work in a budget of 4 GiB:

```
frugl chat allenai/OLMo-2-0425-1B-Instruct
frugl serve allenai/OLMo-2-0425-1B-Instruct
frugl new allenai/OLMo-2-0425-1B-Instruct --chat --lora 16 --weights q4 --batch 4 --context 512 -o olmo2.frugl
frugl plan olmo2.frugl --backend cuda --budget 4GiB
```

The 7B and 13B have the same design. Their weights were not run. frugl does not know the chat format of the
32B. If a message has a marker of the chat format in it, such as `<|user|>`, frugl puts a space into it so
that it stays text.

## OLMo 3, Aion and MiniCPM5-MoE

**A LoRA step of MiniCPM5-15B-A2.5B-Midtrain with its 15,002,556,640 params takes 6.94 GiB of GPU memory**, by its plan for 1,024
tokens. That fits a card with 8 GB. Each token goes through 16 of the 160 experts of
[MiniCPM5-15B-A2.5B-Midtrain](https://huggingface.co/ml-resources/MiniCPM5-15B-A2.5B-Midtrain)
(2026-12-01):

```
frugl new ml-resources/MiniCPM5-15B-A2.5B-Midtrain --lora 16 --lora-targets q,k,v,o --weights q4 --batch 1 --context 1024 -o minicpm5.frugl
frugl plan minicpm5.frugl --backend cuda --budget 6.5GiB
```

The first layer has an MLP and the others have experts. LoRA adapts the attention.

[Olmo-3.1-32B-Think](https://huggingface.co/Syninresearch/Olmo-3.1-32B-Think) (2026-12-04) has
32,233,522,176 params. The plan to write text with its weights in 4 bits takes 18.00 GiB:

```
frugl new Syninresearch/Olmo-3.1-32B-Think --lora 16 --weights q4 --batch 1 --context 1024 -o olmo3.frugl
frugl plan olmo3.frugl --sample --weights q4
```

`frugl new` takes Microsoft's Aion 1.0 Instruct too. The three designs were checked on small random models.

## Muse Glimmer 1.5

frugl plans a LoRA step of [Muse Glimmer 1.5 30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) on 1,024 tokens in 6.99 GiB of a GPU with `--budget 6.5GiB`. 13.89 GiB of the weights then wait in the memory of the computer. A larger budget keeps more of them on the GPU.
The model reads text, images and video.
frugl writes a program for its text model with 27,854,780,928 params:

```
frugl new meta-models/Muse-Glimmer-1.5-30B --chat --lora 16 --weights q4 --batch 1 --context 512 -o glimmer.frugl
frugl plan glimmer.frugl --backend cuda --budget 21GiB
```

The program was checked on a small random model. The model itself has not been run with frugl yet. The plans of
a rank-16 LoRA step with q4 weights on a CUDA GPU:

| batch | without a budget | with `--budget 21GiB` | with `--budget 17.5GiB` |
|---|---|---|---|
| 4x128 | 23.58 GiB | 21.14 GiB | 17.99 GiB |
| 1x512 | 24.19 GiB | 21.31 GiB | 17.95 GiB |

`frugl new` refuses a context above 4096 tokens, the longest that was checked. frugl shows this model no
pictures and `frugl export --gguf` does not support it. `--lora-targets` with `gate` adapts the gate of the MLP
and the one of the attention, as the model's files call both `gate_proj`.

## Dory 2.0

You chat with [Dory 2.0-4B](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16) in 2.61 GiB of memory, by the plan for 1,024 tokens with q4 weights and 4 loops.
It is a looped model: of its 52 layers the middle 24 run several times for each
token, with the same weights. More loops compute more for a token and take no
more weights. Talk to it by its id, or serve it to your agents, with tools:

```
frugl chat nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16 --weights q4
frugl serve nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16 --weights q4
```

The model's config.json asks for 4 loops. NVIDIA recommends 2 to start with. To
set them, download the model with `hf`, which `pip install huggingface_hub`
brings, and write `"n_recurrent_loops": 2` in its
config.json:

```
hf download nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16 --local-dir dory
frugl chat dory --weights q4
```

Each layer keeps a cache of its own for each loop. `frugl plan --sample
--weights q4` gives for the weights, the caches and the work memory together:

| context | 1 loop | 2 loops | 4 loops |
|---|---|---|---|
| 1,024 | 2.50 GiB | 2.53 GiB | 2.61 GiB |
| 8,192 | 3.06 GiB | 3.25 GiB | 3.65 GiB |
| 32,768 | 4.83 GiB | 5.59 GiB | 7.11 GiB |

So 8 GB hold a chat of 32,768 tokens at 4 loops, and 24 GB hold one of 131,072,
which plans 21.76 GiB.

To fine-tune it on [conversations](teach-your-data.md#fine-tuning-on-conversations), put
train.jsonl and val.jsonl in the model's directory:

```
frugl new dory/config.json --chat --lora 16 --weights q4 --batch 1 --context 1024 -o dory/tune.frugl
frugl train dory/tune.frugl --backend cuda --budget 14GiB --tokenizer dory/tokenizer.json --save dory/tune.ck
frugl chat dory/tune.frugl --load dory/tune.ck --tokenizer dory/tokenizer.json --weights q4
```

This step plans 14.03 GiB on a CUDA GPU with 2 loops. `const K` in the program
is the number of loops, 1 to 4. `frugl export --merge-lora` writes the tuned
model back into a directory that `frugl chat` reads, with that number of loops.
If you save an adapter instead, use it with a folder of the model whose
config.json has the same number.

Your documents can be long: a LoRA step on a conversation of 8,192 tokens, about
20 pages, plans 12.96 GiB for the GPU, with all 4 loops of the model.
The plan reads only the
config, so you can see it before you download the model:

```
frugl new nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16 --lora 16 --chat --weights q4 --batch 1 --context 8192 -o long.frugl
frugl plan long.frugl --backend cuda --budget 14GiB
```

To train, write the program into the model's directory, next to your documents
in train.jsonl and val.jsonl:

```
frugl new dory/config.json --lora 16 --chat --weights q4 --batch 1 --context 8192 -o dory/long.frugl
frugl train dory/long.frugl --backend cuda --budget 14GiB --tokenizer dory/tokenizer.json --save dory/long.ck
```

<a id="train-every-weight-of-it"></a>
### Train every weight of Dory 2.0

Train all 4.1 billion weights of Dory 2.0-4B with AdamW, and not just a small
add-on, in a step that frugl plans in 14.49 GiB. AdamW keeps its sums in 8 bits
for that. Leave out `--lora` and write
`--weights bf16`:

```
frugl new dory/config.json --chat --weights bf16 --batch 1 --context 1024 -o dory/full.frugl
frugl train dory/full.frugl --backend cuda --budget 14GiB --tokenizer dory/tokenizer.json --save dory/full.safetensors
```

On one 16 GB Tesla T4 with 2 loops a step took 12.9 seconds and 14.1 GiB of the GPU. The run took 28.9 GiB of
the computer's memory, where the sums of AdamW wait. frugl says before the first step if the computer has less.
[More on states in host memory](more-than-your-card-holds.md#optimizer-states-in-host-memory).

## Nemotron 3 and Cascade 3

You fine-tune Nemotron Cascade 3 with its 31.6 billion params on one 16 GB GPU.
[Teach Cascade 3 on one free GPU](more-than-your-card-holds.md#teach-a-30b-model-on-one-free-gpu) with two lines to copy.
That run took 300 steps with `lr = 2e-4` and the files of `frugl download --weights q4`, which need 18 GB of disk.

Plan a fine-tune of the 31.6 billion params of
[Nemotron-Labs-Cascade-3-30B-A3B](https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B)
on one 16 GB GPU: a LoRA step with 1,024 tokens plans 12.70 GiB. See the plan
before you download the model:

```
frugl new nvidia/Nemotron-Labs-Cascade-3-30B-A3B --chat --lora 16 --weights q4 --batch 1 --context 1024 -o cascade.frugl
frugl plan cascade.frugl --backend cuda --budget 13.5GiB --matmul f32
```

Some values of Cascade 3 are too large for f16 and `--matmul f32` keeps them in f32.

To train it, download the model with `hf` from `pip install huggingface_hub` and put
[conversations](teach-your-data.md#fine-tuning-on-conversations) in train.jsonl and val.jsonl in
its directory:

```
hf download nvidia/Nemotron-Labs-Cascade-3-30B-A3B --local-dir cascade
frugl new cascade/config.json --chat --lora 16 --weights q4 --batch 1 --context 1024 -o cascade/tune.frugl
frugl train cascade/tune.frugl --backend cuda --budget 13.5GiB --matmul f32 --sample 0 --tokenizer cascade/tokenizer.json --save cascade/tune.ck
```

The same commands take
[Nemotron-3-Nano-30B-A3B](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16)
and [Nemotron-3-Nano-4B](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16).
These are the plans with q4 weights and rank 16, for training with `--matmul f32`:

| | a LoRA step on a CUDA GPU | a chat of 32,768 tokens |
|---|---|---|
| Cascade 3 and Nemotron-3-Nano-30B-A3B | 1x1024 in 12.70 GiB, with 7.69 GiB of the weights in the memory of the computer | 18.48 GiB |
| Nemotron-3-Nano-4B | 4x1024 in 13.69 GiB | 5.06 GiB |

Talk to the 4B by its id:

```
frugl chat nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16 --weights q4
```

LoRA on `q`, `k` or `v` also adapts the matrix `in_proj` of the Mamba-2 layers.
`up` and `down` adapt the MLPs and the expert that every token goes through. PEFT
loads the adapter that frugl saves and frugl runs one that PEFT saved.
[Three ways to pay attention](three-ways.md) shows how the model works.
