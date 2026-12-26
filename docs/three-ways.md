# Three ways to pay attention, each on one page of frugl

Nemotron-Labs-Cascade-3-30B-A3B remembers 32,768 tokens in 432 MiB, as
`frugl plan` lays it out. Its program is 133 lines of text that you can read
and change. See the plan without a download of its 63 GB, in a clone of this
repository with a frugl newer than 0.5.13:

```sh
frugl plan examples/nemotron/cascade-3.frugl --sample --weights q4
```

Each of these three open models replaces most of its global attention with
something else. Nemotron Cascade 3 and Muse Glimmer are also in [Sebastian
Raschka's post](https://sebastianraschka.com/blog/2026/three-great-local-llms-nemotron-cascade-qwen4-muse-glimmer.html)
on models to run at home:

| | Nemotron Cascade 3 | Qwen3.5-35B-A3B | Muse Glimmer 1.5 |
| --- | --- | --- | --- |
| Most layers | 23 Mamba-2 | 30 Gated DeltaNet | 39 with a sliding window |
| Other layers | 6 global attention | 10 attention | 13 global attention |
| What most layers remember | 64 matrices of 128 x 64 | 32 matrices of 128 x 128 | keys and values of the last 2,048 tokens |
| Params | 31,577,937,344 | 34,660,610,688 | 27,854,780,928 |
| Planned cache at 32K tokens | **432 MiB** | **1.31 GiB** | **0.99 GiB** |
| Cache if all these layers had its attention | 1.81 GiB | 5.00 GiB | 3.25 GiB |
| Saved | 1.39 GiB | 3.69 GiB | 2.26 GiB |
| Planned memory to run it in 4 bits | 18.49 GiB | 19.99 GiB | 17.11 GiB |
| Lines of frugl | 133 | 253 | 195 |

The memory is what `frugl plan` lays out for one conversation, with the cache in
float32. These are plans: the three large models have not run in frugl at full
size. The row "if all these layers had its attention" multiplies the cache
of one attention layer by the number of layers.

## Nemotron: a state in place of keys and values

A Mamba-2 layer keeps one matrix for each head. At each token the matrix
decays, takes the token in and answers. This is the line that does it:

```rust
let y = decay_mul(c, b * dt.reshape(B, G, HG, T, 1), xs, dt * a) + xs * m.d[i].reshape(G, HG, 1, 1);
```

frugl derives the rest from the page: the cache with its states, the gradients
and the LoRA step.

Talk to its small sister with the same design, Nemotron-3-Nano-4B. It takes a
download of 7.9 GB and a planned 5.07 GiB of memory in 4 bits at 32K tokens:

```sh
curl -fL -o "examples/nemotron/#1" "https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16/resolve/main/{model.safetensors,tokenizer.json,tokenizer_config.json,chat_template.jinja}" &&
frugl chat examples/nemotron/nano-4b.frugl --load examples/nemotron/model.safetensors --tokenizer examples/nemotron/tokenizer.json --weights q4
```

On the real weights both were compared with Hugging Face transformers over 120
tokens. The 4B ran as one program and Cascade 3 one block after the other:

| | Largest logit | Largest difference | Same next token |
| --- | --- | --- | --- |
| Nemotron-3-Nano-4B, the whole program | 23.1 | 0.0001 | 120 of 120 |
| Cascade 3, its 52 blocks one after the other | 27.7 | 0.0004 | 120 of 120 |

`frugl new` writes such a program from the config.json of the model, with the LoRA
and the context that you ask for. [The guide](guide.md#nemotron-3-and-cascade-3)
plans a fine-tune of Cascade 3 on one 16 GB GPU with it.

The programs also hold a LoRA of rank 16 on the Mamba-2 and attention layers.
With the weights in 4 bits and one row in a batch, `frugl plan` lays out a
training step that fits these cards. No card has run one yet:

| Card | Model | Tokens in a row | Planned |
| --- | --- | --- | --- |
| 16 GB | Nemotron-3-Nano-4B | 1,024 | 11.36 GiB |
| 24 GB | Cascade 3 | 2,048 | 22.31 GiB |
| 128 GB | Cascade 3 | 1,024 | 25.73 GiB, with nothing recomputed |

```sh
sed 's/T = 32768/T = 2048/' examples/nemotron/cascade-3.frugl > cascade-lora.frugl
frugl plan cascade-lora.frugl --weights q4 --backend cuda --budget 24GB
```

## Qwen3.5: Gated DeltaNet

A Gated DeltaNet layer also keeps a matrix for each head. Before it writes a
token it takes out what the matrix already says about the token's key.

```sh
frugl new Qwen/Qwen3.5-35B-A3B -o qwen.frugl --batch 1 --context 32768
frugl plan qwen.frugl --sample --weights q4
```

## Muse Glimmer: a sliding window

39 layers read the last 2,048 tokens and every fourth layer reads all of them.
frugl sees the window in the page's `causal_mask` and keeps only the keys and
values that a layer still reads, so the cache takes 0.99 GiB and not 3.25 GiB.
Both kinds share 2 key/value heads between 32 query heads. The program was
checked up to 4,096 tokens and the second line plans it for 32K.

```sh
frugl new meta-models/Muse-Glimmer-1.5-30B -o glimmer.frugl --batch 1 --context 4096
sed 's/T = 4096/T = 32768/' glimmer.frugl > glimmer-32k.frugl
frugl plan glimmer-32k.frugl --sample --weights q4
```

## Your own design

Small programs of these ideas and four others are in
[examples/designs](../examples/designs). Change a line and train one on your
own text.
