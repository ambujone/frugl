# Will a model fit your GPU for training? Check before you download it

**You can plan a fine-tune of a model with 35 billion parameters for a card with 8 GB, before you download 114
GB.** One command says if a model fits your GPU for training or for chat. This one has 4 billion parameters:

```
frugl fit microsoft/Sico-GUI-4B --task lora --weights q4 --budget 6.5GiB
```

```
microsoft/Sico-GUI-4B: a rank-16 LoRA fine-tune at batch 1 x 1024 tokens fits in 6.50 GiB: planned 6.47 GiB, 30.97 MiB to spare
```

The training step learns from one text of 1,024 tokens. A token is a word or a part of one. No model in mind? `frugl fit`
alone lists [what your computer can teach](check-the-memory.md#frugl-fit), also without a graphics card.

You need [frugl](install.md) and no graphics card. The command downloads only the config of the model, a few kB.
Write the id of any model that [frugl runs](use-a-model-from-hugging-face.md#limits), such as `Qwen/Qwen3-4B`. If
it does not fit, frugl prints what you can change.

<a id="pick-the-budget-for-your-card"></a>
<a id="pick-the-job-and-the-budget"></a>
## Pick the job and the budget for 8, 12, 16 or 24 GB of VRAM

| You want to | `--task` |
|---|---|
| teach a model your work with a small add-on (LoRA) | `lora` |
| talk to a model | `infer` |
| train every weight | `finetune` |
| train with a reward | `grpo` |

`--budget` is the memory that the job may take. These leave room for your screen and for CUDA, which takes about
0.5 GiB:

| Your card | `--budget` |
|---|---|
| 8 GB | `6.5GiB` |
| 12 GB | `10GiB` |
| 16 GB | `14GiB` |
| 24 GB | `21GiB` |

On a Mac or without a card leave out `--budget` and frugl takes 3/4 of your memory.

`frugl fit` alone shows [the biggest model that your computer can
teach](check-the-memory.md#frugl-fit).

<a id="it-does-not-fit-do-the-next-line-that-you-have-not-done"></a>
## It does not fit? Try these in order

1. **Weights in 4 bits:** `--weights q4`. This saves the most.
2. **Shorter texts:** `--context 512` in place of 1,024 tokens.
3. **Fewer bytes for each number:** open the file that `frugl new` wrote and delete the `//` in front of
   `allow store bf16 for activations, store int8 for optimizer;`. The training then stores numbers in 1 or 2 bytes
   in place of 4.
4. **A budget:** `frugl train my-ai/job.frugl --budget 6.5GiB` and the options that you had. frugl computes some
   values again to stay below it.
5. **A smaller model:** a LoRA step of `microsoft/Sico-GUI-0.8B` fits in 1 GiB with 4-bit weights and 4 chats of
   128 tokens.

## Plan the step for your NVIDIA card

`frugl fit` counts all weights on the card. `frugl plan` with `--backend cuda` lets some wait in the memory of your
computer. So 35 billion parameters fit on a card with 8 GB. The step takes 6.99 GiB there with CUDA and 16.88 GiB
of the weights wait:

```
frugl new Qwen/Qwen4-35B-A3B --lora 16 --chat --weights q4 --batch 1 --context 1024 -o qwen4.frugl
frugl plan qwen4.frugl --backend cuda --budget 6.5GiB
```

The last line of the output is what the card needs with CUDA. For your own model write its file in place of
`qwen4.frugl`.

<a id="keep-the-weights-of-an-8b-model-in-bf16"></a>
**Train without 4-bit weights.** Most models come in bf16, 2 bytes for each number. For Qwen3-8B that is 16.4 GB.
On a card with 16 GB the plan is 14.33 GiB, computes nothing twice and 10.16 GiB of the weights wait in your computer:

```
frugl new Qwen/Qwen3-8B --lora 16 --chat --batch 1 --context 1024 -o qwen3-8b.frugl
frugl plan qwen3-8b.frugl --weights bf16 --backend cuda --budget 14GiB
```

To train it give `frugl train` the same `--weights bf16 --backend cuda --budget 14GiB`.

<a id="more"></a>
## What you can train on 8 to 64 GB

[The newest models with their memory](newest-models.md), [what you can train on 8 to 64
GB](https://ambujone.github.io/frugl/what-can-you-train.html) and [two GPUs](train-on-two-gpus.md).

<sub>These are plans for one text of 1,024 tokens a step. [Measured runs next to their plans](memory-measured.md#measured-against-pytorch).</sub>
