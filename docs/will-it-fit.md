# Will it fit on your GPU? See the memory before you download an LLM

**A model with 35 billion parameters, a card with 8 GB, and the plan says that you can fine-tune it.** You
know before you download 114 GB. With a release after 0.5.16 `frugl fit` alone shows [the biggest model that
your computer can teach](check-the-memory.md#frugl-fit). Ask for any model in one line, here for one with 4 billion parameters on
the same card:

```
frugl fit microsoft/Sico-GUI-4B --task lora --weights q4 --budget 6.5GiB
```

```
microsoft/Sico-GUI-4B: a rank-16 LoRA fine-tune at batch 1 x 1024 tokens fits in 6.50 GiB: planned 6.47 GiB, 30.97 MiB to spare
```

It reads the config of the model, a few kB. LoRA teaches a model with a small add-on and leaves the model
as it is. Write the id of any model that [frugl runs](use-a-model-from-hugging-face.md#limits), such as `Qwen/Qwen3-4B`. frugl is free and open source. [Install
it](install.md#install) first.

## Pick the budget for your card

| Your card | LoRA with `--budget` |
|---|---|
| 8 GB | `6.5GiB` |
| 12 GB | `10GiB` |
| 16 GB | `14GiB` |
| 24 GB | `21GiB` |

The rest of the card is for CUDA, which takes about 0.5 GiB, and for your screen. Leave out `--budget` and frugl takes 3/4 of the
memory of the computer, which is right for a Mac or a computer without a graphics card.

| You want to | `--task` |
|---|---|
| teach a model your work with a small add-on | `lora` |
| talk to a model | `infer` |
| train every weight | `finetune` |
| train with a reward | `grpo` |

## It does not fit? Do the next line that you have not done

frugl tries most of these for you and prints which of them fits.

1. **Weights in 4 bits:** `--weights q4`. This saves the most.
2. **Shorter texts:** `--context 512` in place of 1,024 tokens.
3. **Two lines in the program:** open the file that `frugl new` wrote and take the `//` away in front of
   `allow store bf16 for activations, store int8 for optimizer;`.
4. **A budget:** `frugl train my-ai/job.frugl --budget 6.5GiB` and the options that you had. frugl computes
   some values again to stay below it. With an NVIDIA GPU it also keeps weights in the memory of the
   computer.
5. **A smaller model:** a LoRA step of `microsoft/Sico-GUI-0.8B` fits in 1 GiB.

## Plan the step for your NVIDIA card

This is how 35 billion parameters fit on a card with 8 GB. The step plans 6.96 GiB there and keeps 16.88 GiB of the weights in
the memory of your computer:

```
frugl new Qwen/Qwen4-35B-A3B --lora 16 --chat --weights q4 --batch 1 --context 1024 -o qwen4.frugl
frugl plan qwen4.frugl --backend cuda --budget 6.5GiB
```

The last line of the output is what the card has to hold, with CUDA. The same two lines work for a
model of your own: `frugl plan my-model.frugl`.

## Keep the weights of an 8B model in bf16

**16.4 GB of weights, a card with 16 GB and the LoRA step plans 13.95 GiB in all.** You train on the weights of
Qwen3-8B in bf16, as they come in the download, and not in 4 bits. 3.41 GiB of them wait in the memory of your
computer:

```
frugl new Qwen/Qwen3-8B --lora 16 --chat --batch 1 --context 1024 -o qwen3-8b.frugl
frugl plan qwen3-8b.frugl --weights bf16 --backend cuda --budget 14GiB
```

`frugl fit` plans for one memory and says that these weights do not fit in 14 GiB. `frugl plan` with
`--backend cuda` lets some of them wait in the memory of your computer.

To train it give `frugl train` the same `--weights bf16 --backend cuda --budget 14GiB`.

## More

- [The newest models with their memory](newest-models.md).
- [What can you train on 8 to 64 GB?](https://ambujone.github.io/frugl/what-can-you-train.html) Pick your
  computer and copy the command.
- [Two GPUs](train-on-two-gpus.md).
- [How frugl plans the memory](memory-planning.md).

<sub>These are plans for one text of 1,024 tokens a step. The 1 GiB is for 4 chats of 128 tokens with the
weights in 4 bits. [Measured runs next to their plans](memory-planning.md#measured-against-pytorch).</sub>
