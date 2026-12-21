# AI models you can read and run

Six designs from famous open models. Each is one file of fewer than 80 lines
that trains from nothing on a laptop. Change a line and see what happens.

```
examples/shakespeare/fetch.sh
frugl train examples/models/llama.frugl
```

The first command downloads 1.1 MB of Shakespeare. The second trains a model on
it and lets it write.

These are tiny models in the style of the famous ones and not the models
themselves. Each file has the one idea that its model is known for. All read the
same text and have about the same number of weights, so you can compare them.

Start with [llama.frugl](llama.frugl). The other files change one thing in it, so
`diff examples/models/llama.frugl examples/models/qwen3.frugl` shows you the
idea. [gpt2.frugl](gpt2.frugl) is the older design that Llama changed.

| File | The idea | Weights | Held-out loss | Memory of the plan | Time |
|---|---|---|---|---|---|
| [gpt2.frugl](gpt2.frugl) | Every place in the text has numbers of its own, so the model knows the order | 818,048 | to measure | 126.8 MiB | to measure |
| [llama.frugl](llama.frugl) | Turning the numbers of a letter tells how far apart two letters are, and a gate opens or closes each number | 812,288 | to measure | 106.7 MiB | to measure |
| [gemma.frugl](gemma.frugl) | Three layers see only the last 16 letters and one sees everything | 812,288 | to measure | 106.7 MiB | to measure |
| [qwen3.frugl](qwen3.frugl) | What a letter asks for and what it offers get a steady size before they are compared | 812,544 | to measure | 115.2 MiB | to measure |
| [mixtral.frugl](mixtral.frugl) | Eight small experts, and each letter picks two of them | 816,384 | to measure | 146.4 MiB | to measure |
| [qwen3.5.frugl](qwen3.5.frugl) | Three layers keep notes of a fixed size in place of looking back at every letter | 813,932 | to measure | 169.1 MiB | to measure |

## Change this line and see

| File | Change | Held-out loss before | After |
|---|---|---|---|
| gpt2 | `m.letters[text] + m.places` to `m.letters[text]` | to measure | to measure |
| llama | `silu(linear(x, m.gate[l]))` to `1.0` | to measure | to measure |
| gemma | `WINDOW = 16` to `WINDOW = 1` | to measure | to measure |
| qwen3 | `lr = 1e-3` to `lr = 1e-2` | to measure | to measure |
| mixtral | `EXPERTS = 8` to `EXPERTS = 2` | to measure | to measure |
| qwen3.5 | `decay_mul(q, new, decay_solve(k, new, v, fade), fade)` to `v` | to measure | to measure |

## What is left out

The files keep the one idea and leave out other parts of the real models:

- **GPT-2** ([code](https://github.com/openai/gpt-2/blob/master/src/model.py)):
  dropout and smaller start values for the layers that write into the sum.
- **Llama** ([paper](https://arxiv.org/abs/2302.13971), section 2.2): a table of
  its own for the scores of the next letter. All six files share one table.
- **Gemma 3** ([paper](https://arxiv.org/abs/2503.19786)): it has 5 nearby layers
  for each one that sees everything and a window of 1024. It also has QK-Norm, a
  second norm after each part and another turning speed in the nearby layers.
- **Qwen3** ([paper](https://arxiv.org/abs/2505.09388)): several queries share one
  key and value.
- **Mixtral** ([paper](https://arxiv.org/abs/2401.04088)): only the two picked
  experts do any work. Here all eight run and six count for nothing. The numbers
  are the same but it saves no time.
- **Qwen3.5** ([config](https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/main/config.json),
  [Gated DeltaNet paper](https://arxiv.org/abs/2412.06464)): the layer with
  attention also has a gate and QK-Norm. The start values that say how fast the
  notes fade are different too.

## How it was measured

All files use tiny Shakespeare, one character at a time. 90% is for training and
10% is held out. They have 4 layers of 128 channels, look back 128 characters and
train for 3000 steps of 16 pieces of text with the same optimizer.
