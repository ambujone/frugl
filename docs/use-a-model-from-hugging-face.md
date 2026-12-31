# Use any model from Hugging Face or PyTorch

**You turn a model from Hugging Face into a program that you can read, run and change.** See what a LoRA step of
SmolLM2-1.7B takes:

```
frugl new HuggingFaceTB/SmolLM2-1.7B --lora 16 -o smollm2-1.7b.frugl
frugl plan smollm2-1.7b.frugl --budget 12GiB
```

This step of 4 rows of 128 tokens plans 5.93 GiB. The two lines need no weights, just the `config.json` of the model.

Run the commands below that name `examples/` in the folder that [holds it](install.md#get-the-examples).

## SmolLM2-135M from Hugging Face

**You go from a model on Hugging Face to a program of about 110 lines that you can read, run and change.**
[SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M) has 134,515,008 params and is a download of
269 MB. frugl reads the model's own files:

```
curl -fL --create-dirs -o "smollm2/#1" "https://huggingface.co/HuggingFaceTB/SmolLM2-135M/resolve/main/{config.json,model.safetensors,tokenizer.json}"
frugl new smollm2/config.json -o smollm2/smollm2.frugl
frugl sample smollm2/smollm2.frugl --load smollm2/model.safetensors --tokenizer smollm2/tokenizer.json --prompt "The largest planet in the solar system is" --temperature 0 --tokens 12
```

```
The largest planet in the solar system is Jupiter. It is the largest planet in the solar system and
```

At temperature 0 you get the same text each time. The first run compiles the model, which took 15 to 70 seconds
on an M4 and up to 3.5 minutes when it was busy. After that 60 tokens take under a second. `--backend interp`
needs no compiler. It wrote 8 tokens in 32 seconds. The program reads and writes up to 128 tokens. `T` in it sets that number.

Give `--prompt` more than once to write several texts at once:

```sh
frugl sample smollm2/smollm2.frugl --load smollm2/model.safetensors --tokenizer smollm2/tokenizer.json --temperature 0 --tokens 40 --prompt "The capital of France is" --prompt "Once upon a time, there was a little dragon who"
```

The texts come in the order of the prompts with a line `---` between them. Text `k` draws with seed
`--seed + k`, so the same prompt given 8 times gives 8 different texts at a temperature above 0. `--rows N` sets how
many run at once, at most 16 if you do not give it. Each row takes memory for its own KV cache, the values that
the model keeps of the text so far. 16 texts at once gave 739 tokens per second on an M4 with Metal and one gave 257.
[Qwen 3.5](run-qwen.md#qwen-35) and [Inkling-2-Mini](run-qwen.md#inkling-2-mini) write one text after another.

Start from a ready-made small copy of a model: Gemma 4 26B-A4B is a download of
16.4 GB in NVFP4 and of 51.6 GB as Google publishes it.

```
frugl new RedHatAI/gemma-4-26B-A4B-it-NVFP4 --chat --lora 16 -o gemma.frugl
frugl new Qwen/Qwen3-0.6B-FP8 --chat --lora 16 -o qwen.frugl
frugl chat openbmb/MiniCPM5-2B-MLX --weights q4
```

frugl reads the NVFP4 and FP8 weights that ModelOpt and compressed-tensors write,
as in the copies of NVIDIA, Red Hat and Unsloth, the FP8 weights that Qwen
publishes and MLX's weights of 2 to 8 bits in groups of 64. `--weights q4` or `q8` packs those again. An
export writes floats and a `config.json` for them, so transformers loads it. For
a mixture of experts take the NVFP4 or FP8 copy and for pictures the original
model or its FP8 copy.

The tokenizer is the model's `tokenizer.json`, with a byte-level or a SentencePiece BPE model. If frugl
cannot follow a part of the file, the error names it. A prompt starts with the tokens that the file puts first,
such as `<|begin_of_text|>` for Llama 3. If frugl does not know that part of the file it says so. The text of a special token in a prompt, such as
`<|endoftext|>`, becomes that token.

<a id="fine-tuning"></a>
### Fine-tune SmolLM2-135M on your own text

You train every weight of SmolLM2-135M with a budget of 2.25 GiB, here on tiny Shakespeare in the folder that [holds
`examples`](install.md#get-the-examples):

```
examples/shakespeare/fetch.sh
frugl encode examples/shakespeare/shakespeare.txt --tokenizer smollm2/tokenizer.json -o smollm2/train.bin
frugl encode examples/shakespeare/shakespeare_val.txt --tokenizer smollm2/tokenizer.json -o smollm2/val.bin
frugl train smollm2/smollm2.frugl --budget 2.25GiB --tokenizer smollm2/tokenizer.json --prompt "ROMEO:" --sample 80 --save tuned.ck
```

The step of 4 x 128 tokens plans 2.34 GiB. The budget brings it to 2.25 GiB. In a run of 200 steps the loss on
held-out text fell from 3.566 to 3.272 in 12 minutes on a busy M4. The process peaked at 2.52 GB. To load the result
in transformers write it under the names of the Hugging Face file and put `config.json` next to it:

```
frugl export smollm2/smollm2.frugl --load tuned.ck -o tuned/model.safetensors
```

## Models checked against transformers

**frugl gives the numbers of Hugging Face transformers.** Talk to a chat model of this table or of the
sections on its family of models by its id. A base model such as SmolLM2-135M or GPT-2 [goes on with a
text](#write-with-a-base-model-and-teach-it-your-text) and does not chat:

```
frugl chat Qwen/Qwen3-0.6B
```

A model gives a score, a logit, to each token that could come next. The table has the largest difference
between the logits of frugl and those of transformers on the model's own weights. Granite, SmolLM3 and OLMo 2
ran with their weights in bf16 and the others in 32 bits. Greedy decoding, which always takes the most likely token, gave the same text for every prompt
tried. The last column is a memory budget that a full fine-tune ran in.

| | logits within | full fine-tune in |
|---|---|---|
| [SmolLM2-135M](#smollm2-135m-from-hugging-face) | 1.4e-4 | 2.25 GiB |
| [Qwen2.5-0.5B](run-qwen.md#qwen25-05b-from-hugging-face) | 2.8e-4 | 4.5 GiB |
| [Qwen2.5-3B](run-gemma-llama-and-more.md#llama-32-1b-from-hugging-face) | 1.6e-4 | 20.04 GiB, 5 steps |
| [Qwen3-0.6B](run-qwen.md#qwen3-06b-from-hugging-face) | 1.6e-4 | 4.5 GiB |
| [Llama 3.2 1B](run-gemma-llama-and-more.md#llama-32-1b-from-hugging-face) | 1.1e-4 | 8.25 GiB, 50 steps |
| [TinyLlama 1.1B](run-gemma-llama-and-more.md#tinyllama-11b-from-hugging-face) | 5.3e-5 | 7 GiB |
| [Qwen3.5-0.8B, 2B and 4B](run-qwen.md#qwen-35) | 1.6e-4 | only LoRA was run |
| [Gemma 3 270M](run-gemma-llama-and-more.md#gemma-3-270m-from-hugging-face) | 1.1e-4 | 4.5 GiB |
| [Gemma 3 4B](run-gemma-llama-and-more.md#gemma-3-4b-from-hugging-face) | 3.4e-4 | only LoRA was run |
| [Gemma 4 E2B](run-gemma-llama-and-more.md#gemma-4-e2b-from-hugging-face) | 4.0e-4 | only LoRA was run |
| [Gemma 4 E4B](run-gemma-llama-and-more.md#gemma-4-e4b) | 3.6e-4 | only LoRA was run |
| [Granite 3.3 2B and 4.2 3B](run-gemma-llama-and-more.md#granite) | 1.4e-4 | only LoRA was run |
| [SmolLM3-3B](run-gemma-llama-and-more.md#smollm3) | 5.9e-4 | not run |
| [OLMo 2 1B](run-gemma-llama-and-more.md#olmo-2) | 8.2e-5 | not run |

The other designs were compared on small models with random weights: the logits are within 1.0e-4 and
the greedy tokens are the same. A test in `crates/frugl-train/tests` does it for each design. Its first
lines say how to run it and how to repeat the checks of this table on your computer.

The tokenizer was compared too, on up to 1.75 million strings for each of SmolLM2, Qwen2.5, Qwen3,
Llama 3, Llama 2, Mistral 7B and Gemma 3. It gave the tokens of Hugging Face for all but 18. Those 18 have a
control character that SmolLM2 has no token for. Hugging Face drops it and frugl reports an error.

[The newest LLMs](newest-models.md) with their memory and commands have a page of their own.

## Other Llama-family models

**One command turns a model on Hugging Face into a program that you can read, plan and train:**

```
frugl new HuggingFaceTB/SmolLM2-1.7B --lora 16 -o smollm2-1.7b.frugl
frugl plan smollm2-1.7b.frugl --budget 12GiB
```

`frugl new` downloads only the model's `config.json` and needs no weights to plan. It also takes the path
of a `config.json`. `--batch` and `--context` set the size of a step, 4 rows of 128 tokens by default.
`--lora 16` trains [LoRA](lora.md#lora), a small add-on. This step plans 5.93 GiB. `--chat` writes a program
that learns from [conversations](teach-your-data.md#fine-tuning-on-conversations).

Without `--lora` every weight trains. That takes 22.04 GiB for this model. The program has an `allow`
line behind `//` that lets frugl store some values in 16 or 8 bits. Remove the `//` and the step fits in 12 GiB.

### Write with a base model and teach it your text

A base model goes on with a text and does not chat. This works for every model below that has its weights on
Hugging Face. Here it is SmolLM2-135M, a download of 269 MB:

```
cp -RL "$(frugl download HuggingFaceTB/SmolLM2-135M)" base
frugl new base/config.json -o base/write.frugl --batch 1 --context 128
frugl sample base/write.frugl --load base/model.safetensors --tokenizer base/tokenizer.json --prompt "The capital of France is" --tokens 40 --temperature 0
```

To teach it your own text, turn two text files into tokens. The second one is for the test. Then train:

```
frugl new base/config.json -o base/learn.frugl
frugl encode my_text.txt --tokenizer base/tokenizer.json -o base/train.bin
frugl encode my_other_text.txt --tokenizer base/tokenizer.json -o base/val.bin
frugl train base/learn.frugl --tokenizer base/tokenizer.json --budget 2.25GiB --save my.ck
```

The budget is the one for SmolLM2-135M. For another model run `frugl plan base/learn.frugl` first and give a
budget near what it prints. If your computer has less remove the `//` in front of the `allow` line of the
program. The [table](#models-checked-against-transformers) has budgets that ran.

A larger model comes in several weight files with an index. Give `--load` the file
`model.safetensors.index.json` then.

### Which models `frugl new` takes

- **By their config:** `LlamaForCausalLM`, `MistralForCausalLM`, `Qwen2ForCausalLM`, `Qwen3ForCausalLM`,
  `Gemma3ForCausalLM`, `GPT2LMHeadModel` and the designs that have a section of their own.
- **The text model of a model that also reads pictures**, for any `ForConditionalGeneration` whose
  `text_config` is one of these models and whose files name its tensors `model.language_model.` or
  `language_model.`. MiniCPM-V 4.7 and MiniCPM-OCR have the text model of a Qwen 3.5. LFM3-VL and
  LFM3-Omni have an LFM3. If frugl's tests never ran the class around the text model, `frugl new` and
  `frugl chat` say so and name [the comparison](add-a-model.md#4-compare-with-the-original) to run first.
- **Any other design:** [write a page of text](add-a-model.md).

frugl writes a program only when it computes what transformers computes. Otherwise it stops and names
the field of the config, such as a `rope_scaling` that is neither Llama 3's nor YaRN, a `sliding_window` shorter
than the context or an activation other than SiLU. It also refuses sizes far above those of any model.

To train you need the weights as `.safetensors` and a `tokenizer.json` with a byte-level or
SentencePiece BPE model. No real Mistral weights were run, only a small random model.

## Any other model from Hugging Face or PyTorch

frugl writes the language models [above](#other-llama-family-models) by itself. For
other models `frugl new` asks PyTorch for the graph of the model and writes that as a
program that you can read, change and train. It needs `pip install torch
transformers`, and for the models of timm also `pip install timm`:

```
pip install torch transformers
frugl new BAAI/bge-small-en-v1.5 -o bge.frugl
frugl plan bge.frugl --budget 1GiB
```

The first line that starts with `frugl` writes the program `bge.frugl` and the
weights `bge.safetensors`. `--batch` and `--context` set `B` and `T`. `T` is always 77
for CLIP. No code of the model's repository runs and no pickle is read. What you get
depends on the model:

| Model | The columns of a batch | It learns |
|---|---|---|
| Embeddings, such as BGE, E5 and all-MiniLM | `idx`, `mask` and `idx_2`, `mask_2` | that two texts of a row belong together |
| `ForSequenceClassification`, also rankers | `idx`, `mask`, often `kind`, and `label`, or `y` for numbers | the class or the numbers of a text. With several tags for a text `label` has a 1 for each that is right |
| `ForMaskedLM`, such as BERT and RoBERTa | `idx`, `mask`, `label` | the tokens that `label` has. -100 marks the other places |
| `ForTokenClassification` | `idx`, `mask`, `label` | a class for each token |
| T5 and translators such as OPUS-MT | `idx`, `mask`, `before`, `label` | the next token of the answer. `before` is the answer moved right by one |
| CLIP | `image`, `idx`, `mask` | which text belongs to which image |
| Image classifiers of transformers and timm | `image`, `label` | the class of an image |
| GPT-2, OPT and other language models | tokens in `train.bin` and `val.bin` | the next token |

`mask` is 1 at the tokens of a text and 0 where it is filled up. The tokenizer of the
model makes both. This writes pairs of texts for the model above. `questions` and `answers` are two
lists with 1,000 of your texts each:

```python
import numpy as np
from safetensors.numpy import save_file
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("BAAI/bge-small-en-v1.5")

def columns(texts, end):
    t = tokenizer(texts, padding="max_length", truncation=True, max_length=128, return_tensors="np")
    return {"idx" + end: t["input_ids"].astype(np.int32), "mask" + end: t["attention_mask"].astype(np.int32)}

save_file({**columns(questions, ""), **columns(answers, "_2")}, "train.safetensors")
```

A model that reads two texts as one row, such as a ranker, gets both from
`tokenizer(questions, answers, ...)`. Its `token_type_ids` are the column `kind`, 0 in the
first text and 1 in the second. Some models want a word such as `query: ` in front of
each text. Their page says which.

Write `val.safetensors` the same way from other pairs. Then `frugl train bge.frugl
--save bge.ck` trains it and `frugl export bge.frugl --load bge.ck -o new.safetensors`
writes the params back under the names that they have in PyTorch, after `model.`.

### A model of your own from PyTorch

`frugl new model.pt2` writes a frugl program for your own PyTorch model. Export the model with a batch and a context that are no size of the model, such as 97 and
127. This needs PyTorch 2.9 or newer:

```python
import torch

tokens = torch.zeros(97, 127, dtype=torch.long)
exported = torch.export.export(model.eval(), (tokens,))
torch.export.save(exported, "model.pt2")
```

```
frugl new model.pt2 -o mine.frugl
```

The program starts with `const B = 97;  const T = 127;`. Set `B` to the batch that you
want to train with and `T` to your context, up to the one that you exported. Set the
steps and the learning rate in the `train` block. Then plan and train:

```
frugl plan mine.frugl --budget 4GiB
```

A model that takes only tokens learns from `train.bin` and is tested on `val.bin`, both
next to the program. Write them from two text files with the tokenizer of your model:

```
frugl encode my_text.txt --tokenizer tokenizer.json -o train.bin
frugl encode my_other_text.txt --tokenizer tokenizer.json -o val.bin
frugl train mine.frugl --save mine.ck
```

Any other model learns from `train.safetensors` and `val.safetensors`. Its `batch` line
names the columns and [Your own columns](train-on-numbers.md#your-own-columns) shows how to write them.

The model takes one or more tensors whose first axis is the batch and gives one tensor.
The shape of that says how it learns: logits `[B, T, V]` learn the next token if the
model takes only tokens `[B, T]`, and a label for each place otherwise. `[B, K]` learns
a class of each row, `[B, K, H, W]` a class of each pixel and `[B]` or `[B, 1]` a number.
A model that gives a single number gives its own loss. Change the `loss` line of the
program for anything else.

A param with `requires_grad = False` stays frozen, and so do buffers such as the mean and
the variance of a batch norm. An op that frugl does not know is an error with its name,
the module and the line of your model that calls it.

### Change the program

The layers are a loop, the params and most lines have the names of the model, and each
line shows its shape. So a change is a line or two:

- **Dropout.** Wrap a value in `dropout(x, 0.1)`, such as what a layer adds to `x`. It is
  on in training and off in evaluation. BERT has it after the embeddings and on the
  output of the attention and of the MLP.
- **Another norm.** `frugl parts` lists the functions that come with frugl, such as
  `norm(x, scale)`. Call one of these or write your own function above `forward`. Leave the
  param of a bias that nothing reads any more, since every tensor of the weights file needs
  a param. `frugl check` then says that it learns nothing.
- **LoRA.** Add two params for each matrix and add their product to it. Params without a
  tensor in the file start from what stands after `=`:

```frugl
  param query_a: f32[L, 8, C] = normal(0.02);
  param query_b: f32[L, C, 8] = zeros;
```

```frugl
    let turned = (x @ m.query[l].T + x @ m.query_a[l].T @ m.query_b[l].T * 2.0 + m.query_bias[l]).reshape(B, T, 12, 32).permute(0, 2, 1, 3);
```

A `freeze` line in the `train` block keeps the params of the model as they are and trains
only the new ones. It takes their names, where `*` stands for any letters:

```frugl
  freeze    *embeddings, *_LayerNorm, *_dense, *_bias, query, key, value;
  store     f32 for frozen;
```

Without the `store` line the frozen params round to bf16. If the program has a `freeze` line, add
the names to it. A higher rate suits LoRA, such as `lr = 1e-3`. [LoRA](lora.md#lora) has more.

## Limits

- Pre-alpha with one author.
- Sizes are fixed when the program is compiled. Language models run so far: GPT-2, a small Llama, SmolLM2-135M and 360M,
  Qwen2.5-0.5B and 3B, Llama 3.2 1B, TinyLlama 1.1B, Qwen3-0.6B and 8B,
  Qwen3.5-0.8B, 2B, 4B and 9B, Qwen3.8-27B, Dory 2.0-4B, Gemma 3 270M and 4B,
  Gemma 4 E2B and E4B, granite-3.3-2b-instruct, granite-4.2-3b, SmolLM3-3B and
  OLMo-2-0425-1B-Instruct. Pictures work with Qwen 3.5 and were checked only with the 0.8B.
  Gemma 3 4B and Gemma 4 read only text in frugl and so do Qwen2-VL,
  Qwen2.5-VL and Qwen3-VL. Qwen2-VL, Qwen2.5-VL, Gemma 4 12B and 26B-A4B,
  Qwen4-35B-A3B, Inkling-2-Mini, ZAYA1.5, Muse Glimmer 1.5, Nemotron 3, Cascade 3 and Mistral 5 Nano have a program that was checked on
  a small model with random weights. Of these the whole Qwen4-35B-A3B, Cascade 3 and ZAYA1.5 also answered and trained on a T4.
- Training data is text, conversations or columns of numbers. Chat knows these
  formats (templates): ChatML (SmolLM2, Qwen2.5, Qwen2.5-VL), that of Qwen3-VL,
  those of Qwen3, Qwen 3.5, Qwen 3.6, Qwen 3.8, Qwen 4, Gemma 4, Nanbeige 4.3, MiniCPM5 and LFM3
  with thinking off, Granite 3.3, OLMo 2 Instruct, Llama 3, Gemma 3,
  Mistral 7B Instruct v0.3, Mistral 5 Nano, Muse Glimmer 1.5 without its messages to itself and
  Nemotron 3, Granite 4.2, Inkling 2, ZAYA1.5 and SmolLM3 with thinking off. Only those of Qwen3, Qwen 3.5, Qwen 3.6, Qwen 3.8,
  Qwen 4, Nemotron 3, Granite 4.2, Inkling 2 and Mistral 5 Nano write tool calls.
- Weights split across several files (as Qwen2.5-3B and Llama 3.2 3B come) load
  through their `model.safetensors.index.json`. That was checked on SmolLM2-135M
  split into two files and on Qwen2.5-3B on a Kaggle CPU machine. Qwen3-1.7B has
  also been loaded from its two files to generate text on a T4 but not compared
  with transformers.
- Three kinds of tokenizer (which splits text into tokens): one token per
  character, GPT-2's from llm.c's tokenizer file and a Hugging Face
  `tokenizer.json` with a BPE model. The BPE model can be byte-level
  (GPT-2, SmolLM2, Qwen2.5, Qwen3 and Llama 3) or SentencePiece's (Llama 2,
  Mistral, Gemma 3 and Gemma 4). Unigram models such as T5's do not load.
- The budget covers the training step: its params, optimizer state and
  temporary buffers. It does not cover the rest of the process: the
  data, the runtime and the compiled step. With the C backend, evaluation and
  sampling run on the step's params and in its memory. Two peaks of the whole
  process on macOS from before frugl 0.5.10: the TinyStories step planned
  1.10 GiB (1.18 GB) and peaked at 1.21 GB. The GPT-2 124M step at batch 4x64
  planned 1.93 GiB (2.07 GB) and peaked at 2.12 GB as the example runs it,
  starting from `gpt2_124M.bin` with evaluation. The two steps now plan 676 MiB
  and 1.80 GiB.
- The 8.25 GiB plan of Llama 3.2 1B stores activations in bf16 and optimizer
  state in int8, which changes results a little. Most of the saving comes
  from the int8 state. It is at batch 1x128 on a fanless M4 MacBook Air. There
  a step takes 2.9 s and the longest run so far is 50 steps.
- On Linux install OpenBLAS (`libopenblas-dev`): without it frugl uses
  its own matrix multiply (GEMM). That is about 10x slower than Apple's
  Accelerate at GPT-2 size.
- The Metal backend (`--backend metal`, macOS only) runs every example.
  With `--gemm mps` it is about 2x faster than the C backend at GPT-2
  size but slower on the tiny model. Its training step has not been
  compared with a GPU framework. [Against Ollama](use-your-graphics-card.md#against-ollama-on-a-mac)
  compares how it generates text.
- The CUDA backend (`--backend cuda`, needs an NVIDIA GPU) is new.
  Most of its measurements are from a Tesla T4. Some larger models ran on an L4
  or an A10. The [benchmarks](benchmarks.md#training-gpt-2-on-a-tesla-t4) have the times
  next to other tools.
- LoRA (which trains a small add-on instead of all the weights) is behind
  Unsloth on CUDA. On Qwen3-0.6B at batch 4x128 and rank 16 on a T4 a step
  takes frugl 166.4 ms and 3,352 MiB of GPU memory. Unsloth with 16-bit weights
  took 141.7 ms and 2,376 MiB in the same session. Its 4-bit setting used the
  least memory in an earlier run: 1,163 MiB ([LoRA](lora.md#lora)).
- q8 and q4 weights on CUDA are read as they are stored only when a model
  generates text. Reading a prompt and training with QLoRA widen them a slice
  at a time for cuBLAS, to f16 or for a q8 training step to f32. With
  Qwen3-8B in q4 on an L4, the first token of a 596-token prompt took 1.05 s
  against 0.21 s in llama.cpp. That was before each matmul of a prompt ran as
  one GEMM in f16.
- The largest full fine-tune so far is Qwen2.5-3B for 5 steps on a Kaggle CPU
  machine. The largest LoRA fine-tune is [Qwen3-30B-A3B](run-qwen.md#lora-on-the-attention)
  for 30 steps on an NVIDIA A10.
