# Export a fine-tuned LLM to GGUF, Ollama or PyTorch

<a id="take-your-model-to-ollama-llamacpp-or-pytorch"></a>
**One command converts your fine-tuned model to GGUF. If Ollama runs on this computer, it gets the model too.**
Run the commands in the folder that [holds `examples`](install.md#get-the-examples).
This exports the model of the [pirate fine-tune](pirate.md):

```
frugl export smol/pirate.frugl --load pirate.ck --merge-lora --ollama -o pirate.gguf
```

```
...
wrote pirate.gguf
wrote pirate.Modelfile
talk to it: ollama run pirate
...
```

For PyTorch go to [Take your own model to PyTorch](#take-your-own-model-to-pytorch).

<a id="use-your-model-in-ollama"></a>
## Convert your model to GGUF and run it in Ollama

`frugl export --ollama` writes your model as a GGUF file, the format Ollama reads,
and a Modelfile next to it. If Ollama runs on this computer it gives it the model too, as with
the command at the top of this guide. [Teach the model that you run in
Ollama](run-your-model-in-ollama.md) has the short way. This is every detail.

At the end the export asks the file and the trained model up to 200 questions of the program's
`val` file and says how many each has right. After about two minutes it stops and
counts what it has. A model that needs longer than that for its first replies gets
no score. If most answers there are sentences, as those of the pirate, it
says how many replies are the same word for word. The files are ready before that,
so Ctrl-C keeps them and the command still ends well.

Talk to the model:

```
ollama run pirate "Where should I go on holiday?"
```

If Ollama is not running, the export prints the command that gives it the model: `ollama create
pirate -f pirate.Modelfile`. If it has a model of that name, the command has a free one.

The model gets the name of the file in small letters. The GGUF file holds the
model's tensors, its config, its tokenizer and its chat template, taken from the
folder of the program's `model ... from` file.

<a id="how-good-the-model-is-there"></a>
### How good the GGUF file is in Ollama

The GGUF file of `frugl export --ollama` has 5 bits per value in the matrices that LoRA changed. Matrices that q4
holds exactly have 4. It has about the size of the Q4_K_M files that most models
in Ollama have.

frugl keeps the q4 weights as they are, halves the steps between them and rounds
each row so that its errors cancel in what the LoRA reads. So the file keeps what
[plain rounding to 4 bits](lora.md#qlora) would remove.

Right answers to questions that training did not see, after LoRA next to q4 weights.
The jobs are to name one of 77 topics of a bank question and to read the fields of a
receipt. Both files have the size of Q4_K_M or less:

| Model and job | Questions | `frugl score` | This file in Ollama 0.40.23 | Merged and rounded to Q4_K_M |
|---|---|---|---|---|
| SmolLM2-135M, topics | 800 | 78.9% | 79.2% | 70.8% |
| SmolLM2-135M, receipts | 400 | 89.2% | 90.5% | 59.0% |
| Qwen3-0.6B, topics | 400 | 72.2% | 71.2% | 69.8% |
| Qwen3-0.6B, receipts | 400 | 86.2% | 86.0% | 90.0% |

The last column has the first 400 questions of each job and was read in PyTorch.

frugl reads the score of the file from the values in it and does not start Ollama.

`--weights` picks another size: `q8` for 8 bits per value, rounded in the same way, and
`bf16` or `f16` for 16. A merged LoRA for support tickets on
[Krill-0.8B](https://huggingface.co/SovereignStudio/Krill-0.8B) (2026-12-25), a Qwen 3.5, gives
files of 530 MB, 812 MB and 1.5 GB.

<a id="which-models-it-takes"></a>
### Which models you can convert to GGUF

`frugl export` writes GGUF files of Llama models, such as SmolLM2 and Llama 3.2, Qwen2.5, Qwen3, also
with a mixture of experts, Qwen 3.5 and Gemma 3. With `--gguf` it writes the matrices
in f16 and the norms in f32, under llama.cpp's names, as llama.cpp's
`convert_hf_to_gguf.py` does with `--outtype f16`.
SmolLM2-135M-Instruct gives the same tensors, tokens and merges, byte for
byte, as Ollama's `smollm2:135m`. So does Qwen2.5-0.5B-Instruct, compared with
the f16 file of `bartowski/Qwen2.5-0.5B-Instruct-GGUF`. Gemma 3 270M gives the same tensors
and tokens as that of `unsloth/gemma-3-270m-it-GGUF`. Krill-0.8B, a Qwen 3.5, gives the
matrices of `convert_hf_to_gguf.py --outtype bf16` byte for byte. Of its vectors 8 of 288 decay
rates differ in the last bit, where frugl has the nearest value. To compare the export of a
model in the folder `smol` with such a file, get the script and use:

```
git clone --depth 1 https://github.com/ambujone/frugl
python3 frugl/scripts/check-gguf.py same smol smollm2-135m.gguf
```

<a id="train-a-gguf-file-further"></a>
### Fine-tune a GGUF file

frugl fine-tunes the model in a GGUF file, also one that you already run in Ollama. Name it as `ollama list` does:

```
curl -fLO https://ambujone.github.io/frugl/cafe/cafe.csv
frugl new cafe.csv --job answers --model ollama:qwen3:0.6b
frugl train cafe
ollama run cafe "Which bus goes to Cafe Lumo?"
```

On Windows, in PowerShell:

```
curl.exe -fLO https://ambujone.github.io/frugl/cafe/cafe.csv
frugl new cafe.csv --job answers --model ollama:qwen3:0.6b
frugl train cafe
ollama run cafe "Which bus goes to Cafe Lumo?"
```

[Teach the model that you run in Ollama](run-your-model-in-ollama.md) shows what you see. This is every
detail:

- `ollama:NAME` goes with `--job answers`, `labels` and `fields`. The folder gets the name of your table.
  `-o FOLDER` gives it another one.
- `frugl train cafe` runs on the graphics chip of a Mac, else on an NVIDIA card, else on the processor.
  `--backend c` picks the processor.
- After the last step it writes `cafe/cafe.gguf` and `cafe/cafe.Modelfile` and gives them to Ollama as
  `cafe`. It does so only if Ollama has no model of that name. The original model stays as it is.
- Train the folder again after `mv cafe cafe-2` and Ollama gets `cafe-2` next to `cafe`.
- Ctrl-C ends the training early and keeps what your model learned. frugl prints the command that gives
  it to Ollama then.
- `cafe/ollama.txt` has the name of the model that you started from. Without this file `frugl train`
  leaves Ollama alone.

For a program that you want to change yourself write it alone:

```
frugl new ollama:qwen3:0.6b --chat --lora 16 -o my-qwen/chat.frugl
frugl plan my-qwen/chat.frugl
```

`frugl plan` says how much memory the training takes before anything runs. Put your `train.jsonl` and
`val.jsonl` into `my-qwen`, one conversation in each line:

```
{"messages": [{"role": "user", "content": "Where is my order?"}, {"role": "assistant", "content": "On its way!"}]}
```

Then train and talk to it. The last command writes the trained model for Ollama:

```
frugl train my-qwen/chat.frugl --tokenizer my-qwen/tokenizer.json --save my-qwen/chat.ck
frugl chat my-qwen/chat.frugl --load my-qwen/chat.ck --tokenizer my-qwen/tokenizer.json
frugl export my-qwen/chat.frugl --load my-qwen/chat.ck --merge-lora --ollama --weights q8 -o my-qwen.gguf
```

A GGUF file that you downloaded works the same way:

```
frugl new Qwen3-0.6B-Q4_K_M.gguf --chat --lora 16 -o my-qwen/chat.frugl
```

- **Trained and compared with llama.cpp:** qwen3:0.6b, qwen3.5:0.8b, qwen2.5:0.5b, llama3.2:1b,
  lfm3:1.7b and gemma3:270m from Ollama's library. Each learned for 50 steps and then llama.cpp
  measured the same gain with the adapter, to 0.03 of the loss.
- **More families that `frugl new` writes a program for:** Qwen 3.8 and Qwen 4, Qwen models with
  experts, Gemma 4, Nanbeige, Granite, SmolLM3, OLMo 2, Nemotron 3, MiniCPM5 with experts and Muse
  Glimmer. Compare the first loss with llama.cpp before a long run.
- **Back to Ollama:** Qwen2.5, Qwen3, Qwen 3.5 without experts, Llama and Gemma 3 with the last
  command above. Talk to the others with `frugl chat` or
  [`frugl serve`](use-your-llm-in-your-app.md).
- **Files:** f32, bf16, f16, Q8_0, Q4_0, the blocks of names from IQ1_S and Q2_K to Q6_K and the
  [ternary ones](lora.md#teach-a-ternary-model-your-job). A model in several files works too. Name the
  first one.
- **No second download:** frugl reads the weights out of the GGUF file. The folder gets the
  tokenizer, the chat template and a link to the file.
- **The same model:** LoRA trains on the weights that you run. The program keeps blocks of 4 bits in
  [k4](language.md), which has the same 16 steps for each 32 values, and others in q8. Before the
  first step, the loss of Qwen3-0.6B in Q4_K_M is 3.0779 on a text for which llama.cpp gives 3.0860.

To use less memory, give `--weights q4`. A ternary file takes the least of all as it is.
For your own mix, change the line `store` of the program.

### Compare a GGUF file with your adapter

Merged your adapter with another tool? See how much of it is in the GGUF file, tensor by tensor:

```
frugl check my-model.gguf --like my-adapter
```

```
my-model.gguf: kept: all 168 matrices that the adapter changes have its update, with 100% of its strength
```

`my-adapter` is the folder with `adapter_model.safetensors` and `adapter_config.json`, as PEFT, Unsloth
and frugl save it. Any tool can have made the GGUF file. frugl takes the base model that the config
names. `--base` gives another one, as a folder or an id of Hugging Face.

If something is missing, the answer is `partly lost` or `lost`, with the tensor and what to do. The
command then ends with an error, so that a script stops before it uploads the file:

```
my-model.gguf: partly lost
- `q_proj` in all 28 layers is that of the base model, without the training: see `blk.0.attn_q.weight`.
  Merge again with a tool that knows `q_proj`, such as merge_and_unload() of PEFT, and convert again
```

It finds:

- an update that was merged with the wrong scale and how strong it is in the file
- modules whose training is not in the file
- an output layer that is tied to the embedding, or an embedding that changed with it
- another chat template than that of the training, with what both write for the same message
- rounding that hides what the adapter learned, with a note if it comes close to that

The percentage says how much of the update is in the file. From 75% on frugl says `kept`. That does not
mean the same answers: rounding to 4 bits can change them, so try a few of your own prompts too. frugl
compares the matrices that the adapter trained, the embedding, the output layer and the chat template.
It does not run the model or look at the values of other matrices. It takes files in f32, f16, bf16, Q8_0 and the blocks of names such as Q2_K, Q4_K_M, Q6_K and
IQ4_XS.

<a id="the-chat-format-and-the-settings"></a>
### The chat template and the settings in the Modelfile

The Modelfile has the chat format that `frugl chat` uses, the tokens that end a
reply there and the same temperature, 0.2. `--modelfile FILE` writes it to
another place, also with `--gguf`. `--system TEXT` adds a system message for
every chat that has none. A model of `frugl new --job` gets the one in its
`system.txt` without that. With [the newest code](install.md#the-newest-code) the chat
template that `frugl export FOLDER` writes has it too, so transformers and llama.cpp
get the same tokens as `frugl chat`. A model that learned from a table gets a text
there without the spaces and line ends around it, as it learned. For Gemma 3 it goes in the first message of the user,
as in the model's own template. With only a `FROM` line Ollama picks the format
itself and the answers differ: it leaves out the system message that SmolLM2's
format starts with, lets Qwen3 think before it answers and gives Llama 3.2
today's date.

Models without a fine-tune in f16 gave these greedy replies of up to 40 tokens, with a
context of 1024 tokens. The pirate chats are most of the prompts. In each reply
that is missing here, two tokens are about as likely where it parts, so rounding
decides:

| Model | The same as frugl in llama.cpp | In Ollama 0.40.23 |
|---|---|---|
| SmolLM2-135M-Instruct | 51 of 51 | 48 of 48 |
| Qwen2.5-0.5B-Instruct | 48 of 51 | 46 of 48 |
| Qwen3-0.6B | 50 of 51 | 47 of 48 |
| Llama-3.2-1B-Instruct | 51 of 51 | 48 of 48 |
| Gemma 3 270M | 50 of 51 | 47 of 48 |
| Gemma 3 1B | 50 of 51 | 48 of 48 |

`check-gguf.py` prints these numbers for the models that you name, here in the folders `smol` and `qwen3`.
[Get it](#which-models-it-takes) first:

```
python3 frugl/scripts/check-gguf.py ollama smol qwen3
```

`--check` compares the file with llama.cpp for you. Put llama.cpp's
`llama-server` on the PATH and add the flag to the export:

```
frugl export smol/pirate.frugl --load pirate.ck --merge-lora --gguf -o pirate.gguf --check
```

frugl and llama.cpp then write the likeliest reply of up to 40 tokens to the
same prompts. llama.cpp uses the chat template and the tokenizer in the file
and its own settings. If all is well the export prints
`51 of 51 replies match`. When two tokens are about as likely, rounding can pick
the other one. The file is good then too and the export prints two lines, such as
`50 of 51 replies match` and `1 more: where they part two tokens are about as
likely, so rounding decides`. If a reply differs otherwise, the export ends
with an error. It names the first token that differs and the likely cause: an
extra start token, another chat template, other merges, a repetition penalty,
RoPE scaling or the weights.

47 of the prompts come from the pirate chats. One has a system message, letters
of other languages and code. Three are long and fill the context of the program
up to 3000 tokens. `--check my.jsonl` asks your own, in the format of
[`frugl sample --prompts`](chat.md#many-replies-to-a-file-of-prompts). A note
tells how many prompts were left out because the program's context has no room
for 40 more tokens after them.

Checked with build 13209 of llama.cpp on Linux. To run
the check on models that you downloaded, or on SmolLM2 with five faults put
into its file on purpose, use:

```
python3 frugl/scripts/check-gguf.py replies smol qwen3
python3 frugl/scripts/check-gguf.py faults smol
```

The second one ends with `found 5 of 5 faults`: an extra start token, a
repetition penalty, a chat template without the system message, other RoPE
scaling and two swapped merges.

Things to know:

- frugl computes in f32 and the file holds f16 or less. llama.cpp also rounds what
  it multiplies with matrices in bf16, q8 and q4. That is where the rounding
  comes from. frugl answers with the values in the file, so
  the check compares the two programs and the score says what the rounding costs.
- frugl asks llama.cpp for replies without thinking and with the date in
  Llama 3's template, as `frugl chat` writes them. On its own `llama-server`
  lets Qwen3 think and gives Llama 3.2 today's date.
- Long prompts find wrong RoPE scaling. Set a T of 3040 or more in the program
  to ask them at full length.
- Prompts with the kind of text that your users write, such as their language
  or code, find merges in another order.
- The export writes the GGUF file first. Then it gives `llama-server` up to
  10 minutes to load the model and 10 for each reply.

Without `--gguf`, `frugl export` writes a folder that `frugl chat` and
transformers load. When the file holds only the model's tensors under
their Hugging Face names, as with `--merge-lora`, export copies
`config.json`, the tokenizer files and the chat template from the folder
of the program's `model ... from` file:

```
frugl export smol/pirate.frugl --load pirate.ck --merge-lora -o pirate/model.safetensors
echo "Where should I go on holiday?" | frugl chat pirate --temperature 0
```

```
merged `q_lora_a` and `q_lora_b` into `q_w`, scale 2, 30 updates
...
wrote pirate/model.safetensors
copied config.json, tokenizer.json and tokenizer_config.json from smol
Arr, choose a port city or island, matey, where the sea be calmer.
```

That is the same reply as the program's with its checkpoint. Ollama
0.40.21 on a Mac imports such a folder (`FROM ./pirate`) for its MLX
runner. That runner does not read SmolLM2's tokenizer yet, so
`ollama run pirate` stops with `unsupported pretokenizer "Digits"`. It
does read Qwen3's.

## Take your own model to PyTorch

`frugl export --torch` takes a model that you wrote yourself to PyTorch, together
with what it learned:

```
frugl train examples/tiny/tiny.frugl --save tiny.ck
frugl export examples/tiny/tiny.frugl --load tiny.ck --torch tiny
```

`tiny/model.py` is your program in Python. Your functions, loops, names and
comments are still there, the `model` block is an `nn.Module` and the shapes
stand in comments. It needs only PyTorch, so you can read it, change it and go
on training there. `tiny/model.safetensors` holds the params. In the folder
`tiny`:

```python
import torch
from safetensors.torch import load_file
from model import GPT2

model = GPT2()
model.load_state_dict(load_file("model.safetensors"))
logits = model(torch.tensor([[1, 2, 3]]))
```

`model.loss(idx, tgt)` is the loss of the train block. For data in columns it
takes the columns that the loss reads, such as `model.loss(x, y)`. Params that
the program freezes have `requires_grad=False`.

The model also takes another batch size and shorter rows if the program gives
both a name, as `B` and `T` in `tokens("rhymes.txt", B, T)`, and uses those
names for its shapes. It reads them from the shape of `idx` and computes from
them what the program computes from the constants. A param with an axis of `T`,
such as `wpe: f32[T, C]`, is cut to the length of the rows. The logits and the
loss are the same as frugl's up to the rounding of f32.

The tokens are those of your training data. In a model that learned from a
`.txt` file each character is a token and its number is its place in
`sorted(set(text))`, where `text` is all the text of the `data` clause.
