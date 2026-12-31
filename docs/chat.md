# Chat with an LLM in your terminal

<a id="chat-with-a-model"></a>
**One line downloads a model and you talk to it in your terminal.** Nothing that you write leaves your computer:

```
frugl chat HuggingFaceTB/SmolLM2-135M-Instruct
```

The name is the model's id on Hugging Face. Type a message and press Enter. The reply appears as the model writes it.

| Type | What it does |
|---|---|
| `/reset` | starts the conversation over |
| `/image other.jpg` | shows a picture with your next message |
| `/help` | shows the commands |
| `/exit` or Ctrl-D | ends the chat |

<a id="chat"></a>
## Pick what it talks to

| You have | Write |
|---|---|
| a model on Hugging Face | `frugl chat HuggingFaceTB/SmolLM2-135M-Instruct` |
| a folder with the model | `frugl chat gemma-3-270m-it` |
| [an adapter from PEFT or Unsloth](#an-adapter-that-you-trained-in-the-cloud) | `frugl chat my-adapter` |
| your own model from a file of questions | `frugl chat mine.frugl --load mine.ck` |

- **A folder** needs the model's `config.json`, `model.safetensors`, `tokenizer.json` and `tokenizer_config.json`. It
  comes first when its name is spelled like an id.
- **Your own model from a `.txt` file of questions and answers** needs no tokenizer. It answers each message on its own
  and does not read the ones before it. See [From a file of questions to a chat](from-questions-to-chat.md).
- **A model that learned labels or fields** also reads each message by itself.

Run the commands with files of the repo in the folder that [holds `examples`](install.md#get-the-examples).

<a id="set-how-it-answers"></a>
## Set the system prompt, the temperature and the context

| Option | What it does | Without it |
|---|---|---|
| `--system "Answer in one line."` | replaces the system message of the model's template | the template's own |
| `--temperature 0` | a lower number gives the likely words more often | 0.2 |
| `--tokens 100` | cuts a reply after that many tokens | 512 |
| `--context 4096` | how many tokens of the conversation the model reads | at most 1024 |

A program reads its `T` in place of `--context`. When the conversation no longer fits, frugl leaves out the oldest
exchanges and says so. The model keeps what it has read in a KV cache, so each turn reads only the new message.

frugl writes your messages in the form that each model learned. [Chat templates](chat-templates.md) lists the models it
knows and what it does with thinking and tools.

## Ask questions about your own notes

Put your notes as `.txt` files into a folder `notes`. The model reads them before your question:

```
echo "When are we open on Saturday?" > question.txt
frugl chat Qwen/Qwen3-0.6B --context 4096 --system "Answer from these notes: $(cat notes/*.txt)" < question.txt
```

The first time it downloads the model (1.5 GB) and prepares it for your processor. Leave out `< question.txt` to ask one question after another. With 4,096 tokens there is room for about 2,500 words of
notes. A larger number of `--context` reads more.

## Ask from a script

`frugl chat` reads one message a line, so it also answers in a pipe:

```
$ printf 'What is the capital of France?\nAnd of Italy?\n' | frugl chat HuggingFaceTB/SmolLM2-135M-Instruct --temperature 0
The capital of France is Paris.
The capital of Italy is Rome.
```

Put a text of several lines on one line first, such as a receipt. Otherwise each line is a message of its own: `tr '\n'
' ' < receipt.txt | frugl chat ...`. A line with `/reset` starts over before the next text.

A message can get no answer, such as one that is too long for the model. It gets an empty line and the error names its
line. The messages after it get their answers on their own lines. At the end `frugl chat` lists the lines with no answer
and exits with an error.

## Download a large model in 4 bits

A model with 32 billion parameters takes 24 GB of disk in place of 66 GB if frugl rounds it to 4 bits while it downloads:

```
frugl download revy1/CodeV-T1-32B-RL --weights q4
```

It prints the folder of the model. Give that folder to `frugl chat`, `serve` and `new` in place of the id. With
`--weights q4` they compute the same bits as from the original files. They read less than a third of the bytes at each
start. `--weights q8` keeps 8 bits. frugl rounds each file as soon as it is there and deletes the original before the next
one.

## Get a model that asks for a login

frugl downloads a gated model, such as Llama 3.2, with your access token from Hugging Face:

1. Accept the license on the model's page on Hugging Face.
2. Create a token at [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens).
3. Set `HF_TOKEN` to it. If you logged in with `hf auth login`, frugl uses that token.

<a id="an-adapter-that-you-trained-in-the-cloud"></a><a id="use-an-adapter-that-you-trained-in-the-cloud"></a>
## Run a LoRA adapter from PEFT or Unsloth

`frugl chat` and `frugl serve` run a LoRA adapter that you trained in the cloud with PEFT or Unsloth. Give frugl
the folder with `adapter_model.safetensors` and `adapter_config.json`:

```
echo "What is the capital of France?" | frugl chat my-adapter
frugl serve my-adapter
```

frugl reads the base model, the rank, the scale and the layers from `adapter_config.json`. The base model downloads the
first time. If the folder has a `tokenizer.json`, frugl uses that tokenizer and its chat template.

### Train it further

Put `train.jsonl` and `val.jsonl` with your conversations [next to the
program](teach-your-data.md#fine-tuning-on-conversations) that this writes:

```
frugl new my-adapter --chat -o my.frugl
```

It prints the command that trains, with the paths of the adapter and the tokenizer. Save to a folder of its own. The
result is an adapter again, which frugl and PEFT both load:

```
frugl train my.frugl --load my-adapter/adapter_model.safetensors --tokenizer ~/.cache/frugl/hf/HuggingFaceTB/SmolLM2-135M-Instruct/tokenizer.json --save better/adapter_model.safetensors
frugl chat better
```

### Which adapters work

LoRA and rsLoRA on the attention, the MLP and the LM head of these models work:

- the Llama, Qwen, Mistral, Granite, SmolLM3 and OLMo 2 models that `frugl new` writes
- [Nemotron 3](run-gemma-llama-and-more.md#nemotron-3-and-cascade-3)

frugl runs an adapter exactly or stops with the reason, such as DoRA or a trained embedding. Merge such an adapter with the
tool that trained it, such as PEFT's `merge_and_unload()`. Save the model with its tokenizer and give frugl that folder.
If the config names no base model or one ending in `-bnb-4bit`, the error says what to write in its place.

<a id="questions-about-a-picture"></a>
## Ask about a picture

With a Qwen 3.5 model `frugl chat` also reads pictures. `--image` shows one with your first message:

```
frugl chat Qwen/Qwen3.5-0.8B --image photo.jpg
```

Then ask more about the same picture. `/image other.jpg` shows another one. On most terminals you can drop the file on
the window after `/image`. Give `--image` several times to ask about several pictures at once.

**Your file** is a JPEG or a PNG of up to 50 million pixels. frugl turns a phone photo the right way up as the file says.
It cannot read HEIC, WebP or GIF and says so. Save such a picture as a JPEG first. An iPhone saves HEIC files unless you
choose Most Compatible in Settings under Camera, Formats.

**Small print** needs more tokens. A picture takes one token for every 32 x 32 pixels and at most 1,024 tokens, which is
about a million pixels. frugl makes a larger one smaller and says so. `--image-tokens N` sets another limit, up to 16,384.
A higher one takes longer, since the model looks at the whole picture before its first word.

**A long chat** leaves out its oldest exchanges with their pictures. With `--image` the context is 4 times the limit of
tokens unless you set `--context`.

**The models.** Only Qwen3.5-0.8B [was checked](run-qwen.md#pictures-with-qwen-35). The larger ones and Qwen3.8-27B have a
part that reads pictures too, so frugl also takes pictures for them. Other models refuse a picture. The part runs with the
C, Metal and CUDA backends and the interpreter refuses pictures. It is in memory only while it reads one. Its weights are
in bf16 with every `--weights`.

**The colours.** Like transformers frugl leaves out transparency: a transparent pixel shows the colour it has without it,
which can be black. A PNG with 16 bits a sample keeps the high byte of each. Pillow does the same but for grey, where it
gives white for every value above 255.

<a id="many-replies-to-a-file-of-prompts"></a>
## Get many replies to a file of prompts

`frugl sample --prompts` draws several replies to each prompt of a file. A checker can then score your model before and
after a fine-tune. Each line of `prompts.jsonl` holds a `prompt` or `messages` that end with a user message, and maybe an
`id`:

```
{"id": "dog", "prompt": "How many legs does a dog have?"}
{"id": "uk", "messages": [{"role": "system", "content": "Answer in one line."}, {"role": "user", "content": "What is the capital of England?"}]}
```

This takes the checkpoint that [Fine-tuning on conversations](teach-your-data.md#fine-tuning-on-conversations) trains:

```
frugl sample examples/chat/chat.frugl --load pirate.ck --tokenizer examples/chat/tokenizer.json --prompts prompts.jsonl --samples 8 --temperature 1 --tokens 100 -o replies.jsonl
```

You get one JSON line for each reply, in order:

```
{"line":1,"id":"dog","try":0,"seed":0,"end":"stop","text":"...","tokens":[...]}
```

| Field | What it says |
|---|---|
| `line` | the line of the prompt in the file |
| `try` | which reply to the prompt it is, from 0 |
| `seed` | reply `k` of the whole file draws with seed `--seed + k`, so the same command gives the same replies with one version of frugl |
| `end` | `stop` if the reply ended by itself, `length` if it reached `--tokens` or the end of the context |
| `text`, `tokens` | the reply, without the token that ends a message |

- **Put what your prompts share first.** With [the newest code](install.md#the-newest-code) your tables, a long document or the rules of a task
  are read once for all prompts and not again for each. A file with several such texts is fastest with the prompts of each one together.
- **You can stop it.** frugl draws up to 16 replies at a time and writes them as soon as they are done. stderr says how
  many are done.
- **Cut replies** are counted at the end on stderr.
- **A prompt that is too long** to leave room for a reply is an error before the first one is asked. The error names its
  line.
- **Your model learned with an instruction?** If the folder that `frugl new --job` wrote has a `system.txt`, add `--system
  "$(cat tickets/system.txt)"`. It goes to every prompt that has no system message, so the lines need only `{"prompt":
  "..."}`.

<a id="where-the-files-go"></a>
## Where frugl stores the models

- **The folder.** frugl downloads with `curl` to `~/.cache/frugl/hf/HuggingFaceTB/SmolLM2-135M-Instruct`, or under
  `$XDG_CACHE_HOME/frugl/hf` if that is set. Later runs read the files there without asking Hugging Face.
- **A copy that you have.** `hf download` or transformers may have put the whole model in `~/.cache/huggingface/hub`, or
  where `HF_HOME` or `HF_HUB_CACHE` says. Then frugl uses that copy.
- **A download that stops.** Run the same command again and it picks up where it stopped.
- **The size.** Before the weights frugl downloads the config and the tokenizer. It checks that it can run the model and
  knows its chat template. It says how large the weights are and if the model is larger than your memory, so you can stop
  there. `frugl serve` checks that the model fits.
- **The check.** frugl compares the weights with the SHA-256 that Hugging Face lists for them.
- **A mirror of Hugging Face.** Set `HF_ENDPOINT` to it.
