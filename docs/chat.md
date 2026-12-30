# Chat with a model

You talk to a model from Hugging Face or to your own in the terminal.
Run the commands in the folder that [holds `examples`](install.md#get-the-examples).

## Chat

`frugl chat` talks to an instruct model. Give it the model's Hugging
Face id:

```
frugl chat HuggingFaceTB/SmolLM2-135M-Instruct
```

The first time, frugl downloads the files it reads with `curl` to
`~/.cache/frugl/hf/HuggingFaceTB/SmolLM2-135M-Instruct`, or under
`$XDG_CACHE_HOME/frugl/hf` if that is set. Later runs read them from there
without asking Hugging Face. If Hugging Face's own tools, such as
`hf download` or transformers, have already downloaded the whole model to
`~/.cache/huggingface/hub`, or where `HF_HOME` or `HF_HUB_CACHE` puts it, frugl
uses that copy instead. If the download stops, run the same command again and
it picks up where it stopped. Before the weights, frugl downloads the config
and the tokenizer and checks that it can run the model and knows its chat
template. It says how large the weights are and if the model is larger than
your memory, so you can stop there. `frugl serve` checks that the model fits.
frugl checks the downloaded weights against the SHA-256 that Hugging Face
lists for them.

A model with 32 billion parameters takes 24 GB of disk in place of 66 GB if you
round it to 4 bits while it downloads. This needs a release after 0.5.16:

```
frugl download revy1/CodeV-T1-32B-RL --weights q4
```

frugl rounds each file as soon as it is there and deletes the original before the
next one. The command prints the folder of the model, which you give to `frugl chat`,
`serve` and `new` in place of the id. With `--weights q4` they compute the same bits as from
the original files and read less than a third of the bytes at each start. `--weights q8`
keeps 8 bits.

A gated model, such as Llama 3.2, needs an access token. Accept the
model's license on its Hugging Face page, create a token at
https://huggingface.co/settings/tokens and set `HF_TOKEN` to it. If you
have logged in with `hf auth login`, frugl uses that token without
`HF_TOKEN`. frugl also reads `HF_ENDPOINT`, for a mirror of Hugging Face.

A directory with the model's `config.json`, `model.safetensors`,
`tokenizer.json` and `tokenizer_config.json` works too. A directory
comes first when its name is spelled like an id.

Type a message and press Enter. The reply appears as the model writes it.
`/reset` starts the conversation over, `/help` shows the commands and `/exit` or
Ctrl-D ends it. A model that learned labels or fields reads each message by itself.
frugl chat reads one message a line from stdin, so it also answers in a
pipe:

```
$ printf 'What is the capital of France?\nAnd of Italy?\n' | frugl chat HuggingFaceTB/SmolLM2-135M-Instruct --temperature 0
The capital of France is Paris.
The capital of Italy is Rome.
```

Put a text of several lines, such as a receipt, on one line first or each line is
a message of its own: `tr '\n' ' ' < receipt.txt | frugl chat ...`. A line with
`/reset` starts over before the next text.

In a pipe a message that gets no answer, such as one too long for the
model, gets an empty line and the error names its line. The messages after
it get their answers on their own lines. At the end `frugl chat` lists the
lines with no answer and exits with an error.

A model that you trained from nothing on a `.txt` file of questions and
answers needs no tokenizer: `frugl chat mine.frugl --load mine.ck`. It answers
each message on its own and does not read the ones before it. See [From a file
of questions to a chat](from-questions-to-chat.md).

The chat template comes from `chat_template.jinja` or
`tokenizer_config.json`. frugl knows these templates: ChatML, which
SmolLM2, Qwen2.5 Instruct and Qwen2.5-VL use, Qwen3-VL's, Qwen3's, Qwen 3.5's, Qwen 3.6's, Qwen
3.8's, Qwen 4's, that of Llama 3 and 3.2 Instruct, Gemma 3's, that of Gemma 4, that of Mistral 7B Instruct v0.3, Nanbeige 4.3's, MiniCPM5's, LFM3's, those of Granite 3.3 and Granite 4.2, Inkling 2's, ZAYA1.5's, SmolLM3's, that of OLMo 2 Instruct, Muse Glimmer 1.5's and Nemotron 3's, which Nemotron-3-Nano-4B, Nemotron Cascade 3 and Dory 2.0 use. Another template is an error.
frugl writes the template in Rust instead of running its Jinja code, and its
tokens are those of transformers' `apply_chat_template` on 10 conversations
for each of SmolLM2-135M, Qwen2.5-0.5B, Qwen2.5-VL-3B, Qwen3-VL-2B, Llama 3.2
1B and Llama 3 8B Instruct, on 27 for Qwen3-0.6B, on 26 for each of Qwen3.5-0.8B, Qwen3.6-27B
and Qwen3.8-27B, on 13 for gemma-3-270m-it, on 24 for each of gemma-4-E2B-it, gemma-4-12B-it and gemma-4-E4B-it-MLX-4bit, whose template is an earlier one, on 18 for each of Nanbeige4.3-3B and LFM3-1.7B, on
15 for Mistral-7B-Instruct-v0.3, on 14 for Muse-Glimmer-1.5-30B, on 34 for
each of NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16, NVIDIA-Nemotron-3-Nano-4B-BF16 and Nemotron-Labs-Cascade-3-30B-A3B, on 10 for each of granite-3.3-2b-instruct and OLMo-2-0425-1B-Instruct, on 35 for
granite-4.2-3b and on 16 for each of SmolLM3-3B and MiniCPM5-2B and on 21 for ZAYA1.5-8B-Diffusion. With a SentencePiece tokenizer, they were
checked on NeuralHermes-2.5-Mistral-7B, a ChatML fine-tune of Mistral: the
tokens and masks are those that transformers' `PreTrainedTokenizerFast`
gives. Llama 3.2's template writes today's date into the system message in
transformers. frugl writes the date the template falls back to, 26 Jul 2024,
so the tokens do not change from day to day. The check gave transformers
that date. The templates of Granite 3.3 and SmolLM3 write today's date too and
frugl writes the day of the model's release: April 16, 2025 for Granite 3.3 when
you give no system message and 08 July 2025 for SmolLM3.

Qwen3 can think before it answers. frugl turns thinking off, as
`enable_thinking=False` does in transformers: the start of a reply ends
with an empty think block, `<think>\n\n</think>\n\n`, and the replies
before the last user message are written without their think blocks. A
fine-tune learns the reply after the empty block, or the whole think block
when a reply in the data has reasoning in `<think>` tags. Templates whose
replies always start with `<think>`, as those of QwQ and Qwen3's Thinking
models do, are an error.

Qwen3's template also writes tools. The tools go in the system message,
each as the JSON text that transformers' `tojson` writes, which is
Python's `json.dumps`. A reply's tool calls follow its content, each a
`<tool_call>` block with the tool's name and its arguments. Arguments
given as a string, as OpenAI's API gives them, are written as they are.
The results of tools, messages with the role `tool`, become one user
message with each result in `<tool_response>` tags. For Qwen3-0.6B the
tokens and masks are those of transformers on 9 conversations with
tools.

Qwen 3.5's template writes tools too, but a call is a
`<function=get_weather>` block with one `<parameter=city>` block for each
argument. frugl turns thinking off for these models as well. Other templates
refuse tools, tool calls and their results.

Qwen 3.6's template is Qwen 3.5's except that arguments that are not text
are written as JSON, such as `true` in place of `True`.

Qwen 3.8's template writes arguments as Qwen 3.6's does. Every reply keeps
its empty think block, so `frugl chat` reads only the new message at each
turn. An empty system message is left out. A think block in a reply of your
data stays in the text after the empty one, as in transformers.

Qwen 4's template writes tools and their calls too, with thinking off. Its
tokens are those of the encoder that Qwen ships with the model, which splits
each message into tokens apart from the template around it. So text such as
`<|im_end|>` in a message stays text. The tokens and masks are those of
that encoder on 30 conversations.

Nemotron 3's template writes tools and calls as Qwen 3.5's does, with each
tool in tags such as `<name>` and `<parameter>` in place of JSON. frugl turns
thinking off, so a reply starts with `<think></think>`. The block stays in
every reply, so `frugl chat` reads only the new message at each turn. Granite
4.2's template is the same with each tool as a line of JSON.

Gemma 3's template has no system turn. It puts the system message at the
start of the first user message, followed by a blank line. After the
system message the roles must go user, assistant, user and so on: frugl
refuses other orders, as the template does in transformers. A reply ends
at `<end_of_turn>`.

```
frugl chat gemma-3-270m-it
```

Gemma 4's template writes the system message as a turn of its own and ends
each turn with `<turn|>`. frugl turns thinking off, as transformers does
unless you set `enable_thinking`, and leaves the thoughts in `<|channel>`
blocks out of the replies it writes. The templates of the larger Gemma 4
models start a reply with an empty thought and so does frugl.

Mistral 7B Instruct v0.3's template writes each user message between
`[INST]` and `[/INST]`, and nothing starts a reply, so the model writes
a space before the content of its reply. frugl leaves that space out of
the replies it shows and sends. The template puts the system message at
the start of the last user message, followed by a blank line. So in a
chat each turn moves it, and the model reads the conversation again from
the turn before. A conversation that ends with a reply, as those to
fine-tune on do, has no system message in the template's text. The roles
must alternate as with Gemma 3, and only the first message may be a
system message. The templates of Mistral 7B Instruct v0.1 and v0.2,
which write `[INST]` as text, and those of later Mistral models are an
error.

Muse Glimmer 1.5's template starts every conversation with a system message
of its own and puts yours in it. In transformers it also writes today's date
there. frugl leaves the date out, so the tokens do not change from day to day.
The model can write messages to itself before it answers. frugl
starts each reply as a message to the user, so it answers at once.

The model keeps a KV cache of the conversation, so each turn reads only
the new message. With a model directory the model reads at most 1024
tokens, or `--context`. A program reads its `T`. When the conversation no
longer fits, frugl leaves out the oldest exchanges and says so.
`--temperature` is 0.2 unless set, `--tokens` caps a reply at 512 tokens
and `--system` replaces the template's system message.

## An adapter that you trained in the cloud

PEFT and Unsloth save a LoRA adapter as a folder with
`adapter_model.safetensors` and `adapter_config.json`. Give frugl the folder:

```
echo "What is the capital of France?" | frugl chat my-adapter
frugl serve my-adapter
```

frugl reads the base model, the rank, the scale and the layers from
`adapter_config.json`. The base model downloads the first time, as any model
that you name by its id. If the folder has a `tokenizer.json`, frugl uses that
tokenizer and its chat template.

frugl runs LoRA and rsLoRA on the attention, the MLP and the LM head of the
Llama, Qwen, Mistral, Granite, SmolLM3 and OLMo 2 models that `frugl new` writes and on
those of [Nemotron 3](run-gemma-llama-and-more.md#nemotron-3-and-cascade-3). It runs an adapter
exactly or stops with the reason, such as DoRA or a trained embedding. Merge
such an adapter with the tool that trained it, such as PEFT's
`merge_and_unload()`, save the model with its tokenizer and give frugl that
folder. If the config names no base model or one ending in `-bnb-4bit`, the
error says what to write in its place.

To train the adapter further on your own conversations, write its program and
put `train.jsonl` and `val.jsonl` [next to it](teach-your-data.md#fine-tuning-on-conversations):

```
frugl new my-adapter --chat -o my.frugl
```

It prints the command that trains, with the paths of the adapter and the
tokenizer. Save to a folder of its own and the result is an adapter again, which
frugl and PEFT both load:

```
frugl train my.frugl --load my-adapter/adapter_model.safetensors --tokenizer ~/.cache/frugl/hf/HuggingFaceTB/SmolLM2-135M-Instruct/tokenizer.json --save better/adapter_model.safetensors
frugl chat better
```

## Questions about a picture

Qwen 3.5 models also read pictures. `--image` shows one with your first
message:

```
frugl chat Qwen/Qwen3.5-0.8B --image photo.jpg
```

You can ask more about the same picture and show another one with
`/image other.jpg`, which goes with your next message. On most terminals you
can drop the file on the window after `/image`. Give `--image` several times
to ask about several pictures at once.

frugl reads JPEG and PNG files of up to 50 million pixels. It turns a phone
photo the right way up as the file says. Like transformers it leaves out
transparency: a transparent pixel shows the colour it has without it, which
can be black. A PNG with 16 bits a sample keeps the high byte of each. Pillow
does the same but for grey, where it gives white for every value above 255.
frugl cannot read HEIC, WebP or GIF and says so. Save such a picture as a JPEG
first. An iPhone saves HEIC files unless you choose Most Compatible in Settings
under Camera, Formats.

A picture takes one token for every 32 x 32 pixels and at most 1,024 tokens,
which is about a million pixels. frugl makes a larger one smaller and says so.
`--image-tokens N` sets another limit, up to 16,384. A higher one helps with
small print and takes longer, since the model looks at the whole picture before
its first word. With `--image` the context is 4 times that limit unless you set
`--context`. A conversation that gets longer leaves out its oldest exchanges
with their pictures.

The part of the model that reads pictures is in memory only while it reads
one. Its weights are in bf16 with every `--weights`. It runs with the C, Metal
and CUDA backends. The interpreter refuses pictures. Only Qwen3.5-0.8B
[was checked](run-qwen.md#pictures-with-qwen-35). The larger ones and Qwen3.8-27B have such
a part too, so frugl also takes pictures for them. Other models refuse a
picture.

## Many replies to a file of prompts

`frugl sample --prompts` draws replies to the prompts of a JSONL file, so
that a checker can score them, for example before and after a
fine-tune. Each line holds `messages` that end with a user message, or a
`prompt` string, which becomes one user message, and maybe an `id`:

```
{"id": "dog", "prompt": "How many legs does a dog have?"}
{"id": "uk", "messages": [{"role": "system", "content": "Answer in one line."}, {"role": "user", "content": "What is the capital of England?"}]}
```

With the checkpoint that [Fine-tuning on conversations](teach-your-data.md#fine-tuning-on-conversations) trains:

```
frugl sample examples/chat/chat.frugl --load pirate.ck --tokenizer examples/chat/tokenizer.json --prompts prompts.jsonl --samples 8 --temperature 1 --tokens 100 -o replies.jsonl
```

frugl writes each prompt with the chat template, draws 8 replies to it,
up to 16 at a time in rows of the model, and writes one JSON line for
each reply, in order:

```
{"line":1,"id":"dog","try":0,"seed":0,"end":"stop","text":"...","tokens":[...]}
```

Each group of rows is written as soon as it is done, and stderr says how
many replies are done, so a run that stops keeps the replies it finished.
`line` is the prompt's line in the file and `try` counts its replies
from 0. Reply `k` of the whole file draws with seed `--seed + k`, so the
same seed gives the same replies. `end` is `stop` when the reply ended at
the token that ends a message, which `text` and `tokens` leave out, and
`length` when it reached `--tokens` or the end of the context. At the end
stderr says how many replies were cut off like that. Prompts too long to
leave room for a reply are an error before the first one is asked, with
their lines.

If the folder that `frugl new --job` wrote has a `system.txt`, the model
learned with that instruction. `--system "$(cat tickets/system.txt)"` gives it
to every prompt that has no system message, so the lines need only
`{"prompt": "..."}`.
