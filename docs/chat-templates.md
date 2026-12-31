# Chat templates of Qwen, Llama, Gemma, Mistral and more

<a id="chat-templates"></a>
**You type plain text and the model reads it in the form that it learned.** A chat template puts marks around each
message. frugl takes the template from the model's `chat_template.jinja` or `tokenizer_config.json`, so you write nothing.
This page says which ones it knows and what each does with your system message, with thinking and with tools.

<a id="find-your-model"></a>
## Which chat template your model has

| Models | The template | Thinking | Tools |
|---|---|---|---|
| SmolLM2, Qwen2.5 Instruct, Qwen2.5-VL | ChatML | | |
| Qwen3-VL | its own | | |
| [Qwen3](#qwen3) | its own | turned off | yes |
| [Qwen 3.5, Qwen 3.6, Qwen 3.8, Qwen 4](#qwen-35-to-qwen-4) | one for each | turned off | yes |
| Llama 3 and 3.2 Instruct | Llama 3's | | |
| [Gemma 3](#gemma-3) | its own | | |
| [Gemma 4](#gemma-4) | its own | turned off | |
| [Mistral 7B Instruct v0.3](#mistral-7b-instruct-v03) | its own | | |
| [Nemotron-3-Nano-4B, Nemotron Cascade 3, Dory 2.0](#nemotron-3-and-granite-42) | Nemotron 3's | turned off | yes |
| [Granite 4.2](#nemotron-3-and-granite-42) | its own | turned off | yes |
| [Muse Glimmer 1.5](#muse-glimmer-15) | its own | skipped | |
| Inkling 2 | its own | turned off | yes |
| [Mistral 5 Nano](#mistral-5-nano) | its own | in the reply | yes |
| Nanbeige 4.3, MiniCPM5, LFM3, ZAYA1.5, SmolLM3 | one for each | turned off | |
| Granite 3.3, OLMo 2 Instruct | one for each | | |

Another template is an error. So are templates whose replies always start with `<think>`, as those of QwQ and Qwen3's
Thinking models do. Templates without `yes` under Tools refuse tools, tool calls and their results.

## The date in the system message

Some templates write today's date into the system message. frugl writes a fixed one, so the tokens do not change from day
to day:

| Model | The date |
|---|---|
| Llama 3.2 | 26 Jul 2024, the date the template falls back to |
| Granite 3.3 without a system message | April 16, 2025, the day of its release |
| SmolLM3 | 08 July 2025, the day of its release |
| Muse Glimmer 1.5 | none |

## Mistral 5 Nano

**Thinking.** Write the thoughts of a reply at its start, between `[THINK]` and `[/THINK]`. frugl learns them with the reply.
A reply without them is learned as it is. The setting for the effort is `high`, the default of the model.

**Tools.** The tools go before the first question. Calls and results are written as Mistral's own library writes them.

## Qwen3

**Thinking.** Qwen3 can think before it answers. frugl turns that off, as `enable_thinking=False` does in transformers. The
start of a reply ends with an empty think block, `<think>\n\n</think>\n\n`. The replies before the last user message are
written without their think blocks. A fine-tune learns the reply after the empty block. If a reply in your data has
reasoning in `<think>` tags, it learns the whole think block.

**Tools.** The tools go in the system message, each as the JSON text that transformers' `tojson` writes, which is Python's
`json.dumps`. The tool calls follow the content of a reply. Each is a `<tool_call>` block with the tool's name and its
arguments. Arguments given as a string, as OpenAI's API gives them, are written as they are. The results of tools are
messages with the role `tool`. They become one user message with each result in `<tool_response>` tags.

## Qwen 3.5 to Qwen 4

frugl turns thinking off for all of them.

- **Qwen 3.5.** A tool call is a `<function=get_weather>` block with one `<parameter=city>` block for each argument.
- **Qwen 3.6.** The same as Qwen 3.5, except that arguments that are not text are written as JSON, such as `true` in place
  of `True`.
- **Qwen 3.8.** Arguments are written as in Qwen 3.6. Every reply keeps its empty think block, so `frugl chat` reads only
  the new message at each turn. An empty system message is left out. A think block in a reply of your data stays in the
  text after the empty one, as in transformers.
- **Qwen 4.** The tokens are those of the encoder that Qwen ships with the model. It splits each message into tokens apart
  from the template around it. So text such as `<|im_end|>` in a message stays text.

## Nemotron 3 and Granite 4.2

Nemotron 3's template writes tools and calls as Qwen 3.5's does, with each tool in tags such as `<name>` and `<parameter>`
in place of JSON. Granite 4.2's is the same with each tool as a line of JSON. frugl turns thinking off, so a reply starts
with `<think></think>`. The block stays in every reply, so `frugl chat` reads only the new message at each turn.

## Gemma 3

There is no system turn. The system message goes at the start of the first user message, followed by a blank line. After it
the roles must go user, assistant, user and so on. frugl refuses other orders, as the template does in transformers. A
reply ends at `<end_of_turn>`.

## Gemma 4

The system message is a turn of its own and each turn ends with `<turn|>`. frugl turns thinking off, as transformers does
unless you set `enable_thinking`. It leaves the thoughts in `<|channel>` blocks out of the replies it writes. The templates
of the larger Gemma 4 models start a reply with an empty thought and so does frugl.

## Mistral 7B Instruct v0.3

Each user message stands between `[INST]` and `[/INST]`. Nothing starts a reply, so the model writes a space before it.
frugl leaves that space out of the replies it shows and sends.

The system message goes at the start of the last user message, followed by a blank line. So in a chat each turn moves it.
The model then reads the conversation again from the turn before. A conversation that ends with a reply, as those to
fine-tune on do, has no system message in the template's text.

The roles must alternate as with Gemma 3 and only the first message may be a system message. The templates of Mistral 7B
Instruct v0.1 and v0.2, which write `[INST]` as text, and those of later Mistral models are an error.

## Muse Glimmer 1.5

Every conversation starts with a system message of the template and yours goes in it. The model can write messages to
itself before it answers. frugl starts each reply as a message to the user, so it answers at once.

## How the templates were checked

frugl writes each template in Rust and does not run its Jinja code. Its tokens are those of transformers'
`apply_chat_template` on this many conversations:

| Model | Conversations |
|---|---|
| SmolLM2-135M, Qwen2.5-0.5B, Qwen2.5-VL-3B, Qwen3-VL-2B, Llama 3.2 1B, Llama 3 8B Instruct | 10 each |
| granite-3.3-2b-instruct, OLMo-2-0425-1B-Instruct | 10 each |
| gemma-3-270m-it | 13 |
| Muse-Glimmer-1.5-30B | 14 |
| Mistral-7B-Instruct-v0.3 | 15 |
| SmolLM3-3B, MiniCPM5-2B | 16 each |
| Nanbeige4.3-3B, LFM3-1.7B | 18 each |
| ZAYA1.5-8B-Diffusion | 21 |
| gemma-4-E2B-it, gemma-4-12B-it, gemma-4-E4B-it-MLX-4bit, whose template is an earlier one | 24 each |
| Qwen3.5-0.8B, Qwen3.6-27B, Qwen3.8-27B | 26 each |
| Qwen3-0.6B | 27 |
| NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16, NVIDIA-Nemotron-3-Nano-4B-BF16, Nemotron-Labs-Cascade-3-30B-A3B | 34 each |
| granite-4.2-3b | 35 |

- **Tools.** For Qwen3-0.6B the tokens and masks are also those of transformers on 9 conversations with tools.
- **Qwen 4.** The tokens and masks are those of Qwen's own encoder on 30 conversations.
- **The date.** The check of Llama 3.2 gave transformers the date that frugl writes.
- **SentencePiece.** Templates with such a tokenizer were checked on NeuralHermes-2.5-Mistral-7B, a ChatML fine-tune of
  Mistral. The tokens and masks are those that transformers' `PreTrainedTokenizerFast` gives.
