# Serve an LLM on your computer with OpenAI's API

<a id="serve-a-model-to-your-apps"></a>
**Your apps call a model on your computer as they call OpenAI.** The address is all that you change. Start the server:

```
frugl serve slm4all/SLM4ALL-v1 --memory 2GB
```

It downloads the model the first time. Then it says how much memory it takes and waits for your apps:

```
context: 4096 tokens, to fit in memory. --context T sets it
memory plan: bf16 weights 256.57 MiB, KV cache 180.00 MiB for 4096 tokens, working memory 74.49 MiB to read 256 tokens at once, 4 calls at once 1017.89 MiB, server 215.06 MiB, 1.70 GiB in all, fits in 1.86 GiB
serving SLM4ALL-v1 at http://127.0.0.1:8080/v1, 4 calls at once, Ctrl-C stops it
```

Save this as `ask.py` and run it in a second terminal. It needs `pip install openai`:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="none")
r = client.chat.completions.create(
    model="SLM4ALL-v1", messages=[{"role": "user", "content": "What is the capital of France?"}]
)
print(r.choices[0].message.content)
```

That is all. Any API key works. Do you use another tool?

| You use | Go to |
|---|---|
| Claude Code, Codex, OpenCode or another coding agent | [Your coding agent on your own computer](coding-agents.md) |
| Open WebUI, LangChain or LiteLLM | [Connect your tools](connect-your-tools.md) |
| Anthropic's SDK | [Claude Code on your own model](claude-code.md) |
| your own fine-tune | [Use your own LLM in your app](use-your-llm-in-your-app.md) |

<a id="serving"></a>
## Pick a model

`frugl serve` takes a model as [`frugl chat`](chat.md#pick-what-it-talks-to) does: an id on Hugging Face, a folder or an
adapter. `--weights q4` makes it [smaller](run-in-4-bits.md). It answers three APIs on 127.0.0.1:

| Address | API |
|---|---|
| `POST /v1/chat/completions` | OpenAI's chat completions |
| `POST /v1/responses` | [OpenAI's Responses](#the-responses-api) |
| `POST /v1/messages` | [Anthropic's Messages](claude-code.md#apps-with-anthropics-sdk) |
| `GET /v1/models` | the name of the model and the size of its context as `max_model_len` |

Give a client the base URL `http://127.0.0.1:8080/v1`.

## Set the memory and the length of a chat

`--memory` is what the model may take. Give 6GB, 12GB or whatever your other programs leave. frugl then picks two things:

- **The context**, the longest conversation that the model can read, with its reply.
- **How many requests run at once**, up to 8.

Without `--memory` one request runs at a time. The limit is then 3/4 of the computer's memory. The context is as many
tokens as fit, up to what the model takes and at most 8192.

Set `--context` for a longer chat or for a shorter and faster one. frugl never lowers a `--context` that you set. If it
does not fit, `frugl serve` stops and names the `--context` or `--weights` that would fit. A longer context needs more
memory and reads prompts more slowly, even short ones.

[The server in detail](serve-in-detail.md#how-the-memory-is-counted) has the limits on each kind of card and how a large
model starts faster from the second time on.

<a id="get-the-reply-word-by-word"></a>
## Stream the reply word by word

`frugl serve` sends the reply word by word if you add `"stream": true` to the request:

```
curl http://127.0.0.1:8080/v1/chat/completions -d '{"messages": [{"role": "user", "content": "Hi"}], "stream": true}'
```

## Answer several people at once

`frugl serve --rows N` answers up to N requests at once. Ask for as many rows as the requests that you send at once:

```
frugl serve HuggingFaceTB/SmolLM2-135M-Instruct --rows 8
```

It works with models such as Llama, Qwen2.5 and Gemma 3 and `--backend metal`, `cuda` or `c`, the default. Without it
requests run one after another and take no more memory. The plan at the start says how much memory the rows take. [How rows
share the model](serve-in-detail.md#how-rows-share-the-model) has the rest.

<a id="get-json-of-your-schema"></a>
## Get structured output as JSON of your schema

With `response_format` the reply of `frugl serve` is JSON that your app can read, with any model. Add this to the first
program of this page:

```python
import json

r = client.chat.completions.create(
    model="SmolLM2-135M-Instruct",
    messages=[{"role": "user", "content": "Anna is 31 and lives in Oslo. Give the name, age and city as JSON."}],
    response_format={"type": "json_schema", "json_schema": {"name": "person", "schema": {
        "type": "object",
        "properties": {"name": {"type": "string"}, "age": {"type": "integer"}, "city": {"type": "string"}},
        "required": ["name", "age"],
    }}},
)
person = json.loads(r.choices[0].message.content)
```

The model draws only from the tokens that keep the reply to the schema. So the smallest model writes JSON that parses and
matches.

- **Say in your message what you want in each field.** The model reads the message and not the schema.
- **Leave room.** Give `max_tokens` for the shortest reply, about one token for each byte of it. When `max_tokens` comes
  near, frugl lets the model draw only what still closes the JSON in time.
- **Any JSON object.** `{"type": "json_object"}` gives one.
- **The rules.** [Which rules work](serve-in-detail.md#which-schema-rules-work) lists what a schema can have.

OpenAI's client also writes the schema of a Pydantic class and reads the reply as one, in the same program:

```python
from typing import Optional
from pydantic import BaseModel

class City(BaseModel):
    name: str
    country: Optional[str]

class Person(BaseModel):
    name: str
    age: int
    home: City

r = client.chat.completions.parse(
    model="SmolLM2-135M-Instruct",
    messages=[{"role": "user", "content": "Anna is 31 and lives in Oslo. Give her name, age and home as JSON."}],
    response_format=Person,
)
person = r.choices[0].message.parsed
```

## Let the model call your functions

Give `tools` in the request. A reply that calls tools comes back as OpenAI's `tool_calls`, with `finish_reason`
`"tool_calls"`. Your messages may then hold those replies and the results of the tools, with the role `tool`. You need a
model with the chat template of Qwen3, Qwen 3.5, Qwen 3.6, Qwen 3.8, Qwen 4, Nemotron 3 or Granite 4.2. With other models a
request with tools gets a 400 error that says so.

| `tool_choice` | What the model does |
|---|---|
| `"auto"` | chooses whether to call a tool |
| `"required"` | makes one call |
| `{"type": "function", "function": {"name": "NAME"}}` | calls that tool |
| `"none"` | does not see the tools |

`"parallel_tool_calls": false` allows at most one call. Every call names one of your tools and has arguments that match its
`parameters`. [Tool calls in detail](serve-in-detail.md#tool-calls) says what comes back when there is no room for a call.

<a id="the-responses-api"></a>
## Use OpenAI's Responses API

`frugl serve` answers OpenAI's Responses API at `POST /v1/responses`, which Codex and OpenAI's Agents SDK use. Ask it with OpenAI's client:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="none")
r = client.responses.create(model="any", input="What is the capital of France?")
print(r.output_text)
```

- **What it reads.** `input`, `instructions`, `tools`, `tool_choice`, `parallel_tool_calls`, `max_output_tokens`,
  `temperature`, `top_p`, `top_k`, `min_p`, `stream` and a JSON Schema in `text.format`.
- **`input`** is a text or a list of messages, tool calls and their results. Send the whole conversation in it with each
  request.
- **`tools`** can have the types `function`, `custom` and `namespace`. Calls keep to the schema of their tool.
- **Pictures** come as `input_image`. Start the server with [`--image-tokens`](#pictures).
- **A cut reply.** One that `max_output_tokens` ends has the status `incomplete`.
- **`usage.input_tokens_details.cached_tokens`** says how much of the prompt was already read.

<a id="long-texts"></a>
## Ask about long texts

Ask `frugl serve` about a text of 4,000 tokens and the answer starts after 0.76 s with a Qwen3 0.6B model on a Tesla T4. For
16,000 tokens it is 5.5 s. Give `--context` room for your text and the answer:

```
frugl serve Qwen/Qwen3-0.6B --weights q4 --context 17408 --backend cuda
```

[How a long prompt is read](serve-in-detail.md#how-a-long-prompt-is-read) says why.

## Go on after a restart

Ask about a long manual today and go on tomorrow: of a chat with 8,209 tokens `frugl serve` read only the 44 new ones after a
restart. Start it on the processor as always.

This needs the newest code. `pip install --force-reinstall git+https://github.com/ambujone/frugl` [builds it with Rust](install.md#the-newest-code) in about two minutes.

```
frugl serve Qwen/Qwen3.5-0.8B
```

Once a reply is out, the server keeps what it has read of a chat with 1,000 tokens or more in a file. After a restart it
takes that file when a request starts with the same text. `cached_tokens` in the reply says how many tokens it did not read
again. The next reply has the same tokens as without the restart, bit for bit, when it goes on with that chat and draws with
temperature 0 or a `seed`.

- **A new question comes first.** The server stops writing as soon as a request arrives and goes on later. Leave it running
  for a few seconds after the last reply, so that the file is whole.
- **The same model.** A file is used only with the same weights and LoRA, the same `--context` and the same build of frugl.
  If a byte of it changed, the text is read again as if there were no file.
- **Its size.** A chat takes 25 KB for each token with Qwen3.5-0.8B and 229 KB with Qwen3-0.6B.
- **Where it is.** The files are in `~/.cache/frugl/chats` or in `$XDG_CACHE_HOME/frugl/chats`. They hold what you typed
  and are not encrypted. On Linux and macOS only your user can read them. You can delete them at any time.
- **How much it takes.** At most 20 GiB, and never the last 2 GiB that are free. The chat used longest ago goes first.
  `--disk 5GiB` sets another limit. `--disk none` writes no chats and leaves the files that are there to you.
- **Which models.** Models of text such as Qwen3, Qwen 3.5 and Gemma 3, on the processor with one request at a time, the
  default. With `--memory` add `--rows 1`.

Time it on your computer with three models, after
`git clone --depth 1 https://github.com/ambujone/frugl && cd frugl`:

```
python3 bench/restart/restart.py
```

<a id="pictures"></a>
## Send pictures

A Qwen 3.5 model also reads pictures. Start the server with `--image-tokens N`, the most tokens of a picture:

```
frugl serve Qwen/Qwen3.5-0.8B --image-tokens 1024
```

Then a message may hold pictures, in the form that OpenAI's API has for them. The URL of a picture is a `data:` URL with the
JPEG or PNG file in it:

```python
import base64

from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="none")
photo = base64.b64encode(open("photo.jpg", "rb").read()).decode()
r = client.chat.completions.create(
    model="Qwen3.5-0.8B",
    messages=[{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{photo}"}},
        {"type": "text", "text": "What is in this picture?"},
    ]}],
)
print(r.choices[0].message.content)
```

- **Without `--image-tokens`** a request with a picture gets a 400 error that names the flag.
- **An address of the web** gets a 400 error that says what to send. `frugl serve` fetches no address and opens no file for
  a request. A server on your computer would otherwise read your files and your network for anyone who can send it a
  request.
- **A large picture** takes at most the tokens of `--image-tokens`, as in [frugl chat](chat.md#ask-about-a-picture). The
  server's own output says when it made one smaller.
- **A second question** about a picture does not read it again. The pictures of the last request stay in memory as what the
  model read.

<a id="with-open-webui-opencode-and-langchain"></a><a id="with-open-webui-and-langchain"></a><a id="with-litellm"></a>
## Connect other tools

[Connect your tools](connect-your-tools.md) has the lines to copy for a chat page in your browser with [Open
WebUI](connect-your-tools.md#with-open-webui), for an agent with [LangChain](connect-your-tools.md#with-langchain) and for
[LiteLLM](connect-your-tools.md#with-litellm).

## When a request fails

| You see | What it means |
|---|---|
| 400 with the name of a member | that member would change the reply and frugl does not do it. The error says what to send |
| 403 | a web page asked, or the `Host` header names [another computer](serve-in-detail.md#who-can-ask-your-model) |
| 503 | no room at the moment. Send the request again |
| another 4xx | the request never fits. The answer says why |
| `context_length_exceeded` | the conversation is too long. Make it shorter or set a larger `--context` |

A request has up to 10 MiB, or 32 MiB for a model that reads pictures.
